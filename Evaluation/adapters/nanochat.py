"""Candidate native adapter for the audited d6d86cb-era GPT/KVCache API.
Only explicit local source checkout and safe tokenizer JSON; never unpickle a tokenizer
or run the native Engine's calculator/tool execution. Real reference assets must be tested.
"""
import importlib
import subprocess
import sys
import time
from pathlib import Path
import torch
from .base import ModelAdapter
from ..experiments import revision
from ..protocol import read,sha


def validate_entry(entry,profile):
    if entry.get('layout')!='nanochat_d6d86cb_native' or entry.get('tokenizer_format') not in ('tiktoken_json','hf_tokenizer_json'):
        raise ValueError('Unsupported Nanochat layout/tokenizer format; explicit version adapter required')
    revision(entry['source_revision']);revision(entry['revision'])
    if not entry['source_revision'].startswith('d6d86cb'):
        raise ValueError('Only audited d6d86cb source API supported; patched/later revisions need a separate reviewed adapter')
    if not isinstance(entry.get('source_dir'),str) or not entry['source_dir']:raise ValueError('Local Nanochat checkout required')
    if not isinstance(entry.get('tokenizer_provenance'),str) or not entry['tokenizer_provenance'].strip():raise ValueError('Verified tokenizer provenance required')
    cfg=read(entry['config']['path']);cfg=cfg.get('model_config',cfg)
    fields={'sequence_len','vocab_size','n_layer','n_head','n_kv_head','n_embd'}
    if set(cfg)!=fields or any(type(v) is not int or v<=0 for v in cfg.values()):raise ValueError('Unsupported Nanochat GPTConfig')
    if cfg['n_layer']!=profile['reference_depth'] or cfg['sequence_len']!=entry['context'] or cfg['n_embd']!=profile['own_model_config']['d_model'] or cfg['n_embd']%cfg['n_head'] or cfg['n_head']%cfg['n_kv_head'] or (cfg['n_embd']//cfg['n_head'])%2:raise ValueError('Reference depth/width/context mismatch')
    return cfg


def source_modules(entry):
    path=Path(entry['source_dir']).resolve()
    def git(*args):return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()
    if Path(git('rev-parse','--show-toplevel')).resolve()!=path or git('rev-parse','HEAD')!=entry['source_revision'] or git('status','--porcelain','--untracked-files=all'):
        raise ValueError('Reference source must be exact pinned clean local checkout')
    # Extra ignored .py files must not silently override tracked imports.
    tracked=set(git('ls-files','nanochat').splitlines())
    for file in (path/'nanochat').rglob('*.py'):
        if str(file.relative_to(path)) not in tracked or file.is_symlink():raise ValueError('Unexpected reference Python source')
    for name,module in list(sys.modules.items()):
        if name=='nanochat' or name.startswith('nanochat.'):
            f=getattr(module,'__file__',None)
            if not f or not Path(f).resolve().is_relative_to(path/'nanochat'):raise ValueError('Different Nanochat source already imported; use separate process')
    sys.path.insert(0,str(path))
    try:
        gpt=importlib.import_module('nanochat.gpt');engine=importlib.import_module('nanochat.engine')
        if not all(Path(m.__file__).resolve().is_relative_to(path/'nanochat') for m in (gpt,engine)):raise ValueError('Reference import path mismatch')
        return gpt,engine
    finally:sys.path.remove(str(path))


class SafeTokenizer:
    def __init__(self,path,format):
        import base64
        if format=='tiktoken_json':
            import tiktoken
            p=read(path)
            if set(p)!={'name','pat_str','mergeable_ranks','special_tokens'}:raise ValueError('Unexpected safe tokenizer JSON fields')
            if not isinstance(p['mergeable_ranks'],list):raise ValueError('Expected base64 rank pairs')
            ranks={base64.b64decode(k,validate=True):v for k,v in p['mergeable_ranks']}
            if len(ranks)!=len(p['mergeable_ranks']):raise ValueError('Duplicate tokenizer byte sequences')
            self.impl=tiktoken.Encoding(name=p['name'],pat_str=p['pat_str'],mergeable_ranks=ranks,special_tokens=p['special_tokens']);self.special=p['special_tokens'];self.vocab=self.impl.n_vocab;self.format=format
        else:
            from tokenizers import Tokenizer
            self.impl=Tokenizer.from_file(str(path));self.special={t['content']:int(t['id']) for t in read(path).get('added_tokens',[]) if t.get('special')};self.vocab=self.impl.get_vocab_size();self.format=format
        if not {'<|bos|>','<|user_start|>','<|user_end|>','<|assistant_start|>','<|assistant_end|>'}<=set(self.special):raise ValueError('Required native template markers missing')
        if len(set(self.special.values()))!=len(self.special) or any(type(v) is not int or not 0<=v<self.vocab for v in self.special.values()):raise ValueError('Invalid special token mapping')
    def encode(self,text):
        ids=self.impl.encode_ordinary(text) if self.format=='tiktoken_json' else self.impl.encode(text,add_special_tokens=False).ids
        if set(ids)&set(self.special.values()):raise ValueError('Special marker in ordinary input')
        return ids
    def decode(self,ids):
        return self.impl.decode(list(ids)) if self.format=='tiktoken_json' else self.impl.decode(list(ids),skip_special_tokens=False)
    def render(self,messages):
        from Step06_post_training.post01_conversation import normalize_messages
        normalize_messages(messages,for_generation=True)
        # Native d6d86cb behavior: system merged into first user using blank line.
        messages=[dict(m) for m in messages]
        if messages[0]['role']=='system':
            messages[1]['content']=messages[0]['content']+'\n\n'+messages[1]['content'];messages=messages[1:]
        ids=[self.special['<|bos|>']]
        for m in messages:
            role=m['role'];ids.extend([self.special[f'<|{role}_start|>'],*self.encode(m['content']),self.special[f'<|{role}_end|>']])
        ids.append(self.special['<|assistant_start|>']);return ids


class NanochatAdapter(ModelAdapter):
    def __init__(self,entry,device):
        super().__init__();gpt,engine=source_modules(entry);cfg=read(entry['config']['path']);cfg=cfg.get('model_config',cfg)
        self.tokenizer=SafeTokenizer(entry['tokenizer']['path'],entry['tokenizer_format']);self.context=entry['context'];self.bos=self.tokenizer.special['<|bos|>'];self.eos=self.tokenizer.special['<|assistant_end|>'] if entry['stage']=='sft' else self.bos;self.special=set(self.tokenizer.special.values());self.cache_type=engine.KVCache
        if self.tokenizer.vocab!=cfg['vocab_size']:raise ValueError('Reference vocabulary mismatch')
        state=torch.load(entry['weights']['path'],map_location='cpu',weights_only=True)
        if not isinstance(state,dict) or not state or not all(isinstance(v,torch.Tensor) for v in state.values()):raise ValueError('Expected native tensor-only state dict')
        clean={k.removeprefix('_orig_mod.'):v for k,v in state.items()}
        if len(clean)!=len(state):raise ValueError('Duplicate native state keys')
        with torch.device('meta'):self.model=gpt.GPT(gpt.GPTConfig(**cfg))
        self.model.to_empty(device=device);self.model.init_weights();self.model.load_state_dict(clean,strict=True,assign=True);self.model.to(device=device,dtype=torch.float32).eval()
        # Native GPT asserts BF16 rotary tables; preserve the upstream quantized buffers.
        self.model.cos=self.model.cos.to(torch.bfloat16);self.model.sin=self.model.sin.to(torch.bfloat16)
        self.audit["native_bf16_rotary_tables"]=1
        if self.model.config.sequence_len!=self.context:raise ValueError('Native context mismatch')
    def encode(self,text):return self.tokenizer.encode(text)
    def decode(self,ids):return self.tokenizer.decode(ids)
    def logits(self,ids):return self.model(ids)
    @torch.inference_mode()
    def _sample(self,ids,budget,stop):
        if len(ids)+budget>self.context:raise ValueError('Prompt exceeds context budget')
        m=self.model.config;cache=self.cache_type(batch_size=1,num_heads=m.n_kv_head,seq_len=len(ids)+budget,head_dim=m.n_embd//m.n_head,num_layers=m.n_layer)
        x=torch.tensor([ids],device=self.device,dtype=torch.long);banned=sorted(self.special-({self.eos} if stop else set()))
        for _ in range(budget):
            logits=self.model(x,kv_cache=cache)[0,-1].float();logits[banned]=-torch.inf;token=int(logits.argmax().item());yield token
            if stop and token==self.eos:return
            x=torch.tensor([[token]],device=self.device,dtype=torch.long)
    def stream_ids(self,ids,budget,stop=False):
        from contextlib import closing
        with closing(self._sample(ids,budget,stop)) as stream:
            for token in stream:
                if stop and token==self.eos:return
                yield token
    def chat_turn(self,messages,budget):
        ids=self.tokenizer.render(messages);start=time.monotonic();sampled=list(self._sample(ids,budget,True));stop=bool(sampled and sampled[-1]==self.eos);visible=sampled[:-1] if stop else sampled
        return {'messages':messages,'response':self.decode(visible),'metadata':{'prompt_tokens':len(ids),'completion_tokens':len(sampled),'finish_reason':'stop' if stop else 'length','stop_token_sampled':stop,'dropped_turns':0,'generation_seconds':time.monotonic()-start}}
