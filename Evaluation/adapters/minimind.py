"""MiniMind2 104M native Llama-named weights. Same layout and checks as archived B09 loader."""
import torch
from .base import ModelAdapter
from ..protocol import read
from ..chat_template import read_native_template
from dataclasses import asdict


class MiniMindAdapter(ModelAdapter):
    def __init__(self,entry,device):
        super().__init__()
        from transformers import LlamaConfig,LlamaForCausalLM,PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        cfg=read(entry['config']['path']);state=torch.load(entry['weights']['path'],map_location='cpu',weights_only=True)
        expected={'model_type':'llama','hidden_size':768,'num_hidden_layers':16,'num_attention_heads':8,'num_key_value_heads':2,'intermediate_size':2048,'vocab_size':6400,'tie_word_embeddings':True}
        if entry['layout']!='llama_named_native_half_split_rope' or any(cfg.get(k)!=v for k,v in expected.items()) or cfg.get('rope_scaling') is not None: raise ValueError('Unsupported reference layout/config; do not silently convert')
        if not torch.equal(state['model.embed_tokens.weight'],state['lm_head.weight']): raise ValueError('Tied reference weights differ')
        self.context=512; self.bos=int(cfg['bos_token_id']);self.eos=int(cfg['eos_token_id'])
        config=LlamaConfig(vocab_size=6400,hidden_size=768,intermediate_size=2048,num_hidden_layers=16,num_attention_heads=8,num_key_value_heads=2,max_position_embeddings=512,rms_norm_eps=float(cfg['rms_norm_eps']),rope_theta=float(cfg['rope_theta']),hidden_act='silu',tie_word_embeddings=True,attention_bias=False,mlp_bias=False,bos_token_id=self.bos,eos_token_id=self.eos,pad_token_id=0,attention_dropout=0.0)
        self.model=LlamaForCausalLM(config);self.model.load_state_dict(state,strict=True);self.model.to(device).eval()
        if sum(p.numel() for p in self.model.parameters())!=104030976: raise ValueError('Reference parameter count mismatch')
        self.backend=Tokenizer.from_file(entry['tokenizer']['path']); self.special={int(t['id']) for t in read(entry['tokenizer']['path']).get('added_tokens',[]) if t.get('special')}
        if self.backend.get_vocab_size()!=6400 or not {self.bos,self.eos}<=self.special: raise ValueError('Reference tokenizer identity differs')
        self.chat_engine=None
        if entry['stage']=='sft':
            template=read_native_template(entry['template']['path'])
            self.tokenizer=PreTrainedTokenizerFast(tokenizer_file=entry['tokenizer']['path'],bos_token=self.backend.id_to_token(self.bos),eos_token=self.backend.id_to_token(self.eos),pad_token=self.backend.id_to_token(0),chat_template=template)
            self.chat_engine=self
    def encode(self,text):
        ids=self.backend.encode(text,add_special_tokens=False).ids
        if any(x in self.special for x in ids): raise ValueError('Special token in ordinary benchmark text')
        return ids
    def decode(self,ids): return self.backend.decode(list(ids),skip_special_tokens=False)
    def logits(self,ids): return self.model(ids,use_cache=False).logits
    @torch.inference_mode()
    def stream_ids(self,ids,budget,stop=False):
        # Explicit cached Llama single-token forwards, same timing contract as own engine.
        x=torch.tensor([ids],dtype=torch.long,device=self.device);past=None
        banned=sorted(self.special-({self.eos} if stop else set()))
        for i in range(budget):
            out=self.model(x,past_key_values=past,use_cache=True);past=out.past_key_values
            scores=out.logits[0,-1].float();scores[banned]=-torch.inf
            token=int(scores.argmax().item())
            if stop and token==self.eos: return
            yield token
            x=torch.tensor([[token]],dtype=torch.long,device=self.device)
    def chat_turn(self,messages,budget):
        from Step06_post_training.post01_conversation import normalize_messages
        normalize_messages(messages,for_generation=True)
        # Native MiniMind template; input messages retain role semantics, never string slice.
        import time
        ids=self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
        if len(ids)+budget>self.context: raise ValueError('Prompt exceeds context budget')
        start=time.monotonic()
        x=torch.tensor([ids],dtype=torch.long,device=self.device)
        with torch.inference_mode():
            result=self.model.generate(x,max_new_tokens=budget,do_sample=False,use_cache=True,eos_token_id=self.eos,pad_token_id=0,suppress_tokens=sorted(self.special-{self.eos}))
        generated=result[0,len(ids):].tolist();stop=bool(generated and generated[-1]==self.eos)
        return {'messages':messages,'response':self.backend.decode(generated,skip_special_tokens=True),'metadata':{'prompt_tokens':len(ids),'completion_tokens':len(generated),'finish_reason':'stop' if stop else 'length','stop_token_sampled':stop,'dropped_turns':0,'generation_seconds':time.monotonic()-start}}
