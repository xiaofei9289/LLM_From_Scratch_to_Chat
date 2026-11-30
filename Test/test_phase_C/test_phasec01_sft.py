"""CPU acceptance with real GPT/AdamW/DDP and synthetic byte tokenizer."""
import json
from dataclasses import replace
from pathlib import Path
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import TensorDataset
from Step02_data.data06_data_loader import build_cyclic_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline02_loss import compute_loss
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline05_checkpoint import save_checkpoint, load_checkpoint, read_parent_checkpoint
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step06_post_training.post02_chat_template import render_conversation
from Step06_post_training.post03_sft_data import prepare_sft_data, verify_sft_data
from Step06_post_training.post04_sft_dataset import SFTDataset
from Step06_post_training.post05_sft_trainer import SFTTrainer
from Step06_post_training.post06_sft_train import run_sft
from Step07_chat.chat01_engine import ChatEngine


class ByteTokenizer:
    special_token_to_id = {f'<|{name}|>': 256 + i for i, name in enumerate(
        ('bos','user_start','user_end','assistant_start','assistant_end','python_start','python_end','output_start','output_end'))}
    vocab = dict.fromkeys(range(265))
    fingerprint = 'test-tokenizer'
    def encode_ordinary(self, text): return list(text.encode())
    def encode_special(self, token): return self.special_token_to_id[token]
    def decode(self, ids): return bytes(ids).decode(errors='replace')
    def decode_single_token_bytes(self, i): return bytes([i])


def messages(user='Q', answer='ABC'):
    return [{'role':'user','content':user},{'role':'assistant','content':answer}]


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps({'messages': row}, ensure_ascii=False)+'\n' for row in rows), encoding='utf-8')


def test_template_alignment_and_injection():
    tok = ByteTokenizer()
    conversation = [{'role':'system','content':'S'}, *messages('<|assistant_end|>', '你好')]
    ids, mask = render_conversation(tok, conversation)
    prompt, _ = render_conversation(tok, conversation[:-1], for_generation=True)
    assert ids[:len(prompt)] == prompt
    assert ids.count(260) == 1
    assert [i for i, keep in zip(ids,mask) if keep] == [*tok.encode_ordinary('你好'),260]
    assert not any(mask[:len(prompt)])
    with pytest.raises(ValueError): render_conversation(tok, messages()[:-1])


def test_dataset_manifest_mask_and_padding(tmp_path):
    tok = ByteTokenizer()
    train,val,output = [tmp_path/n for n in ('train','val','data')]
    write_jsonl(train,[messages(),messages(),messages('long','x'*100)])
    write_jsonl(val,[messages('Other','Y')])
    manifest = prepare_sft_data(train,val,output,tok,32)
    assert manifest['splits']['train']['retained'] == 1
    assert manifest['splits']['train']['duplicates'] == manifest['splits']['train']['too_long'] == 1
    assert len(verify_sft_data(output,tok.fingerprint,32)) == 64
    x,y = SFTDataset(output/'train',32,256)[0]
    assert x.shape == y.shape == (32,)
    assert y[y!=-100].tolist() == [65,66,67,260]
    assert x[-1] == 256 and y[-1] == -100
    with pytest.raises(FileExistsError): prepare_sft_data(train,val,output,tok,32)
    p=output/'train.mask.bin'; changed=bytearray(p.read_bytes()); changed[0]^=1; p.write_bytes(changed)
    with pytest.raises(ValueError,match='fingerprint'): verify_sft_data(output,tok.fingerprint,32)


def test_overlap_rejected(tmp_path):
    train,val,output = [tmp_path/n for n in ('train','val','data')]
    write_jsonl(train,[messages()]); write_jsonl(val,[messages()])
    with pytest.raises(ValueError,match='overlap'): prepare_sft_data(train,val,output,ByteTokenizer(),32)
    assert not output.exists()


def tiny_model(vocab=16, context=4):
    return GPT(BaseModelConfig(vocab_size=vocab,context_length=context,d_model=16,n_layers=1,n_heads=2,n_kv_heads=1,d_ff=32))


def config(**kwargs):
    return replace(TrainingConfig(micro_batch_size=1,gradient_accumulation_steps=2,max_steps=3,warmup_steps=0,
        device='cpu',grad_clip=100.,tokenizer_path='synthetic.json',learning_rate=.001,eval_interval=2,
        checkpoint_interval=2,log_interval=1),**kwargs)


def data():
    return (torch.tensor([[1,2,3,4],[2,3,4,5],[3,4,5,6],[4,5,6,7]]),
            torch.tensor([[2,-100,-100,-100],[3,4,5,-100],[-100,-100,-100,-100],[5,6,7,8]]))


def assert_global_gradient(rank=0,world_size=1):
    torch.manual_seed(123)
    raw=tiny_model(); ref=tiny_model(); ref.load_state_dict(raw.state_dict())
    model=DDP(raw,broadcast_buffers=False) if world_size>1 else raw
    cfg=config(); x,y=data()
    loader=build_cyclic_dataloader(TensorDataset(x,y),1,rank=rank,world_size=world_size)
    opts=build_optimizers(raw,cfg,adamw_only=True)
    params=[p for group in opts['adamw'].param_groups for p in group['params']]
    assert len(params)==len(set(map(id,params)))==len(list(raw.parameters()))
    trainer=SFTTrainer(model,loader,None,opts,cfg,'data','tok',{'stage':'sft'})
    metric=trainer.train_step(); n=2*world_size
    loss=compute_loss(ref(x[:n]),y[:n]); loss.backward()
    assert metric['train_loss']==pytest.approx(loss.item(),rel=1e-5)
    assert metric['supervised_tokens']==int((y[:n]!=-100).sum())
    for p,q in zip(raw.parameters(),ref.parameters()):
        torch.testing.assert_close(p.grad,q.grad,rtol=2e-4,atol=2e-6)


def test_global_gradient_single(): assert_global_gradient()


def ddp_worker(rank,path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=f'file://{path}',rank=rank,world_size=2)
    try: assert_global_gradient(rank,2)
    finally: dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(),reason='Gloo unavailable')
def test_global_gradient_two_rank(tmp_path):
    mp.spawn(ddp_worker,args=(str((tmp_path/'rendezvous').resolve()),),nprocs=2,join=True)


def test_zero_global_tokens():
    model=tiny_model(); cfg=config(); x,y=data(); y.fill_(-100)
    trainer=SFTTrainer(model,build_cyclic_dataloader(TensorDataset(x,y),1),None,
        build_optimizers(model,cfg,adamw_only=True),cfg,'data','tok',{'stage':'sft'})
    with pytest.raises(ValueError,match='No supervised'): trainer.train_step()
    assert trainer.global_step==0


def assert_tree_equal(a,b):
    if isinstance(a,torch.Tensor): torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: assert_tree_equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for i,j in zip(a,b): assert_tree_equal(i,j)
    else: assert a==b


def test_weight_inheritance_and_resume(tmp_path):
    tok=ByteTokenizer(); train,val,root=[tmp_path/n for n in ('train','val','data')]
    write_jsonl(train,[messages('A','B'),messages('C','DEF'),messages('E','中文')]); write_jsonl(val,[messages('F','G')])
    prepare_sft_data(train,val,root,tok,32)
    parent=tmp_path/'base.pt'; raw=tiny_model(265,32); base_opt=build_optimizers(raw,config(),adamw_only=True)
    save_checkpoint(parent,raw,base_opt,9,config(),'base-data',tok.fingerprint)
    _,sha=read_parent_checkpoint(parent,tok.fingerprint)
    cfg=config(checkpoint_dir=str(tmp_path/'full'))
    assert run_sft(parent,root,cfg,tokenizer=tok)==3
    split=replace(cfg,checkpoint_dir=str(tmp_path/'split'))
    assert run_sft(parent,root,split,stop_after_step=1,tokenizer=tok)==1
    one=Path(split.checkpoint_dir)/'checkpoint_step_1.pt'
    assert run_sft(parent,root,split,resume_path=one,tokenizer=tok)==3
    full=torch.load(Path(cfg.checkpoint_dir)/'checkpoint_step_3.pt',weights_only=True)
    resumed=torch.load(Path(split.checkpoint_dir)/'checkpoint_step_3.pt',weights_only=True)
    assert full['global_step']==resumed['global_step']==3
    assert full['task_identity']['parent_checkpoint_sha256']==sha
    for k in ('model','optimizers','rng_state','task_identity'): assert_tree_equal(full[k],resumed[k])
    with pytest.raises(ValueError,match='阶段'): load_checkpoint(Path(cfg.checkpoint_dir)/'checkpoint_step_3.pt',raw,base_opt)
    with pytest.raises(ValueError,match='Base Model'): read_parent_checkpoint(Path(cfg.checkpoint_dir)/'checkpoint_step_3.pt',tok.fingerprint)


def test_chat_generation_and_stream():
    engine=ChatEngine.__new__(ChatEngine); engine.config=InferenceConfig(greedy=True,max_new_tokens=4,device='cpu')
    engine.model=tiny_model(265,32).eval(); engine.tokenizer=ByteTokenizer(); prompt=messages()[:-1]
    ids,options=engine._prepare(prompt)
    assert ids[-1]==259 and options['eos_token_id']==260
    assert 260 not in options['forbidden_token_ids'] and 259 in options['forbidden_token_ids']
    assert engine.chat(prompt)==''.join(engine.stream(prompt))
    with pytest.raises(ValueError,match='exceeds context'): engine.chat(prompt,max_new_tokens=32)


def test_real_tokenizer_if_available(tmp_path):
    pytest.importorskip('tiktoken')
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step01_tokenizer.tokenizer01_bpe_core import BpeTables
    from Step01_tokenizer.tokenizer01_bpe_core import SPECIAL_TOKENS
    vocab={i:bytes([i]) for i in range(256)}; special={s:256+i for i,s in enumerate(SPECIAL_TOKENS)}
    vocab.update({i:s.encode() for s,i in special.items()})
    tokenizer=ByteLevelBPETokenizer(BpeTables(vocab,{},special))
    path=tmp_path/'tokenizer.json'; tokenizer.save(path); loaded=ByteLevelBPETokenizer.load(path)
    ids,mask=render_conversation(loaded,messages('<|assistant_end|>','你好'))
    assert ids.count(special['<|assistant_end|>'])==1
    assert loaded.decode([i for i,flag in zip(ids,mask) if flag][:-1])=='你好'


def ddp_resume_worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{root}/ddp_init", rank=rank, world_size=2)
    try:
        cfg = config(checkpoint_dir=root)
        x,y = data()
        def make():
            torch.manual_seed(91)
            raw = tiny_model()
            wrapped = DDP(raw, broadcast_buffers=False)
            loader = build_cyclic_dataloader(TensorDataset(x,y),1,rank=rank,world_size=2)
            return SFTTrainer(wrapped,loader,None,build_optimizers(raw,cfg,adamw_only=True),cfg,
                              "data","tok",{"stage":"sft"})
        full = make()
        for _ in range(3): full.train_step()
        partial = make(); partial.train_step()
        path = Path(root)/"ddp_resume.pt"; partial.save(path)
        resumed = make(); resumed.resume(path)
        for _ in range(2): resumed.train_step()
        assert resumed.global_step == full.global_step
        assert_tree_equal(resumed.raw_model.state_dict(),full.raw_model.state_dict())
        assert_tree_equal(resumed.optimizers["adamw"].state_dict(),full.optimizers["adamw"].state_dict())
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_resume(tmp_path):
    mp.spawn(ddp_resume_worker,args=(str(tmp_path.resolve()),),nprocs=2,join=True)


def test_real_tokenizer_end_to_end(tmp_path):
    pytest.importorskip("tiktoken")
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step01_tokenizer.tokenizer01_bpe_core import BpeTables
    from Step01_tokenizer.tokenizer01_bpe_core import SPECIAL_TOKENS
    vocab={i:bytes([i]) for i in range(256)}
    special={s:256+i for i,s in enumerate(SPECIAL_TOKENS)}
    vocab.update({i:s.encode() for s,i in special.items()})
    tok_path=tmp_path/"tokenizer.json"
    ByteLevelBPETokenizer(BpeTables(vocab,{},special)).save(tok_path)
    tok=ByteLevelBPETokenizer.load(tok_path)
    train,val,root=[tmp_path/n for n in ("train","val","data")]
    write_jsonl(train,[messages("A","你好"),messages("C","D")]); write_jsonl(val,[messages("E","F")])
    prepare_sft_data(train,val,root,tok,32)
    raw=tiny_model(265,32); base=tmp_path/"base.pt"
    cfg=config(tokenizer_path=str(tok_path),checkpoint_dir=str(tmp_path/"sft"))
    save_checkpoint(base,raw,build_optimizers(raw,cfg,adamw_only=True),9,cfg,"data",tok.fingerprint)
    run_sft(base,root,cfg)
    inf=InferenceConfig(checkpoint_path=str(Path(cfg.checkpoint_dir)/"checkpoint_step_3.pt"),
                        tokenizer_path=str(tok_path),device="cpu",greedy=True,max_new_tokens=4)
    engine=ChatEngine(inf)
    assert engine.chat(messages()[:-1])=="".join(engine.stream(messages()[:-1]))
    with pytest.raises(ValueError,match="Chat requires"):
        ChatEngine(replace(inf,checkpoint_path=str(base)))



def test_sft_trainer_configures_gpt_runtime_through_public_api():
    model = tiny_model()
    cfg = config(precision="bf16", native_gqa=True, bf16_residual=True)
    x, y = data()
    loader = build_cyclic_dataloader(TensorDataset(x, y), 1)
    optimizers = build_optimizers(model, cfg, adamw_only=True)

    trainer = SFTTrainer(model, loader, None, optimizers, cfg, "data", "tok", {"stage": "sft"})

    assert trainer.raw_model.bf16_residual is True
    assert all(block.attention.native_gqa is True for block in trainer.raw_model.blocks)


def test_stage04_shared_trainer_infrastructure():
    from Step04_training_pipeline.pipeline07_base_trainer import BaseTrainer
    from Step04_training_pipeline.pipeline07_trainer import Trainer
    assert issubclass(Trainer, BaseTrainer) and issubclass(SFTTrainer, BaseTrainer)
    assert Trainer.train_step is not SFTTrainer.train_step
    for name in ('_get_batch', '_sync_context', '_optimizer_step', 'run_on_main', 'save_checkpoint', 'load_checkpoint', '_train_loop'):
        assert getattr(Trainer, name) is getattr(SFTTrainer, name) is getattr(BaseTrainer, name)


def test_v2_sft_entry_with_synthetic_tokenizer(tmp_path):
    tok = ByteTokenizer()
    train, val, dataset = [tmp_path / n for n in ('train', 'val', 'data')]
    write_jsonl(train, [messages('A', 'B'), messages('C', 'D')])
    write_jsonl(val, [messages('E', 'F')])
    prepare_sft_data(train, val, dataset, tok, 32)
    raw = tiny_model(265, 32)
    base = tmp_path / 'base.pt'
    cfg = config(checkpoint_dir=str(tmp_path / 'sft'))
    save_checkpoint(base, raw, build_optimizers(raw, cfg, adamw_only=True), 9, cfg, 'data', tok.fingerprint)
    assert run_sft(base, dataset, cfg, tokenizer=tok, stop_after_step=1) == 1
    resume = Path(cfg.checkpoint_dir) / 'checkpoint_step_1.pt'
    assert run_sft(base, dataset, cfg, tokenizer=tok, resume_path=resume) == cfg.max_steps
    with pytest.raises(FileExistsError, match='already exists'):
        run_sft(base, dataset, cfg, tokenizer=tok)
    with pytest.raises(ValueError, match='latest checkpoint'):
        run_sft(base, dataset, cfg, tokenizer=tok, resume_path=resume)
    with pytest.raises(ValueError, match='differ from Base'):
        run_sft(base, dataset, replace(cfg, checkpoint_dir=str(tmp_path)), tokenizer=tok)
