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
from Step04_training_pipeline.pipeline05_checkpoint import save_checkpoint, load_checkpoint, read_parent_checkpoint, base_task
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step06_post_training.post02_chat_template import render_conversation
from Step06_post_training.post03_sft_data import prepare_sft_data, verify_sft_data
from Step06_post_training.post04_sft_dataset import SFTDataset
from Step04_training_pipeline.pipeline07_base_trainer import Trainer
from Step06_post_training.post06_sft_train import run_post_training
from Step02_data.data09_dataset_manifest import sha256_file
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
    trainer=Trainer(model,loader,None,opts,cfg,'data','tok',task_identity={'stage':'sft'})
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
    trainer=Trainer(model,build_cyclic_dataloader(TensorDataset(x,y),1),None,
        build_optimizers(model,cfg,adamw_only=True),cfg,'data','tok',task_identity={'stage':'sft'})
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


def run_sft_case(parent, root, cfg, *, scope="pilot", **options):
    manifest = root / "manifest.json"
    return run_post_training(
        parent, root, cfg, stage="sft", parent_stage="base", scope=scope,
        parent_sha256=sha256_file(parent) if parent.is_file() else "0" * 64, parent_steps=3,
        dataset_sha256=sha256_file(manifest) if manifest.is_file() else "0" * 64,
        **options,
    )


def test_weight_inheritance_and_resume(tmp_path):
    tok=ByteTokenizer(); train,val,root=[tmp_path/n for n in ('train','val','data')]
    write_jsonl(train,[messages('A','B'),messages('C','DEF'),messages('E','中文')]); write_jsonl(val,[messages('F','G')])
    prepare_sft_data(train,val,root,tok,32)
    parent=tmp_path/'base.pt'; raw=tiny_model(265,32); base_opt=build_optimizers(raw,config(),adamw_only=True)
    save_checkpoint(parent,raw,base_opt,3,config(),'base-data',tok.fingerprint)
    _,sha=read_parent_checkpoint(parent,tok.fingerprint,parent_stage="base",scope="pilot")
    cfg=config(checkpoint_dir=str(tmp_path/'full'))
    assert run_sft_case(parent,root,cfg,tokenizer=tok)==3
    split=replace(cfg,checkpoint_dir=str(tmp_path/'split'))
    assert run_sft_case(parent,root,split,stop_after_step=1,tokenizer=tok)==1
    one=Path(split.checkpoint_dir)/'checkpoint_step_1.pt'
    assert run_sft_case(parent,root,split,resume_path=one,tokenizer=tok)==3
    full=torch.load(Path(cfg.checkpoint_dir)/'checkpoint_step_3.pt',weights_only=True)
    resumed=torch.load(Path(split.checkpoint_dir)/'checkpoint_step_3.pt',weights_only=True)
    assert full['global_step']==resumed['global_step']==3
    assert full['task_identity']['parent_checkpoint_sha256']==sha
    for k in ('model','optimizers','rank_rng_states','task_identity'): assert_tree_equal(full[k],resumed[k])
    with pytest.raises(ValueError,match='阶段'): load_checkpoint(Path(cfg.checkpoint_dir)/'checkpoint_step_3.pt',raw,base_opt)
    with pytest.raises(ValueError,match='stage, scope or objective'): read_parent_checkpoint(Path(cfg.checkpoint_dir)/'checkpoint_step_3.pt',tok.fingerprint,parent_stage='base',scope='pilot')


def test_chat_generation_and_stream():
    engine=ChatEngine.__new__(ChatEngine); engine.config=InferenceConfig(greedy=True,max_new_tokens=4,device='cpu')
    engine.model=tiny_model(265,32).eval(); engine.tokenizer=ByteTokenizer(); prompt=messages()[:-1]
    prepared=engine.prepare_chat(prompt)
    ids, options = prepared.prompt_ids, prepared.options
    assert ids[-1]==259 and options['eos_token_id']==260
    assert 260 not in options['forbidden_token_ids'] and 259 in options['forbidden_token_ids']
    assert engine.chat(prompt)==''.join(engine.stream(prompt))
    with pytest.raises(ValueError,match='exceeds context'): engine.chat(prompt,max_new_tokens=32)


def test_real_tokenizer_if_available(tmp_path):
    pytest.importorskip('tiktoken')
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step01_tokenizer.tokenizer01_bpe_core import SPECIAL_TOKENS
    vocab={i:bytes([i]) for i in range(256)}; special={s:256+i for i,s in enumerate(SPECIAL_TOKENS)}
    vocab.update({i:s.encode() for s,i in special.items()})
    tokenizer=ByteLevelBPETokenizer(vocab, special)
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
            return Trainer(wrapped,loader,None,build_optimizers(raw,cfg,adamw_only=True),cfg,
                              "data","tok",task_identity={"stage":"sft"})
        full = make()
        for _ in range(3): full.train_step()
        partial = make(); partial.train_step()
        path = Path(root)/"ddp_resume.pt"; partial.save_checkpoint(path)
        resumed = make(); resumed.load_checkpoint(path)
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
    from Step01_tokenizer.tokenizer01_bpe_core import SPECIAL_TOKENS
    vocab={i:bytes([i]) for i in range(256)}
    special={s:256+i for i,s in enumerate(SPECIAL_TOKENS)}
    vocab.update({i:s.encode() for s,i in special.items()})
    tok_path=tmp_path/"tokenizer.json"
    ByteLevelBPETokenizer(vocab, special).save(tok_path)
    tok=ByteLevelBPETokenizer.load(tok_path)
    train,val,root=[tmp_path/n for n in ("train","val","data")]
    write_jsonl(train,[messages("A","你好"),messages("C","D")]); write_jsonl(val,[messages("E","F")])
    prepare_sft_data(train,val,root,tok,32)
    raw=tiny_model(265,32); base=tmp_path/"base.pt"
    cfg=config(tokenizer_path=str(tok_path),checkpoint_dir=str(tmp_path/"sft"))
    save_checkpoint(base,raw,build_optimizers(raw,cfg,adamw_only=True),cfg.max_steps,cfg,"data",tok.fingerprint)
    run_sft_case(base,root,cfg)
    inf=InferenceConfig(checkpoint_path=str(Path(cfg.checkpoint_dir)/"checkpoint_step_3.pt"),
                        tokenizer_path=str(tok_path),device="cpu",greedy=True,max_new_tokens=4)
    engine=ChatEngine(inf)
    assert engine.chat(messages()[:-1])=="".join(engine.stream(messages()[:-1]))
    with pytest.raises(ValueError,match="Chat requires"):
        ChatEngine(replace(inf,checkpoint_path=str(base)))







def test_v2_sft_entry_with_synthetic_tokenizer(tmp_path):
    tok = ByteTokenizer()
    train, val, dataset = [tmp_path / n for n in ('train', 'val', 'data')]
    write_jsonl(train, [messages('A', 'B'), messages('C', 'D')])
    write_jsonl(val, [messages('E', 'F')])
    prepare_sft_data(train, val, dataset, tok, 32)
    raw = tiny_model(265, 32)
    base = tmp_path / 'base.pt'
    cfg = config(checkpoint_dir=str(tmp_path / 'sft'))
    save_checkpoint(base, raw, build_optimizers(raw, cfg, adamw_only=True), cfg.max_steps, cfg, 'data', tok.fingerprint)
    assert run_sft_case(base, dataset, cfg, tokenizer=tok, stop_after_step=1) == 1
    resume = Path(cfg.checkpoint_dir) / 'checkpoint_step_1.pt'
    assert run_sft_case(base, dataset, cfg, tokenizer=tok, resume_path=resume) == cfg.max_steps
    with pytest.raises(FileExistsError, match='already exists'):
        run_sft_case(base, dataset, cfg, tokenizer=tok)
    with pytest.raises(ValueError, match='latest checkpoint'):
        run_sft_case(base, dataset, cfg, tokenizer=tok, resume_path=resume)
    with pytest.raises(ValueError, match='differ from the parent'):
        run_sft_case(base, dataset, replace(cfg, checkpoint_dir=str(tmp_path)), tokenizer=tok)


@pytest.mark.parametrize('rows', [[], [{'role':'assistant','content':'x'}],
    [{'role':'user','content':' '}], [*messages(), {'role':'system','content':'x'}]])
def test_stage06_conversation_invalid(rows):
    from Step06_post_training.post01_conversation import normalize_messages
    with pytest.raises(ValueError):
        normalize_messages(rows)


def test_stage06_conversation_nonmutation():
    from Step06_post_training.post01_conversation import normalize_messages
    rows = [{'role':'system','content':'S'}, *messages('U','A'), *messages('U2','A2')]
    before = json.dumps(rows)
    assert normalize_messages(rows)[0]['content'] == 'S\n\nU'
    assert normalize_messages(rows[:-1], for_generation=True)[-1]['role'] == 'user'
    assert json.dumps(rows) == before


@pytest.fixture
def stage06_data(tmp_path):
    tok = ByteTokenizer()
    train,val,root = [tmp_path/n for n in ('train','val','data')]
    write_jsonl(train,[messages('A','B'),messages('C','DEF')])
    write_jsonl(val,[messages('E','F')])
    prepare_sft_data(train,val,root,tok,32)
    return root,tok


@pytest.mark.parametrize('seed', [None,42])
@pytest.mark.parametrize('index', [-1,2,True,1.5])
def test_stage06_dataset_index(stage06_data, seed, index):
    root,_ = stage06_data
    ds = SFTDataset(root/'train',32,256,shuffle_seed=seed)
    with pytest.raises(IndexError,match='index'):
        ds[index]


@pytest.mark.parametrize('length,pad', [(0,256),(True,256),(32,-1),(32,True),(32,265)])
def test_stage06_dataset_config(stage06_data, length, pad):
    root,_ = stage06_data
    with pytest.raises(ValueError):
        SFTDataset(root/'train',length,pad,vocab_size=265)


@pytest.mark.parametrize('mutation', ['first_mask','invalid_mask','no_supervision','token','mask_size'])
def test_stage06_dataset_corruption(stage06_data, mutation):
    import numpy as np
    root,_ = stage06_data
    p = root/'train.mask.bin'; data = bytearray(p.read_bytes())
    if mutation == 'token':
        p = root/'train.bin'; data = bytearray(p.read_bytes()); data[:2] = (265).to_bytes(2,'little')
    elif mutation == 'first_mask': data[0] = 1
    elif mutation == 'invalid_mask': data[1] = 2
    elif mutation == 'no_supervision': data[:] = bytes(len(data))
    else: data.pop()
    p.write_bytes(data)
    with pytest.raises(ValueError):
        SFTDataset(root/'train',32,256,vocab_size=265)[0]


@pytest.mark.parametrize('mutation', ['tokenizer','stats','mask_size','offsets'])
def test_stage06_manifest_semantics(stage06_data, mutation):
    from Step06_post_training.post03_sft_data import sha256_file
    root,tok = stage06_data
    path = root/'manifest.json'; manifest = json.loads(path.read_text())
    if mutation == 'stats': manifest['splits']['train']['tokens'] += 1
    else:
        name = {'tokenizer':'train.meta.json','mask_size':'train.mask.bin','offsets':'train.offsets.bin'}[mutation]
        p = root/name
        if mutation == 'tokenizer':
            meta = json.loads(p.read_text()); meta['tokenizer_sha256'] = 'wrong'; p.write_text(json.dumps(meta))
        elif mutation == 'mask_size': p.write_bytes(p.read_bytes()[:-1])
        else: p.write_bytes((1).to_bytes(8,'little') + p.read_bytes()[8:])
        manifest['files'][name] = sha256_file(p)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verify_sft_data(root,tok.fingerprint,32)


@pytest.mark.parametrize('kwargs', [{'num_workers':-1},{'num_workers':True},{'num_workers':1.5},
    {'stop_after_step':0},{'stop_after_step':True},{'stop_after_step':3}])
def test_stage06_entry_preflight(tmp_path, kwargs):
    with pytest.raises(ValueError,match='num_workers|stop_after_step'):
        run_sft_case(tmp_path/'missing',tmp_path/'missing',config(),**kwargs)


def stage06_parent(root, tok, *, conflict=None, scope="pilot"):
    model = tiny_model(265,32); cfg = config(); path = root/'base.pt'
    save_checkpoint(path,model,build_optimizers(model,cfg,adamw_only=True),cfg.max_steps,cfg,'base',tok.fingerprint,task_identity=base_task(scope))
    if conflict:
        ck = torch.load(path,weights_only=True)
        head = ck['model']['lm_head.weight']
        ck['model']['lm_head.weight'] = head.clone()+1 if conflict=='value' else head.double()
        torch.save(ck,path)
    return path


@pytest.mark.parametrize('conflict', ['value','dtype'])
def test_stage06_parent_tied_conflict(tmp_path, stage06_data, conflict):
    root,tok = stage06_data
    parent = stage06_parent(tmp_path,tok,conflict=conflict)
    out = tmp_path/'out'
    with pytest.raises(ValueError,match='tied weights disagree'):
        run_sft_case(parent,root,config(checkpoint_dir=str(out)),tokenizer=tok)
    assert not out.exists()


def test_formal_sft_checks_assets_and_resume(tmp_path, stage06_data):
    from Step02_data.data09_dataset_manifest import sha256_file
    from Step04_training_pipeline.pipeline05_checkpoint import read_checkpoint

    root, tok = stage06_data
    parent = stage06_parent(tmp_path, tok, scope="formal")
    run = tmp_path / "run"
    run.mkdir()
    (run / "training_plan.json").write_text("{}")
    cfg = config(checkpoint_dir=str(run / "checkpoints"))
    assets = dict(base_checkpoint_sha256=sha256_file(parent), tokenizer_sha256=tok.fingerprint,
                  dataset_sha256=verify_sft_data(root, tok.fingerprint, 32))
    formal = dict(assets=assets, readiness_sha256="accepted")
    opts = dict(tokenizer=tok, formal_identity=formal, scope="formal")

    with pytest.raises(ValueError, match="differs from the formal plan"):
        run_sft_case(parent, root, cfg, tokenizer=tok, scope="formal",
                formal_identity={"assets": {**assets, "dataset_sha256": "changed"}})
    assert not Path(cfg.checkpoint_dir).exists()

    assert run_sft_case(parent, root, cfg, stop_after_step=1, **opts) == 1
    checkpoint = Path(cfg.checkpoint_dir) / "checkpoint_step_1.pt"
    assert read_checkpoint(checkpoint)["formal_identity"] == formal
    with pytest.raises(ValueError, match="identity differs from Checkpoint"):
        run_sft_case(parent, root, cfg, resume_path=checkpoint, tokenizer=tok, scope="formal",
                formal_identity={**formal, "readiness_sha256": "replaced"})
    assert run_sft_case(parent, root, cfg, resume_path=checkpoint, **opts) == cfg.max_steps


def stage06_validation_worker(rank, root, port):
    import os
    from Step06_post_training import post06_sft_train as entry
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port))
    torch.set_num_threads(1)
    root = Path(root); original = entry.SFTDataset
    def inject(prefix,*args,**kwargs):
        if Path(prefix).name == 'val' and rank == 0:
            raise ValueError('injected validation loader failure')
        return original(prefix,*args,**kwargs)
    entry.SFTDataset = inject
    with pytest.raises(RuntimeError,match='Validation loader initialization failed: ValueError: injected validation loader failure'):
        run_sft_case(root/'base.pt',root/'data',config(checkpoint_dir=str(root/'ddp')),tokenizer=ByteTokenizer())
    assert not dist.is_initialized()
    (root/f'rank{rank}.ok').touch()


@pytest.mark.skipif(not dist.is_gloo_available(),reason='Gloo unavailable')
def test_stage06_rank_zero_validation_failure(tmp_path, stage06_data):
    import socket
    _,tok = stage06_data
    stage06_parent(tmp_path,tok)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port = sock.getsockname()[1]
    mp.spawn(stage06_validation_worker,args=(str(tmp_path),port),nprocs=2,join=True)
    assert all((tmp_path/f'rank{r}.ok').is_file() for r in (0,1))
    assert not (tmp_path/'ddp').exists()


@pytest.mark.parametrize('batch_size,exists', [(0,False),(4,True)])
def test_stage06_evaluation_preflight(tmp_path, monkeypatch, batch_size, exists):
    import sys
    from Step06_post_training.post07_sft_evaluate import main
    output = tmp_path/'report.json'
    if exists: output.write_text('keep')
    monkeypatch.setattr(sys,'argv',['eval','--checkpoint','missing','--tokenizer','missing',
        '--dataset','missing','--output',str(output),'--batch-size',str(batch_size)])
    with pytest.raises(FileExistsError if exists else ValueError): main()
    if exists: assert output.read_text() == 'keep'
    else: assert not output.exists()


@pytest.mark.parametrize('mode', ['success','nonfinite','changed_checkpoint'])
def test_stage06_evaluation_identity(tmp_path, stage06_data, monkeypatch, mode):
    import sys
    from types import ModuleType
    from Step06_post_training import post07_sft_evaluate as entry
    from Step06_post_training.post03_sft_data import sha256_file
    root,tok = stage06_data
    checkpoint = tmp_path/'weights.pt'; checkpoint.write_bytes(b'fixture')
    model = tiny_model(265,32).eval()
    loader = ModuleType('Step05_inference_pipeline.inference01_loader')
    loader.load_for_inference = lambda *a,**kw: (model,tok,3)
    monkeypatch.setitem(sys.modules,loader.__name__,loader)
    original = entry.evaluate
    def evaluate(*a,**kw):
        result = original(*a,**kw)
        if mode == 'nonfinite': result['val_loss'] = float('nan')
        if mode == 'changed_checkpoint': checkpoint.write_bytes(b'changed')
        return result
    monkeypatch.setattr(entry,'evaluate',evaluate)
    output=tmp_path/'report.json'
    monkeypatch.setattr(sys,'argv',['eval','--checkpoint',str(checkpoint),'--tokenizer','synthetic',
        '--dataset',str(root),'--output',str(output),'--device','cpu'])
    if mode != 'success':
        with pytest.raises(ValueError,match='Non-finite|Checkpoint changed'): entry.main()
        assert not output.exists()
    else:
        entry.main()
        result=json.loads(output.read_text())
        assert result['checkpoint_sha256']==sha256_file(checkpoint)
        assert result['evaluation_dataset_sha256']==verify_sft_data(root,tok.fingerprint,32)
        assert result['checkpoint_step']==3 and result['assistant_ppl']>0
