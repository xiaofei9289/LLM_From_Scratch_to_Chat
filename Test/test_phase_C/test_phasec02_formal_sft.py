import json
import hashlib
import pytest
from Test.test_phase_C.test_phasec01_sft import ByteTokenizer as SingleByteTokenizer, messages
from concurrent.futures import ThreadPoolExecutor


class ByteTokenizer(SingleByteTokenizer):
    def encode_batch(self, texts, *, num_threads):
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            return list(pool.map(self.encode_ordinary, texts))

from Workflows.Phase_C_SFT.workflow02_prepare_formal_sft import prepare_candidate, split_for
from Step06_post_training.post03_sft_data import sha256_file, verify_sft_data


def test_candidate_deterministic(tmp_path):
    raw = tmp_path/'raw.jsonl'
    rows = [{'conversations': messages(f'q{i}', 'A')} for i in range(100)]
    rows += [rows[0], {'conversations': messages('Q', 'A'*100)}, {'conversations': []}]
    raw.write_text('\n'.join(json.dumps(r) for r in rows)+'\n\n{bad}\n')
    kwargs = dict(expected_raw_sha=sha256_file(raw), context=32, val_per_mille=300)
    a = prepare_candidate(raw,tmp_path/'a',ByteTokenizer(),**kwargs)
    b = prepare_candidate(raw,tmp_path/'b',ByteTokenizer(),**kwargs)
    assert a['counts'] == {'raw_lines':105, 'retained':100, 'duplicate':1, 'too_long':1, 'invalid':2, 'blank':1}
    assert a['dataset_sha256'] == b['dataset_sha256']
    assert a['dataset_sha256'] == verify_sft_data(tmp_path/'a/dataset',ByteTokenizer.fingerprint,32)
    assert a['splits']['train']['retained'] + a['splits']['val']['retained'] == 100
    assert a['formal_training_authorized'] is False
    train = set((tmp_path/'a/train.jsonl').read_text().splitlines())
    val = set((tmp_path/'a/val.jsonl').read_text().splitlines())
    assert not train & val
    with pytest.raises(FileExistsError): prepare_candidate(raw,tmp_path/'a',ByteTokenizer(),**kwargs)


def test_raw_mismatch(tmp_path):
    raw = tmp_path/'raw.jsonl'; raw.write_text('{}\n')
    with pytest.raises(ValueError, match='SHA256'): prepare_candidate(raw,tmp_path/'bad',ByteTokenizer(),expected_raw_sha='bad')
    assert not (tmp_path/'bad').exists()


def test_hash_split_stable():
    identity=hashlib.sha256(b'abc').digest()
    assert split_for(identity) == split_for(identity)


def test_budget_and_commands(tmp_path, monkeypatch):
    import shlex
    import sys

    from Workflows.Phase_C_SFT.workflow02_prepare_formal_sft import budget_for, training_commands
    b = budget_for(1281, 2000)
    assert (b['max_steps'], b['global_batch_size'], b['cyclic_wrap_samples']) == (21,64,63)
    assert b['compute_positions'] == 21*64*512
    assert b['first_stop_step'] == 20
    assert budget_for(64,128)['cyclic_wrap_samples'] == 0
    assert budget_for(1281,2000,8,4) == b
    with pytest.raises(ValueError): budget_for(1,0)
    plan={'world_size':2,'base_checkpoint':str(tmp_path/'base with spaces.pt'),'dataset':str(tmp_path/'data'),
          'config':str(tmp_path/'run with spaces/formal_sft.yaml'),'num_workers':0,'budget':b}
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,3')
    cmds = training_commands(plan)
    start, resume = map(shlex.split, (cmds['start'], cmds['resume']))
    assert start[:7] == ['env', 'CUDA_VISIBLE_DEVICES=2,3', 'TRITON_DEFAULT_FP_FUSION=1',
                         sys.executable, '-m', 'torch.distributed.run', '--standalone']
    assert start[-3:] == ['train', '--run-dir', str(tmp_path/'run with spaces')]
    assert resume == [*start, '--resume', str(tmp_path/'run with spaces/checkpoints/checkpoint_step_20.pt')]
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    assert shlex.split(training_commands(plan)['start'])[:4] == [
        'env', '-u', 'CUDA_VISIBLE_DEVICES', 'TRITON_DEFAULT_FP_FUSION=1']
    plan['budget']=budget_for(64,128)
    assert training_commands(plan)['resume'] is None


def test_prepare_plan_check_and_tamper(tmp_path, monkeypatch):
    """小语料真实编码/文件验证；GPU 检查用替身，不宣称真实 CUDA 验收。"""
    from contextlib import nullcontext
    from Workflows.Phase_C_SFT import workflow02_prepare_formal_sft as wf
    import torch
    import yaml
    from Step04_training_pipeline.pipeline01_configure import TrainingConfig
    from Step06_post_training import post06_sft_train as sft
    raw=tmp_path/'raw.jsonl'; raw.write_text('\n'.join(json.dumps({'conversations':messages(f'q{i}','A')}) for i in range(100))+'\n')
    base=tmp_path/'base/checkpoint.pt'; base.parent.mkdir(); base.write_bytes(b'fake base')
    tokenizer=tmp_path/'tokenizer.json'; tokenizer.write_bytes(b'fake tokenizer')
    tok=ByteTokenizer(); tok.fingerprint=sha256_file(tokenizer)
    monkeypatch.setattr(wf,'RAW_SHA',sha256_file(raw))
    monkeypatch.setattr(wf,'VAL_PER_MILLE',300)
    output=tmp_path/'prepared'; run=tmp_path/'run'
    r=wf.prepare_candidate(raw,output,tok,expected_raw_sha=wf.RAW_SHA,val_per_mille=300)
    assert wf.verified_data(output, tok.fingerprint)==r
    assert len((output/'review_samples.jsonl').read_text().splitlines())==20
    plan=wf.make_plan(output,run,base,tokenizer,r,base_identity=(sha256_file(base), 12))
    config=yaml.safe_load((run/'formal_sft.yaml').read_text())
    assert config['max_steps']==plan['budget']['max_steps']
    assert config['device']=='cuda' and config['precision']=='bf16' and config['compile_model'] is True
    assert config['checkpoint_dir']==str(run/'checkpoints')
    assert not plan['formal_training_authorized']
    monkeypatch.setattr(wf,'disk_free',lambda p: 100*1024**3)
    monkeypatch.setattr(torch.cuda,'is_available',lambda: True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda: 2)
    monkeypatch.setattr(torch.distributed,'is_nccl_available',lambda: True)
    monkeypatch.setattr(torch.cuda,'device',lambda i: nullcontext())
    monkeypatch.setattr(torch.cuda,'is_bf16_supported',lambda **kw: True)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda: (40*1024**3,48*1024**3))
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda i: 'test GPU')
    monkeypatch.setenv('TRITON_DEFAULT_FP_FUSION','1')
    runtime = {'torch': str(torch.__version__)}
    monkeypatch.setattr(wf, 'runtime_identity', lambda _: runtime)
    monkeypatch.setattr(wf, 'configure_deterministic_runtime', lambda _: None)
    with pytest.raises(ValueError, match='readiness.json'):
        wf.run_formal_training(run)
    with pytest.raises(ValueError, match='workflow02_prepare_formal_sft train'):
        sft.run_post_training(base, output/'dataset', TrainingConfig(**config), stage="sft",
                              parent_stage="base", scope="formal", parent_sha256=plan["base_checkpoint_sha256"],
                              parent_steps=plan["base_step"], dataset_sha256=plan["dataset_sha256"])

    assert wf.check_plan(run,False)['commands'] is None
    with pytest.raises(ValueError, match='approved receipt'):
        wf.run_formal_training(run)
    ready=wf.check_plan(run,True)
    assert ready['status']=='C08_READY_FOR_FIRST20' and ready['formal_training_authorized']
    with pytest.raises(ValueError, match='world size'):
        wf.run_formal_training(run)
    monkeypatch.setenv('WORLD_SIZE', '2')
    with pytest.raises(ValueError, match='single-node'):
        wf.run_formal_training(run)
    monkeypatch.setenv('LOCAL_WORLD_SIZE', '2')
    with monkeypatch.context() as patch:
        patch.setattr(wf, 'runtime_identity', lambda _: {'torch': 'changed'})
        with pytest.raises(ValueError, match='environment'):
            wf.run_formal_training(run)
    plan_path = run/'training_plan.json'
    plan_bytes = plan_path.read_bytes()
    plan_path.write_bytes(plan_bytes + b'\n')
    with pytest.raises(ValueError, match='exact training plan'):
        wf.run_formal_training(run)
    plan_path.write_bytes(plan_bytes)

    launches = []
    monkeypatch.setattr(sft, 'run_post_training', lambda *args, **kwargs: launches.append((args, kwargs)))
    wf.run_formal_training(run)
    resume = run/'checkpoints/checkpoint_step_1.pt'
    wf.run_formal_training(run, resume)
    args, launch = launches[0]
    assert args[:2] == (str(base), str(output/'dataset'))
    assert launch['resume_path'] is None
    assert launch['formal_identity']['assets']['dataset_sha256'] == r['dataset_sha256']
    assert launches[1][1]['resume_path'] == resume
    assert launches[1][1]['formal_identity'] == launch['formal_identity']
    with pytest.raises(FileExistsError): wf.make_plan(output,run,base,tokenizer,r,base_identity=(sha256_file(base), 12))
    (run/'formal_sft.yaml').write_text('bad: true\n')
    with pytest.raises(ValueError,match='identity changed'): wf.check_plan(run,True)
    with pytest.raises(ValueError, match='config differs'):
        wf.run_formal_training(run)


def test_prepare_rejects_overlapping_output(tmp_path):
    from Workflows.Phase_C_SFT import workflow02_prepare_formal_sft as wf
    with pytest.raises(ValueError,match='separate'):
        wf.make_plan(tmp_path/'data',tmp_path/'data/run',tmp_path/'base/checkpoint.pt',tmp_path/'tok.json',{},base_identity=('hash', 12))


class CountingBatchTokenizer(ByteTokenizer):
    def __init__(self):
        self.calls = []
    def encode_ordinary(self, text):
        raise AssertionError('unexpected second/single encoding')
    def encode_batch(self, texts, *, num_threads):
        self.calls.append((list(texts), num_threads))
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            return list(pool.map(lambda t: list(t.encode()), texts))


def test_batch_single_pass_matches_serial(tmp_path):
    from Step06_post_training.post01_conversation import normalize_messages
    from Step06_post_training.post02_chat_template import render_conversation
    from Step06_post_training.post03_sft_data import prepare_sft_data
    import numpy as np
    rows = [messages(f'问题{i}<|assistant_end|>', '回答🙂') for i in range(100)]
    rows += [[{'role':'system','content':'规则'}, *messages('你好','可以'), *messages('再问','好')],
             rows[0], messages('too long','X'*1000)]
    raw = tmp_path/'raw.jsonl'
    lines = [json.dumps({'conversations': r},ensure_ascii=False) for r in rows]
    lines.insert(2, '{bad}')
    lines.insert(4, '')
    raw.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    kwargs = dict(expected_raw_sha=sha256_file(raw), context=128, val_per_mille=300)
    expected = {'train':[], 'val':[]}; rejected = []; seen = set()
    for line_no, line in enumerate(lines,1):
        if not line.strip():
            rejected.append((line_no,'blank')); continue
        try:
            norm = normalize_messages(json.loads(line)['conversations'])
        except ValueError:
            rejected.append((line_no,'invalid')); continue
        ids, mask = render_conversation(SingleByteTokenizer(), norm)
        if len(ids)-1 > 128:
            rejected.append((line_no,'too_long')); continue
        ident=hashlib.sha256(np.asarray(ids,dtype='<u4').tobytes()).digest()
        if ident in seen:
            rejected.append((line_no,'duplicate')); continue
        seen.add(ident)
        expected[split_for(ident,42,300)].append(json.dumps({'messages':norm},ensure_ascii=False)+'\n')
    tok = CountingBatchTokenizer()
    a = prepare_candidate(raw,tmp_path/'a',tok,encode_batch_size=7,num_threads=4,**kwargs)
    b = prepare_candidate(raw,tmp_path/'b',ByteTokenizer(),encode_batch_size=1,num_threads=1,**kwargs)
    assert [text for texts,_ in tok.calls for text in texts] == [m['content'] for r in rows for m in normalize_messages(r)]
    assert all(n==4 for _,n in tok.calls)
    assert len(tok.calls) > 1
    for name in ('train','val'):
        assert (tmp_path/f'a/{name}.jsonl').read_text() == ''.join(expected[name])
    assert [(r['line'],r['reason']) for r in map(json.loads,(tmp_path/'a/rejected.jsonl').read_text().splitlines())] == rejected
    ref=tmp_path/'reference'
    prepare_sft_data(tmp_path/'a/train.jsonl',tmp_path/'a/val.jsonl',ref,SingleByteTokenizer(),128)
    for path in ref.iterdir():
        assert path.read_bytes() == (tmp_path/'a/dataset'/path.name).read_bytes() == (tmp_path/'b/dataset'/path.name).read_bytes(), path.name
    for name in ('train.jsonl','val.jsonl','rejected.jsonl','review_samples.jsonl'):
        assert (tmp_path/'a'/name).read_bytes()==(tmp_path/'b'/name).read_bytes()
    assert a['dataset_sha256']==b['dataset_sha256']
    assert {k:v for k,v in a.items() if k!='encoding'}=={k:v for k,v in b.items() if k!='encoding'}


def test_batch_failure_no_publish(tmp_path):
    class Broken(ByteTokenizer):
        def encode_batch(self,*args,**kwargs):
            raise RuntimeError('encoder failed')
    raw=tmp_path/'raw.jsonl'; raw.write_text(json.dumps({'conversations':messages()})+'\n')
    with pytest.raises(RuntimeError,match='encoder failed'):
        prepare_candidate(raw,tmp_path/'data',Broken(),expected_raw_sha=sha256_file(raw))
    assert not (tmp_path/'data').exists()
    assert not list(tmp_path.glob('.exp001-sft-*'))
    with pytest.raises(ValueError,match='thread count'):
        prepare_candidate(raw,tmp_path/'bad',ByteTokenizer(),expected_raw_sha=sha256_file(raw),num_threads=0)


def test_real_batch_tokenizer_equivalence(tmp_path):
    pytest.importorskip('tiktoken')
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step01_tokenizer.tokenizer01_bpe_core import SPECIAL_TOKENS
    from Step06_post_training.post01_conversation import normalize_messages
    from Step06_post_training.post02_chat_template import render_conversation, render_normalized_batch
    from Step06_post_training.post03_sft_data import prepare_sft_data
    vocab={i:bytes([i]) for i in range(256)}
    vocab[256]=b'ab'
    specials={s:257+i for i,s in enumerate(SPECIAL_TOKENS)}
    vocab.update({i:s.encode() for s,i in specials.items()})
    path=tmp_path/'tokenizer.json'
    ByteLevelBPETokenizer(vocab, specials).save(path)
    tok=ByteLevelBPETokenizer.load(path)
    rows=[messages(f'ab {i} <|assistant_end|>', '你好🙂 ab') for i in range(60)]
    rows += [[{'role':'system','content':'system'},*messages('ab','ab'),*messages('a','b')]]
    normalized=[normalize_messages(r) for r in rows]
    assert render_normalized_batch(tok,normalized,num_threads=4)==[render_conversation(tok,r) for r in rows]
    raw=tmp_path/'raw.jsonl'; raw.write_text(''.join(json.dumps({'conversations':r},ensure_ascii=False)+'\n' for r in rows))
    result=prepare_candidate(raw,tmp_path/'data',tok,expected_raw_sha=sha256_file(raw),context=128,val_per_mille=300,encode_batch_size=9,num_threads=4)
    prepare_sft_data(tmp_path/'data/train.jsonl',tmp_path/'data/val.jsonl',tmp_path/'reference',tok,128)
    assert result['dataset_sha256']==verify_sft_data(tmp_path/'reference',tok.fingerprint,128)


@pytest.mark.parametrize('delta', [-1,1])
def test_stage06_batch_message_count(delta):
    from Step06_post_training.post02_chat_template import render_normalized_batch
    class Broken(ByteTokenizer):
        def encode_batch(self,texts,**kwargs):
            result = super().encode_batch(texts,**kwargs)
            return result[:-1] if delta < 0 else result+[[]]
    with pytest.raises(ValueError,match='count mismatch'):
        render_normalized_batch(Broken(),[messages()])


@pytest.mark.parametrize('ids,mask', [([256,265],[0,1]),([256,-1],[0,1]),([256,1.5],[0,1]),
    ([256,1],[1,1]),([256,1],[0,0]),([256,1],[0,2]),([256,1],[0.,1.])])
def test_stage06_writer_rejects_invalid(tmp_path,ids,mask):
    from Step06_post_training.post03_sft_data import open_sft_writers
    with open_sft_writers(tmp_path/'data',ByteTokenizer(),32) as writers:
        writer = writers['train']
        with pytest.raises(ValueError): writer.append(ids,mask)
        assert writer.stats['retained']==writer.writer.num_documents==0
        assert writer.mask_file.tell()==0


def test_stage06_prepublication_validation(tmp_path):
    from Step06_post_training.post03_sft_data import open_sft_writers, finalize_sft_data
    tok=ByteTokenizer(); root=tmp_path/'data'
    from Step06_post_training.post02_chat_template import render_conversation
    ids, mask = render_conversation(tok, messages())
    with open_sft_writers(root,tok,32) as writers:
        for writer in writers.values():
            writer.append(ids, mask)
    (root/'val.mask.bin').write_bytes(b'')
    with pytest.raises(ValueError,match='mask length'):
        finalize_sft_data(root,tok,32,writers,{'train':'a','val':'b'})
    assert not (root/'manifest.json').exists() and not (root/'_SUCCESS').exists()
