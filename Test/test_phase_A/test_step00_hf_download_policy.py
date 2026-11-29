"""Minimal 下载策略：使用小文件及模拟 Hub，不访问网络。"""
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import huggingface_hub as hub
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from Step00_corpus import corpus01_sources as s
from Step00_corpus.corpus00_config import DownloadConfig, SourceConfig

REPO = 'org/repo'
REV = 'a' * 40
PAYLOAD = b'{"text":"hello"}\n'
SHA = hashlib.sha256(PAYLOAD).hexdigest()
FILES = {'nested/train.jsonl': SHA, 'val.jsonl': SHA}


def write_files(**kwargs):
    for name in kwargs['allow_patterns']:
        path = Path(kwargs['local_dir']) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(PAYLOAD)
    return str(kwargs['local_dir'])


def download(tmp_path, files=FILES, mode='auto', revision=REV):
    return s.download_corpus(REPO, revision, files, tmp_path, download=DownloadConfig(mode))


@pytest.mark.parametrize('mode,endpoint', [('auto',s.OFFICIAL),('official',s.OFFICIAL),('mirror',s.MIRROR)])
@pytest.mark.parametrize('files', [FILES, {'nested/train.jsonl':SHA}])
def test_download_and_local_reuse(tmp_path, monkeypatch, mode, endpoint, files):
    mock = Mock(side_effect=write_files)
    monkeypatch.setattr(hub, 'snapshot_download', mock)
    out = download(tmp_path, files, mode)
    assert list(out) == list(files)
    assert all(p.read_bytes() == PAYLOAD and src == endpoint for p,src in out.values())
    kw = mock.call_args.kwargs
    assert kw['repo_id'] == REPO and kw['revision'] == REV and kw['repo_type'] == 'dataset'
    assert kw['endpoint'] == endpoint and kw['token'] is False and kw['allow_patterns'] == list(files)
    reused = download(tmp_path, files, 'local')
    assert all(reused[n] == (out[n][0], 'verified_local') for n in files)
    assert mock.call_count == 1


def test_fallback(tmp_path, monkeypatch):
    def transfer(**kw):
        if kw['endpoint'] == s.OFFICIAL:
            # A partial official batch must not be published or reused as complete.
            write_files(**{**kw, 'allow_patterns': [kw['allow_patterns'][0]]})
            try:
                raise httpx.ConnectError('offline')
            except httpx.ConnectError as error:
                raise LocalEntryNotFoundError('missing') from error
        return write_files(**kw)
    mock = Mock(side_effect=transfer)
    monkeypatch.setattr(hub, 'snapshot_download', mock)
    result = download(tmp_path)
    assert [c.kwargs['endpoint'] for c in mock.call_args_list] == [s.OFFICIAL,s.MIRROR]
    assert all(v[1] == s.MIRROR for v in result.values())


@pytest.mark.parametrize('status', [401,403,404])
def test_non_network_error_no_fallback(tmp_path, monkeypatch, status):
    req = httpx.Request('GET', s.OFFICIAL)
    mock = Mock(side_effect=HfHubHTTPError('failure', response=httpx.Response(status,request=req)))
    monkeypatch.setattr(hub, 'snapshot_download', mock)
    with pytest.raises(HfHubHTTPError): download(tmp_path)
    assert mock.call_count == 1


@pytest.mark.parametrize('mode,calls', [('auto',2),('official',1),('mirror',1)])
def test_network_failure_exhausted(tmp_path, monkeypatch, mode, calls):
    mock = Mock(side_effect=httpx.ConnectError('offline'))
    monkeypatch.setattr(hub, 'snapshot_download', mock)
    with pytest.raises(httpx.ConnectError): download(tmp_path,mode=mode)
    assert mock.call_count == calls
    assert not list(tmp_path.rglob('*.jsonl'))


def test_corrupt_batch_no_publish(tmp_path, monkeypatch):
    mock = Mock(side_effect=write_files)
    monkeypatch.setattr(hub, 'snapshot_download', mock)
    with pytest.raises(ValueError,match='SHA256'):
        download(tmp_path, {**FILES,'val.jsonl':'b'*64})
    assert mock.call_count == 1 and not list(tmp_path.rglob('*.jsonl'))


def test_incomplete_batch_no_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, 'snapshot_download', lambda **kw: write_files(**{**kw,'allow_patterns':['nested/train.jsonl']}))
    with pytest.raises(FileNotFoundError): download(tmp_path)
    assert not list(tmp_path.rglob('*.jsonl'))


def test_existing_corrupt_file_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, 'snapshot_download', write_files)
    out = download(tmp_path)
    path = out['val.jsonl'][0]
    path.write_bytes(b'corrupt')
    mock = Mock()
    monkeypatch.setattr(hub, 'snapshot_download', mock)
    with pytest.raises(ValueError,match='SHA256'): download(tmp_path)
    mock.assert_not_called()
    assert path.read_bytes() == b'corrupt'


def test_missing_only_download(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, 'snapshot_download', write_files)
    existing = download(tmp_path,{'val.jsonl':SHA})['val.jsonl'][0]
    mock = Mock(side_effect=write_files)
    monkeypatch.setattr(hub, 'snapshot_download', mock)
    out = download(tmp_path)
    assert mock.call_args.kwargs['allow_patterns'] == ['nested/train.jsonl']
    assert out['val.jsonl'] == (existing,'verified_local')


@pytest.mark.parametrize('files,revision', [(FILES,'main'),({'../x':SHA},REV),({'*.jsonl':SHA},REV),({'a':'bad'},REV)])
def test_invalid_identity(tmp_path,monkeypatch,files,revision):
    mock=Mock(); monkeypatch.setattr(hub,'snapshot_download',mock)
    with pytest.raises(ValueError): download(tmp_path,files,revision=revision)
    mock.assert_not_called()


def test_local_mode_missing(tmp_path,monkeypatch):
    mock=Mock(); monkeypatch.setattr(hub,'snapshot_download',mock)
    with pytest.raises(FileNotFoundError): download(tmp_path,mode='local')
    mock.assert_not_called()


def test_structured_source_and_reader(tmp_path,monkeypatch):
    monkeypatch.setattr(hub,'snapshot_download',write_files)
    cfg=SourceConfig(train_source=dict(repo_id=REPO,revision=REV,files={'nested/train.jsonl':SHA}),
                     download_dir=tmp_path,val_ratio=0,download={'mode':'mirror'})
    resolved=s.resolve_sources(cfg)
    assert list(s.labeled_documents(sources=resolved)) == [('train','hello')]
    assert resolved.train_files[0].name=='train.jsonl'
    assert s.resolve_sources(cfg)==resolved


@pytest.mark.parametrize('batch,count', [('first',8),('exp002',84),('exp003',244)])
def test_formal_selection(tmp_path,monkeypatch,batch,count):
    # Mock transfer only; check the real frozen selection and manifest writer.
    script=(Path(__file__).resolve().parents[2]/'download_formal_corpus.sh').read_text()
    code=script.split("<<'PYTHON'\n",1)[1].rsplit('\nPYTHON',1)[0]
    frozen=json.loads(code.split("REMOTE = json.loads(r'''",1)[1].split("''')",1)[0])
    identities={(v['repo'],e['path']):(e['bytes'],e['remote_sha256'],v['revision'])
                for k,v in frozen.items() if k in ('minimind','fineweb') for e in v['files']}
    calls=[]
    def transfer(repo,revision,files,storage):
        calls.append((repo,revision,files)); out={}
        for name,sha in files.items():
            size,expected,rev=identities[repo,name]
            assert sha==expected and revision==rev
            path=Path(storage)/name; path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('wb') as f: f.truncate(size) # sparse fixture; no real corpus transfer
            out[name]=(path,s.MIRROR)
        return out
    monkeypatch.setattr(s,'download_corpus',transfer)
    monkeypatch.setattr(sys,'argv',['download_formal_corpus.sh',batch])
    monkeypatch.setenv('LLM_CORPUS_ROOT',str(tmp_path))
    exec(compile(code,'download_formal_corpus.sh','exec'),{'__name__':'__main__'})
    report=json.loads((tmp_path/'reports'/f'raw_corpus_{batch}_verified.json').read_text())
    assert len(calls)==2 and sum(len(c[2]) for c in calls)==count
    assert report['file_count']==count and all(r['download_endpoint']==s.MIRROR for r in report['files'])


def test_formal_failure_no_manifest(tmp_path,monkeypatch):
    script=(Path(__file__).resolve().parents[2]/'download_formal_corpus.sh').read_text()
    code=script.split("<<'PYTHON'\n",1)[1].rsplit('\nPYTHON',1)[0]
    monkeypatch.setattr(s,'download_corpus',Mock(side_effect=ValueError('SHA256 mismatch')))
    monkeypatch.setattr(sys,'argv',['download_formal_corpus.sh','first'])
    monkeypatch.setenv('LLM_CORPUS_ROOT',str(tmp_path))
    with pytest.raises(ValueError,match='SHA256'):
        exec(compile(code,'download_formal_corpus.sh','exec'),{'__name__':'__main__'})
    assert not (tmp_path/'reports'/'raw_corpus_first_verified.json').exists()


def test_existing_formal_manifest_preserved(tmp_path,monkeypatch):
    script=(Path(__file__).resolve().parents[2]/'download_formal_corpus.sh').read_text()
    code=script.split("<<'PYTHON'\n",1)[1].rsplit('\nPYTHON',1)[0]
    target=tmp_path/'reports/raw_corpus_first_verified.json'
    target.parent.mkdir(); target.write_text('original evidence')
    mock=Mock(); monkeypatch.setattr(s,'download_corpus',mock)
    monkeypatch.setattr(sys,'argv',['download_formal_corpus.sh','first'])
    monkeypatch.setenv('LLM_CORPUS_ROOT',str(tmp_path))
    with pytest.raises(FileExistsError):
        exec(compile(code,'download_formal_corpus.sh','exec'),{'__name__':'__main__'})
    mock.assert_not_called(); assert target.read_text()=='original evidence'


def test_remote_url_is_not_a_source_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        s.get_source_files('hf://datasets/org/repo@' + REV + '/a.jsonl', storage_dir=tmp_path)
