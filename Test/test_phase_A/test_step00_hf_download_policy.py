"""Pinned Hub download and publication using local fixtures."""
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import huggingface_hub as hub

from Step00_corpus import corpus01_sources as s
from Step00_corpus.corpus00_config import SourceConfig

REPO = 'org/repo'
REV = 'a' * 40
MIRROR = 'https://hf-mirror.com'
PAYLOAD = b'{"text":"hello"}\n'
SHA = hashlib.sha256(PAYLOAD).hexdigest()
FILES = {'nested/train.jsonl': SHA, 'val.jsonl': SHA}


def write_files(**kwargs):
    for name in kwargs['allow_patterns']:
        path = Path(kwargs['local_dir']) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(PAYLOAD)


def test_pinned_hub_download(tmp_path, monkeypatch):
    transfer = Mock(side_effect=write_files)
    monkeypatch.setattr(hub, 'snapshot_download', transfer)
    out = s.download_corpus(REPO, REV, FILES, tmp_path, endpoint=MIRROR, local_files_only=True)
    assert all(path.read_bytes() == PAYLOAD and endpoint == MIRROR for path, endpoint in out.values())
    options = transfer.call_args.kwargs
    assert options['revision'] == REV and options['repo_type'] == 'dataset'
    assert options['allow_patterns'] == list(FILES) and options['local_files_only']
    assert options['endpoint'] == MIRROR and options['token'] is False


@pytest.mark.parametrize('files,revision', [(FILES,'main'),({'../x':SHA},REV),({'*.jsonl':SHA},REV),({'a':'bad'},REV)])
def test_invalid_identity(tmp_path, monkeypatch, files, revision):
    transfer = Mock()
    monkeypatch.setattr(hub, 'snapshot_download', transfer)
    with pytest.raises(ValueError):
        s.download_corpus(REPO, revision, files, tmp_path)
    transfer.assert_not_called()


def test_corrupt_file_rejected(tmp_path, monkeypatch):
    def corrupt(**kwargs):
        write_files(**kwargs)
        (Path(kwargs['local_dir']) / 'val.jsonl').write_bytes(b'corrupt')
    monkeypatch.setattr(hub, 'snapshot_download', corrupt)
    with pytest.raises(ValueError, match='SHA256'):
        s.download_corpus(REPO, REV, FILES, tmp_path)


def test_structured_source_and_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, 'snapshot_download', write_files)
    config = SourceConfig(train_source=dict(repo_id=REPO,revision=REV,files=FILES,endpoint=MIRROR),
                          download_dir=tmp_path, val_ratio=0)
    sources = s.resolve_sources(config)
    assert list(s.labeled_documents(sources=sources)) == [('train','hello'),('train','hello')]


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
            out[name]=(path,MIRROR)
        return out
    monkeypatch.setattr(s,'download_corpus',transfer)
    monkeypatch.setattr(sys,'argv',['download_formal_corpus.sh',batch])
    monkeypatch.setenv('LLM_CORPUS_ROOT',str(tmp_path))
    exec(compile(code,'download_formal_corpus.sh','exec'),{'__name__':'__main__'})
    report=json.loads((tmp_path/'reports'/f'raw_corpus_{batch}_verified.json').read_text())
    assert len(calls)==2 and sum(len(c[2]) for c in calls)==count
    assert report['file_count']==count and all(r['download_endpoint']==MIRROR for r in report['files'])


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
