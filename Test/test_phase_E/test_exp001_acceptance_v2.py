"""Local synthetic checks; do not use cloud credentials or real model weights."""
import hashlib
import json
import tarfile
import pytest
from Workflows.Phase_E_Model_Evaluation import exp001_final_acceptance_v2 as runner


def test_offline_reference_verifies_bytes_and_rejects_tampering(tmp_path,monkeypatch):
    staging=tmp_path/'staging';staging.mkdir();profile=tmp_path/'profile.json';identity=tmp_path/'identity.json'
    tok=staging/'tokenizer.json';tok.write_bytes(b'tokenizer bytes')
    config=staging/'tokenizer_config.json';config.write_text(json.dumps({'tokenizer_class':'PreTrainedTokenizerFast'}))
    template=staging/'chat_template.jinja';template.write_text('{{ messages[0].content }}\n')
    w=staging/'full_sft_768.pth';w.write_bytes(b'fake weight')
    def item(p):
        b=p.read_bytes();return {'filename':p.name,'size':len(b),'git_blob_id':hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()}
    rev='a'*40;tr='b'*40
    identity.write_text(json.dumps({'weights':{**item(w),'repository':'example/weights','revision':rev,'sha256':runner.sha(w)},'tokenizer':{'repository':'example/tokenizer','revision':tr,'files':[item(tok),item(config)]}}))
    profile.write_text(json.dumps({'expected':{'reference_base':{'weights_repo':'example/weights','weights_revision':rev,'tokenizer_repo':'example/tokenizer','used_tokenizer_revision':tr,'tokenizer_sha256':runner.sha(tok),'tokenizer_path':str(tok)}}}))
    for name,value in {'BASE':tmp_path,'PROFILE':profile,'IDENTITY':identity,'IDENTITY_SHA':runner.sha(identity),'STAGING':staging,'TEMPLATE_REPO':'example/tokenizer','TEMPLATE_REVISION':tr,'TEMPLATE_ITEM':item(template)}.items():monkeypatch.setattr(runner,name,value)
    output=tmp_path/'proof.json';runner.fetch_reference(output);proof=runner.load(output)
    assert proof['weight']['sha256']==runner.sha(w) and proof['tokenizer']['sha256']==runner.sha(tok)
    assert proof['template']['filename']=='chat_template.jinja' and proof['template']['sha256']==runner.sha(template)
    assert proof['tokenizer_config']['sha256']==runner.sha(config)
    assert proof['supplemental_official_template_identity']['git_blob_id']==item(template)['git_blob_id']
    assert json.loads(config.read_text())=={'tokenizer_class':'PreTrainedTokenizerFast'}
    original=template.read_bytes();template.write_bytes(b'X'+original[1:])
    with pytest.raises(RuntimeError,match='Official Git blob mismatch'):runner.fetch_reference(tmp_path/'bad_template.json')
    template.write_bytes(original)
    w.write_bytes(b'fake weighT')
    with pytest.raises(RuntimeError,match='Asset SHA256 mismatch'):runner.fetch_reference(tmp_path/'bad.json')


def test_resume_rechecks_archive_and_live_bytes(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'VER',tmp_path)
    d=tmp_path/'EXP001_Final_Acceptance_v3_test';d.mkdir();summary=d/'summary.json';summary.write_text('{"stages":{}}')
    (d/'SHA256SUMS.txt').write_text(f'{runner.sha(summary)}  summary.json\n')
    archive=d.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as t:t.add(d,arcname=d.name)
    (tmp_path/(d.name+'.sha256')).write_text(f'{runner.sha(archive)}  {archive.name}\n')
    assert runner.verify_resume(d)=={'stages':{}}
    summary.write_text('{"stages":{"E03":"tampered"}}')
    with pytest.raises(RuntimeError,match='Asset SHA256 mismatch'):runner.verify_resume(d)
