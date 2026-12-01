#!/usr/bin/env python3
"""Archive Stage07 cloud evidence and commit documentation only. Python stdlib + Git.
No GPU, network, dependency installation, reset, clean, or push operations.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import statistics
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
import zipfile

BASE_COMMIT = 'e134f42c611e69ebb89d93e981450927c48d5dab'
BASE_TREE = 'dde59a6ddfbc5ed4d252f2197cb2e6d91ff7ed84'
BASE_NAME = 'LLM_From_Scratch_to_Chat_20261130_182413.zip'
BASE_SHA = 'beb0f7db694dda735f75614755bcd97ca1a540f6583c20c98a686031e648d86b'
PREFIX = 'LLM_From_Scratch_to_Chat/'
PARENT = 'run_20261201T011327_161317Z.tar.gz'
PARENT_SHA = '0680647c09fc8408c03b83b814716757ca6a3ff71dd3fe980d8522c4bc94d101'
SUPPLEMENT = 'run_20261201T014129_840975Z.tar.gz'
SUPPLEMENT_SHA = '5c79ab293e01c2f16ba787f2f6ece507aa7497e87e15f4c20e5568b763616b5b'
ORCHESTRATOR_SHA = 'a9232b7c0d90b38924b4efdfca36960a6dd2363a830dab2fda91a73f7f284233'
SUPPLEMENT_SCRIPT_SHA = '570007b1afef859ba155b1e48a4e9f5a6a026a915bd86a9138af7028a43a1f85'
EVIDENCE = 'Verification_Evidence/Stage07_Cloud_Acceptance_20261201/'
DOCS = ('Development_Notes/Development_Log.md', 'Development_Notes/Project_Roadmap.md')
MESSAGE = 'docs: archive Stage07 cloud technical acceptance evidence'
MODELS = ('own_base', 'own_sft', 'reference_base', 'reference_chat')
BUNDLE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and '\\' not in name and all(x not in ('', '.', '..') for x in name.split('/'))


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()


def manifest(data):
    return ''.join(f'{sha(value)}  {name}\n' for name, value in sorted(data.items())).encode()


def check_manifest(raw, files, label):
    entries = {}
    for line in raw.decode().splitlines():
        digest, name = line.split('  ', 1)
        require(safe_name(name) and name not in entries, f'{label}: unsafe/duplicate manifest path {name}')
        entries[name] = digest
    require(set(entries) == set(files), f'{label}: manifest coverage differs')
    for name, data in files.items():
        require(sha(data) == entries[name], f'{label}: hash mismatch {name}')
    return len(entries)


def load_archive(path, expected, count):
    raw = path.read_bytes()
    require(sha(raw) == expected, f'{path.name}: archive SHA256 mismatch')
    side = path.with_name(path.name + '.sha256').read_text().split()
    require(side == [expected, path.name], f'{path.name}: checksum sidecar mismatch')
    with tarfile.open(path, 'r:gz') as tar:
        data = {}
        for item in tar.getmembers():
            require(item.isfile() and safe_name(item.name) and item.name not in data, f'Unsafe archive member: {item.name}')
            with tar.extractfile(item) as f:
                data[item.name] = f.read()
    require(len(data) == count, f'{path.name}: member count mismatch')
    check_manifest(data['SHA256SUMS'], {k:v for k,v in data.items() if k != 'SHA256SUMS'}, path.name)
    print('ARCHIVE_AND_MANIFEST_PASS', path.name, count - 1, flush=True)
    return data


def load_baseline(path):
    require(sha(path.read_bytes()) == BASE_SHA, 'Baseline ZIP SHA256 mismatch')
    data, modes = {}, {}
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and z.comment.decode() == BASE_COMMIT, 'Baseline ZIP identity/CRC mismatch')
        names = [x.filename for x in z.infolist()]
        require(len(names) == len(set(names)), 'Duplicate ZIP entries')
        identity = dict(line.split('=',1) for line in z.read(PREFIX+'SNAPSHOT_IDENTITY.txt').decode().splitlines())
        require(identity['git_commit'] == BASE_COMMIT and identity['git_tree'] == BASE_TREE and identity['dirty_paths'] == '0' and identity['package_name'] == BASE_NAME, 'Baseline identity mismatch')
        for info in z.infolist():
            if info.is_dir():
                continue
            require(info.filename.startswith(PREFIX), 'Unexpected ZIP prefix')
            name = info.filename[len(PREFIX):]
            require(safe_name(name), f'Unsafe ZIP path {name}')
            if name == 'SNAPSHOT_IDENTITY.txt':
                continue
            mode = info.external_attr >> 16
            require(mode in (0, 0o100755), f'Unexpected ZIP file mode {name}: {mode:o}')
            data[name] = z.read(info)
            modes[name] = '100755' if mode & 0o111 else '100644'
    require(len(data) == 580 and sum(x=='100755' for x in modes.values()) == 11, 'Baseline tracked file count/mode mismatch')
    print('BASELINE_ARCHIVE_PASS', len(data), flush=True)
    return data, modes


def xml_count(raw, expected):
    root = ET.fromstring(raw)
    suites = [root] if root.tag == 'testsuite' else root.findall('testsuite')
    require(bool(suites), 'Empty pytest report')
    count = sum(int(x.attrib['tests']) for x in suites)
    require(count == expected and len(root.findall('.//testcase')) == count, 'Unexpected pytest test count')
    require(all(int(x.attrib[k]) == 0 for x in suites for k in ('errors','failures','skipped')), 'pytest failure/error/skip')
    require(not any(root.findall('.//' + tag) for tag in ('error','failure','skipped')), 'pytest non-passing test case')
    return count


def review(baseline):
    a = load_archive(BUNDLE/PARENT, PARENT_SHA, 114)
    b = load_archive(BUNDLE/SUPPLEMENT, SUPPLEMENT_SHA, 47)
    aj, bj = lambda k: json.loads(a[k]), lambda k: json.loads(b[k])
    parent, final = aj('summary.json'), bj('summary.json')
    for s in (parent, final):
        require((s['release_commit'],s['release_sha256'],s['tree']) == (BASE_COMMIT,BASE_SHA,BASE_TREE), 'Cloud release identity mismatch')
        require(s['formal_training_authorized'] is False and s['production_serving_authorized'] is False, 'Authorization scope mismatch')
    require(parent['status']=='CLOUD_TECHNICAL_ACCEPTANCE_INCOMPLETE' and final['status']=='CLOUD_TECHNICAL_ACCEPTANCE_PASS', 'Unexpected cloud status')
    require(final['parent_archive_sha256']==PARENT_SHA, 'Parent archive binding mismatch')
    failed = {k for k,v in parent['stages'].items() if v['status']!='PASS'}
    require(failed=={'GPU10_evaluation'}, 'Unexpected parent failures')
    require(len(final['stages'])==35 and all(v['status']=='PASS' for v in final['stages'].values()), 'Supplement incomplete')
    inherited = set(final['inherited_from_parent'])
    require(inherited==set(parent['stages'])-failed, 'Inherited stage coverage mismatch')
    for k in inherited:
        require(final['stages'][k]==dict(parent['stages'][k],evidence_origin='parent_archive'), f'Inherited stage mismatch: {k}')
    require(final['stages']['GPU10_evaluation']['previous_status']=='FAIL', 'Failure history missing')
    for x,y in [('summary.json','results/parent_summary.json'),('SHA256SUMS','results/parent_SHA256SUMS'),('logs/E01_protocol.log','logs/parent_E01_protocol.log'),('results/final_asset_hashes.json','results/final_asset_hashes.json'),('results/evaluation/registry.json','results/evaluation/registry.json'),('results/evaluation/capacity.json','results/evaluation/capacity.json')]:
        require(a[x]==b[y], f'Cross-archive mismatch: {x}')
    require(sha(a['results/orchestrator.py'])==ORCHESTRATOR_SHA and sha(b['results/supplement.py'])==SUPPLEMENT_SCRIPT_SHA, 'Orchestrator identity mismatch')
    receipt=bj('results/parent_receipt.json')
    require(receipt['archive_sha256']==PARENT_SHA and receipt['manifest_entries']==113 and set(receipt['inherited_stages'])==inherited and receipt['original_orchestrator_sha256']==ORCHESTRATOR_SHA and receipt['supplement_sha256']==SUPPLEMENT_SCRIPT_SHA,'Parent receipt mismatch')
    require(b'Network is unreachable' in a['logs/E01_protocol.log'] and b'LocalEntryNotFoundError' in a['logs/E01_protocol.log'], 'Original E01 failure evidence missing')
    for marker,path in [(b'GPU00_SOURCE_RELEASE_PASS','logs/GPU00_source_publish.log'),(b'GPU01_ENVIRONMENT_AUDIT_COLLECTED','logs/GPU01_environment_audit.log')]:
        require(marker in a[path], f'Missing {marker!r}')
    counts={k:xml_count(a['results/pytest_'+k+'.xml'],v) for k,v in [('train',525),('eval',113),('serve',28)]}
    special=xml_count(a['results/cuda_special.xml'],2)
    asgi=[xml_count(a[k],295) for k in sorted(a) if '/asgi/' in k and k.endswith('/pytest.xml')]
    require(asgi==[295,295], 'Missing ASGI evidence')
    assets=aj('results/final_asset_hashes.json')
    require(len(assets)==19 and all(len(v)==64 for v in assets.values()), 'Asset inventory mismatch')
    ev='results/evaluation/'
    protocol=bj(ev+'protocol.json')
    require(b[ev+'protocol.json']==b[ev+'protocol_attempt_01.json'], 'Offline protocol replay differs')
    prov=final['evaluation_data_provenance']
    require(prov['kind']=='offline' and prov['source']=='/root/rivermind-data/hf_evaluation_cache' and prov['status']=='PASS' and prov['protocol_sha256']==sha(b[ev+'protocol.json']), 'Dataset provenance mismatch')
    attempts=bj('results/dataset_attempts.json')
    require(len(attempts)==2 and attempts[0]['status']=='FAIL' and attempts[1]==prov, 'Dataset attempt history mismatch')
    samples={k:len(v['records']) for k,v in protocol['tasks'].items()}
    require(samples==prov['sample_counts'] and sorted(samples.values())==[19,19,19,19,20,100], 'Protocol sample count mismatch')
    for key,n in [('source_sha256',100),('shared_sha256',4)]:
        require(len(protocol[key])==n, 'Protocol identity coverage mismatch')
        for name,digest in protocol[key].items():
            require(sha(baseline[name])==digest, f'Protocol/source mismatch: {name}')
    report=bj(ev+'report/report.json')
    require(report['status']=='E_AUTOMATED_EVALUATION_COMPLETE' and not report['missing'] and len(report['artifacts'])==12, 'E06 incomplete')
    require(report['protocol_sha256']==sha(b[ev+'protocol.json']) and report['registry_sha256']==sha(b[ev+'registry.json']), 'E06 protocol/registry mismatch')
    for obj in report['artifacts'].values():
        path=ev+Path(obj['path']).name
        require(sha(b[path])==obj['sha256'], f'E06 artifact mismatch: {path}')
    mcq={}; reference=None; timing={}; trials=0
    for model in MODELS:
        d=bj(ev+'standard_'+model+'.json'); r=d['results']
        require(d['protocol_sha256']==report['protocol_sha256'] and d['registry_sha256']==report['registry_sha256'], f'MCQ identity mismatch: {model}')
        require(set(r['samples'])==set(samples), 'MCQ task coverage mismatch')
        ids={}; total=correct=norm=0
        for task,rows in r['samples'].items():
            require(len(rows)==samples[task], 'MCQ sample count mismatch')
            ids[task]=[(x['doc_id'],x['doc_hash'],x['prompt_hash'],x['target_hash']) for x in rows]
            c=sum(x['acc'] for x in rows); n=sum(x['acc_norm'] for x in rows)
            require(all(x['acc'] in (0,1) and x['acc_norm'] in (0,1) for x in rows), 'Invalid accuracy value')
            require(abs(c/len(rows)-r['results'][task]['acc,none'])<1e-12 and abs(n/len(rows)-r['results'][task]['acc_norm,none'])<1e-12, 'MCQ metric mismatch')
            total+=len(rows);correct+=c;norm+=n
        require(total==196, 'MCQ total mismatch')
        if reference is None: reference=ids
        require(ids==reference,'Cross-model sample identity mismatch')
        mcq[model]={'n':total,'correct':int(correct),'normalized_correct':int(norm),'accuracy':correct/total,'normalized_accuracy':norm/total}
        d=bj(ev+'inference_'+model+'.json')
        require(d['protocol_sha256']==report['protocol_sha256'] and d['registry_sha256']==report['registry_sha256'] and d['warmup']==5 and d['repeat']==20 and len(d['rows'])==12,'Inference protocol mismatch')
        for row in d['rows']:
            require(len(row['trials'])==20, 'Inference trial count mismatch')
            trials+=len(row['trials'])
            if row['kind']=='token_length' and row['prompt_tokens']==32 and row['output_budget']==32:
                timing[model]={'ttft_ms_p50':1000*statistics.median(x['ttft_seconds'] for x in row['trials']),'decode_tokens_s_p50':statistics.median(x['decode_tokens_per_second'] for x in row['trials'])}
    require(trials==960 and len(timing)==4, 'Inference totals mismatch')
    chat={}
    for name in ('native_chat_own_sft','native_chat_reference_chat','plain_text_own_base','plain_text_own_sft'):
        d=bj(ev+name+'.json');chat[name]=d['metrics']['overall']
    hist=aj('results/historical_assistant_eval.json')
    require(hist['checkpoint_step']==18262 and hist['precision']=='fp32' and abs(hist['assistant_loss']-1.9959423281987552)<=0.001, 'Historical SFT evaluation mismatch')
    pre=aj('results/pretraining_e2e.json')
    require(pre['status']=='PASSED' and len(pre['checks'])==12,'Pretraining E2E incomplete')
    print('CROSS_ARCHIVE_EVIDENCE_PASS', '35 stages; 666 pytest; 590 additional ASGI; 784 MCQ; 960 timing trials',flush=True)
    return {'status':'CLOUD_FINAL_INDEPENDENT_EVIDENCE_PASS','release_commit':BASE_COMMIT,'release_tree':BASE_TREE,'release_sha256':BASE_SHA,'archives':{PARENT:{'sha256':PARENT_SHA,'members':114,'manifest_entries':113},SUPPLEMENT:{'sha256':SUPPLEMENT_SHA,'members':47,'manifest_entries':46}},'cloud_stages':len(final['stages']),'inherited_stages':len(inherited),'pytest':counts,'pytest_total':sum(counts.values()),'cuda_special_repeat':special,'additional_asgi':sum(asgi),'formal_asset_hash_records':len(assets),'evaluation_provenance':prov,'mcq':mcq,'chat':chat,'timing_32_32':timing,'inference_trials':trials,'historical_assistant_evaluation':hist,'historical_reference_loss':1.9959423281987552,'precision_short_benchmark':{k:aj('results/precision_'+k+'.json') for k in ('fp32','bf16')},'formal_training_authorized':False,'production_serving_authorized':False,'scope':'Offline archive verification only; no independent GPU rerun or direct access to cloud asset bytes.'}


def report_text(r):
    hist=r['historical_assistant_evaluation']
    lines=['# Stage00–07 云端技术验收最终归档','', '**状态：`CLOUD_TECHNICAL_ACCEPTANCE_PASS` / `CLOUD_FINAL_INDEPENDENT_EVIDENCE_PASS`**','', '## 验收基准与范围','',f'- 基准：`{BASE_NAME}`',f'- Commit：`{BASE_COMMIT}`',f'- Tree：`{BASE_TREE}`',f'- SHA256：`{BASE_SHA}`','- 2026-12-01，Ubuntu 22.04.5，2× RTX 4090（驱动报告每卡49140 MiB，非标准24GB配置），Python 3.12.13，PyTorch 2.15.0+cu132，NCCL 2.30.7。','- Training 复用原环境；Evaluation / Serving 新建独立环境；不改变历史正式训练资产。','- 本报告为离线证据审查；不宣称重新运行 GPU 或直接读取云端权重实体。','', '## 验收结果','', '- GPU00/01 发布和审计记录完整。GPU02–11：最终35个子任务 PASS，其中18个继承原验收。','- 原验收唯一 FAIL：E01 Hugging Face 网络不可达，完整保留；补充使用历史 hf_evaluation_cache，离线协议重放字节一致，未使用镜像。','- pytest：525 Training + 113 Evaluation + 28 Serving = 666 passed，0 failed/errors/skipped。CUDA 专项2项为重复专项，不计入666之外的独立测试数。','- NCCL、FP32/BF16 Native DDP、Resume、CUDA 专项、真实语料200步预训练、Inference、SFT、单/双卡 Serving 通过。','- 单卡/双卡 ASGI 各295项通过（590次额外测试执行，不宣称590个独立新用例）。','- 19项正式资产哈希记录两轮一致；完整资产实体未随证据归档。',f'- 历史 SFT Step 18262 Assistant Loss：原1.9959423281987552，本轮{hist["assistant_loss"]:.15f}；PPL {hist["assistant_ppl"]:.12f}。','', '## Evaluation 指标（诊断，不是质量门槛）','', '- 6个任务、每模型196题，四模型784条记录；固定题目身份一致。','', '| Model | Correct | Accuracy | Normalized Accuracy |','|---|---:|---:|---:|']
    for name,v in r['mcq'].items():lines.append(f'| {name} | {v["correct"]}/{v["n"]} | {v["accuracy"]:.2%} | {v["normalized_accuracy"]:.2%} |')
    lines+=['','| Chat condition | Strict cases | Rule pass rate |','|---|---:|---:|']
    for name,v in r['chat'].items():lines.append(f'| {name} | {v["passed_cases"]}/{v["cases"]} | {v["instruction_rate"]:.2%} |')
    lines+=['','| Model | TTFT p50 (ms), 32/32 | Decode p50 (tokens/s), 32/32 |','|---|---:|---:|']
    for name,v in r['timing_32_32'].items():lines.append(f'| {name} | {v["ttft_ms_p50"]:.2f} | {v["decode_tokens_s_p50"]:.2f} |')
    lines+=['','- 四模型合计960次正式引擎测量。MCQ差异不构成统计显著性证明；Chat严格通过率低，工程通过不等同模型质量达标。','- 短程精度测试：FP32 10541.27 tokens/s，BF16 10379.92 tokens/s；仅5个正式 step、无额外优化组合，不代表正式训练吞吐。','- 不同模型/词表/实现的性能属于系统级比较，非单组件消融。','', '## 证据身份','']
    for name,v in r['archives'].items():lines.append(f'- `{name}`：{v["members"]} files；内部 {v["manifest_entries"]}/{v["manifest_entries"]}；SHA256 `{v["sha256"]}`。')
    lines+=['','原始归档、checksum、机器可读独立审查、归档脚本以及目录 SHA256SUMS 均保留。原 E01 失败不被覆盖。','', '## 后续边界','', '- 本次仅更新两份开发文档和新增证据，不改变生产源码、测试、依赖、配置、历史权重。','- 正式训练 `FORMAL_TRAINING_AUTHORIZED=false`；生产部署 `PRODUCTION_SERVING_AUTHORIZED=false`。','- EXP002 / EXP003 需独立正式训练准备和授权；EXP001 历史正式训练源码和成果不替换。','- 最终归档 Git commit 与新快照由 MacBook 生成并回读；归档提交身份以外部 receipt 为准，避免自引用哈希。','']
    return '\n'.join(lines).encode()


def prepend(old, body):
    first, sep, rest = old.partition(b'\n')
    require(sep and first.startswith(b'# '), 'Unexpected document heading')
    return first + sep + b'\n' + body + b'\n---\n' + rest


def build_payload(base,r):
    added={name:(BUNDLE/name).read_bytes() for name in (PARENT,PARENT+'.sha256',SUPPLEMENT,SUPPLEMENT+'.sha256')}
    added.update({'Independent_Review.json':json_bytes(r),'Final_Acceptance_Report.md':report_text(r),'Stage07_Cloud_Closeout.py':Path(__file__).read_bytes()})
    added['SHA256SUMS']=manifest(added)
    change={EVIDENCE+k:v for k,v in added.items()}
    block=(f'## 2026-12-01 — Stage00–07 Cloud Technical Acceptance Closeout\n\n**状态：`CLOUD_TECHNICAL_ACCEPTANCE_PASS` / `CLOUD_FINAL_INDEPENDENT_EVIDENCE_PASS`**\n\n- 云端验收基准 `{BASE_NAME}`，commit `{BASE_COMMIT}`。\n- GPU00–11 完成；666 passed / 0 failed / 0 skipped；两轮35个最终子任务 PASS。\n- Native DDP FP32/BF16、NCCL、真实预训练/Resume、SFT、EXP001 历史正式权重兼容及单/双卡 Serving 通过。\n- E01 原网络失败保留，使用历史离线缓存恢复，E00–E06 完整通过。四模型784道题记录、960次推理测量。\n- 两轮归档内部证据113/113及46/46校验通过；19项资产哈希记录一致。\n- 详细报告：[Final Acceptance Report](../{EVIDENCE}Final_Acceptance_Report.md)。\n- 本轮只归档证据与文档；原生产源码、测试、依赖及配置保持不变。\n- 技术验收不等于质量门槛或生产 SLA；正式训练和生产 Serving 均未授权。\n- 后续：最终归档快照回读，EXP002 独立准备与授权，不启动 EXP003。\n').encode()
    for doc in DOCS:change[doc]=prepend(base[doc],block)
    require(len(change)==10 and len(added)==8,'Unexpected closeout scope')
    return change


def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args])


def textgit(repo,*args):
    return git(repo,*args).decode().strip()


def git_map(repo,ref=None):
    out=git(repo,'ls-tree','-r','-z',ref) if ref else git(repo,'ls-files','--stage','-z')
    result={}
    for row in out.split(b'\0'):
        if not row:continue
        meta,path=row.split(b'\t',1);parts=meta.decode().split();name=path.decode()
        if ref:
            mode,kind,oid=parts;require(kind=='blob',f'Unexpected tree kind: {name}')
        else:
            mode,oid,stage=parts;require(stage=='0',f'Unmerged path: {name}')
        require(name not in result,f'Duplicate Git path {name}')
        result[name]=(mode,oid)
    return result


def expected_map(data,modes):
    return {k:(modes[k],blob(v)) for k,v in data.items()}


def check_worktree(repo,data,modes):
    for name,raw in data.items():
        path=repo/name
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(repo),f'Missing/unsafe worktree file {name}')
        require(path.read_bytes()==raw,f'Worktree bytes differ: {name}')
        require(bool(path.stat().st_mode & stat.S_IXUSR)==(modes[name]=='100755'),f'Worktree executable bit differs: {name}')


def clean(repo):
    require(not git(repo,'status','--porcelain','--untracked-files=all'),'Git worktree/index not clean; inspect manually (no reset/clean performed)')


def publish(repo,base,modes,changes,out,verify_only=False):
    require(Path(textgit(repo,'rev-parse','--show-toplevel')).resolve()==repo,'Not repository root')
    require(textgit(repo,'symbolic-ref','--short','HEAD')=='main','Expected main branch')
    require(not out.is_relative_to(repo),'Output directory must be outside repo')
    require(textgit(repo,'rev-parse',BASE_COMMIT+'^{tree}')==BASE_TREE,'Base Git tree mismatch')
    original=expected_map(base,modes)
    require(git_map(repo,BASE_COMMIT)==original,'Base Git tree bytes/modes mismatch')
    final=dict(base,**changes);final_modes=dict(modes,**{k:'100644' for k in changes if k not in base})
    expected=expected_map(final,final_modes)
    head=textgit(repo,'rev-parse','HEAD');clean(repo)
    if head==BASE_COMMIT:
        require(git_map(repo)==original,'Baseline index mismatch')
        check_worktree(repo,base,modes)
        for name in changes:
            if name not in base:
                path=repo/name
                require(not path.exists() and not path.is_symlink(),f'New evidence already exists: {name}')
                require(path.parent.resolve().is_relative_to(repo),f'Unsafe evidence parent: {name}')
        require(not (repo/EVIDENCE).exists(),'Evidence directory already exists')
        print('BASELINE_GIT_AND_WORKTREE_PASS 580',flush=True)
        if verify_only:return
        # Commit identity preflight before any project files are written.
        git(repo,'var','GIT_AUTHOR_IDENT');git(repo,'var','GIT_COMMITTER_IDENT')
        for name,data in changes.items():
            path=repo/name
            path.parent.mkdir(parents=True,exist_ok=True)
            if name in base:path.write_bytes(data)
            else:
                with path.open('xb') as f:f.write(data)
                path.chmod(0o644)
        check_worktree(repo,final,final_modes)
        subprocess.run(['git','-C',str(repo),'add','--',*sorted(changes)],check=True)
        require(git_map(repo)==expected,'Staged content/mode scope mismatch')
        changed={x.decode() for x in git(repo,'diff','--cached','--name-only','-z').split(b'\0') if x}
        require(changed==set(changes),'Staged paths differ from allowlist')
        require(not git(repo,'diff','--name-only','-z'),'Unstaged changes present')
        require(not git(repo,'ls-files','--others','--exclude-standard','-z'),'Unexpected untracked files')
        subprocess.run(['git','-C',str(repo),'diff','--cached','--check'],check=True)
        tree=textgit(repo,'write-tree')
        print('FINAL_STAGED_SCOPE_PASS 10; unchanged=578; tracked=588',flush=True)
        subprocess.run(['git','-C',str(repo),'commit','-m',MESSAGE],check=True)
        head=textgit(repo,'rev-parse','HEAD')
        require(textgit(repo,'rev-parse','HEAD^{tree}')==tree,'Committed tree differs from staged tree')
    else:
        # Safe retry only for an already-completed exact closeout commit.
        require(textgit(repo,'rev-list','--parents','-n','1','HEAD').split()==[head,BASE_COMMIT], 'HEAD is neither base nor exact closeout child')
        require(textgit(repo,'log','-1','--format=%s')==MESSAGE,'Unexpected closeout commit message')
        print('EXACT_CLOSEOUT_COMMIT_RETRY',head,flush=True)
    require(textgit(repo,'rev-list','--parents','-n','1','HEAD').split()==[head,BASE_COMMIT],'Unexpected commit parent')
    require(git_map(repo,'HEAD')==expected and git_map(repo)==expected,'Final Git tree/index mismatch')
    check_worktree(repo,final,final_modes);clean(repo)
    print('FINAL_COMMIT_SCOPE_AND_BYTES_PASS',head,flush=True)
    if verify_only:return
    out.mkdir(parents=True,exist_ok=True)
    result=subprocess.run([sys.executable,str(repo/'Tools/snapshot.py'),'--output-dir',str(out)],cwd=repo,check=True,capture_output=True,text=True)
    print(result.stdout,end='',flush=True)
    if result.stderr:print(result.stderr,file=sys.stderr,end='')
    paths=[Path(x.removeprefix('Snapshot: ')) for x in result.stdout.splitlines() if x.startswith('Snapshot: ')]
    require(len(paths)==1,'Snapshot tool output missing')
    archive=paths[0];require(archive.parent.resolve()==out,'Unexpected snapshot path')
    digest=sha(archive.read_bytes());checksum=archive.with_name(archive.name+'.sha256')
    require(checksum.read_text().split()==[digest,archive.name],'Final snapshot checksum mismatch')
    tree=textgit(repo,'rev-parse','HEAD^{tree}')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and z.comment.decode()==head,'Final ZIP CRC/comment mismatch')
        names=[x.filename for x in z.infolist() if not x.is_dir()]
        require(len(names)==589 and set(names)=={PREFIX+k for k in final}|{PREFIX+'SNAPSHOT_IDENTITY.txt'},'Final ZIP path coverage mismatch')
        identity=dict(line.split('=',1) for line in z.read(PREFIX+'SNAPSHOT_IDENTITY.txt').decode().splitlines())
        require(identity['git_commit']==head and identity['git_tree']==tree and identity['dirty_paths']=='0' and identity['package_name']==archive.name,'Final snapshot identity mismatch')
        for name,data in final.items():
            info=z.getinfo(PREFIX+name)
            require(z.read(info)==data and bool((info.external_attr>>16)&0o111)==(final_modes[name]=='100755'),f'Final ZIP bytes/mode mismatch: {name}')
    clean(repo)
    receipt={'status':'STAGE07_CLOUD_CLOSEOUT_COMPLETE','validated_source_commit':BASE_COMMIT,'archive_commit':head,'archive_tree':tree,'tracked_files':588,'unchanged_baseline_files':578,'modified_docs':list(DOCS),'added_evidence_files':sorted(k for k in changes if k not in base),'snapshot':archive.name,'snapshot_sha256':digest,'snapshot_bytes':archive.stat().st_size,'formal_training_authorized':False,'production_serving_authorized':False}
    receipt_path=out/(archive.name+'.closeout.json')
    with receipt_path.open('xb') as f:f.write(json_bytes(receipt))
    print('FINAL_SNAPSHOT_BYTE_AND_MODE_READBACK_PASS 589',flush=True)
    print('CLOSEOUT_RECEIPT',receipt_path,flush=True)
    print('STAGE07_CLOUD_CLOSEOUT_COMPLETE',flush=True)
    print('FORMAL_TRAINING_AUTHORIZED=false',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.home()/'01-LLM/project/LLM_From_Scratch_to_Chat')
    p.add_argument('--baseline',type=Path,default=Path.home()/'Downloads'/BASE_NAME)
    p.add_argument('--output-dir',type=Path,default=Path.home()/'Downloads')
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    base,modes=load_baseline(args.baseline.expanduser().resolve())
    r=review(base);changes=build_payload(base,r)
    publish(args.repo.expanduser().resolve(),base,modes,changes,args.output_dir.expanduser().resolve(),args.verify_only)
    if args.verify_only:print('CLOSEOUT_PREFLIGHT_PASS (no changes made)')

if __name__=='__main__':
    try:main()
    except (Exception,KeyboardInterrupt) as exc:
        print('CLOSEOUT_STOP:',str(exc),file=sys.stderr,flush=True)
        print('Preserve repository state and inspect git status; no automatic reset/clean performed.',file=sys.stderr,flush=True)
        sys.exit(1)
