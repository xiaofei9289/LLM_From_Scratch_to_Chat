"""CPU regression plus optional formal checkpoint HTTP smoke. No training or dependency changes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
import importlib.metadata
from Serving.config import ServingConfig, ROOT


def formal_smoke(cfg):
    import asyncio
    from contextlib import aclosing
    import httpx
    from Serving.api import create_app
    from Serving.service import InferenceService
    from Serving.worker_pool import ServingError
    async def run():
        service=InferenceService(cfg)
        app=create_app(cfg,service)
        payload={'model':cfg.model_id,'messages':[{'role':'user','content':'你好，请简短回答。'}],
                 'temperature':0,'max_tokens':16,'stream':False,'seed':42}
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                ready=(await client.get('/readyz')).json()
                plain=await client.post('/v1/chat/completions',json=payload)
                plain.raise_for_status(); plain=plain.json()
                stream=await client.post('/v1/chat/completions',json=dict(payload,stream=True,stream_options={'include_usage':True}))
                stream.raise_for_status()
                events=[json.loads(l[6:]) for l in stream.text.splitlines() if l.startswith('data: ') and l!='data: [DONE]']
                text=''.join(e['choices'][0]['delta'].get('content','') for e in events if e.get('choices'))
                assert 'data: [DONE]' in stream.text and text==plain['choices'][0]['message']['content'] and events[-1]['usage']==plain['usage']
                assert any(e.get('choices') and e['choices'][0].get('finish_reason')==plain['choices'][0]['finish_reason'] for e in events)
                # Assign one job per worker before yielding to event loop; no timing assumptions.
                jobs=[service.pool.submit(payload['messages'],dict(max_new_tokens=16,greedy=True,seed=42)) for _ in cfg.devices]
                assert len({j.worker_device for j in jobs})==len(cfg.devices)
                async def collect(job):
                    chunks=[]; meta=None
                    async with aclosing(service.events(job)) as ev:
                        async for x in ev:
                            if isinstance(x,str): chunks.append(x)
                            else: meta=x
                    assert meta and meta['finish_reason'] in ('stop','length')
                    return dict(text=''.join(chunks),metadata=meta)
                results=await asyncio.gather(*(collect(j) for j in jobs))
                assert service.pool.stats()['idle']==len(cfg.devices)
                # Device assignment proven; concurrent kernel execution / cross-device exact equality not assumed.
                return {'identity':cfg.public_identity(),'ready':ready,'http_json':plain,'http_stream_usage':events[-1]['usage'],
                        'worker_results':results,'all_workers_released':True,
                        'cross_device_text_equal':len({r['text'] for r in results})==1,
                        'note':'Interface smoke only; no quality, wire-disconnect, performance or actual simultaneous kernel proof.'}
    return asyncio.run(run())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint');p.add_argument('--tokenizer');p.add_argument('--registry');p.add_argument('--devices',default='cpu')
    p.add_argument('--output-root',type=Path,default=ROOT/'Verification_Evidence/Phase_F_Deployment')
    a=p.parse_args()
    if a.registry and (a.checkpoint or a.tokenizer):p.error('Registry and explicit assets are mutually exclusive')
    if bool(a.checkpoint)!=bool(a.tokenizer): p.error('Supply both assets or neither')
    run=a.output_root/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');run.mkdir(parents=True)
    versions={}
    for name in ('torch','tiktoken','fastapi','uvicorn','pydantic','httpx','pytest'):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]=None
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    cmd=[sys.executable,'-m','pytest','Test/test_phase_A/test_step03_model.py','Test/test_phase_A/test_step05_inference.py','Test/test_phase_C','Test/test_phase_D','Test/test_phase_F','-q','--junitxml',str(run/'pytest.xml')]
    with (run/'pytest.log').open('w') as log:
        proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    print((run/'pytest.log').read_text())
    from xml.etree import ElementTree as ET
    totals={k:0 for k in ('tests','failures','errors','skipped')}
    xml=run/'pytest.xml'
    if xml.exists():
        root=ET.parse(xml).getroot(); suites=[root] if root.tag=='testsuite' else list(root.findall('testsuite'))
        totals={k:sum(int(s.get(k,'0')) for s in suites) for k in totals}
    report={'versions':versions,'pytest':totals,'pytest_exit':proc.returncode,'status':'F_CPU_REGRESSION_FAIL','formal_smoke':None}
    if proc.returncode==0:
        report['status']='F_CPU_CANDIDATE_SKIPS_PENDING' if totals['skipped'] else 'F_CPU_PASS_GPU_PENDING'
        if (a.checkpoint or a.registry) and not totals['skipped']:
            try:
                cfg=ServingConfig.from_registry(a.registry,a.devices.split(',')) if a.registry else ServingConfig.exp001(a.checkpoint,a.tokenizer,a.devices.split(','))
                report['formal_smoke']=formal_smoke(cfg)
                report['status']='F_FORMAL_INTERFACE_SMOKE_PASS_FULL_ACCEPTANCE_PENDING'
            except Exception as e:
                report['status']='F_FORMAL_SMOKE_FAIL';report['error_type']=type(e).__name__
                (run/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
                raise
    (run/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(report['status'],run)
    return int(proc.returncode!=0 or ((a.checkpoint is not None or a.registry is not None) and report['formal_smoke'] is None))


if __name__=='__main__': raise SystemExit(main())
