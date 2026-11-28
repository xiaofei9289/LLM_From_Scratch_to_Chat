import asyncio
import json
from contextlib import aclosing
from dataclasses import replace
import pytest
from fastapi.testclient import TestClient
from Serving.api import create_app
from Serving.service import InferenceService
from Serving.worker_pool import WorkerPool
from Test.test_phase_F.test_phasef02_worker_pool import config, FakeWorker, until, M


def fixture(**kw):
    cfg=config(**kw);pool=WorkerPool(cfg,FakeWorker);service=InferenceService(cfg,pool)
    return create_app(cfg,service),pool


def body(**kw):
    return dict({'model':'exp001-sft-104m','messages':M,'temperature':0,'max_tokens':4},**kw)


def test_http_json_sse_same_counts_and_auth():
    app,pool=fixture(api_key='test-secret')
    with TestClient(app) as c:
        assert c.get('/healthz').status_code==200
        assert c.get('/readyz').json()['ready']
        assert c.get('/v1/models').status_code==401
        headers={'Authorization':'Bearer test-secret'}
        assert c.get('/v1/models',headers=headers).json()['data'][0]['id']=='exp001-sft-104m'
        assert c.post('/v1/chat/completions',json=body()).status_code==401
        j=c.post('/v1/chat/completions',json=body(),headers=headers);assert j.status_code==200,j.text
        stream=c.post('/v1/chat/completions',json=body(stream=True,stream_options={'include_usage':True}),headers=headers)
        assert stream.status_code==200,stream.text
        events=[json.loads(x[6:]) for x in stream.text.splitlines() if x.startswith('data: ') and x!='data: [DONE]']
        assert len({e['id'] for e in events})==1 and events[0]['choices'][0]['delta']=={'role':'assistant'}
        assert 'data: [DONE]' in stream.text and events[-1]['usage']==j.json()['usage']=={'prompt_tokens':5,'completion_tokens':3,'total_tokens':8}
        assert ''.join(e['choices'][0]['delta'].get('content','') for e in events if e['choices'])==j.json()['choices'][0]['message']['content']=='你好'
        assert events[-2]['choices'][0]['finish_reason']=='stop'
        assert c.get('/').status_code==200 and c.get('/static/app.js').status_code==200


@pytest.mark.parametrize('data,status', [(body(model='bad'),404),(body(top_p=.9),400),(body(max_tokens=99),400),(body(temperature=-1),400),(body(stream='true'),400),(body(messages=[{'role':'assistant','content':'X'}]),400),(body(n=2),400),(body(stream_options={'include_usage':True}),400)])
def test_invalid_api_fields(data,status):
    app,pool=fixture()
    with TestClient(app) as c:
        r=c.post('/v1/chat/completions',json=data)
        assert r.status_code==status and not pool.workers[0].calls


def test_body_limit():
    app,pool=fixture(max_body_bytes=200)
    with TestClient(app) as c:
        r=c.post('/v1/chat/completions',json=body(messages=[{'role':'user','content':'x'*300}]))
        assert r.status_code==413 and not pool.workers[0].calls


def test_disconnect_does_not_release_active_worker():
    # Actual ASGI request + disconnect messages, no buffering TestClient semantics.
    async def run():
        app,pool=fixture(); sent=[]; inp=asyncio.Queue();w=pool.workers[0]
        raw=json.dumps(body(stream=True)).encode()
        await inp.put({'type':'http.request','body':raw,'more_body':False})
        scope={'type':'http','asgi':{'version':'3.0','spec_version':'2.4'},'http_version':'1.1','method':'POST','scheme':'http','path':'/v1/chat/completions','raw_path':b'/v1/chat/completions','query_string':b'','root_path':'','headers':[(b'content-type',b'application/json')],'client':('127.0.0.1',1),'server':('127.0.0.1',8000)}
        async def send(msg): sent.append(msg)
        async with app.router.lifespan_context(app):
            w.mode='hold'; task=asyncio.create_task(app(scope,inp.get,send))
            try:
                await until(lambda:any(x['type']=='http.response.start' for x in sent))
                job=next(iter(pool.active.values()))[0]
                await inp.put({'type':'http.disconnect'});await asyncio.wait_for(task,2)
                assert job.cancel_event.is_set() and not job.done.done() and pool.stats()['busy']==1
                w.release.set();await until(job.done.done);assert pool.stats()['idle']==1
                assert not any(b'[DONE]' in x.get('body',b'') for x in sent)
            finally:
                w.release.set()
                if not task.done(): task.cancel();await asyncio.gather(task,return_exceptions=True)
    asyncio.run(run())


def test_real_tiny_chat_engine_over_http(monkeypatch):
    from Test.test_phase_D.test_phased01_chat import make_engine
    from Serving.worker import Worker
    cfg=config()
    class TinyWorker(Worker):
        def initialize(self): self.engine=make_engine()
    pool=WorkerPool(cfg,TinyWorker); app=create_app(cfg,InferenceService(cfg,pool))
    with TestClient(app) as c:
        req=body(seed=42)
        j=c.post('/v1/chat/completions',json=req); assert j.status_code==200,j.text
        s=c.post('/v1/chat/completions',json=dict(req,stream=True,stream_options={'include_usage':True}));assert s.status_code==200,s.text
        ev=[json.loads(x[6:]) for x in s.text.splitlines() if x.startswith('data: ') and x!='data: [DONE]']
        assert j.json()['usage']==ev[-1]['usage'] and 'data: [DONE]' in s.text
        assert j.json()['choices'][0]['message']['content']==''.join(x['choices'][0]['delta'].get('content','') for x in ev if x['choices'])
        bad=c.post('/v1/chat/completions',json=body(messages=[{'role':'user','content':'x'*50}]))
        assert bad.status_code==400 and c.get('/readyz').json()['ready']


def test_non_exp001_model_discovery_and_api():
    app,pool=fixture(model_id='exp003-sft')
    with TestClient(app) as c:
        assert c.get('/v1/models').json()['data'][0]['id']=='exp003-sft'
        assert c.post('/v1/chat/completions',json=body(model='exp003-sft')).status_code==200
        assert c.post('/v1/chat/completions',json=body()).status_code==404
        js=c.get('/static/app.js').text
        assert "fetch('/v1/models'" in js and "const model = 'exp001-sft-104m'" not in js
