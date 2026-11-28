"""Optional actual Chromium + local Uvicorn test. Fake workers only, never a production service.
Install Playwright separately for this optional test; pass --chromium /path/to/chromium.
"""
import argparse
import os
import socket
import subprocess
import sys
import time
import httpx
from Serving.config import ROOT


def fixture_server(port):
    from Serving.api import create_app
    from Serving.service import InferenceService
    from Serving.worker_pool import WorkerPool
    from Test.test_phase_F.test_phasef02_worker_pool import config, FakeWorker
    from Step05_inference_pipeline.inference03_generator import check_cancel
    import uvicorn
    class BrowserWorker(FakeWorker):
        def run(self, job):
            job.mark_ready({'prompt_tokens':5})
            prompt=job.messages[-1]['content']
            if prompt=='hold':
                job.emit('partial')
                while not job.cancelled(): time.sleep(.01)
                check_cancel(job.cancelled)
            job.emit('你好 <script>alert(1)</script>')
            job.emit(' / messages='+str(len(job.messages)))
            return dict(prompt_tokens=5,completion_tokens=3,finish_reason='stop',stop_token_sampled=True,dropped_turns=0,generation_seconds=.01)
    cfg=config(('cuda:0','cuda:1'),api_key='browser-test',request_timeout=10,model_id='exp003-sft')
    uvicorn.run(create_app(cfg,InferenceService(cfg,WorkerPool(cfg,BrowserWorker))),host='127.0.0.1',port=port,access_log=False,log_level='warning')


def smoke(chromium):
    from playwright.sync_api import sync_playwright, expect
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    proc=subprocess.Popen([sys.executable,'-m','Test.test_phase_F.browser_smoke','--fixture-server',str(port)],cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    try:
        for _ in range(100):
            if proc.poll() is not None: raise RuntimeError('fixture server exited')
            try:
                if httpx.get(url+'/readyz',timeout=.5).status_code==200:break
            except httpx.HTTPError:pass
            time.sleep(.1)
        else:raise RuntimeError('fixture server not ready')
        with sync_playwright() as pw:
            browser=pw.chromium.launch(executable_path=chromium,args=['--no-sandbox'])
            page=browser.new_page(); errors=[]; dialogs=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('dialog',lambda d:(dialogs.append(d.message),d.dismiss()))
            page.goto(url);page.locator('#key').fill('browser-test');page.locator('#system').fill('S');page.locator('#tokens').fill('4')
            def send(prompt):
                page.locator('#prompt').fill(prompt);page.locator('#send').click()
            send('Q1');expect(page.locator('#status')).to_contain_text('Finished: stop');expect(page.locator('#model-name')).to_have_text('exp003-sft');expect(page.locator('#history')).to_contain_text('你好 <script>alert(1)</script> / messages=2');assert not dialogs
            send('Q2');expect(page.locator('#status')).to_contain_text('Finished: stop');expect(page.locator('#history')).to_contain_text('messages=4')
            send('hold');expect(page.locator('#history')).to_contain_text('partial');page.locator('#stop').click();expect(page.locator('#status')).to_contain_text('Cancelled');expect(page.locator('#prompt')).to_have_value('hold');expect(page.locator('#history')).not_to_contain_text('partial')
            send('Q3');expect(page.locator('#status')).to_contain_text('Finished');expect(page.locator('#history')).to_contain_text('messages=6')
            page.locator('#reset').click();expect(page.locator('#history')).to_be_empty();send('Q4');expect(page.locator('#status')).to_contain_text('Finished');expect(page.locator('#history')).to_contain_text('messages=2')
            second=browser.new_page();second.goto(url);expect(second.locator('#history')).to_be_empty();assert not errors,errors
            browser.close()
        print('BROWSER_FAKE_WORKER_WIRE_SMOKE_PASS: multi-turn, Unicode, escaped HTML, abort/retry, reset, separate sessions')
        # Actual HTTP benchmark path, using fake workers, not performance evidence.
        env=dict(os.environ,LLM_SERVING_API_KEY='browser-test')
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            output=os.path.join(tmp,'bench.json')
            subprocess.run([sys.executable,'-m','Workflows.Phase_F_Deployment.workflow03_benchmark_serving','--url',url,'--workers','2','--model-id','exp003-sft','--requests','4','--max-tokens','4','--output',output],check=True,cwd=ROOT,env=env)
            import json
            with open(output) as f:r=json.load(f)
            assert all(level['success']==4 for level in r['levels'])
        print('HTTP_BENCHMARK_FAKE_WORKER_FUNCTIONAL_PASS (no performance claim)')
    finally:
        proc.terminate()
        try:proc.wait(10)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--chromium');p.add_argument('--fixture-server',type=int,help=argparse.SUPPRESS);a=p.parse_args()
    if a.fixture_server:fixture_server(a.fixture_server)
    else:smoke(a.chromium)

if __name__=='__main__':main()
