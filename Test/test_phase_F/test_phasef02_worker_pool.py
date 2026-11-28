import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading
import time
import pytest
from Serving.config import ServingConfig
from Serving.worker_pool import WorkerPool, ServingError
from Serving.service import InferenceService
from Step05_inference_pipeline.inference03_generator import check_cancel


def config(devices=('cpu',),**kwargs):
    return ServingConfig('x','y','a'*64,'b'*64,1,32,devices=devices,max_new_tokens=8,default_new_tokens=4,**kwargs)


M=[{'role':'user','content':'Q'}]


class FakeWorker:
    def __init__(self,cfg,device):
        self.device=device;self.executor=ThreadPoolExecutor(max_workers=1)
        self.failed=False;self.release=threading.Event();self.entered=threading.Event();self.closed=False;self.calls=[]
        self.mode='normal';self.thread=None
    def initialize(self): self.thread=threading.get_ident()
    def run(self,job):
        assert threading.get_ident()==self.thread
        self.calls.append(job.id);self.entered.set();job.mark_ready({'prompt_tokens':5})
        if self.mode=='hold':
            # Simulates an uninterruptible GPU kernel, then observes cancellation.
            assert self.release.wait(4)
        check_cancel(job.cancelled)
        if self.mode=='fail': raise RuntimeError('private path must not leak')
        for x in ('你','好'):
            job.emit(x)
        return dict(prompt_tokens=5,completion_tokens=3,finish_reason='stop',stop_token_sampled=True,dropped_turns=0,generation_seconds=.01)
    def close(self): self.closed=True


async def until(test,timeout=2):
    end=time.monotonic()+timeout
    while not test():
        assert time.monotonic()<end,'timed out'
        await asyncio.sleep(.005)


def test_config_validation_and_identity(tmp_path):
    with pytest.raises(ValueError): config(('cuda:0','cuda:0'))
    with pytest.raises(ValueError): config(('cpu','cuda:0'))
    f=tmp_path/'a';f.write_bytes(b'x')
    c=replace(config(),checkpoint=str(f),tokenizer=str(f))
    with pytest.raises(ValueError,match='SHA256'): c.verify_assets()


def test_fifo_capacity_cancel_waiting_and_active_lease():
    async def run():
        p=WorkerPool(config(max_waiting=2),FakeWorker);await p.start();w=p.workers[0];w.mode='hold'
        try:
            a=p.submit(M,{}); await until(w.entered.is_set)
            b=p.submit(M,{});c=p.submit(M,{})
            with pytest.raises(ServingError) as e:p.submit(M,{})
            assert e.value.status==429
            p.cancel(b);assert b.done.done() and len(p.pending)==1
            d=p.submit(M,{})
            p.cancel(a);assert not a.done.done() and len(p.idle)==0 and len(p.active)==1
            w.release.set();await until(lambda:d.done.done())
            assert w.calls==[a.id,c.id,d.id]
            assert a.done.result().code=='cancelled' and c.done.result()['finish_reason']=='stop'
            assert p.stats()['idle']==1
        finally:
            w.release.set();await p.close()
        assert w.closed
    asyncio.run(run())


def test_parallel_worker_ownership():
    async def run():
        p=WorkerPool(config(('cuda:0','cuda:1')),FakeWorker);await p.start()
        for w in p.workers: w.mode='hold'
        try:
            a=p.submit(M,{});b=p.submit(M,{});c=p.submit(M,{})
            await until(lambda:all(w.entered.is_set() for w in p.workers))
            assert a.worker_device!=b.worker_device and c.state=='QUEUED' and p.stats()['busy']==2
            p.workers[0].release.set();await until(c.done.done)
            assert c.worker_device==a.worker_device and not b.done.done()
        finally:
            for w in p.workers:w.release.set()
            await p.close()
    asyncio.run(run())


def test_queue_timeout_and_stalled_consumer():
    async def run():
        p=WorkerPool(config(queue_timeout=.05,stall_timeout=.05,stream_buffer=1),FakeWorker);await p.start();w=p.workers[0];w.mode='hold'
        try:
            a=p.submit(M,{}); b=p.submit(M,{})
            await until(b.done.done);assert b.done.result().code=='queue_timeout'
            w.release.set();await until(a.done.done);assert a.done.result().code=='output_stalled'
            assert p.stats()['idle']==1
        finally:w.release.set();await p.close()
    asyncio.run(run())


def test_failure_degrades_ready_and_drains_waiters():
    async def run():
        p=WorkerPool(config(),FakeWorker);await p.start();w=p.workers[0];w.mode='fail'
        try:
            a=p.submit(M,{});b=p.submit(M,{})
            await until(b.done.done);assert a.done.result().code==b.done.result().code=='worker_failed'
            assert not p.ready and 'private' not in str(a.done.result())
            with pytest.raises(ServingError):p.submit(M,{})
        finally:await p.close()
    asyncio.run(run())


def test_startup_failure_closes_initialized_workers():
    class Bad(FakeWorker):
        def initialize(self):
            super().initialize()
            if self.device=='cuda:1': raise RuntimeError('bad startup')
    async def run():
        p=WorkerPool(config(('cuda:0','cuda:1')),Bad)
        with pytest.raises(RuntimeError):await p.start()
        assert not p.ready and all(w.closed for w in p.workers)
    asyncio.run(run())
