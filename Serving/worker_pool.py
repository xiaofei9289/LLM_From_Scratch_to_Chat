"""Event-loop-owned FIFO scheduler; worker threads own synchronous GPU execution."""
import asyncio
from collections import deque
import queue
import threading
import time
from uuid import uuid4
from Step05_inference_pipeline.inference03_generator import GenerationCancelled, check_cancel
from .worker import Worker


class ServingError(RuntimeError):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


class Job:
    def __init__(self, loop, config, messages, options):
        self.id = 'chatcmpl-' + uuid4().hex
        self.created = int(time.time())
        self.loop, self.config = loop, config
        self.messages, self.options = messages, options
        self.started = time.monotonic()
        self.deadline = self.started + config.request_timeout
        self.queue_deadline = min(self.deadline, self.started + config.queue_timeout)
        self.assigned_at = None
        self.worker_device = None
        self.ready = loop.create_future()  # holds info or ServingError, never an unobserved exception
        self.done = loop.create_future()   # holds metadata or ServingError
        self.buffer = queue.Queue(maxsize=config.stream_buffer)
        self.cancel_event = threading.Event()
        self.cancel_error = None
        self.timer = None
        self.state = 'QUEUED'

    def cancelled(self):
        return self.cancel_event.is_set() or time.monotonic() >= self.deadline

    def mark_ready(self, info):
        def publish():
            if not self.ready.done():
                self.ready.set_result(info)
        self.loop.call_soon_threadsafe(publish)

    def emit(self, chunk):
        until = min(self.deadline, time.monotonic()+self.config.stall_timeout)
        while True:
            check_cancel(self.cancelled)
            remaining = until-time.monotonic()
            if remaining <= 0:
                raise ServingError(504,'output_stalled','Output consumer stopped reading')
            try:
                self.buffer.put(chunk, timeout=min(.1, remaining))
                return
            except queue.Full:
                pass

    def result(self, value):
        if not self.ready.done():
            self.ready.set_result(value if isinstance(value, ServingError) else ServingError(500,'worker_error','Worker did not prepare request'))
        if not self.done.done():
            self.done.set_result(value)
        self.state = 'DONE'


class WorkerPool:
    def __init__(self, config, worker_factory=Worker):
        self.config = config
        self.workers = [worker_factory(config, d) for d in config.devices]
        self.idle = deque()
        self.pending = deque()
        self.active = {}
        self.accepting = False
        self.started = False

    @property
    def ready(self):
        return self.accepting and self.started and not any(w.failed for w in self.workers)

    def stats(self):
        return {'ready':self.ready,'workers':len(self.workers),'idle':len(self.idle),
                'busy':len(self.active),'waiting':len(self.pending),'failed':sum(w.failed for w in self.workers)}

    async def start(self):
        if self.started:
            raise RuntimeError('Pool already started')
        self.loop = asyncio.get_running_loop()
        try:
            # Sequential initialization avoids concurrent checkpoint deserialization RAM spikes.
            for w in self.workers:
                await self.loop.run_in_executor(w.executor, w.initialize)
                self.idle.append(w)
        except BaseException:
            await self.close()
            raise
        self.started = self.accepting = True

    def submit(self, messages, options):
        if not self.ready:
            raise ServingError(503,'not_ready','Service not ready')
        if not self.idle and len(self.pending) >= self.config.max_waiting:
            raise ServingError(429,'queue_full','Request queue full')
        job = Job(self.loop, self.config, messages, options)
        self.pending.append(job)
        job.timer = self.loop.call_later(max(0,job.queue_deadline-time.monotonic()), self._expire, job)
        self._dispatch()
        return job

    def _expire(self, job):
        if job.state == 'QUEUED':
            self.cancel(job, ServingError(504,'queue_timeout','Queue wait timed out'))

    def cancel(self, job, error=None):
        if job.done.done():
            return
        if job.cancel_error is None:
            job.cancel_error = error or ServingError(499,'cancelled','Request cancelled')
        job.cancel_event.set()
        if job.state == 'QUEUED':
            self.pending.remove(job)
            job.timer.cancel()
            job.result(job.cancel_error)
        # Active job remains owned by its worker until the executor returns.

    def _dispatch(self):
        while self.ready and self.idle and self.pending:
            job = self.pending[0]
            if time.monotonic() >= job.queue_deadline:
                self._expire(job)
                continue
            self.pending.popleft()
            job.timer.cancel()
            w = self.idle.popleft()
            job.state = 'RUNNING'
            job.assigned_at = time.monotonic()
            job.worker_device = w.device
            self.active[job.id] = (job, w, self.loop.create_task(self._run(w,job)))

    async def _run(self, w, job):
        # Never cancel this task merely because the HTTP client disconnected.
        try:
            value = await self.loop.run_in_executor(w.executor, w.run, job)
            if job.cancelled():
                raise GenerationCancelled('Cancelled')
        except GenerationCancelled:
            value = job.cancel_error or ServingError(504,'request_timeout','Request timed out')
        except ServingError as e:
            value = e
        except ValueError:
            # Only preflight validation is known recoverable. Fail closed for generation errors.
            if job.ready.done():
                w.failed = True
                value = ServingError(500,'generation_failed','Generation failed')
            else:
                value = ServingError(400,'invalid_context','Invalid conversation or token budget')
        except Exception:
            w.failed = True
            value = ServingError(503,'worker_failed','Model worker failed')
        if isinstance(value, dict):
            value = dict(value, queue_seconds=job.assigned_at-job.started, worker_device=w.device,
                         total_seconds=time.monotonic()-job.started)
        self.active.pop(job.id)
        job.result(value)
        if not w.failed:
            self.idle.append(w)
        else:
            # Fail closed: existing requests may drain, do not start new ones.
            for pending in list(self.pending):
                self.cancel(pending, ServingError(503,'worker_failed','Model worker failed'))
        self._dispatch()

    async def close(self):
        self.accepting = False
        for job in list(self.pending):
            self.cancel(job)
        for job, _, _ in list(self.active.values()):
            self.cancel(job)
        tasks = [t for _,_,t in self.active.values()]
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=self.config.shutdown_timeout)
            if pending:
                raise RuntimeError('Worker shutdown timed out; supervisor must terminate process; resources not declared released')
        for w in self.workers:
            await self.loop.run_in_executor(w.executor, w.close)
            w.executor.shutdown(wait=True)
        self.idle.clear()
        self.started = False
