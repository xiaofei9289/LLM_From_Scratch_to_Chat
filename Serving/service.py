"""Shared async service for JSON and SSE; no GPU work on the event loop."""
import asyncio
import queue
import time
from .worker_pool import WorkerPool, ServingError


class InferenceService:
    def __init__(self, config, pool=None):
        self.config = config
        self.pool = pool if pool is not None else WorkerPool(config)

    async def start(self):
        await self.pool.start()

    async def close(self):
        await self.pool.close()

    async def _check(self, job, disconnected):
        if disconnected is not None and await disconnected():
            self.pool.cancel(job)
            raise ServingError(499,'cancelled','Client disconnected')
        if time.monotonic() >= job.deadline:
            error = ServingError(504,'request_timeout','Request timed out')
            self.pool.cancel(job,error)
            raise error

    async def prepare(self, messages, options, disconnected=None):
        job = self.pool.submit(messages, options)
        try:
            while not job.ready.done():
                await self._check(job, disconnected)
                await asyncio.sleep(.01)
            value = job.ready.result()
            if isinstance(value, ServingError):
                raise value
            return job
        except BaseException:
            self.pool.cancel(job)
            raise

    async def events(self, job, disconnected=None):
        """Yield text deltas, then exactly one terminal metadata dict on success."""
        try:
            while True:
                await self._check(job, disconnected)
                try:
                    chunk = job.buffer.get_nowait()
                except queue.Empty:
                    if job.done.done():
                        value = job.done.result()
                        if isinstance(value, ServingError):
                            raise value
                        yield value
                        return
                    await asyncio.sleep(.01)
                else:
                    yield chunk
        finally:
            if not job.done.done():
                self.pool.cancel(job)
