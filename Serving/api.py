"""Private HTTP + SSE service. No model initialization at import."""
import asyncio
from contextlib import asynccontextmanager, aclosing
import hmac
import json
from pathlib import Path
import time
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from pydantic import ValidationError
from starlette.requests import ClientDisconnect
from .schemas import ChatRequest
from .service import InferenceService
from .worker_pool import ServingError

STATIC = Path(__file__).resolve().parent/'static'


def usage(meta):
    return {'prompt_tokens':meta['prompt_tokens'], 'completion_tokens':meta['completion_tokens'],
            'total_tokens':meta['prompt_tokens']+meta['completion_tokens']}


def error_body(e):
    return {'error':{'message':str(e),'type':e.code,'code':e.code}}


def sse(value):
    return 'data: '+json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n\n'


class ManagedStreamingResponse(StreamingResponse):
    """Always close iterator and signal cancellation, even if ASGI send is interrupted.

    Starlette handles HTTP framing; explicitly race stream vs disconnect on all ASGI versions.
    """
    def __init__(self, content, service, job, **kw):
        super().__init__(content, **kw)
        self.service, self.job = service, job

    async def __call__(self, scope, receive, send):
        async def timed_send(message):
            remaining = min(self.job.config.stall_timeout, self.job.deadline-time.monotonic())
            if remaining <= 0:
                raise TimeoutError('Response deadline exceeded')
            await asyncio.wait_for(send(message), remaining)
        stream = asyncio.create_task(self.stream_response(timed_send))
        disconnect = asyncio.create_task(self.listen_for_disconnect(receive))
        try:
            done, _ = await asyncio.wait([stream,disconnect], return_when=asyncio.FIRST_COMPLETED)
            if stream in done:
                await stream
        except (OSError, TimeoutError, ClientDisconnect):
            pass
        finally:
            self.service.pool.cancel(self.job)
            for task in (stream,disconnect):
                if not task.done():
                    task.cancel()
            await asyncio.gather(stream,disconnect,return_exceptions=True)
            await self.body_iterator.aclose()


def create_app(config, service=None):
    service = service if service is not None else InferenceService(config)

    @asynccontextmanager
    async def lifespan(app):
        # Global precision policy must be set before worker threads start.
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        await service.start()
        try:
            yield
        finally:
            await service.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = service

    @app.exception_handler(ServingError)
    async def serving_error(request, exc):
        return JSONResponse(error_body(exc),status_code=exc.status)

    def authorize(request):
        if config.api_key is not None:
            value = request.headers.get('authorization','')
            expected = 'Bearer '+config.api_key
            if not hmac.compare_digest(value.encode(),expected.encode()):
                raise ServingError(401,'unauthorized','Valid Bearer token required')

    async def parse(request):
        authorize(request)
        try:
            length = request.headers.get('content-length')
            if length is not None and int(length)>config.max_body_bytes:
                raise ServingError(413,'body_too_large','Request body too large')
            if length is not None and int(length)<0:
                raise ValueError('negative length')
        except ValueError:
            raise ServingError(400,'invalid_request','Invalid Content-Length') from None
        if request.headers.get('content-type','').split(';',1)[0].strip().lower() != 'application/json':
            raise ServingError(415,'invalid_content_type','Expected application/json')
        data = bytearray()
        try:
            async with asyncio.timeout(config.queue_timeout):
                async for chunk in request.stream():
                    if len(data)+len(chunk)>config.max_body_bytes:
                        raise ServingError(413,'body_too_large','Request body too large')
                    data.extend(chunk)
        except TimeoutError:
            raise ServingError(408,'body_timeout','Request body timed out') from None
        except ClientDisconnect:
            raise ServingError(499,'cancelled','Client disconnected') from None
        try:
            req = ChatRequest.model_validate_json(bytes(data))
            options = req.options(config)
        except (ValidationError, ValueError):
            raise ServingError(400,'invalid_request','Invalid request fields, conversation or generation budget') from None
        if req.model != config.model_id:
            raise ServingError(404,'model_not_found','Unknown model')
        return req, options

    @app.get('/')
    async def index():
        return FileResponse(STATIC/'index.html',headers={'Cache-Control':'no-store','Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"})

    @app.get('/static/app.js')
    async def js():
        return FileResponse(STATIC/'app.js',media_type='application/javascript')

    @app.get('/static/style.css')
    async def css():
        return FileResponse(STATIC/'style.css',media_type='text/css')

    @app.get('/healthz')
    async def health():
        return {'status':'ok'}

    @app.get('/readyz')
    async def ready():
        stats = service.pool.stats()
        return JSONResponse(stats,status_code=200 if stats['ready'] else 503)

    @app.get('/v1/models')
    async def models(request: Request):
        authorize(request)
        return {'object':'list','data':[{'id':config.model_id,'object':'model','created':0,'owned_by':'local'}]}

    @app.post('/v1/chat/completions')
    async def completions(request: Request):
        req, options = await parse(request)
        job = await service.prepare(req.message_dicts(), options, request.is_disconnected)
        common = {'id':job.id,'created':job.created,'model':config.model_id}
        if not req.stream:
            chunks = []
            try:
                async with aclosing(service.events(job, request.is_disconnected)) as events:
                    async for event in events:
                        if isinstance(event,str):
                            chunks.append(event)
                        else:
                            return dict(common,object='chat.completion',choices=[{'index':0,'message':{'role':'assistant','content':''.join(chunks)},'finish_reason':event['finish_reason']}],usage=usage(event))
                raise ServingError(500,'generation_failed','Missing terminal event')
            finally:
                service.pool.cancel(job)

        async def stream():
            def chunk(delta, finish=None):
                return sse(dict(common,object='chat.completion.chunk',choices=[{'index':0,'delta':delta,'finish_reason':finish}]))
            try:
                yield chunk({'role':'assistant'})
                async with aclosing(service.events(job)) as events:
                    async for event in events:
                        if isinstance(event,str):
                            yield chunk({'content':event})
                        else:
                            yield chunk({}, event['finish_reason'])
                            if req.stream_options and req.stream_options.include_usage:
                                yield sse(dict(common,object='chat.completion.chunk',choices=[],usage=usage(event),
                                               serving_metrics={k:event[k] for k in ('queue_seconds','generation_seconds','worker_device','total_seconds','dropped_turns','stop_token_sampled','peak_memory_bytes') if k in event}))
                            yield 'data: [DONE]\n\n'
            except ServingError as exc:
                # Headers already sent: explicit terminal error, never [DONE] or fake stop.
                yield sse(error_body(exc))
            finally:
                service.pool.cancel(job)
        return ManagedStreamingResponse(stream(),service,job,media_type='text/event-stream',
            headers={'Cache-Control':'no-cache, no-transform','X-Accel-Buffering':'no'})
    return app
