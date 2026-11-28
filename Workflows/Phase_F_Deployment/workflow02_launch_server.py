"""Launch private C-Lite+ service from the maintenance source root."""
import argparse
import os
import ipaddress
from Serving.config import ServingConfig
from Serving.api import create_app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint')
    p.add_argument('--tokenizer')
    p.add_argument('--registry',help='Frozen registry, alternative to legacy EXP001 assets')
    p.add_argument('--devices',default='cpu',help='cpu or cuda:0,cuda:1 (visible device indices)')
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--port',type=int,default=8000)
    p.add_argument('--max-waiting',type=int,default=4)
    p.add_argument('--queue-timeout',type=float,default=30)
    p.add_argument('--request-timeout',type=float,default=120)
    a=p.parse_args()
    key=os.environ.get('LLM_SERVING_API_KEY')
    try:
        loopback=ipaddress.ip_address(a.host).is_loopback
    except ValueError:
        p.error('Use explicit IP address (default loopback)')
    if not loopback:
        p.error('This private candidate only listens on loopback. Use SSH tunnel or authenticated HTTPS reverse proxy.')
    options=dict(api_key=key,max_waiting=a.max_waiting,queue_timeout=a.queue_timeout,request_timeout=a.request_timeout)
    if a.registry:
        if a.checkpoint or a.tokenizer:p.error('Use registry OR explicit EXP001 assets')
        cfg=ServingConfig.from_registry(a.registry,a.devices.split(','),**options)
    else:
        if not (a.checkpoint and a.tokenizer):p.error('Supply --registry or both EXP001 assets')
        cfg=ServingConfig.exp001(a.checkpoint,a.tokenizer,a.devices.split(','),**options)
    import uvicorn
    uvicorn.run(create_app(cfg),host=a.host,port=a.port,workers=1,loop='asyncio',http='h11',timeout_graceful_shutdown=30,access_log=False)


if __name__=='__main__': main()
