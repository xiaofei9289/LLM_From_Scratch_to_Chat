"""HTTP SSE benchmark, fixed request workload; run only after formal deployment acceptance."""
import argparse
import asyncio
import json
import os
import math
import time
from pathlib import Path
from datetime import datetime,timezone
import httpx

PROMPTS=['你好，请简单介绍自己。','请用一句话解释什么是语言模型。','What is a token? Answer briefly.','把苹果、香蕉、梨写成三行。']


def percentile(xs,p):
    if not xs: return None
    return sorted(xs)[max(0,math.ceil(p*len(xs))-1)]


async def bench(a):
    key=os.getenv('LLM_SERVING_API_KEY'); headers={'Authorization':'Bearer '+key} if key else {}
    payload={'model':getattr(a,'model_id','exp001-sft-104m'),'stream':True,'stream_options':{'include_usage':True},'temperature':0,'seed':42,'max_tokens':a.max_tokens}
    async with httpx.AsyncClient(base_url=a.url,headers=headers,timeout=a.timeout) as c:
        ready=(await c.get('/readyz'));ready.raise_for_status();actual=ready.json()
        if actual['workers']!=a.workers or actual['busy'] or actual['waiting']: raise RuntimeError('Wrong or busy worker pool')
        models=await c.get('/v1/models');models.raise_for_status()
        if payload['model'] not in [m['id'] for m in models.json()['data']]:raise RuntimeError('Benchmark model ID not served')
        async def request(i):
            t=time.monotonic(); first=None; meta=None; usage=None; done=False; finish=None; count=0
            try:
                async with c.stream('POST','/v1/chat/completions',json=dict(payload,messages=[{'role':'user','content':PROMPTS[i%len(PROMPTS)]}])) as r:
                    if r.status_code!=200: return {'status':f'HTTP_{r.status_code}','total_seconds':time.monotonic()-t}
                    async for line in r.aiter_lines():
                        if not line.startswith('data: '): continue
                        data=line[6:]
                        if data=='[DONE]': done=True;break
                        event=json.loads(data)
                        if 'error' in event: return {'status':event['error']['code'],'total_seconds':time.monotonic()-t}
                        if event.get('choices'):
                            choice=event['choices'][0]
                            if choice['delta'].get('content') and first is None: first=time.monotonic()-t
                            if choice.get('finish_reason'): finish=choice['finish_reason']
                        if event.get('usage'): usage=event['usage'];meta=event.get('serving_metrics')
                if not (done and usage and meta and finish in ('stop','length')): raise ValueError('Incomplete SSE')
                return {'status':'ok','ttft_seconds':first,'total_seconds':time.monotonic()-t,**usage,'serving_metrics':meta}
            except Exception as e:
                return {'status':type(e).__name__,'total_seconds':time.monotonic()-t}
        warm=await asyncio.gather(*(request(i) for i in range(a.workers)))
        if any(r['status']!='ok' for r in warm): raise RuntimeError('Warmup failed')
        levels=[]
        for concurrency in a.concurrency:
            rows=[];start=time.monotonic()
            # Fixed closed-loop waves; same requests and settings per concurrency.
            for offset in range(0,a.requests,concurrency):
                rows.extend(await asyncio.gather(*(request(i) for i in range(offset,min(offset+concurrency,a.requests)))))
            duration=time.monotonic()-start; good=[r for r in rows if r['status']=='ok'];ttft=[r['ttft_seconds'] for r in good if r['ttft_seconds'] is not None];queue=[r['serving_metrics']['queue_seconds'] for r in good]
            totals=[r['total_seconds'] for r in good];mem={}
            for r in good:
                m=r['serving_metrics'];d=m['worker_device']
                if 'peak_memory_bytes' in m: mem[d]=max(mem.get(d,0),m['peak_memory_bytes'])
            levels.append(dict(concurrency=concurrency,requests=len(rows),success=len(good),wall_seconds=duration,
                               aggregate_sampled_tokens_per_second=sum(r['completion_tokens'] for r in good)/duration,
                               successful_requests_per_second=len(good)/duration,
                               ttft_p50=percentile(ttft,.5),ttft_p95=percentile(ttft,.95),ttft_observations=len(ttft),
                               queue_p50=percentile(queue,.5),queue_p95=percentile(queue,.95),
                               latency_p50=percentile(totals,.5),latency_p95=percentile(totals,.95),peak_memory_bytes_by_device=mem,rows=rows))
        return dict(status='MEASURED_NOT_QUALITY_GATE',workers=a.workers,protocol={'prompts':PROMPTS,'generation':payload,'requests_per_level':a.requests,'closed_loop_waves':True,'usage_includes_stop_token':True},levels=levels)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',default='http://127.0.0.1:8000');p.add_argument('--workers',type=int,required=True)
    p.add_argument('--model-id',default='exp001-sft-104m');p.add_argument('--concurrency',type=int,nargs='+',default=[1,2,4]);p.add_argument('--requests',type=int,default=16);p.add_argument('--max-tokens',type=int,default=64);p.add_argument('--timeout',type=float,default=150);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.workers<1 or a.requests<1 or not 1<=a.max_tokens<=128 or any(c<1 for c in a.concurrency): p.error('Invalid workload')
    if a.output.exists(): p.error('Output exists; will not overwrite')
    result=asyncio.run(bench(a));result['utc']=datetime.now(timezone.utc).isoformat();a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print('Benchmark saved:',a.output)

if __name__=='__main__': main()
