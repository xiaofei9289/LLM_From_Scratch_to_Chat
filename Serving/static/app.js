'use strict';
const $ = id => document.getElementById(id);
let history = [], controller = null;
function bubble(role, text) {
  const node = document.createElement('div');
  node.className = `message ${role}`;
  node.textContent = `${role === 'user' ? 'You' : 'Assistant'}\n${text}`;
  $('history').append(node); $('history').scrollTop = $('history').scrollHeight;
  return node;
}
function redraw() { $('history').replaceChildren(); for(const msg of history) bubble(msg.role,msg.content); }
function busy(value) {
  for (const id of ['send','reset','system','temperature','topk','tokens','key','prompt']) $(id).disabled=value;
  $('stop').disabled=!value;
}
$('reset').onclick = () => { history=[]; redraw(); $('status').textContent='New conversation'; };
$('stop').onclick = () => controller?.abort();
window.addEventListener('pagehide', () => controller?.abort());
$('form').onsubmit = async e => {
  e.preventDefault(); if(controller) return;
  const prompt = $('prompt').value.trim(); if(!prompt) return;
  const messages = [...($('system').value.trim() ? [{role:'system',content:$('system').value.trim()}] : []), ...history, {role:'user',content:prompt}];
  const body={messages,temperature:Number($('temperature').value),max_tokens:Number($('tokens').value),stream:true,stream_options:{include_usage:true}};
  if ($('topk').value) body.top_k=Number($('topk').value);
  controller=new AbortController(); busy(true); redraw(); bubble('user',prompt); const answer=bubble('assistant','');
  let text='', done=false, finish=null, tokenUsage=null, reader;
  try {
    const headers={'Content-Type':'application/json'}; if($('key').value) headers.Authorization='Bearer '+$('key').value;
    $('status').textContent='Waiting for worker…';
    const models=await fetch('/v1/models',{headers,signal:controller.signal});
    if(!models.ok) throw Error(`Model discovery HTTP ${models.status}`);
    const available=(await models.json()).data;
    if(!Array.isArray(available)||available.length!==1||typeof available[0].id!=='string') throw Error('Expected one served model');
    body.model=available[0].id; $('model-name').textContent=body.model;
    const res=await fetch('/v1/chat/completions',{method:'POST',headers,body:JSON.stringify(body),signal:controller.signal});
    if(!res.ok) { const data=await res.json(); throw Error(data.error?.message || `HTTP ${res.status}`); }
    reader=res.body.getReader(); const decoder=new TextDecoder(); let buf='';
    while(true) {
      const next=await reader.read(); buf+=decoder.decode(next.value,{stream:!next.done});
      // Server emits LF SSE frames; also accept CRLF, including split chunks.
      buf=buf.replace(/\r\n/g,'\n'); let idx;
      while((idx=buf.indexOf('\n\n'))>=0) {
        const frame=buf.slice(0,idx); buf=buf.slice(idx+2);
        const data=frame.split('\n').filter(l=>l.startsWith('data:')).map(l=>l.slice(5).trimStart()).join('\n');
        if(!data) continue; if(data==='[DONE]') { done=true; continue; }
        const obj=JSON.parse(data); if(obj.error) throw Error(obj.error.message);
        const choice=obj.choices?.[0]; if(choice?.finish_reason) finish=choice.finish_reason;
        if(choice?.delta?.content) { text+=choice.delta.content; answer.textContent='Assistant\n'+text; $('history').scrollTop=$('history').scrollHeight; }
        if(obj.usage) tokenUsage=obj.usage;
      }
      if(next.done) break;
    }
    if(!done || !['stop','length'].includes(finish) || !text.trim()) throw Error('Incomplete or empty response');
    history.push({role:'user',content:prompt},{role:'assistant',content:text}); $('prompt').value='';
    $('status').textContent=`Finished: ${finish}${tokenUsage?' · '+tokenUsage.completion_tokens+' tokens':''}`;
  } catch(err) {
    $('status').textContent=err.name==='AbortError'?'Cancelled; input kept for retry':`Error: ${err.message}`;
    redraw(); // no incomplete turn is committed
  } finally {
    if(reader) { try { await reader.cancel(); } catch(_) {} }
    controller=null; busy(false); $('prompt').focus();
  }
};
