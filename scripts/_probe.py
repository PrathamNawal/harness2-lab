import json,sys,time,urllib.request
sys.path.insert(0,'.')
from agent.harness import load_harness
name=sys.argv[1]; h=load_harness(); sysm=h.render_system(); tools=[{"type":"function","function":{"name":t["name"],"description":t["description"],"parameters":t["input_schema"]}} for t in h.active_tools()]
from agent.backend import *
import agent.backend as B
be=[c for n,c in vars(B).items() if isinstance(c,type) and hasattr(c,'execute') or n in('MockBackend','Backend','SupportBackend')]
msgs=[{"role":"system","content":sysm},{"role":"user","content":sys.argv[2]}]
t0=time.time()
for step in range(6):
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",data=json.dumps({"model":name,"messages":msgs,"tools":tools,"temperature":0.3,"max_tokens":500,"chat_template_kwargs":{"enable_thinking":False}}).encode(),headers={"content-type":"application/json"}),timeout=280))
    m=r['choices'][0]['message']; tm=r['timings']
    print(round(time.time()-t0,1),{k:round(tm[k],1) for k in('prompt_n','prompt_per_second','predicted_n','predicted_per_second')},[c['function'] for c in m.get('tool_calls') or []],(m.get('content') or '')[:300],flush=True)
    if not m.get('tool_calls') or time.time()-t0>240: break
    msgs.append(m)
    b=globals().setdefault('_b',B.StoreBackend())
    for c in m['tool_calls']:
        f=getattr(b,'execute',None) or getattr(b,'call',None) or getattr(b,'run',None)
        try: out=f(c['function']['name'],json.loads(c['function']['arguments']))
        except Exception as e: out=repr(e)
        msgs.append({"role":"tool","tool_call_id":c['id'],"content":out if isinstance(out,str) else json.dumps(out)})
