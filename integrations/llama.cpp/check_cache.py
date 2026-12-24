"""End-to-end cache checks on the Qwen4 llama.cpp server (one idle slot)."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

def probe(endpoint, output, source):
    def request(payload):
        t = time.perf_counter()
        req = Request(endpoint + '/v1/chat/completions', data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=240) as r:
            d = json.load(r)
        return d, round((time.perf_counter()-t)*1000, 1)
    rows = []
    def send(label, messages, cache=True, mode='none'):
        body = dict(model='qwen4', messages=messages, temperature=0, seed=197,
                    max_tokens=32, reasoning_effort=mode,
                    chat_template_kwargs={'preserve_thinking':True})
        if not cache:
            body['cache_prompt'] = False
        r, ms = request(body)
        timing = r['timings']
        msg = r['choices'][0]['message']
        u = r['usage']
        record = dict(label=label, cached=timing.get('cache_n',u.get('prompt_tokens_details',{}).get('cached_tokens',0)),
                    prompt=timing['prompt_n'], total=u['prompt_tokens'], generated=u['completion_tokens'],
                    prefill_ms=round(timing['prompt_ms'],1), wall_ms=ms, mode=mode,
                    result=hashlib.sha256(json.dumps(msg,sort_keys=True).encode()).hexdigest())
        rows.append(record)
        print(label, record['total'],record['cached'],record['prompt'],record['prefill_ms'],ms,
              str(msg)[:130], flush=True)
        output.write_text(json.dumps(rows,indent=2))
        return msg
    def user(s):return {'role':'user','content':s}
    system = {'role':'system','content':'Review the provided source. Answer with the exact identifier or literal requested. No explanation.'}
    text=source.read_text(encoding='utf8')
    text=text[:26000]
    base=[system,user('Read this file and give the name of the class or function containing the first call to sha256. Answer with its name only.\n\n'+text)]
    first=send('initial',base)
    child=base+[first,user('Which hashing algorithm is used for file integrity? Reply only with the name.')]
    second=send('follow-up',child)
    grand=child+[second,user('What is the default name of the weights file? Give its exact filename.')]
    third=send('third',grand)
    again=send('repeat',grand)
    alt=base+[first,user('Give the base model repository ID only.')]
    sibling=send('fork',alt)
    new=[{'role':'system','content':'Reply with the number only.'},user('How many bytes are there in a kibibyte?')]
    other=send('unrelated',new)
    send('short-follow-up',new+[other,user('And in a mebibyte?')])
    for label,messages,expected in [('new',new,other),('fork',alt,sibling),('third',grand,third),('follow-up',child,second),('initial',base,first)]:
        ref=send('cold-'+label,messages,False)
        print('same',label,ref==expected,flush=True)
    next_first=send('after-opt-out',base)
    assert all(x['cached']==0 for x in rows if x['label'].startswith('cold-') or x['label'] in ('initial','unrelated','after-opt-out'))
    assert rows[1]['cached']>0 and rows[2]['cached']>0 and rows[3]['cached']>0
    assert all(x['cached']+x['prompt']==x['total'] for x in rows)
    assert all(x['result']==next(y['result'] for y in rows if y['label']==('unrelated' if x['label']=='cold-new' else x['label'][5:])) for x in rows if x['label'].startswith('cold-'))
    assert again==third and next_first==first
    print('Qwen4 clean prefix checks passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--endpoint',default='http://127.0.0.1:8000')
    p.add_argument('--output',type=Path,default=Path('probe.json'))
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[2]/'src/latentport/lptune/bundle.py')
    opts=p.parse_args()
    probe(opts.endpoint.rstrip('/'),opts.output,opts.source)
