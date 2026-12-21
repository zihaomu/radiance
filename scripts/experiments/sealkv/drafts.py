"""Pair verified greedy continuations and draft sequences on identical token prefixes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

PATTERN=re.compile(r'^seal verify (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$')


def read(folder):
    traces=defaultdict(list)
    for line in (folder/'server.log').read_text().splitlines():
        m=PATTERN.match(line)
        if m:
            seq,n,anchor,a,b,c,accepted=map(int,m.groups())
            traces[seq].append((n,anchor,[a,b,c],accepted))
    samples={}
    paths=sorted(folder.glob('*.sse.jsonl'),key=lambda f:f.stat().st_mtime_ns)
    if len(traces)!=len(paths) or not paths:
        raise ValueError('need a complete B1 run with RADIANCE_SEAL_DRAFT=1')
    for seq,path in zip(sorted(traces),paths):
        tokens=[]
        for line in path.read_text().splitlines():
            event=json.loads(line)['event']
            if isinstance(event,dict):
                for item in event.get('choices',[]):
                    tokens.extend(item.get('token_ids',[]))
        sample=path.name.split('.')[0]
        gold={}
        for n,anchor,draft,count in traces[seq]:
            if not 0<n<=len(tokens) or anchor!=tokens[n-1]:
                raise ValueError(f'{sample} anchor mismatch at {n}')
            if n+3<=len(tokens):
                if prefix(tokens[n:n+3],draft)!=count:
                    raise ValueError(f'{sample} acceptance mismatch at {n}')
                gold[n]=draft
        samples[sample]=(tokens,gold)
    return samples


def prefix(target,draft):
    for i,(x,y) in enumerate(zip(target,draft)):
        if x!=y: return i
    return len(draft)


def pair(baseline,candidate):
    rows=[]
    for key,(ref,proposals) in baseline.items():
        new,other=candidate[key]
        for n,draft in proposals.items():
            if n not in other or ref[:n]!=new[:n]: continue
            rows.append(dict(sample=key,n=n,baseline=prefix(ref[n:n+3],draft),
                             fixed_draft=prefix(new[n:n+3],draft),
                             fixed_target=prefix(ref[n:n+3],other[n]),
                             both=prefix(new[n:n+3],other[n])))
    if not rows: raise ValueError('no shared verification prefixes')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reference',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    rows=pair(read(args.reference),read(args.candidate))
    print(len(rows),'matched calls',len({r['sample'] for r in rows}),'prompts')
    for k in ['baseline','fixed_draft','fixed_target','both']:
        print(k,sum(r[k] for r in rows), '/', 3*len(rows))
    args.out.write_text(json.dumps(rows,indent=2)+'\n')
