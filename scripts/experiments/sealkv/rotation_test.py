"""Alternate real rank/layer working sets, including the gate and split merge."""
import argparse
import csv
from pathlib import Path
from statistics import median

import torch

import native_test as api
from batch_replay import bind,measure,prepare,read


def run(folder,end,t):
    buckets={key:[] for key in ['stock','identity','a','b','d']}
    for layer in (5,9):
        for rank in range(2):
            path=folder/f'r{rank}-l{layer:02}-n{end}-t2048.qbt'
            x,q,pos,used,map_,sel=read(path)
            gate=torch.randn((t,4096),device='cuda',dtype=torch.bfloat16)
            out=torch.empty_like(q[-t:])
            codes=torch.empty_like(out,dtype=torch.int8)
            sc=torch.empty((t,16),device='cuda')
            pool,_=prepare('stock',x,map_,len(q))
            common=(q[-t:],pool,sel[-t:],used[-t:],None,None,None,out)
            buckets['stock'].append(bind(api.stock.r4d_rad_attn_decode_ghq_h256_gqa8_bs4_i4r,
                                         *common,gate.view(-1,512)[:,256:],codes,sc))
            buckets['identity'].append(bind(api.lib.seal_identity_i4r,*common,gate,codes,sc))
            for key in ['a','b','d']:
                kv,live=prepare(key,x,map_,len(q))
                buckets[key].append(bind(api.lib.seal_attend,q[-t:],kv,sel[-t:],used[-t:],
                                         pos[-t:],map_,live,out,gate,codes,sc))
    def sequence(functions):
        def issue():
            for fn in functions:fn()
        return issue
    samples=measure({k:sequence(v) for k,v in buckets.items()},9,1 if t>8 else 5)
    for k,times in samples.items():
        yield end,t,k,median(times)/4,median(a/b for a,b in zip(times,samples['stock'])),times


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    torch.manual_seed(123)
    with torch.cuda.stream(torch.cuda.Stream()),args.out.open('w') as f:
        api.tmp=torch.empty(2048*8*2*258*4,dtype=torch.uint8,device='cuda')
        w=csv.writer(f)
        w.writerow(['length','rows','reader','us','ratio','four_call_samples_us'])
        for end in [131072,1046528]:
            for t in [2048,4]:
                w.writerows(run(args.folder,end,t))
                f.flush()
