"""V2 calibration on real sparse queries, disjoint from the scored text corpus."""
import argparse
import csv
from pathlib import Path

import numpy as np
from codec import FORMATS,pack,rotate,probs


def refine(v,n):
    hi=np.max(np.abs(v),axis=1,keepdims=True)
    out=np.zeros_like(v)
    error=np.full(len(v),np.inf)
    for ratio in np.linspace(1/6,2/3,n) if n>1 else [.5]:
        scale=(ratio*hi).astype('f2').astype('f4')
        z=(np.clip(np.floor(v/np.maximum(scale,1e-30)),-2,1)+.5)*scale
        cost=np.sum((z-v)**2,axis=1)
        ok=cost<error
        out[ok]=z[ok]
        error[ok]=cost[ok]
    return out


def sample(path):
    with path.open('rb') as f:
        magic,rank,layer,end,t,m,ng,p=np.fromfile(f,'i4',8)
        assert magic==0x31544251
        pos,used=np.fromfile(f,'i4',2*t).reshape(2,t)
        table=np.fromfile(f,'i4',m)
        inv=np.full(table.max()+1,-1,'i4')
        inv[table]=np.arange(m)
        sel=np.fromfile(f,'i4',p*t).reshape(t,p)
        groups=np.fromfile(f,'i4',ng)
        def data(n):return (np.fromfile(f,'u2',n).astype('u4')<<16).view('f4')
        q=data(t*2048).reshape(t,8,256)
        kv=data(ng*8192).reshape(ng,16,2,256)
    for r in [t//2,t-1]:
        idx=(inv[sel[r,:(used[r]+3)//4],None]*4+np.arange(4)).ravel()[:used[r]]
        g=np.unique(idx//16)
        hit=np.searchsorted(groups,g)
        assert np.array_equal(groups[hit],g)
        x=rotate(kv[hit].reshape(-1,2,256))
        rows=np.searchsorted(g,idx//16)*16+idx%16
        rq=rotate(q[r])
        z,means,where=pack(x,FORMATS['D']).read(np.arange(len(x)))
        mu=means[where]
        k,v=x[rows,0],x[rows,1]
        ref=probs(rq@k.T/16)@v
        modes={'v2':z[rows,1]+mu[rows,1]}
        for n in (1,64):
            modes['search'+str(n)]=refine(v-mu[rows,1],n)+mu[rows,1]
        for mode,values in modes.items():
            for tail in ([256,512,1024,1280] if mode=='v2' else [256]):
                cold=((idx>=128)&((idx//16+1)*16<=pos[r]+1-tail))[:,None]
                keys=np.where(cold,z[rows,0]+mu[rows,0],k)
                pred=probs(rq@keys.T/16)@np.where(cold,values,v)
                yield (path.name,r,mode,tail,float(np.linalg.norm(pred-ref)/np.linalg.norm(ref)),
                       float(np.mean((values-v)**2)),float(cold.mean()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trace',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    with args.dest.open('w') as f:
        out=csv.writer(f)
        out.writerow(['file','row','method','tail','output_rel_l2','v_mse','cold_fraction'])
        for end in (8192,65536):
            for layer in (0,5,9):
                path=args.trace/f'r1-l{layer:02d}-n{end}-t2048.qbt'
                out.writerows(sample(path))
