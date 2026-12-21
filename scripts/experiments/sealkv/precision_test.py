"""Compare FP32 explicit decompression and unquantized zero / cancellation probes."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import native_test as api
from batch_replay import bind,prepare
from codec import FORMATS,pack,rotate,probs,bf16


def check(kind,case):
    rng=np.random.default_rng(1997)
    n=8192
    data=bf16(rng.normal(size=(n,2,256)))
    if case=='zero':data.fill(0)
    elif case=='cancel':
        data[:,1]=bf16(np.repeat((1-2*(np.arange(n//16)%2))*32,16)[:,None]+.125*data[:,1])
        data[:,0]=0
    x=torch.from_numpy(data).cuda().bfloat16()
    table=rng.permutation(n//4).astype('i4')
    bt=torch.from_numpy(table).cuda()
    stock=kind=='stock'
    kv,live=prepare(kind,x,bt,2048)
    encoded=pack(rotate(data),FORMATS['A' if stock else kind.upper()])
    z,m,i=encoded.read(np.arange(n))
    recon=rotate(z+m[i],inverse=True)
    for t in (1,2,3,4,8,1728,2048):
        pos=np.arange(n-t,n,dtype='i4')
        a=bf16(rng.normal(size=(t,8,256)))
        q=torch.from_numpy(a.reshape(t,-1)).cuda().bfloat16()
        sel=np.full((t,513),-1,'i4')
        if case=='warm':
            pages=np.arange(32)
        elif case=='mixed':
            pages=np.r_[np.arange(32),np.arange(32,512)]
        else:
            # Even row zero of a full prefill must see the entire group
            # outside the BF16 tail, including the extended-tail experiment.
            end=((n-t+1-api.TAIL)//16)*4
            pages=rng.permutation(np.arange(32,end))[:512]
        sel[:,:len(pages)]=table[pages]
        used=torch.full((t,),len(pages)*4,dtype=torch.int32,device='cuda')
        idx=(pages[:,None]*4+np.arange(4)).ravel()
        inp=(q,kv,torch.from_numpy(sel).cuda(),used,torch.from_numpy(pos).cuda(),bt,live)
        out=torch.full_like(q,float('nan'))
        if stock:
            bind(api.stock.r4d_rad_attn_decode_h256_gqa8_bs4_i4r,*inp[:4],None,None,None,out)()
        else:bind(api.lib.seal_attend,*inp,out)()
        y=out.float().cpu().numpy().reshape(t,8,256)
        assert np.isfinite(y).all()
        assert (idx//16+1).max()*16<=pos[0]+1-api.TAIL
        cold=np.ones(len(idx),bool) if stock else idx>=128
        keys,values=np.where(cold[:,None,None],recon[idx],data[idx]).transpose(1,0,2)
        for r in sorted({0,t//2,t-1}):
            explicit=probs(a[r]@keys.T/16)@values
            err=y[r]-bf16(explicit)
            l2=np.linalg.norm(err)/max(1.e-9,np.linalg.norm(explicit))
            peak=np.abs(err).max()
            yield (kind,case,t,r,l2,peak,np.linalg.norm(explicit))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    api.tmp=torch.empty(2048*8*2*258*4,dtype=torch.uint8,device='cuda')
    with args.out.open('w') as f:
        w=csv.writer(f)
        w.writerow(['format','case','rows','probe','rel_l2','max_abs','ref_norm'])
        for kind in ('stock','a','b','d'):
            for case in ('cold','warm','mixed','zero','cancel'):
                records=list(check(kind,case))
                w.writerows(records)
                for row in records:
                    l2,peak=row[4:6]
                    if case=='zero':assert peak==0,row
                    elif case=='cancel':assert peak<=1/128,row
                    else:assert l2<=.003 and peak<=1/128,row
                f.flush()
