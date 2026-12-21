"""FP32 parity and local execution time for the packed sparse reader. No server required."""
import argparse
import csv
import ctypes
import os
from pathlib import Path
import numpy as np
import torch
from codec import FORMATS, attend, bf16, pack, rel, rotate
from traces import read

run = ctypes.CDLL(os.environ['SEAL_HIP']).sparse_launch
run.restype = ctypes.c_int
run.argtypes = [ctypes.c_void_p]+[ctypes.c_int]*3+[ctypes.c_void_p]*8


def bench(trace, kind, repeats=20):
    meta,q,x,pos,idx = trace
    f = FORMATS[kind]
    b = f.block or 4
    groups,inv=np.unique(idx//b,return_inverse=True)
    inv=inv.reshape(-1)
    mask=np.zeros(len(groups),dtype='i4')
    np.bitwise_or.at(mask,inv,1<<(idx%b))
    first=np.full(len(groups),-1,dtype='i4')
    first[inv]=pos-pos%b
    cold=(first>=128)&(first+b<=meta['n']-256)
    offsets=np.where(cold,np.cumsum(cold)-1,-np.cumsum(~cold)).astype('i4')
    blocks=x.reshape(-1,b,2,256)[groups]
    live=blocks[~cold]
    packed=pack(blocks[cold].reshape(-1,2,256),f)
    expected=x[idx].copy()
    used=cold[inv]
    residual,mu,g=packed.read(offsets[inv[used]]*b+idx[used]%b)
    expected[used]=residual+mu[g]
    zero=np.zeros((1,2,256),'f4')
    ref=attend(q,expected,zero,np.zeros(len(idx),int),False)[2]
    data=[torch.from_numpy(np.ascontiguousarray(t)).cuda() for t in
          (q,packed.rows,packed.records,live,mask,offsets)]
    scratch=torch.empty((len(q),len(groups)+(len(groups)+15)//16,258),device='cuda')
    output=torch.empty((len(q),256),device='cuda')
    args=(torch.cuda.current_stream().cuda_stream,ord(kind),len(groups),len(q),
          *(t.data_ptr() for t in [*data,scratch,output]))
    for _ in range(3):
        assert run(*args)==0
    actual=output.cpu().numpy()
    assert np.isfinite(actual).all()
    delta=float(np.max(abs(actual-ref)))
    err=rel(actual,ref)**.5
    if err>5e-5 and delta>5e-5:
        raise AssertionError((meta,kind,delta,err))
    samples=[]
    for _ in range(5):
        t0,t1=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        t0.record()
        for _ in range(repeats):
            assert run(*args)==0
        t1.record()
        t1.synchronize()
        samples.append(t0.elapsed_time(t1)*1000/repeats)
    return dict(meta,kind=kind,groups=len(groups),cold=int(used.sum()),
                packed_bytes=packed.rows.nbytes+packed.records.nbytes,
                scratch_bytes=scratch.numel()*4,max_abs=delta,rel_l2=err,
                us=float(np.median(samples)))


def synthetic():
    rng=np.random.default_rng(17)
    n=8595
    x=rotate(bf16(rng.standard_normal((8608,2,256),dtype='f4')))
    q=rotate(bf16(rng.standard_normal((8,256),dtype='f4')))
    for name,pages in [('adjacent',np.arange(512)),('isolated',np.arange(512)*4),
                       ('random',rng.choice(2048,512,replace=False))]:
        pos=np.ravel(pages[:,None]*4+np.arange(4))
        pos=np.concatenate((pos,np.arange(n-3,n)))
        x[n:]=np.nan
        yield dict(file=name,rank=0,layer=0,n=n,queries=1,used=len(pos)),q,x,pos,pos


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dir',type=Path)
    parser.add_argument('--pattern',default='*.kvq')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    traces=(read(p) for p in sorted(args.dir.glob(args.pattern))) if args.dir else synthetic()
    with args.out.open('w') as file:
        writer=None
        for trace in traces:
            for name in 'ABCDE':
                row=bench(trace,name)
                if writer is None:
                    writer=csv.DictWriter(file,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            file.flush()
            print(row['file'],flush=True)
        assert writer
