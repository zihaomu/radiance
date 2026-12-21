"""B1 synthetic single-layer cached replay. Time the actual plugin calls with HIP events."""
import argparse
import csv
import ctypes as C
from pathlib import Path
import statistics

import numpy as np
import torch

from codec import FORMATS, bf16, pack, probs, rotate
import native_test as native


def gpu(x):
    return torch.from_numpy(np.ascontiguousarray(x)).cuda()


def event_time(fn):
    # Capture several invocations so Python launch latency stays outside the timed region.
    stream=torch.cuda.current_stream()
    fn()
    graph=torch.cuda.CUDAGraph()
    graph.capture_begin()
    for _ in range(10):
        fn()
    graph.capture_end()
    graph.replay()
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times=[]
    for _ in range(15):
        start.record(stream)
        graph.replay()
        end.record(stream)
        end.synchronize()
        times.append(start.elapsed_time(end)*100)
    return statistics.median(times)


def stock_read(q,kv,sel,used,out):
    # QSA provides a different table for every row, so q_len is one.
    ts=(native.Tensor*8)()
    for i,t in ((0,q),(1,kv),(2,sel),(3,used),(7,out)):
        ts[i]=native.Tensor(t)
    args=native.Args(ts,8,None,0,native.tmp.data_ptr(),native.tmp.numel())
    rc=native.stock.r4d_rad_attn_decode_h256_gqa8_bs4_i4r(
        C.byref(args),C.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc:
        raise ValueError(rc)


def bench(kind):
    rng=np.random.default_rng(17)
    period=2048
    x=bf16(rng.standard_normal((period,2,256),dtype='f4'))
    packed=pack(rotate(x),FORMATS['A' if kind=='stock' else kind])
    z,mu,inv=packed.read(np.arange(period))
    decoded=rotate(z+mu[inv],inverse=True)
    k,v=[gpu(x[:,i]).bfloat16().repeat(2,1) for i in (0,1)]
    for length in (2048,8192,131072,1048256):
        blocks=length//4
        table=rng.permutation(blocks).astype('i4')
        bt=gpu(table)
        width={'stock':260,'A':261,'B':278,'D':214}[kind]
        kv=torch.empty((blocks,1,4,width),device='cuda',dtype=torch.uint8)
        positions=torch.arange(length,dtype=torch.int32,device='cuda')
        slots=bt[positions//4]*4+positions%4
        live=torch.empty((native.LIVE,512),device='cuda',dtype=torch.bfloat16)

        def write(s,t):
            off=s%period
            native.launch(native.lib.seal_store,k[off:off+t],v[off:off+t],positions[s:s+t],
                          slots[s:s+t],bt,kv,live)

        if kind=='stock':
            copies=(length+period-1)//period
            kv[bt.long()]=gpu(packed.rows).view(-1,1,4,width).repeat(copies,1,1,1)[:blocks]
        else:
            for i in range(0,length,period):
                write(i,min(length-i,period))
        # Only append the last chunk again for a write benchmark after finishing the reads.
        for n in (1,4,8,2048):
            used=np.zeros(n,'i4')
            selected=np.zeros((n,513),'i4')
            q=bf16(rng.normal(size=(n,8,256)))
            for i in range(n):
                end=length-n+i+1
                pages=rng.choice(end//4,size=min(512,end//4),replace=False)
                used[i]=4*len(pages)+end%4
                if end%4:
                    pages=np.append(pages,end//4)
                selected[i,:len(pages)]=table[pages]
            ids=(pages[:,None]*4+np.arange(4)).ravel()[:used[-1]]
            cold=(ids>=128)&((ids//16+1)*16<=length-native.TAIL)
            if kind=='stock':
                cold[:]=True
            rows=np.where(cold[:,None,None],decoded[ids%period],x[ids%period])
            ref=bf16(probs(q[-1]@rows[:,0].T/16)@rows[:,1])
            query=gpu(q.reshape(n,-1)).bfloat16()
            sel,counts=gpu(selected),gpu(used)
            out=torch.empty_like(query)
            def read():
                if kind=='stock':
                    stock_read(query,kv,sel,counts,out)
                else:
                    native.launch(native.lib.seal_attend,query,kv,sel,counts,
                                  positions[-n:],bt,live,out)
            us=event_time(read)
            actual=out.float().cpu().numpy().reshape(n,8,256)
            rel=np.linalg.norm(actual[-1]-ref)/np.linalg.norm(ref)
            if not np.isfinite(actual).all() or rel>.01:
                raise ValueError((kind,length,n,rel))
            yield dict(kind=kind,context=length,queries=n,op='read',us=us,rel_l2=rel)
        if kind!='stock':
            # A full-step repeat would clobber the BF16 ring if it started at a different
            # position. Reissue exactly the same positions and values, in the same order.
            for n in (1,4,8,2048):
                start=length-n
                us=event_time(lambda:write(start,n))
                yield dict(kind=kind,context=length,queries=n,op='append_close',us=us,rel_l2='')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    args=p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()),args.output.open('w') as f:
        native.tmp=torch.empty(2048*8*2*258*4,dtype=torch.uint8,device='cuda')
        writer=csv.DictWriter(f,fieldnames=['kind','context','queries','op','us','rel_l2'])
        writer.writeheader()
        for fmt in ('stock','A','B','D'):
            for row in bench(fmt):
                writer.writerow(row)
                f.flush()
