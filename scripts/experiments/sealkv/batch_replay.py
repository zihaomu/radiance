"""Replay real per-row QSA tables. No request processing or selection in the timed graph."""
import argparse
import csv
import ctypes as C
import json
import os
from pathlib import Path
import statistics

import numpy as np
import torch
import native_test as api


def bind(fn,*tensors):
    ts=(api.Tensor*len(tensors))()
    for i,t in enumerate(tensors):
        if t is not None:
            ts[i]=api.Tensor(t)
            if t.ndim==4 and t.shape[-1]==260:
                ts[i].dtype=38
    params=(api.Param*2)(api.Param(b'block_size',1,4),api.Param(b'act',2,0,0,b'sigmoid'))
    call=api.Args(ts,len(tensors),C.addressof(params),2,api.tmp.data_ptr(),api.tmp.numel())
    stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
    def run():
        _=params,tensors
        rc=fn(C.byref(call),stream)
        if rc: raise ValueError((fn.__name__,rc))
    return run


def measure(calls,repeats=7,inner=6):
    """One graph per implementation. Alternate the order on every repeat."""
    graphs={}
    for k,fn in calls.items():
        fn()
        g=torch.cuda.CUDAGraph()
        g.capture_begin()
        for _ in range(inner): fn()
        g.capture_end()
        g.replay()
        graphs[k]=g
    start,stop=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times={k:[] for k in graphs}
    for i in range(repeats):
        for k in list(graphs)[::1 if i%2==0 else -1]:
            start.record()
            graphs[k].replay()
            stop.record()
            stop.synchronize()
            times[k].append(start.elapsed_time(stop)*1000/inner)
    return times


def read(path):
    with path.open('rb') as f:
        magic,rank,layer,length,n,npages,ng,pitch=map(int,np.fromfile(f,'<i4',8))
        assert magic==0x31544251 and pitch==513 and npages==(length+3)//4
        pos=np.fromfile(f,'<i4',n)
        used=np.fromfile(f,'<i4',n)
        table=np.fromfile(f,'<i4',npages)
        sel=np.fromfile(f,'<i4',n*pitch).reshape(n,pitch)
        groups=np.fromfile(f,'<i4',ng)
        q=np.fromfile(f,'<u2',n*2048).reshape(n,2048)
        kv=np.fromfile(f,'<u2',ng*8192).reshape(ng,16,2,256)
        assert not f.read(1)
    assert table.min()>=0 and len(np.unique(table))==npages and table.max()<npages+4096
    assert np.array_equal(pos,np.arange(length-n,length))
    assert np.all(used==np.minimum(pos+1,2048+(pos+1)%4))
    inv=np.full(table.max()+1,-1,'i4')
    inv[table]=np.arange(npages)
    valid=np.arange(513)[None,:]<(used[:,None]+3)//4
    logical=inv[sel[valid]]
    assert np.all(logical>=0) and np.array_equal(np.unique(logical//4),groups)
    data=torch.zeros(((length+15)//16,16,2,256),dtype=torch.bfloat16,device='cuda')
    data[torch.from_numpy(groups).cuda().long()]=torch.from_numpy(kv).view(torch.bfloat16).cuda()
    q=torch.from_numpy(q).view(torch.bfloat16).cuda()
    data=data.view(-1,2,256)[:length]
    return data,q,*(torch.from_numpy(x).cuda() for x in (pos,used,table,sel))


def prepare(kind,x,bt,n):
    width={'stock':260,'a':261,'b':278,'d':214}[kind]
    size=int(bt.max())+1
    kv=torch.empty((size,1,4,width),dtype=torch.uint8,device='cuda')
    length=x.shape[0]
    pos=torch.arange(length,dtype=torch.int32,device='cuda')
    slots=bt[pos//4]*4+pos%4
    k,v=x[:,0].contiguous(),x[:,1].contiguous()
    if kind=='stock':
        bind(api.stock.r4d_rad_kv_store_i4r,k,v,slots,kv)()
        return kv,None
    live=torch.full((api.LIVE,512),float('nan'),dtype=torch.bfloat16,device='cuda')
    def push(s,e):
        bind(api.lib.seal_store,k[s:e],v[s:e],pos[s:e],slots[s:e],bt,kv,live)()
    for i in range(0,length-n,2048): push(i,min(i+2048,length-n))
    push(length-n,length)
    return kv,live


def replay(path,args):
    x,q,positions,used,bt,selected=read(path)
    n=len(q)
    base,_=prepare('stock',x,bt,n)
    variants={k:prepare(k,x,bt,n) for k in args.kinds}
    gate=torch.randn((n,4096),device='cuda',dtype=torch.bfloat16)
    for t in ([n] if args.full_step else sorted({v for v in (args.rows or [1,2,3,4,8,n]) if v<=n})):
        for mode in args.modes:
            out=torch.empty_like(q[-t:])
            codes=torch.empty_like(out,dtype=torch.int8 if mode=='h' else torch.float8_e4m3fn)
            scale=torch.empty((t,16),dtype=torch.float32,device='cuda')
            g=gate[-t:]
            extra=[] if mode=='p' else [g,codes,scale]
            gx=[] if mode=='p' else [g.view(-1,512)[:,256:],codes,scale]
            tag={'p':'','g':'_gq','h':'_ghq'}[mode]
            reader=getattr(api.stock,'r4d_rad_attn_decode'+tag+'_h256_gqa8_bs4_i4r')
            common=(selected[-t:],used[-t:])
            stock=bind(reader,q[-t:],base,*common,None,None,None,out,*gx)
            calls={'stock':stock,'identity':bind(api.lib.seal_identity_i4r,q[-t:],base,
                    *common,None,None,None,out,*extra)}
            for k,(kv,live) in variants.items():
                inp=(q[-t:],kv,*common,positions[-t:],bt,live,out,*extra)
                calls[k]=bind(api.lib.seal_attend,*inp)
                if args.sweep:
                    def force(v,fn=calls[k]):
                        os.environ['RADIANCE_SEAL_SPLITS']=str(v)
                        try:fn()
                        finally:del os.environ['RADIANCE_SEAL_SPLITS']
                    for v in ([8,16,32,48,64] if t<=8 else [1,2]):
                        calls[f'{k}-{v}']=lambda v=v,force=force:force(v)
                if args.compare: calls[k+'-ref']=bind(api.lib.seal_attend_slow,*inp)
            outputs={}
            for key,fn in calls.items():
                fn()
                outputs[key]=[v.clone() for v in ([out] if mode=='p' else [out,codes,scale])]
            for y,z in zip(outputs['stock'],outputs['identity']):
                if not torch.equal(y.view(torch.uint8),z.view(torch.uint8)):
                    raise ValueError(('identity',t,mode,float((y.float()-z.float()).abs().max())))
            times=measure(calls,args.repeats,10 if t<64 else 3)
            for key,vs in times.items():
                y=outputs[key][0].float()
                assert torch.isfinite(y).all()
                oracle=key.split('-')[0]+'-ref'
                ref=outputs.get(oracle,outputs['stock'])[0].float() if not key.endswith('-ref') else outputs['stock'][0].float()
                err=float(torch.linalg.vector_norm(y-ref)/torch.linalg.vector_norm(ref).clamp_min(1e-12))
                if not key.endswith('-ref') and oracle in outputs and err>.02: raise ValueError((key,err))
                yield dict(file=path.name,t=t,mode=mode,reader=key,us=statistics.median(vs),
                           ratio=statistics.median(a/b for a,b in zip(vs,times['stock'])),
                           rel_l2=err,against='same codec' if not key.endswith('-ref') and oracle in outputs else 'stock',
                           samples=json.dumps(vs))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--pattern',nargs='+',default=['r0-l05-n131072-t2048.qbt'])
    p.add_argument('--kinds',default='')
    p.add_argument('--modes',default='phg')
    p.add_argument('--repeats',type=int,default=9)
    p.add_argument('--rows',nargs='+',type=int)
    p.add_argument('--full-step',action='store_true')
    p.add_argument('--sweep',action='store_true')
    p.add_argument('--compare',action='store_true')
    args=p.parse_args()
    torch.manual_seed(17)
    with torch.cuda.stream(torch.cuda.Stream()),args.out.open('w') as file:
        api.tmp=torch.empty(2048*8*2*258*4,dtype=torch.uint8,device='cuda')
        writer=None
        for pattern in args.pattern:
            paths=sorted(args.directory.glob(pattern))
            if not paths:raise FileNotFoundError(pattern)
            for path in paths:
                for row in replay(path,args):
                    if writer is None:
                        writer=csv.DictWriter(file,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    if row['reader']!='stock':
                        print(path.name,row['t'],row['mode'],row['reader'],round(row['us'],2),
                              round(row['ratio'],3),round(row['rel_l2'],6),flush=True)
