"""Test the native plugin's actual entry points, including real paged storage."""
import ctypes as C
import os
from pathlib import Path
import numpy as np
import torch
from codec import FORMATS, bf16, pack, probs, rotate

TAIL=int(os.environ.get("RADIANCE_SEAL_TAIL","256"))
LIVE=2*(TAIL+2240)
lib=C.CDLL(os.environ['SEAL_NATIVE'])
stock=C.CDLL(str(Path(os.environ['SEAL_NATIVE']).with_name('libr4d.so')))


class Param(C.Structure):
    _fields_=[('key',C.c_char_p),('kind',C.c_int),('ival',C.c_int64),
              ('ihi',C.c_int64),('sval',C.c_char_p),('dval',C.c_double)]


class Tensor(C.Structure):
    _fields_=[('ptr',C.c_void_p),('dtype',C.c_uint32),('rank',C.c_uint32),
              ('shape',C.c_int64*6),('stride',C.c_int64*6)]

    def __init__(self,x):
        super().__init__(x.data_ptr(),{torch.bfloat16:3,torch.uint8:9,torch.int32:11,
                         torch.float8_e4m3fn:4,torch.int8:8,torch.float32:1}[x.dtype],
                         x.ndim,(C.c_int64*6)(*x.shape),(C.c_int64*6)(*x.stride()))


class Args(C.Structure):
    # Fields through scratch_bytes are the only fields used by these two launches.
    _fields_=[('t',C.POINTER(Tensor)),('n',C.c_int),('p',C.c_void_p),('np',C.c_int),
              ('scratch',C.c_void_p),('size',C.c_int64),('unused',C.c_uint64*128)]


def launch(fn,*inputs):
    t=(Tensor*len(inputs))(*(Tensor(x) for x in inputs))
    param=Param(b'n',1,256)
    args=Args(t,len(t),C.addressof(param),1,tmp.data_ptr(),tmp.numel())
    result=fn(C.byref(args),C.c_void_p(torch.cuda.current_stream().cuda_stream))
    if result:
        raise RuntimeError((fn,result))


def test(kind):
    fmt=FORMATS[kind]
    stride=32*(fmt.k+fmt.v)+4
    rng=np.random.default_rng(43)
    x=bf16(rng.standard_normal((8256,2,256),dtype='f4'))
    x+=bf16(rng.normal(size=(516,2,256))).repeat(16,axis=0)
    x=bf16(x)
    blocks=len(x)//4
    table=rng.permutation(blocks).astype('i4')
    bt=torch.from_numpy(table).cuda()
    kv=torch.full((blocks,1,4,stride+(1 if kind=="A" else 18)),0xff,dtype=torch.uint8,device='cuda')
    live=torch.full((LIVE,512),float('nan'),device='cuda',dtype=torch.bfloat16)
    packed=pack(rotate(x),fmt)
    z,mu,inv=packed.read(np.arange(len(x)))
    decoded=rotate(z+mu[inv],inverse=True)

    def append(start,end,wrong=0):
        pos=np.arange(start,end,dtype='i4')
        values=x[start:end].copy()
        if wrong:
            values[-wrong:]*=-1
        k,v=[torch.from_numpy(values[:,j].copy()).cuda().bfloat16() for j in (0,1)]
        positions=torch.from_numpy(pos).cuda()
        slots=torch.from_numpy(table[pos//4]*4+pos%4).cuda()
        launch(lib.seal_store,k,v,positions,slots,bt,kv,live)

    errors=[]
    def check(end,n):
        q=bf16(rng.normal(size=(n,8,256)))
        positions=np.arange(end-n,end,dtype='i4')
        sel=np.zeros((n,513),'i4')
        used=[]
        expected=[]
        for i,pos in enumerate(positions):
            length=int(pos)+1
            pick=rng.permutation(length//4)[:512]
            count=len(pick)*4+length%4
            if length%4: pick=np.append(pick,length//4)
            ids=(pick[:,None]*4+np.arange(4)).ravel()[:count]
            sel[i,:len(pick)]=table[pick]
            used.append(count)
            if i in (0,n//2,n-1):
                cold=(ids>=128)&((ids//16+1)*16<=length-TAIL)
                t=np.where(cold[:,None,None],decoded[ids],x[ids])
                expected.append((i,bf16(probs(q[i]@t[:,0].T/16)@t[:,1])))
        out=torch.empty((n,2048),device='cuda',dtype=torch.bfloat16)
        operands=(torch.from_numpy(q.reshape(n,-1)).cuda().bfloat16(),kv,
                  torch.from_numpy(sel).cuda(),torch.tensor(used,dtype=torch.int32,device='cuda'),
                  torch.from_numpy(positions).cuda(),bt,live)
        launch(lib.seal_attend,*operands,out)
        if n<=32 or n==2048:
            gate=torch.from_numpy(rng.normal(size=(n,4096))).cuda().bfloat16()
            for dtype,fn in [(torch.int8,stock.r4d_rad_gate_had_quant_i8g),
                             (torch.float8_e4m3fn,stock.r4d_rad_gate_quant_fp8)]:
                codes=torch.empty_like(out,dtype=dtype)
                scale=torch.empty((n,16),device='cuda')
                gated=torch.empty_like(out)
                launch(lib.seal_attend,*operands,gated,gate,codes,scale)
                oracle=[torch.empty_like(v) for v in (codes,scale,gated)]
                launch(fn,gate.reshape(-1,512)[:,256:],out,*oracle)
                for got,ref in zip((codes,scale,gated),oracle):
                    assert torch.equal(got.view(torch.uint8),ref.view(torch.uint8)), (kind,n,dtype,got.dtype)
        actual=out.float().cpu().numpy().reshape(n,8,256)
        assert np.isfinite(actual).all()
        for i,ref in expected:
            error=float(np.linalg.norm(actual[i]-ref)/np.linalg.norm(ref))
            if error>.003: raise AssertionError((kind,end,n,i,error))
            errors.append(error)
        return actual

    start=0
    for end in [1,4,16,128,256,384,399,400,401,2048,2051,2052,4100,6148,8196]:
        append(start,end)
        check(end,end-start)
        start=end
    flat=kv.cpu().numpy().ravel()
    striped='RADIANCE_SEAL_MEAN_PLANE' not in os.environ
    size=stride*4+(72 if striped and kind!='A' else 4)
    raw=flat[:blocks*size].reshape(blocks,size)[table]
    complete=(start-TAIL)//16*16
    pages=raw[32:complete//4]
    words=pages[:,8:72].copy().reshape(-1,256)
    scales=pages[::4,4:8]
    np.testing.assert_array_equal(pages[:,:4].copy().view('i4').ravel(),np.arange(32,complete//4))
    np.testing.assert_array_equal(pages[:,size-stride*4:].reshape(-1,stride),packed.rows[128:complete])
    if kind!="A":
        rec=np.hstack((words,scales)) if striped else flat[blocks*size:].reshape(-1,272)[8:complete//16,:260]
        np.testing.assert_array_equal(rec,packed.records[8:complete//16,:260])
    append(8196,8204)
    # The last query of this verify batch changes a group's eligibility.
    # Vary only the three uncommitted rows, holding the query and selection fixed.
    state=rng.bit_generator.state
    append(8204,8208)
    good=check(8208,4)
    rng.bit_generator.state=state
    append(8204,8208,3)
    check(8205,1)  # exercise the prefix alone
    rng.bit_generator.state=state
    # Score the same four positions with the perturbed future in the CPU oracle too.
    x[8205:8208]*=-1
    changed=check(8208,4)
    x[8205:8208]*=-1
    np.testing.assert_array_equal(good[0],changed[0])
    for accepted in range(4):
        append(8204,8208,3-accepted)
        append(8205+accepted,8209)
        check(8209,4)
    # Reuse the same allocations for an unrelated sequence with a new physical table.
    table[:]=rng.permutation(blocks)
    bt.copy_(torch.from_numpy(table))
    x=bf16(rng.normal(size=x.shape))
    packed=pack(rotate(x),fmt)
    z,mu,inv=packed.read(np.arange(len(x)))
    decoded=rotate(z+mu[inv],inverse=True)
    append(0,399)
    check(399,1)
    append(399,401)
    check(401,2)
    append(401,1600)
    check(1600,8)
    print(kind,'queries',len(errors),'max relative L2',max(errors),'bytes matched',pages.nbytes)


if __name__=='__main__':
    tmp=torch.empty(2048*8*2*258*4,dtype=torch.uint8,device='cuda')
    for key in 'ABD':
        test(key)
