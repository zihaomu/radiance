"""Verify the exact packed HIP buffers, BF16 reconstruction and query-specific routing."""
import ctypes
import os
import numpy as np
import torch

from codec import FORMATS, bf16, pack, rotate

launch = ctypes.CDLL(os.environ['SEAL_HIP']).seal_launch
launch.argtypes = [ctypes.c_void_p]+[ctypes.c_int]*5+[ctypes.c_void_p]*9
launch.restype = ctypes.c_int


def run(kind, n, protect, seed):
    rng = np.random.default_rng(seed)
    pages = (n+3)//4
    x = bf16(rng.normal(size=(4*pages, 2, 256)))
    x[:2] = 0
    x[2, 0, 0] = 128
    x[3] = bf16(x[3] * 1e-8)
    if len(x)>=8: x[6:8] = np.array([256,-256])[:, None, None]
    x[n:] = np.nan
    mapping = rng.permutation(pages).astype('i4')
    src = np.empty_like(x)
    src.reshape(pages,4,2,256)[mapping] = x.reshape(pages,4,2,256)
    q = min(17, n)
    indices = np.zeros((q,513),'i4')
    used = np.empty(q,'i4')
    expected = []
    f = FORMATS[kind]
    g = f.block or 4
    for i, length in enumerate(range(n-q+1,n+1)):
        pick = rng.permutation(length//4)[:512]
        used[i] = len(pick)*4 + length%4
        if length%4:
            pick = np.append(pick,length//4)
        indices[i,:len(pick)] = mapping[pick]
        cold = (pick*4 >= protect*128) & ((pick*4//g+1)*g <= length-protect*256)
        expected.append(pick+cold*pages)
    cache = torch.zeros(8*pages,2,256,dtype=torch.bfloat16,device='cuda')
    raw = torch.zeros(n, 32*(f.k+f.v)+4,dtype=torch.uint8,device='cuda')
    mu = torch.full((n//g,272),51,dtype=torch.uint8,device='cuda')
    out = torch.full((q,513),-1,dtype=torch.int,device='cuda')
    inv = torch.empty(pages,dtype=torch.int,device='cuda')
    data = [torch.from_numpy(y).cuda() for y in (src,mapping,indices,used)]
    data[0] = data[0].bfloat16()
    res = launch(torch.cuda.current_stream().cuda_stream,ord(kind),protect,n,q,513,
                 *(t.data_ptr() for t in [*data,cache,out,inv,raw,mu]))
    assert res==0
    routed = out.cpu().numpy()
    for j, arr in enumerate(expected):
        np.testing.assert_array_equal(routed[j,:len(arr)],arr)
        assert np.all(routed[j,len(arr):]==-1)
    recon = cache.float().cpu().numpy()
    np.testing.assert_array_equal(recon[:n],x[:n])
    m = n//g*g
    if not m:
        return 0
    p = pack(rotate(x[:m]),f)
    np.testing.assert_array_equal(raw[:m].cpu().numpy(),p.rows)
    if f.block:
        np.testing.assert_array_equal(mu.cpu().numpy(),p.records)
    r, means, inv = p.read(np.arange(m))
    y = bf16(rotate(r+means[inv], inverse=True))
    np.testing.assert_array_equal(recon[pages*4:pages*4+m],y)
    return p.rows.nbytes+p.records.nbytes


if __name__=='__main__':
    for k in 'ABCDE':
        total=0
        for b in [4,16,128,256,384,400,2048,2051,2052,8192]:
            for n in [b-1,b,b+1]:
                for protect in [0,1]:
                    total+=run(k,n,protect,17+protect)
        print(k,total,'bytes OK')
