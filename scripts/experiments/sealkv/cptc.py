"""CPTC-4 / CPTC-2 in two D=128 rings. Requires the unmodified SealKV package."""
import ctypes
import json
import time
import torch

from sealkv import codec, codec2, codebook, trellis_ref
from codec import oracle

torch.set_num_threads(1)
BOOK = codebook.load_codebook().float().contiguous()


def symbols(z, k):
    if k not in (2, 4) or z.shape[-1] != 128 or not torch.isfinite(z).all():
        raise ValueError('CPTC expects finite normalized 128-vectors')
    z = z.contiguous().float()
    out = torch.empty_like(z, dtype=torch.uint8)
    solve = oracle().cptc
    solve.restype = None
    solve.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    solve(z.data_ptr(), z.numel()//128, k, BOOK.data_ptr(), out.data_ptr())
    return out


def normalize(x, split=False):
    scale = x.reshape(-1, 128 if split else x.shape[-1]).std(-1, unbiased=False).clamp_min(1e-12) / 2
    z = (x.reshape(len(scale), -1) * scale.reciprocal()[:, None]).reshape(-1, 128).half()
    sc = scale.bfloat16().repeat_interleave(len(z)//len(scale))
    return z,sc


def encode(x, k, split=False):
    tick = time.perf_counter()
    z,sc=normalize(x,split)
    t0 = time.perf_counter()
    sym = symbols(z, k)
    t1 = time.perf_counter()
    pack = codec.pack_natural if k == 4 else codec2.pack_v2
    unpack = codec.unpack_natural if k == 4 else codec2.unpack_v2
    dequant = codec.dequant_tokens if k == 4 else codec2.dequant_tokens_v2
    codes = pack(sym)
    t2 = time.perf_counter()
    assert torch.equal(unpack(codes).long(), sym.long())
    y = dequant(codes, sc, torch.zeros_like(z), BOOK)
    st = sum(sym.long().roll(-j, -1) << (j*k) for j in range((9+k)//k)) & 1023
    torch.testing.assert_close(BOOK[st]*sc.float()[:, None], y, rtol=0, atol=0)
    return y.reshape_as(x), sym, z, dict(normalize=t0-tick, viterbi=t1-t0, pack=t2-t1)


if __name__ == '__main__':
    torch.manual_seed(17)
    for k in (4, 2):
        x = torch.randn(2, 128)
        x[1] = 0
        y, sym, z, stats = encode(x, k)
        ref = trellis_ref.quantize(z, BOOK.half(), K=k, T=128)
        assert torch.equal(ref, sym)
        for split in (False, True):
            v = torch.randn(16, 256)
            ans, _, _, t = encode(v, k, split)
            print(json.dumps(dict(k=k, split=split, exact_symbols=ref.numel(),
                                  mse=(ans-v).square().mean().item(), seconds=t)))
