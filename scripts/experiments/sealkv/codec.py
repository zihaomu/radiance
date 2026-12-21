"""D=256 CPU experiment. Input rows are [token, K/V, channel] after RoPE."""
import ctypes
import functools
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIGN = np.unpackbits(np.array([0xa80e5d37, 0xa09eeca0, 0x74da0220, 0x1e739660,
                               0x63a4ec35, 0x42061f18, 0x392919a2, 0xb850ed2e],
                              dtype='<u4').view('u1'), bitorder='little')
SIGN = np.float32(1) - 2 * SIGN.astype('f4')


@functools.lru_cache
def oracle():
    so = ctypes.CDLL(os.environ.get('SEAL_REFERENCE', str(Path(__file__).with_name('reference.so'))))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    so.encode_rows.argtypes = [ptr, integer, integer, ptr, ptr]
    so.stock_i4r.argtypes = [ptr, integer, ptr]
    so.stock_i4r.restype = so.encode_rows.restype = None
    return so


def bf16(x):
    u = np.ascontiguousarray(x, dtype='f4').view('u4')
    return ((u + 0x7fff + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view('f4')


def rotate(x, inverse=False):
    if x.shape[-1] != 256:
        raise ValueError('head dimension must be 256')
    y = np.array(x, dtype='f4', order='C', copy=True)
    if not inverse:
        y *= SIGN
    for stride in (1, 2, 4, 8, 16, 32, 64, 128):
        v = y.reshape(-1, 2, stride)
        a, b = v[:, 0].copy(), v[:, 1]
        v[:, 0] = a + b
        v[:, 1] = a - b
    y *= np.float32(1/16)
    return y * SIGN if inverse else y


def encode(x, bits):
    if bits not in (2, 4) or x.ndim != 2 or x.shape[1] != 256:
        raise ValueError('expected 2/4 bits and N x 256')
    x = np.ascontiguousarray(x, dtype='f4')
    if not np.isfinite(x).all():
        raise ValueError('nonfinite input')
    raw = np.empty((len(x), bits * 32), dtype='u1')
    scale = np.empty((len(x), 2), dtype='u1')
    oracle().encode_rows(x.ctypes.data, len(x), bits, raw.ctypes.data, scale.ctypes.data)
    return raw, scale


def unpack(raw, bits):
    shift = np.arange(0, 8, bits, dtype='u1')
    codes = ((raw[..., None] >> shift) & ((1 << bits) - 1)).reshape(len(raw), -1)
    return codes.astype('f4') - ((codes >> (bits-1)).astype('f4') * (1 << bits))


def pair_mean(x):
    while x.shape[1] > 1:
        x = x[:, ::2] + x[:, 1::2]
    return x[:, 0]


def encode_means(x, size, roles='kv'):
    # Natural nibble order, K then V. Two BF16 scales and 12 bytes of padding.
    groups = x.reshape(-1, size, 2, 256)
    mean = pair_mean(groups) / np.float32(size)
    if 'k' not in roles:
        mean[:, 0] = 0
    if 'v' not in roles:
        mean[:, 1] = 0
    rec = np.zeros((len(groups), 272), dtype='u1')
    scale = bf16(np.abs(mean).max(-1) / 7)
    code = (np.rint(mean / np.maximum(scale[..., None], 1e-30)) + 8).clip(0, 15).astype('u1')
    rec[:, :256] = (code[:, :, ::2] | (code[:, :, 1::2] << 4)).reshape(-1, 256)
    rec[:, 256:260] = (scale.view('u4') >> 16).astype('<u2').view('u1')
    return rec, mean


def means(rec):
    low = rec[:, :256].reshape(-1, 2, 128)
    codes = np.stack([low & 15, low >> 4], -1).reshape(-1, 2, 256)
    scales = (rec[:, 256:260].copy().view('<u2').astype('u4') << 16).view('f4')
    return (codes.astype('f4') - 8) * scales[..., None]


@dataclass(frozen=True)
class Format:
    k: int = 4
    v: int = 4
    block: int = 0
    roles: str = 'kv'
    exact_mean: bool = False


FORMATS = dict(A=Format(), B=Format(block=16), C=Format(4, 2),
               D=Format(4, 2, 16), E=Format(4, 2, 4), K2V4=Format(2, 4, 16),
               Dk=Format(4, 2, 16, 'k'), Dv=Format(4, 2, 16, 'v'),
               Dbf=Format(4, 2, 16, 'kv', True))


@dataclass
class Packed:
    fmt: Format
    rows: np.ndarray
    records: np.ndarray

    def read(self, index):
        idx = np.asarray(index, dtype=np.int64).reshape(-1)
        if np.any(idx < 0) or np.any(idx >= len(self.rows)):
            raise IndexError('invalid live row')
        f, r = self.fmt, self.rows[idx]
        sc = r[:, -4:].copy().view('<f2').astype('f4')
        k = unpack(r[:, :32*f.k], f.k)
        v = unpack(r[:, 32*f.k:-4], f.v)
        residual = (np.stack((k, v), axis=1) + .5) * sc[..., None]
        if not f.block:
            return residual, np.zeros((1, 2, 256), 'f4'), np.zeros(len(idx), 'i4')
        groups, inv = np.unique(idx // f.block, return_inverse=True)
        mu = self.records[groups]
        if f.exact_mean:
            mu = (mu.astype('u4') << 16).view('f4')
        else:
            mu = means(mu)
        return residual, mu, inv.reshape(-1)


def pack(x, fmt):
    """x is already rotated. Incomplete blocks must remain in the caller's live store."""
    if x.ndim != 3 or x.shape[1:] != (2, 256) or not len(x) or not np.isfinite(x).all():
        raise ValueError('invalid KV')
    b = fmt.block
    rec = np.empty((0, 272), 'u1')
    if b:
        if b not in (4, 16) or len(x) % b:
            raise ValueError('incomplete block')
        rec, original = encode_means(x, b, fmt.roles)
        if fmt.exact_mean:
            mu = bf16(original)
            rec = (mu.view('u4') >> 16).astype('<u2')
        else:
            mu = means(rec)
        x = (x.reshape(-1, b, 2, 256) - mu[:, None]).reshape(x.shape)
    k, ks = encode(x[:, 0], fmt.k)
    v, vs = encode(x[:, 1], fmt.v)
    return Packed(fmt, np.concatenate((k, v, ks, vs), axis=1), rec)


def probs(logits):
    p = np.exp(logits - logits.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def attend(q, residual, mu, groups, separate=True):
    """Each selected token contributes to the mass of its own block only."""
    if not separate:
        dense = residual + mu[groups]
        logits = q @ dense[:, 0].T * (1/16)
        p = probs(logits)
        return logits, p, p @ dense[:, 1]
    logits = (q @ residual[:, 0].T + (q @ mu[:, 0].T)[:, groups]) * (1/16)
    p = probs(logits)
    mass = np.stack([np.bincount(groups, w, minlength=len(mu)) for w in p]).astype('f4')
    return logits, p, p @ residual[:, 1] + mass @ mu[:, 1]


def rel(x, ref):
    return float(np.sum(np.square(x-ref), dtype='f8') / max(np.sum(ref*ref, dtype='f8'), 1e-20))


def score(q, x, packed, idx):
    residual, mu, inv = packed.read(idx)
    y = residual + mu[inv]
    ref = x[idx]
    logits, p, out = attend(q, residual, mu, inv)
    baseline = q @ ref[:, 0].T / 16
    p0 = probs(baseline)
    expected = p0 @ ref[:, 1]
    dense = attend(q, residual, mu, inv, False)[2]
    kl = np.sum(p0 * (np.log(p0.clip(1e-37)) - np.log(p.clip(1e-37))), axis=-1)
    return dict(k_nmse=rel(y[:, 0], ref[:, 0]), v_nmse=rel(y[:, 1], ref[:, 1]),
                logits_rmse=float(np.sqrt(np.mean((logits-baseline)**2))),
                attn_kl=float(kl.mean()), out_rel_l2=rel(out, expected)**.5,
                out_max_abs=float(np.max(np.abs(out-expected))),
                split_delta=float(np.max(np.abs(dense-out))),
                sealed_bytes=(packed.rows.nbytes+packed.records.nbytes)/len(packed.rows))
