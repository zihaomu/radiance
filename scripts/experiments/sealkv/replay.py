"""CPU codec and sparse attention replay. No model or GPU required for synthetic data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from codec import FORMATS, attend, bf16, oracle, pack, rotate, score


class LiveCache:
    """Serial gold model for append/commit/rollback and BF16 sink + recent tail."""
    def __init__(self, fmt, sink=128, window=256):
        self.fmt, self.sink, self.window = fmt, sink, window
        # Staging publishes whole 4-token pages even without a shared mean.
        self.block = fmt.block or 4
        self.sealed = {}
        self.live = {}
        self.n = 0
        self.next = sink
        self.draft = None

    def stage(self, draft):
        if self.draft is not None:
            raise ValueError("pending verification")
        self.draft = bf16(draft)

    def cancel(self):
        self.draft = None
        self.live.clear()
        self.sealed.clear()
        self.n, self.next = 0, self.sink

    def commit(self, count):
        if self.draft is None or count < 0 or count > len(self.draft):
            raise ValueError("invalid accept count")
        for v in self.draft[:count]:
            self.live[self.n] = v.copy()
            self.n += 1
            if self.next + self.block <= self.n - self.window:
                start = self.next
                raw = np.stack([self.live[j] for j in range(start, start+self.block)])
                self.sealed[start] = pack(rotate(raw), self.fmt)
                for j in range(start, start+self.block):
                    del self.live[j]
                self.next += self.block
        self.draft = None

    def read(self, pos):
        if not 0 <= pos < self.n:
            raise IndexError(pos)
        if pos in self.live:
            return self.live[pos]
        off = (pos-self.sink) % self.block
        r, m, g = self.sealed[pos-off].read([off])
        return rotate((r+m[g])[0], inverse=True)


def check_edges():
    rng = np.random.default_rng(17)
    x = bf16(rng.normal(size=(2064, 2, 256)))
    x[0] = 0
    x[1, 0, 0] = 512
    x[2] = bf16(x[2] * 1e-8)
    x[3:5] = np.array([96, -96], 'f4')[:, None, None]
    raw = np.empty((len(x), 260), 'u1')
    oracle().stock_i4r(x.ctypes.data, len(x), raw.ctypes.data)
    np.testing.assert_array_equal(pack(rotate(x), FORMATS['A']).rows, raw)
    for fmt in FORMATS.values():
        p = pack(rotate(x[:16]), fmt)
        r, mu, g = p.read(np.arange(16))
        assert np.isfinite(r + mu[g]).all()
    for label in ['A', 'B', 'C', 'D', 'E']:
        fmt = FORMATS[label]
        cache = LiveCache(fmt)
        bounds = sorted({v+d for v in (4,16,128,256,384,400,2048,2051,2052) for d in (-1,0,1)})
        for i, end in enumerate(bounds):
            # Stage a different, rejected suffix each time. Never publish it.
            n = cache.n
            cache.stage(np.concatenate([x[n:end], -x[end:end+i%4]]))
            cache.commit(end-n)
            assert cache.n == end and len(cache.live) <= 384 + cache.block - 1
            if label == 'D' and end in (399, 400):
                assert (128 in cache.sealed) == (end == 400)
            assert np.array_equal(cache.read(end-1), x[end-1])
            if cache.sealed:
                j = cache.next - cache.block
                p = pack(rotate(x[j:cache.next]), fmt)
                np.testing.assert_array_equal(p.rows, cache.sealed[j].rows)
                np.testing.assert_array_equal(p.records, cache.sealed[j].records)
            cache.stage(-x[end:end+3])
            cache.commit(0)
            assert cache.n == end
            try:
                cache.read(end)
                raise AssertionError("visible draft")
            except IndexError:
                pass
        other = LiveCache(fmt)
        other.stage(x[:cache.n])
        other.commit(cache.n)
        for j in [0, 127, 128, 142, 255, 1775, 2051]:
            np.testing.assert_array_equal(other.read(j), cache.read(j))
        for accepted in range(4):
            other.cancel()
            other.stage(x[:398])
            other.commit(398)
            other.stage(np.concatenate((x[398:398+accepted],-x[398+accepted:401])))
            other.commit(accepted)
            other.stage(x[398+accepted:405])
            other.commit(7-accepted)
            for j in [128,143,397,398,399,400,404]:
                ref = cache.read(j) if j<144 else x[j]
                np.testing.assert_array_equal(other.read(j), ref)
        other.stage(x[405:408])
        other.cancel()
        other.stage(-x[:4])
        other.commit(4)
        np.testing.assert_array_equal(other.read(2),-x[2])
        np.testing.assert_array_equal(cache.read(2),x[2])
    try:
        pack(x[:15], FORMATS['D'])
        raise AssertionError("incomplete block")
    except ValueError:
        pass
    return dict(stock_bytes_checked=raw.nbytes, boundaries=bounds, protected=list('ABCDE'))


def layout(idx):
    pages = np.unique(idx // 4)
    groups = np.unique(pages // 4)
    r = len(pages) / len(groups)
    return dict(pages=len(pages), groups=len(groups), r=r, logical_k4v2=196+68/r)


def synthetic(path):
    checks = check_edges()
    rows = []
    for seed in (17, 29, 43):
        rng = np.random.default_rng(seed)
        eps = rng.standard_normal((256, 16, 2, 256), dtype='f4')
        offset = rng.standard_normal((256, 1, 2, 256), dtype='f4')
        q = rotate(bf16(rng.standard_normal((8,256), dtype='f4')))
        # Build a noncontiguous physical-to-logical permutation for each sequence.
        page_table = rng.permutation(1024)
        reverse = np.argsort(page_table)
        patterns = dict(adjacent=np.arange(512), pairs=np.arange(1024).reshape(-1,4)[:,:2].ravel(),
                        random=rng.choice(1024, 512, replace=False))
        for a in (0, 1, 4, 16):
            x = rotate(bf16(eps + a*offset)).reshape(-1, 2, 256)
            for name, f in FORMATS.items():
                packed = pack(x, f)
                for mode, pages in patterns.items():
                    physical = page_table[pages]
                    idx = (4*reverse[physical,None]+np.arange(4)).ravel()
                    metrics = score(q, x, packed, idx)
                    rows.append(dict(seed=seed, offset=a, mode=mode, variant=name,
                                     **layout(idx), **metrics))
        # One selected page per 16-token block needs 512 blocks.
        x = rotate(bf16(np.concatenate([eps+offset, eps-offset]))).reshape(-1, 2, 256)
        idx = (16*rng.permutation(512)[:,None]+np.arange(4)).ravel()
        for name, f in FORMATS.items():
            packed = pack(x, f)
            rows.append(dict(seed=seed, offset='mixed', mode='one', variant=name,
                             **layout(idx), **score(q,x,packed,idx)))
        # A final partial page is read from the live BF16 tail, with poison padding.
        tail = np.full((4,2,256),np.nan,'f4')
        tail[:3] = x[-3:]
        r, mu, g = pack(x, FORMATS['D']).read(idx[:-4])
        r = np.concatenate((r,tail[:3]))
        g = np.append(g, [len(mu)]*3)
        mu = np.concatenate((mu,np.zeros_like(mu[:1])))
        np.testing.assert_allclose(attend(q,r,mu,g)[2],attend(q,r,mu,g,False)[2],atol=2e-5)
    assert all(np.isfinite(row['out_rel_l2']) for row in rows)
    max_delta = max(r['split_delta'] for r in rows)
    assert max_delta < .002, max_delta
    checks.update(sparse_rows=len(rows), max_split_abs=max_delta)
    path.mkdir(exist_ok=True, parents=True)
    (path/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    with (path/'synthetic.csv').open('w') as file:
        w = csv.DictWriter(file, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for a in (0,1,4,16):
        print('offset', a, {name: round(float(np.mean([row['out_rel_l2'] for row in rows
            if row['variant']==name and row['offset']==a])),4) for name in FORMATS})
    print(checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    synthetic(parser.parse_args().out)
