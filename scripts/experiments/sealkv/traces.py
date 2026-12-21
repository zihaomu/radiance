"""Replay a real, fixed QSA trace without assigning new scores to unselected pages."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from codec import FORMATS, attend, encode_means, means, pack, probs, rel, rotate


def read(path):
    def b16(f, shape):
        return (np.fromfile(f,'<u2',np.prod(shape)).astype('u4')<<16).view('f4').reshape(shape)
    with path.open('rb') as f:
        magic,rank,layer,n,t,used,ng = map(int,np.fromfile(f,'<i4',7))
        assert magic==0x314c5351 and 0<used<=2051 and 0<ng<=513
        pages = np.fromfile(f,'<i4',(used+3)//4)
        groups = np.fromfile(f,'<i4',ng)
        q = b16(f,(8,256))
        x = b16(f,(ng*16,2,256))
        assert not f.read(1)
    assert np.array_equal(np.unique(pages//4),groups) and len(np.unique(pages))==len(pages)
    pos = (pages[:,None]*4+np.arange(4)).ravel()[:used]
    assert pos.min()>=0 and pos.max()<n and len(pos)==min(n,2048+n%4)
    idx = np.searchsorted(groups,pos//16)*16+pos%16
    assert np.isfinite(q).all() and np.isfinite(x).all()
    meta = dict(file=path.name,rank=rank,layer=layer,n=n,queries=t,used=used)
    return meta,rotate(q),rotate(x),pos,idx


def evaluate(q, ref, residual, mu, inv):
    logits,p,out = attend(q,residual,mu,inv)
    dense = attend(q,residual,mu,inv,False)[2]
    logits0 = q @ ref[:,0].T / 16
    p0 = probs(logits0)
    out0 = p0 @ ref[:,1]
    kl = np.sum(p0*(np.log(p0.clip(1e-37))-np.log(p.clip(1e-37))),axis=1)
    y = residual + mu[inv]
    assert np.isfinite(out).all()
    return dict(k_nmse=rel(y[:,0],ref[:,0]),v_nmse=rel(y[:,1],ref[:,1]),
                logits_rmse=float(np.mean((logits-logits0)**2)**.5),
                attn_kl=float(kl.mean()),out_rel_l2=rel(out,out0)**.5,
                out_abs=float(np.max(abs(out-out0))),split_delta=float(np.max(abs(dense-out))))


def replay(path, trellis=False):
    meta,q,x,pos,idx=read(path)
    ref = x[idx]
    n = meta['n']
    pages = np.unique(pos[(pos>=128)&((pos//16+1)*16<=n-256)]//4)
    g = len(np.unique(pages//4))
    cold_groups = np.unique(idx[(pos>=128)&((pos//16+1)*16<=n-256)]//16)
    if not g:
        raise ValueError('sample has no cold pages')
    selected = x.reshape(-1,16,2,256)[cold_groups]
    energy = (np.square(selected.mean(1)).sum((0,2))*16 /
              np.maximum(np.square(selected).sum((0,1,3)),1e-30))
    meta.update(pages=len(pages),groups=g,r=len(pages)/g,logical_B=196+68*g/len(pages),
                mu_k=float(energy[0]),mu_v=float(energy[1]))
    for name,fmt in FORMATS.items():
        b = fmt.block or 4
        # Encoding a padded record would use unseen data. Pack only groups which
        # are fully present and select the live BF16 rows for every incomplete one.
        eligible = (pos//b+1)*b<=n
        sealed = np.unique(idx[eligible]//b)
        blocks = x.reshape(-1,b,2,256)[sealed].reshape(-1,2,256)
        start = time.monotonic()
        packed = pack(blocks,fmt)
        elapsed = time.monotonic()-start
        for protect in [True,False]:
            mask = (pos>=128)&((pos//b+1)*b<=n-256) if protect else eligible
            loc = np.searchsorted(sealed,idx[mask]//b)*b+idx[mask]%b
            r,mu,grp=packed.read(loc)
            residual=ref.copy()
            residual[mask]=r
            inv=np.zeros(len(idx),int)
            inv[mask]=grp+1
            mu=np.concatenate((np.zeros((1,2,256),'f4'),mu))
            yield dict(meta,kind=name,protect=int(protect),cold=int(mask.sum()),
                       seconds=elapsed,**evaluate(q,ref,residual,mu,inv))
    if trellis:
        import torch
        from cptc import encode, normalize
        from codec import encode as scalar, unpack
        mask=(pos>=128)&((pos//16+1)*16<=n-256)
        sub=idx[mask]
        mean_start=time.monotonic()
        mu=means(encode_means(selected.reshape(-1,2,256),16)[0])
        inv=np.zeros(len(idx),int)
        inv[mask]=np.searchsorted(cold_groups,sub//16)+1
        mu=np.concatenate((np.zeros((1,2,256),'f4'),mu))
        hidden=ref[mask]-mu[inv[mask]]
        mean_s=time.monotonic()-mean_start
        for split in [False,True]:
            residual=ref.copy()
            baseline=ref.copy()
            cost=dict(normalize=0.,viterbi=0.,pack=0.)
            scalar_time=0.
            for j,k in enumerate((4,2)):
                src=torch.from_numpy(hidden[:,j].copy())
                y,_,z,st=encode(src,k,split)
                for key,s in st.items():
                    cost[key]+=s
                residual[mask,j]=y.numpy()
                # Give the scalar codec exactly the FP16 input and BF16 rescaling used
                # by CPTC. Duplicate a half head to run the D256 scalar oracle on D128.
                check,sc=normalize(src,split)
                torch.testing.assert_close(z,check,rtol=0,atol=0)
                xx=z.float().numpy()
                xx=np.tile(xx,(1,2)) if split else xx.reshape(-1,256)
                start=time.monotonic()
                raw,scale=scalar(xx,k)
                scalar_time+=time.monotonic()-start
                yy=(unpack(raw,k)+.5)*scale.view('<f2').astype('f4')
                if split:
                    yy=yy[:,:128]
                baseline[mask,j]=(yy.reshape(-1,128)*sc.float().numpy()[:,None]).reshape(-1,256)
            yield dict(meta,kind='Fsplit' if split else 'F',protect=1,cold=int(mask.sum()),
                       seconds=sum(cost.values()),mean_s=mean_s,**cost,
                       **evaluate(q,ref,residual,mu,inv))
            yield dict(meta,kind='Dnormsplit' if split else 'Dnorm',protect=1,cold=int(mask.sum()),
                       seconds=scalar_time,mean_s=mean_s,**evaluate(q,ref,baseline,mu,inv))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--trellis',action='store_true')
    parser.add_argument('--pattern',default='*.kvq')
    args=parser.parse_args()
    paths=sorted(args.folder.glob(args.pattern))
    if not paths: parser.error('no .kvq samples')
    with args.out.open('w') as f:
        writer=None
        for p in paths:
            for result in replay(p,args.trellis):
                if writer is None:
                    timing=['mean_s','normalize','viterbi','pack'] if args.trellis else []
                    writer=csv.DictWriter(f,fieldnames=list(result)+timing)
                    writer.writeheader()
                writer.writerow(result)
            f.flush()
            print(p.name,flush=True)


if __name__=='__main__':
    main()
