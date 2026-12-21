"""Validate QBT1 metadata independently and count logical traffic before caching."""
import argparse
import csv
from pathlib import Path
import numpy as np


def rows(path):
    with path.open('rb') as f:
        magic,rank,layer,end,t,m,ng,p=map(int,np.fromfile(f,'<i4',8))
        assert magic==0x31544251 and p==513 and m==(end+3)//4
        pos,used=np.fromfile(f,'<i4',2*t).reshape(2,t)
        block=np.fromfile(f,'<i4',m)
        assert block.min()>=0 and np.unique(block).size==m
        inv=np.full(block.max()+1,-1,'i4')
        inv[block]=np.arange(m)
        raw=np.fromfile(f,'<i4',p*t).reshape(t,p)
        groups=np.fromfile(f,'<i4',ng)
        assert f.tell()+2048*2*t+ng*16384==path.stat().st_size
    assert np.array_equal(pos,np.arange(end-t,end))
    assert np.all(used==np.minimum(pos+1,2048+(pos+1)%4))
    valid=np.arange(p)<((used[:,None]+3)//4)
    assert np.all((raw[valid]>=0)&(raw[valid]<len(inv)))
    logical=inv[np.where(valid,raw,block[0])]
    count=np.where(valid,np.minimum(4,used[:,None]-4*np.arange(p)),0)
    assert np.all((logical>=0)[valid]) and np.array_equal(groups,np.unique(logical[valid]//4))
    assert (logical*4+count<=pos[:,None]+1)[valid].all()
    timed_splits=max(1,min(64,256//t))
    for tail in (256,1024):
        cold=valid & (logical>=32) & ((logical//4+1)*16<=pos[:,None]+1-tail)
        sorted_groups=np.sort(np.where(cold,logical//4,-1),axis=1)
        hits=((np.diff(sorted_groups,axis=1)!=0)&(sorted_groups[:,1:]>=0)).sum()
        hits+=(sorted_groups[:,0]>=0).sum()
        tokens=int(count[cold].sum())
        # Per cold 4-token page: 4x196 residual bytes and 260 bytes
        # of shared mean payload (one read per page in the ideal case).
        yield dict(file=path.name,rank=rank,layer=layer,length=end,queries=t,tail=tail,
                   splits=timed_splits,min_used=used.min(),max_used=used.max(),used=used.sum(),
                   selected_pages=valid.sum(),unique_pages=np.unique(logical[valid]).size,
                   hot_fraction=1-tokens/used.sum(),cold_pages=cold.sum(),distinct_group_hits=hits,
                   pages_per_group=cold.sum()/max(1,hits),residual_bytes=tokens*196,
                   mean_bytes_once_per_page=cold.sum()*260,
                   mean_bytes_once_per_group=hits*260,hot_bytes=(used.sum()-tokens)*1024)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    writer=None
    with args.out.open('w') as f:
        for path in sorted(args.folder.glob('*.qbt')):
            for row in rows(path):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
        assert writer is not None
