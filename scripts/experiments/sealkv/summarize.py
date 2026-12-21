"""Collect full-vocabulary KL rows and baseline timing samples from a run directory."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import struct


def quality(path):
    rep=json.loads(path.read_text())
    if rep['ref_form']!='full vocabulary':
        raise ValueError('top-k cannot be compared with full vocabulary')
    scores=rep['all']
    rows=path.with_suffix('.json.rows').read_bytes()
    if len(rows)!=scores['positions']*16:
        raise ValueError('truncated KLD rows')
    raw=list(struct.iter_unpack('<ffff',rows))
    assert all(math.isfinite(x) for r in raw for x in r)
    assert all(v['positions']==256 for v in rep['by_source'].values())
    assert math.isclose(statistics.mean(r[0] for r in raw),scores['kld']['mean'],abs_tol=1e-6)
    return dict(name=path.parent.name,docs=rep['docs'],tokens=scores['positions'],
                kl=scores['kld']['mean'],p95=scores['kld']['p95'],
                top1=scores['top1_agreement'],nll=statistics.mean(r[1] for r in raw),
                ref_nll=statistics.mean(r[2] for r in raw))


def baseline(path):
    data=json.loads(path.read_text())
    for case,s in data.items():
        if not s['valid'] or s['preemptions'] or s['usage']['prompt_tokens_details']['cached_tokens']:
            raise ValueError('invalid sample')
        yield dict(config=path.parent.name,case=case,prompt=s['usage']['prompt_tokens'],
                   output=s['usage']['completion_tokens'],prefill=s['batch_prefill_tok_s'],
                   decode=s['batch_decode_tok_s'],client_first=s['client_first_s'],
                   wall=s['http_wall_s'],mtp=s.get('draft_acceptance'))


def write(path,rows):
    if rows:
        with path.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    root=parser.parse_args().folder
    rows=[quality(p) for p in sorted(root.glob('quality-*/scores.json'))]
    control=next((v for v in rows if v['name']=='quality-i4r-0'),None)
    if control:
        for v in rows:
            v['kl_ratio']=v['kl']/control['kl']
            v['top1_delta_pp']=100*(v['top1']-control['top1'])
            v['distribution_gate']=v['docs']==32 and v['kl_ratio']<=1.05 and v['top1_delta_pp']>=-.5
    write(root/'quality.csv',rows)
    write(root/'speed.csv',[r for p in sorted(root.glob('bench-*/samples.json')) for r in baseline(p)])
