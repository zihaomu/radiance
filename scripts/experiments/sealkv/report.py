"""Reconcile independently archived quality, B1 timing and allocation runs."""
import argparse
import json
from pathlib import Path
import random
import struct
from summarize import quality, write


def load(path):
    return json.loads(path.read_text())


def paired(ctl, test):
    """Stratified resampling of prompt ids. Each has the same number of positions."""
    if set(ctl)!=set(test):
        raise ValueError("prompt ids differ")
    blocks={}
    for k in sorted(ctl):
        if ctl[k]['positions']!=test[k]['positions'] or ctl[k]['docs']!=1 or test[k]['docs']!=1:
            raise ValueError('unpaired prompts')
        blocks.setdefault(k.split('-')[0],[]).append(
            (ctl[k]['kld']['mean'],test[k]['kld']['mean']))
    rng=random.Random(43)
    samples=[]
    for _ in range(5000):
        pairs=[pair for b in blocks.values() for pair in rng.choices(b,k=len(b))]
        a,b=map(sum,zip(*pairs))
        samples.append(100*(b/a-1))
    samples.sort()
    return samples[125],samples[4874]


def compare(files):
    control=next(p for p in files if p.parent.name=='quality-i4r-0')
    report=load(control)
    ref=quality(control)
    for p in files:
        rep=load(p)
        if any(rep[k]!=report[k] for k in ('ref_dir','model','reference','corpus','docs')):
            raise ValueError(f'not the same reference in {p}')
        row=quality(p)
        lo,hi=paired(report['by_source'],rep['by_source'])
        delta=100*(row['kl']/ref['kl']-1)
        top1=100*(row['top1']-ref['top1'])
        yield dict(row,kl_change_pct=delta,ci_low_pct=lo,ci_high_pct=hi,top1_pp=top1,
                   distribution_gate=row['docs']==32 and delta<=5 and top1>=-.5)


def allocation(folder):
    info=load(folder/'server-info.json')
    engine=info['engine']
    if engine['tensor_parallel']!=2 or info['server']['max_num_seqs']!=1 or engine['prefix_cache']:
        raise ValueError('requires uncached TP2 B1')
    groups={g['name']:g for g in engine['kv_groups']}
    main=groups['kv_attn']
    profile,kind,depth=folder.name.split('-')
    layers=main['n_layers']
    if layers!=(11 if depth=='3' else 10):
        raise ValueError('unexpected number of KV layers')
    width={'i8':516,'i4r':260,'i6r':388,'b':278,'d':214}[kind]
    if main['tokens']*width*layers!=main['bytes']:
        raise ValueError('KV bytes mismatch')
    extra=2496*1024*layers if kind in ('b','d') else 0
    peak={}
    with (folder/'resources.jsonl').open() as f:
        for line in f:
            for k,card in json.loads(line)['cards'].items():
                value=card['vram_used_bytes']['value']
                if value is not None:
                    peak[k]=max(peak.get(k,0),value)
    if load(folder/'issues.json') or not peak:
        raise ValueError(f'invalid resources in {folder}')
    pair=load(folder.parent/'lease.json')['physical_gpus']
    if len(pair)!=2 or set(peak)!=set(map(str,pair)):
        raise ValueError(f'resource map does not match lease in {folder}')
    if kind in ('b','d'):
        log=(folder/'server.log').read_text()
        if '-> seal_store_d256' not in log or '-> seal_attend_gate_d256_gqa8' not in log:
            raise ValueError('no native fused dispatch')
    return dict(config=folder.name,tokens=main['tokens'],layers=layers,row_bytes=width,
                pool_bytes=main['bytes'],live_bytes=extra,main_bytes=main['bytes']+extra,
                index_bytes=groups['kv_qsa_bkey']['bytes'],
                groups_plus_live_bytes=sum(v['bytes'] for v in groups.values())+extra,
                physical_gpus=pair,peak_rank0=peak[str(pair[0])],peak_rank1=peak[str(pair[1])])


def performance(files):
    hashes={}
    pair=None
    for p in files:
        folder=p.parent
        current=load(folder.parent/'lease.json')['physical_gpus']
        if pair is not None and pair!=current:
            raise ValueError('keep timed device pairs in separate reports')
        pair=current
        if not (folder/'issues.json').is_file():
            raise ValueError('missing final run audit')
        prompts=load(folder/'hashes.json')
        for case,s in load(p).items():
            if case=='warm':
                continue
            if hashes.setdefault(s['usage']['prompt_tokens'],prompts[case])!=prompts[case]:
                raise ValueError('unpaired prompts')
            if (not s['valid'] or s['usage']['prompt_tokens_details']['cached_tokens'] or
                    s['preemptions'] or s['tokens_by_choice']!=[256] or
                    s['finish_by_choice']!=['length']):
                raise ValueError(f'invalid sample {folder} {case}')
            first,last=s['client_first_s'][0],s['client_last_s'][0]
            yield dict(config=folder.name,case=case,input=s['usage']['prompt_tokens'],
                       output=256,prefill=s['batch_prefill_tok_s'],server_decode=s['batch_decode_tok_s'],
                       client_decode=255/(last-first),ttft=s['ttft_s'],client_first=first,
                       wall=s['http_wall_s'],out_per_sec=256/s['http_wall_s'],
                       mtp_accept=s['draft_acceptance'] if folder.name.endswith('-3') else None,
                       draft=s['draft'],resident=s['rank0_routed_resident'],
                       staged=s['all_rank_staged_bytes'],streamed=s['all_rank_stream_bytes'],
                       preemptions=s['preemptions'])


def pages(path):
    with path.open('rb') as f:
        magic,rank,layer,n,t,used,ng=struct.unpack('<7i',f.read(28))
        if magic!=0x314c5351 or used<1 or used>2051 or ng<1:
            raise ValueError(path)
        count=(used+3)//4
        ids=set(struct.unpack(f'<{count}i',f.read(4*count)))
        if len(ids)!=count or max(ids)*4>=n or min(ids)<0:
            raise ValueError(path)
        return rank,layer,n,t,ids


def overlaps(folder):
    for p in sorted((folder/'overlap-R-0').glob('*.kvq')):
        rank,layer,n,t,ref=pages(p)
        if t<8:
            continue  # generated continuations need not share a prefix
        for candidate in sorted(folder.glob('overlap-*-0')):
            if candidate.name=='overlap-R-0':
                continue
            if load(candidate/'hashes.json')!=load(p.parent/'hashes.json'):
                raise ValueError('prompt mismatch')
            r,l,m,u,ids=pages(candidate/p.name)
            if (r,l,m,u)!=(rank,layer,n,t):
                raise ValueError('trace metadata mismatch')
            yield dict(config=candidate.name,rank=rank,layer=layer,n=n,pages=len(ref),
                       common=len(ref&ids),recall=len(ref&ids)/len(ref),
                       jaccard=len(ref&ids)/len(ref|ids))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('runs',type=Path,nargs='+')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    scores=[]
    speed=[]
    attention=[]
    for root in args.runs:
        for prefix in ('nkl','quality'):
            scores.extend(sorted(root.glob(prefix+'-*/scores.json')))
        for prefix in ('nspeed','bench','nlong','screen'):
            speed.extend(sorted(root.glob(prefix+'-*/samples.json')))
        if (root/'overlap-R-0').is_dir():
            attention.extend(overlaps(root))
    if scores:
        write(args.out/'quality.csv',list(compare(scores)))
    write(args.out/'overlap.csv',attention)
    write(args.out/'speed.csv',list(performance(speed)))
    write(args.out/'memory.csv',[allocation(p.parent) for p in speed])
