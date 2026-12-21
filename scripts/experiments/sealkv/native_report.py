"""Audit opt-in TP2 reader experiments. Diagnostic pairs are never pooled."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from report import load,paired
from summarize import quality,write


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def scores(root):
    stock=root/'q1/quality-i4r-0/scores.json'
    ctl=load(stock)
    base=quality(stock)
    def resolve(value):
        return (root.parents[2]/value.removeprefix('/work/')).resolve(strict=True)
    for f in [stock]+sorted(root.glob('*/nkl-*/scores.json')):
        rep=load(f)
        assert all(rep[key]==ctl[key] for key in ('docs','reference','model','ref_form'))
        assert all(resolve(rep[key])==resolve(ctl[key]) for key in ('ref_dir','corpus'))
        item=quality(f)
        lo,hi=paired(ctl['by_source'],rep['by_source'])
        change=100*(item['kl']/base['kl']-1)
        gap=100*(item['top1']-base['top1'])
        assert item['docs']==32 and item['tokens']==8192
        yield dict(run=f.parts[-3],**item,kl_pct=change,ci_low_pct=lo,ci_high_pct=hi,
                   top1_pp=gap,passed=change<=5 and gap>=-.5)


def audit(d):
    engine=load(d/'server-info.json')['engine']
    assert engine['tensor_parallel']==2 and not engine['prefix_cache']
    assert not load(d/'issues.json')
    cards=load(d.parent/'lease.json')['physical_gpus']
    assert 3 not in cards and len(cards)==2
    peak={}
    for line in (d/'resources.jsonl').read_text().splitlines():
        for k,v in json.loads(line)['cards'].items():
            mem=v['vram_used_bytes']['value']
            if mem is not None:peak[k]=max(peak.get(k,0),mem)
    assert set(peak)==set(map(str,cards))
    mode,kv,depth=d.name.split('-')
    groups={i['name']:i for i in engine['kv_groups']}
    main=groups['kv_attn']
    n=main['n_layers']
    assert n==(11 if depth=='3' else 10)
    cmd=load(d/'cmd.json')
    log=(d/'server.log').read_text()
    seal=kv in ('a','b','d')
    if seal:
        assert '-> seal_store_d256' in log
        fused='RADIANCE_SEAL_SEPARATE_GATE=1' not in cmd
        assert ('-> seal_attend_gate_wmma_d256_gqa8' if fused else '-> seal_attend_wmma_d256_gqa8') in log
    width={'a':261,'b':278,'d':214,'i4r':260,'i8':516,'i6r':388}[kv]
    assert main['tokens']*width*n==main['bytes']
    tail=(1024 if 'RADIANCE_SEAL_TAIL=1024' in cmd else 256) if seal else 0
    extra=2*(tail+2240)*1024*n if seal else 0
    return dict(folder=d.parent.name,run=d.name,cards='/'.join(map(str,cards)),kv=kv,mtp=int(depth),
                tail=tail,layers=n,rows=main['tokens'],pool_bytes=main['bytes'],live_bytes=extra,
                main_bytes=main['bytes']+extra,qsa_keys=groups['kv_qsa_bkey']['bytes'],
                peak0=peak[str(cards[0])],peak1=peak[str(cards[1])])


def requests(d,info):
    hashes=load(d/'hashes.json')
    for k,row in load(d/'samples.json').items():
        assert row['valid'] and not row['preemptions']
        assert not row['usage']['prompt_tokens_details']['cached_tokens']
        assert row['usage']['completion_tokens']==row['tokens_by_choice'][0]
        num=row['usage']['completion_tokens']
        if num!=256 or k.startswith('warm'):continue
        assert row['tokens_by_choice']==[256]
        chunks=[]
        with (d/(k+'.sse.jsonl')).open() as f:
            for line in f:
                event=json.loads(line)['event']
                if not isinstance(event,dict):continue
                for part in event.get('choices',[]):
                    ids=part.get('token_ids')
                    if ids:chunks.append(len(ids))
        assert sum(chunks)==num
        delta=row['client_last_s'][0]-row['client_first_s'][0]
        yield dict(**info,case=k,length=row['usage']['prompt_tokens'],out=num,sha256=hashes[k],
                   prefill=row['batch_prefill_tok_s'],decode=row['batch_decode_tok_s'],
                   ttft=row['ttft_s'],e2e=row['http_wall_s'],client_rate=(num-chunks[0])/delta,
                   packets=len(chunks),first_packet=chunks[0],acceptance=row['draft_acceptance'],
                   resident=row['rank0_routed_resident'],promotions=row['rank0_promotions'],
                   staged_bytes=row['all_rank_staged_bytes'],stream_bytes=row['all_rank_stream_bytes'])


def ratios(rows):
    def key(r):return tuple(r[k] for k in ['cards','mtp','length','sha256','case'])
    ref={key(r):r for r in rows if r['kv']=='i4r'}
    by=defaultdict(list)
    for r in rows:
        if r['kv']=='i4r' or key(r) not in ref: continue
        name=r['run'] if r['folder']=='gates' else r['folder']
        by[(name,r['kv'],r['tail'],r['cards'],r['mtp'],r['length'])].append((ref[key(r)],r))
    for k,pairs in sorted(by.items()):
        out=dict(zip(('group','kv','tail','cards','mtp','length'),k))
        out.update(repeats=len(pairs),distinct_prompts=len({a['sha256'] for a,b in pairs}))
        for name in ('prefill','decode','ttft','e2e','main_bytes'):
            out[name+'_stock']=median(a[name] for a,b in pairs)
            out[name]=median(b[name] for a,b in pairs)
            out[name+'_ratio']=median(b[name]/a[name] for a,b in pairs)
        out['within_speed_screen']=min(out['prefill_ratio'],out['decode_ratio'])>=.95 and max(out['ttft_ratio'],out['e2e_ratio'])<=1.05
        yield out


def ops(d):
    table=-1
    groups=defaultdict(list)
    for s in (d/'server.log').read_text().splitlines():
        if 'calls' in s and 'total ms' in s: table+=1
        fields=s.split()
        if len(fields)<7 or not fields[0].isdigit() or fields[3]!='dev':continue
        if not re.match(r'attn_paged|seal_|qsa_|kv_store|qk_norm_rope|ar_|moe_|gate_had',fields[6]):continue
        groups[table,fields[6]].append((int(fields[0]),float(fields[1])))
    for (tab,op),items in sorted(groups.items()):
        jobs=sum(a for a,b in items)
        ms=sum(b for a,b in items)
        yield dict(run=d.name,table=tab,op=op,sites=len(items),calls=jobs,ms=ms,us_per_call=ms*1000/jobs)


def timeline(csv_path):
    grouped=defaultdict(list)
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            name=r['Kernel_Name']
            if not re.search('selected_wmma|r4d_attn_|close_groups|append_live',name):continue
            key=(name,r['Grid_Size_X'],r['Grid_Size_Y'],r['Grid_Size_Z'],r['VGPR_Count'],
                 r['LDS_Block_Size'],r['Scratch_Size'])
            grouped[key].append((int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1000)
    for k,v in grouped.items():
        yield dict(zip(['kernel','x','y','z','vgpr','lds','scratch','calls','us'],(*k,len(v),median(v))))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    a=cli.parse_args()
    root=a.root.resolve()
    out=root/'summary'
    out.mkdir(exist_ok=True)
    write(out/'quality.csv',list(scores(root)))
    speed=[]; memory=[]; profile=[]
    for f in sorted(root.glob('*/*/samples.json')):
        d=f.parent
        if d.parent.name not in ('aa','screen','longref','longrun','paired1024','extra','gates'):continue
        if not (d/'issues.json').exists():continue
        info=audit(d)
        memory.append(info)
        if d.name.startswith(('profile-','probe-')):
            profile.extend(ops(d))
        else:speed.extend(requests(d,info))
    write(out/'speed.csv',speed)
    write(out/'memory.csv',memory)
    write(out/'pairs.csv',list(ratios(speed)))
    write(out/'profile.csv',profile)
    for f in root.glob('*/profile/*kernel_trace.csv'):
        write(out/(f.parents[1].name+'.csv'),list(timeline(f)))
