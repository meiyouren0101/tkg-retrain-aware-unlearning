"""Phase1 constraints/annotations; preallocated role pools and no bin refill."""
from collections import Counter
import importlib.util
import itertools
from pathlib import Path
import random
import numpy as np
from common import ROOT,emit,digest,dict_table,table
from data import load_data,tuples,retained

spec=importlib.util.spec_from_file_location('phase1_deletion_reference',ROOT/'reuse/phase1/deletions.py')
p1=importlib.util.module_from_spec(spec);spec.loader.exec_module(p1)
N_BINS=p1.N_BINS;P_BINS=p1.P_BINS;D_BINS=p1.D_BINS
nbin=p1.nbin;pbin=p1.pbin;dbin=p1.dbin;annotations=p1.annotations
ROLES=('formal','dev','calibration')

def role_for(name):
    if name=='dev':return 'dev'
    if name.startswith('calib_'):return 'calibration'
    if name.startswith(('event_','pattern_')):return 'formal'
    raise ValueError('Unknown deletion role: '+name)

def pool_sizes(total):
    """Half-up 60/20/20 rounding, then minimum-error sum correction.

    Equal residuals prefer formal, then dev, then calibration when adding;
    reverse that priority when subtracting. Each available triple is assigned.
    """
    if total<0:raise ValueError('Nonnegative supply required')
    weights=(3,1,1)
    rounded=[(2*total*w+5)//10 for w in weights];counts=rounded.copy()
    while sum(counts)<total:
        i=max(range(3),key=lambda i:(total*weights[i]-5*counts[i],-i));counts[i]+=1
    while sum(counts)>total:
        i=max((i for i in range(3) if counts[i]),key=lambda i:(5*counts[i]-total*weights[i],i));counts[i]-=1
    return dict(zip(ROLES,counts)),dict(zip(ROLES,rounded))

def partition_pools(train,gr,stats,seed):
    """Partition all individually safe event-deletion triples in ORIGINAL n bins."""
    constraint=p1.Constraint(train);eligible={};assignment={};pattern_safe={}
    available={b:[] for b in N_BINS};raw=Counter()
    for triple,ids in gr.items():
        b=nbin(stats[ids[0]][0]);raw[b]+=1
        valid=[i for i in ids if constraint.remove([i],commit=False)]
        pattern_safe[triple]=constraint.remove(ids,commit=False)
        if valid:eligible[triple]=valid;available[b].append(triple)
    audit=[]
    for number,b in enumerate(N_BINS):
        triples=available[b].copy();random.Random(seed+number).shuffle(triples)
        sizes,rounded=pool_sizes(len(triples));start=0
        for role in ROLES:
            end=start+sizes[role]
            assignment.update((triple,role) for triple in triples[start:end]);start=end
        assert start==len(triples)
        audit.append(dict(n_bin=b,unique_train_triples=raw[b],available_triples=len(triples),
            excluded_single_deletion_constraints=raw[b]-len(triples),**sizes,
            rounded_formal=rounded['formal'],rounded_dev=rounded['dev'],rounded_calibration=rounded['calibration'],
            adjustment_formal=sizes['formal']-rounded['formal'],adjustment_dev=sizes['dev']-rounded['dev'],
            adjustment_calibration=sizes['calibration']-rounded['calibration'],shuffle_seed=seed+number))
    return assignment,eligible,pattern_safe,audit

def subset_budget(pool,budget,constraint):
    """Whole patterns, closest reachable budget from below, no inter-bin fill."""
    eligible=[ids for ids in pool if constraint.remove(ids,commit=False)]
    reachable={0:None}
    for j,ids in enumerate(eligible):
        size=len(ids)
        for used in sorted(list(reachable),reverse=True):
            n=used+size
            if n<=budget and n not in reachable:reachable[n]=(used,j)
        if budget in reachable:break
    size=max(reachable);chosen=[];at=size
    while at:
        prev,j=reachable[at];chosen.append(eligible[j]);at=prev
    chosen.reverse();selected=[];skips=0
    for ids in chosen:
        if constraint.remove(ids):selected.extend(ids)
        else:skips+=1
    return selected,skips

def sampling_pools(gr,stats,assignment,eligible,role,excluded,rng,kind):
    bins=N_BINS if kind=='event' else P_BINS
    pools={b:[] for b in bins};population=Counter()
    for triple,ids in gr.items():
        if assignment.get(triple)!=role or triple in excluded:continue
        if kind=='event':
            b=nbin(stats[ids[0]][0]);pools[b].append([rng.choice(eligible[triple])]);population[b]+=len(eligible[triple])
        else:
            b=pbin(len(ids));pools[b].append(ids);population[b]+=len(ids)
    return pools,{b:population[b] for b in bins}

def event_choices(pool,budget,constraint,rng):
    pool=pool.copy();rng.shuffle(pool);chosen=[];skipped=0
    for ids in pool:
        if len(chosen)>=budget:break
        if constraint.remove(ids):chosen.extend(ids)
        else:skipped+=1
    return chosen,skipped

def aligned_pair(train,event_pools,pattern_pools,wants,event_rng,pattern_rng):
    """Independent formal sets may reuse triples; align each bin without refill.

    The event cap is first limited by its own available supply/constraints;
    a whole-pattern feasible budget may reduce it further. The two deletions
    have separate entity/relation constraints and do not consume each other.
    """
    ec=p1.Constraint(train);pc=p1.Constraint(train)
    event=[];pattern=[];event_counts={};pattern_counts={};eskips={};pskips={};reductions={}
    for eb,pb in zip(N_BINS,P_BINS):
        e,eskips[eb]=event_choices(event_pools[eb],wants[eb],ec,event_rng)
        candidates=pattern_pools[pb].copy();pattern_rng.shuffle(candidates)
        p,pskips[pb]=subset_budget(candidates,len(e),pc)
        reductions[eb]=len(e)-len(p);e=e[:len(p)]
        event.extend(e);pattern.extend(p);event_counts[eb]=len(e);pattern_counts[pb]=len(p)
        # Removing fewer events restores their coverage budget for later bins.
        ec=p1.Constraint(train)
        assert ec.remove(event)
    return event,pattern,event_counts,pattern_counts,eskips,pskips,reductions

def generate(c,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    data=load_data(c);train=tuples(data['train']);days={q[3]:q[3] for q in train}
    gr=p1.groups(train);stats=annotations(train,train,days)
    settings=c['deletion_pools']
    if settings['fractions']!={'formal':0.6,'dev':0.2,'calibration':0.2}:raise ValueError('Expected fixed 60/20/20 pools')
    assignment,eligible,pattern_safe,pool_audit=partition_pools(train,gr,stats,settings['seed'])
    dict_table(out/'pool_audit.csv',pool_audit);emit(out/'pool_audit.json',dict(settings=settings,bins=pool_audit))
    table(out/'pool_triples.tsv',('s','r','o','n','n_bin','pool','occurrences','pattern_individually_safe'),
        [(*triple,stats[ids[0]][0],nbin(stats[ids[0]][0]),assignment.get(triple,'excluded'),len(ids),pattern_safe[triple])
         for triple,ids in gr.items()],'\t')
    results=[];audit=[];calibration_used=set();paired={}
    set_numbers={s['name']:i for i,s in enumerate(c['sets'])}
    for number,s in enumerate(c['sets']):
        name=s['name'];role=role_for(name);rng=random.Random(c['deletion_seed']+number)
        target=next(x['size'] for x in results if x['name']==s['align_to']) if 'align_to' in s else round(len(train)*s['fraction'])
        if c.get('smoke'):target=next(x['size'] for x in results if x['name']==s['align_to']) if 'align_to' in s else 8
        bins=N_BINS if s['type']=='event' else P_BINS
        excluded=calibration_used if role=='calibration' else set()
        pools,population=sampling_pools(gr,stats,assignment,eligible,role,excluded,rng,s['type'])
        mode=s['policy'] if s['type']=='event' else 'equal'
        wants=p1.quotas(target,population,mode);skips={};reductions={b:0 for b in N_BINS}
        if 'align_to' in s:
            event=next(x for x in results if x['name']==s['align_to'])
            wants=dict(zip(P_BINS,(event['actual_by_bin'][b] for b in N_BINS)))
            plan=paired[name];selected=plan['indices'];counts=plan['counts'];skips=plan['skips'];pools=plan['pools']
            assert counts==wants
        elif s['type']=='event':
            pair=next((p for p in c['sets'] if p.get('align_to')==name),None)
            if pair:
                assert role=='formal'
                prng=random.Random(c['deletion_seed']+set_numbers[pair['name']])
                ppools,_=sampling_pools(gr,stats,assignment,eligible,role,set(),prng,'pattern')
                selected,pattern,counts,pcounts,skips,pskips,reductions=aligned_pair(train,pools,ppools,wants,rng,prng)
                paired[pair['name']]=dict(indices=pattern,counts=pcounts,skips=pskips,pools=ppools)
            else:
                selected=[];counts={};constraint=p1.Constraint(train)
                for b in bins:
                    chosen,skips[b]=event_choices(pools[b],wants[b],constraint,rng)
                    selected.extend(chosen);counts[b]=len(chosen)
        else:
            selected=[];counts={};constraint=p1.Constraint(train)
            for b,pool in pools.items():
                pool=pool.copy();rng.shuffle(pool)
                chosen,skips[b]=subset_budget(pool,wants[b],constraint)
                selected.extend(chosen);counts[b]=len(chosen)
        selected.sort();deleted=[train[i] for i in selected];keep=retained(data['train'],deleted)
        original=annotations(deleted,train,days);kept=annotations(deleted,tuples(keep),days)
        selected_triples={q[:3] for q in deleted}
        assert all(assignment[q]==role for q in selected_triples)
        if role=='calibration':
            assert not selected_triples&calibration_used;calibration_used.update(selected_triples)
        assert {q[0] for q in train}|{q[2] for q in train}=={int(q[0]) for q in keep}|{int(q[2]) for q in keep}
        assert {q[1] for q in train}=={int(q[1]) for q in keep}
        if s['type']=='event':assert len(selected_triples)==len(deleted)
        else:assert all(len(gr[q])==sum(x[:3]==q for x in deleted) for q in selected_triples)
        real_counts=Counter(nbin(a[0]) if s['type']=='event' else pbin(a[0]+1) for a in original)
        assert counts=={b:real_counts[b] for b in bins}
        path=out/(name+'.tsv')
        table(path,('s','r','o','t','n','Δ','n_R','Δ_R'),[(*q,*a,*b) for q,a,b in zip(deleted,original,kept)],'\t')
        path.with_suffix('.tsv.sha256').write_text(digest(path)+'  '+path.name+'\n',encoding='ascii',newline='\n')
        info=dict(**s,pool=role,target=target,size=len(deleted),unique_triples=len(selected_triples),indices=selected,
            sha256=digest(path),requested_by_bin=wants,actual_by_bin=counts,
            available_triples_by_bin={b:len(pools[b]) for b in bins},constraint_skips=skips,
            alignment_reduction_by_bin=reductions,shortfall=target-len(deleted),alignment_difference=len(deleted)-target,
            bin_gt20_facts=counts['>20'],original_n_gt20_facts=sum(a[0]>20 for a in original),
            no_refill=True,entity_relation_preserved=True,isolated_from_other_roles=True,
            within_role_overlap_allowed=role=='formal')
        emit(out/(name+'.json'),info);results.append(info)
        for label,ann in [('original',original),('retained',kept)]:
            ct=Counter((nbin(n),dbin(d)) for n,d in ann)
            table(out/(name+'_'+label+'_bins.csv'),('n_bin',*D_BINS),[(b,*(ct[b,d] for d in D_BINS)) for b in N_BINS])
        audit.append(dict(name=name,type=s['type'],pool=role,target=target,size=len(deleted),shortfall=target-len(deleted),
            bins=counts,requested=wants,unique_triples=len(selected_triples),bin_gt20_facts=counts['>20'],
            original_n_gt20_facts=info['original_n_gt20_facts'],isolated_from_other_roles=True,
            within_formal_overlap_allowed=role=='formal',K=s['K'],train=s['train']))
    pairs=[]
    for a,b in itertools.combinations(results,2):
        aq={train[i] for i in a['indices']};bq={train[i] for i in b['indices']}
        allowed=a['pool']==b['pool']=='formal'
        row=dict(a=a['name'],b=b['name'],pool_a=a['pool'],pool_b=b['pool'],overlap_allowed=allowed,
            quadruple_overlap=len(aq&bq),triple_overlap=len({q[:3] for q in aq}&{q[:3] for q in bq}))
        row['rule_satisfied']=allowed or row['quadruple_overlap']==row['triple_overlap']==0
        assert row['rule_satisfied'];pairs.append(row)
    emit(out/'overlap_audit.json',pairs);dict_table(out/'overlap_audit.csv',pairs);dict_table(out/'deletion_audit.csv',audit)
    high=next(r for r in pool_audit if r['n_bin']=='>20')
    dict_table(out/'high_bin_audit.csv',[dict(name=s['name'],pool=s['pool'],source_n_gt20_pool_triples=high[s['pool']],
        bin_gt20_facts=s['bin_gt20_facts'],original_n_gt20_facts=s['original_n_gt20_facts']) for s in results])
    counts=Counter(nbin(n) for n,_ in stats)
    dict_table(out/'available_bins.csv',[dict(n_bin=b,quadruples=counts[b],
        unique_triples=sum(nbin(len(ids)-1)==b for ids in gr.values()),
        available_triples=next(r['available_triples'] for r in pool_audit if r['n_bin']==b)) for b in N_BINS])
    emit(out/'manifest.json',dict(train_size=len(train),sets=results,calendar_unit='day',
        generation_order=[s['name'] for s in c['sets']],pool_settings=settings,pool_bins=pool_audit,
        pool_assignment_sha256=digest(out/'pool_triples.tsv'),
        rule='event: at most one fact per triple; pattern: all training occurrences; role pools disjoint; formal sets may overlap; calibration sets disjoint'))
    return results

def read_set(folder,name):
    import csv
    with (Path(folder)/(name+'.tsv')).open(encoding='utf-8') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    facts=np.asarray([[int(r[k]) for k in ('s','r','o','t')] for r in rows],dtype=np.int64).reshape(-1,4)
    ann=[(int(r['n']),r['Δ'] if r['Δ']=='inf' else int(r['Δ']),int(r['n_R']),r['Δ_R'] if r['Δ_R']=='inf' else int(r['Δ_R'])) for r in rows]
    return facts,ann

if __name__=='__main__':
    from common import config
    generate(config(),ROOT/'prepared')
