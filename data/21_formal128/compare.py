"""Compare the new, matched-seed experiment against the frozen 65-schedule panel.
Run at repository root with python data/21_formal128/compare.py.
"""
import csv, json, runpy, statistics, math
from pathlib import Path
from scipy.stats import spearmanr, wilcoxon

ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
U='1-1-1-1-1-1-1-1'
TASKS=['burgers_pde','mackey_glass']
def load(path):
    return json.loads(path.read_text())

def export(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def ranks(panel):
    assert len(set(panel.values()))==len(panel), 'Handle tied ranks explicitly'
    return {s:i+1 for i,s in enumerate(sorted(panel,key=panel.get))}

def rho(a,b):
    return float(spearmanr([a[s] for s in a],[b[s] for s in a]).statistic)

def stats(p):
    r=ranks(p)
    pairs=[(s,s[::-1]) for s in p if s[0]>s[-1] and s[::-1] in p]
    return dict(lower_than_uniform=sum(y<p[U] for y in p.values()),uniform_rank=r[U],
        uniform_mse=p[U],first=min(p,key=p.get),first_mse=min(p.values()),single_stage_rank=r['8'],
        larger_first_wins=sum(p[s]<p[t] for s,t in pairs),pairs=len(pairs),
        median_reverse_ratio=statistics.median(p[t]/p[s] for s,t in pairs))

def holm(x):
    order=sorted(x,key=x.get)
    z=0
    res={}
    for i,k in enumerate(order):
        z=max(z,min(1,x[k]*(len(x)-i)))
        res[k]=z
    return res

def read_new():
    rates=load(HERE/'rates.json')
    expected={(t,s) for t in TASKS for s in rates[t]}
    assert len(expected)==256
    if (HERE/'runs').exists():
        rows=[load(p) for p in sorted((HERE/'runs').glob('*.json'))]
    else:
        rows=load(HERE/'results.json')
    assert len(rows)==256 and {(r['task'],r['schedule']) for r in rows}==expected
    for r in rows:
        t,s=r['task'],r['schedule']
        assert r['lr']==rates[t][s] and r['seed_base']==22100 and r['epochs']==500
        assert (r['train_n'],r['test_n'])==((512,512) if t==TASKS[0] else (600,300))
        assert sum(map(int,s.split('-')))==8
        a=r['per_seed']
        assert len(a)==10 and all(math.isfinite(z) and z>=0 for z in a)
        for k,fn in [('mean',statistics.mean),('std',statistics.pstdev),('median',statistics.median)]:
            assert math.isclose(fn(a),r[k],rel_tol=1e-11)
    if (HERE/'runs').exists():
        (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    return {t:{r['schedule']:r for r in rows if r['task']==t} for t in TASKS}

def main():
    new=read_new()
    mod=runpy.run_path(str(ROOT/'scripts/14_cross_cell_regression.py'))
    d13=mod['D13']
    ids={'-'.join(map(str,v['parts'])):k for k,v in d13['e1_diag']['schedules'].items()}
    assert len(ids)==65
    old={};common={};full={};summary={};table=[];all_rows=[];reversals=[]
    for task in TASKS:
        d9=mod['D12']['part1_interior_lr_sweep']['tasks'][task]['schedules']
        d56=d13['e1_train']['tasks'][task]['schedules']
        od={s:{**d9,**d56}[k] for s,k in ids.items()}
        old[task]=p={s:r['test_500ep_10seeds']['mean'] for s,r in od.items()}
        full[task]=f={s:r['mean'] for s,r in new[task].items()}
        common[task]=q={s:f[s] for s in p}
        rp,rq,rf=map(ranks,[p,q,f])
        assert stats(p)['lower_than_uniform']==(64 if task==TASKS[0] else 47)
        summary[task]=dict(paper65=stats(p),new65=stats(q),new128=stats(f),old_new_rho=rho(p,q),
          lower_both=sum(q[s]<q[U] and p[s]<p[U] for s in p),
          lr_changed=sum(od[s]['val_selected_lr']!=new[task][s]['lr'] for s in p))
        for s in sorted(f,key=f.get):
            h=new[task][s]
            all_rows.append(dict(task=task,schedule=s,rank128=rf[s],selected_lr=h['lr'],mse=f[s],std=h['std'],median=h['median']))
        pv={s:float(wilcoxon(new[task][s]['per_seed'],new[task][U]['per_seed'],method='exact').pvalue)
            for s,k in ids.items() if k in d9 and s!=U}
        adj=holm(pv)
        for s in sorted(q,key=q.get):
            table.append(dict(task=task,schedule=s,paper_lr=od[s]['val_selected_lr'],new_lr=new[task][s]['lr'],
                paper_rank65=rp[s],new_rank65=rq[s],new_rank128=rf[s],paper_mean=p[s],new_mean=q[s],
                delta_pct=100*(q[s]/p[s]-1),paper_sd=od[s]['test_500ep_10seeds']['std'],new_sd=new[task][s]['std'],
                paper_better=int(p[s]<p[U]),new_better=int(q[s]<q[U]),new_holm_p_primary9=adj.get(s,'')))
        for s in sorted(f):
            if s[0]>s[-1]:
                rev=s[::-1]
                reversals.append(dict(task=task,larger_first=s,reverse=rev,paper_ratio=p[rev]/p[s] if s in p else '',
                                      new_ratio=f[rev]/f[s],in_common65=int(s in p)))
    for label,panel in [('paper65',old),('new65',common),('new128',full)]:
        a,b=panel.values()
        front=[s for s in sorted(a,key=a.get) if not any(a[j]<a[s] and b[j]<b[s] for j in a)]
        summary[label]=dict(task_spearman=rho(a,b),pareto=front)
        if label!='new128':
            tasks={t:{ids[s]:v for s,v in panel[t].items()} for t in TASKS}
            summary[label]['loso']={name:{m:mod['fit_and_eval_feature_set'](ts,list(ids.values()),*features)['strict_loso_R2']
                 for m,features in mod['FEATURE_SETS'].items()} for name,ts in [(t,{t:tasks[t]}) for t in TASKS]+[('pooled',tasks)]}
    export('comparison65.csv',table)
    export('ranking128.csv',all_rows)
    export('reversals.csv',reversals)
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    main()
