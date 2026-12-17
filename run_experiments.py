#!/usr/bin/env python3
import argparse, csv, io, pathlib, subprocess, itertools, random, statistics
p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('--data-dir',required=True);p.add_argument('--task',choices=['classification','regression'],required=True);p.add_argument('--folds',type=int,default=10);p.add_argument('--runs',type=int,default=10);p.add_argument('--hidden',type=int,default=10);p.add_argument('--budget',type=int,default=3000);p.add_argument('--normalize',choices=['yes','no'],default='yes');p.add_argument('--width',choices=['global','local'],default='local');p.add_argument('--loss',default='mse');p.add_argument('--output',default='results');p.add_argument('--tune',action='store_true');p.add_argument('--methods',default='standard,l2,width_reg,dsp_rbf,dsp_broad,dsp_dual,dsp_dual_l2,dsp_soft,dsp_soft_l2,aar,aar_broad,aar_dual,aar_soft,diversity,diversity_l2,dsp_diversity_l2,dsp_soft_diversity_l2');p.add_argument('--diversity-gamma',type=float,default=.01);p.add_argument('--diversity-epsilon',type=float,default=1e-8);a=p.parse_args();root=pathlib.Path(a.data_dir);out=pathlib.Path(a.output)/a.dataset/a.normalize/a.width/a.loss;out.mkdir(parents=True,exist_ok=True)
def run(tr,te,m,seed,runs,lam,alpha):
 cmd=['./saturation_rbf',str(tr),str(te),a.task,str(runs),str(a.hidden),str(a.budget),str(lam),'5','--normalize',a.normalize,'--rbf-width',a.width,'--penalty',m,'--loss',a.loss,'--l2-alpha',str(alpha),'--aar-alpha',str(alpha),'--diversity-gamma',str(a.diversity_gamma),'--diversity-epsilon',str(a.diversity_epsilon),'--seed-start',str(seed),'--gradient-check','no'];return list(csv.DictReader(io.StringIO(subprocess.check_output(cmd,text=True)),delimiter='\t'))
def split(src,fold):
 lines=src.read_text().split();d,n=map(int,lines[:2]);rows=[lines[2+i*(d+1):2+(i+1)*(d+1)] for i in range(n)];rng=random.Random(9000+fold);groups={}
 for row in rows:groups.setdefault(row[-1] if a.task=='classification' else 'all',[]).append(row)
 train=[];val=[]
 for g in groups.values():
  rng.shuffle(g);k=min(len(g)-1,max(1,round(.2*len(g))));val+=g[:k];train+=g[k:]
 if not val:raise ValueError('Empty validation split')
 paths=[out/f'fold{fold}.{x}' for x in ('inner','validation')]
 for path,rr in zip(paths,[train,val]):path.write_text(f'{d} {len(rr)}\n'+'\n'.join(' '.join(r) for r in rr)+'\n')
 return paths
for fold in range(1,a.folds+1):
 tr=root/f'{a.dataset}_{fold}.train';te=root/f'{a.dataset}_{fold}.test'
 for m in a.methods.split(','):
  dest=out/f'{fold}_{m}.tsv'
  if dest.exists():continue
  lam,alpha=.01,.0001
  if a.tune and m!='standard':
   it,iv=split(tr,fold);grid=itertools.product([.001,.01,.1] if m.startswith('dsp') or m in ('aar_broad','aar_dual','aar_soft') else [.01],[1e-5,1e-4,1e-3] if m.startswith('aar') or m in ('l2','width_reg','dsp_dual_l2','dsp_soft_l2','diversity_l2','dsp_diversity_l2','dsp_soft_diversity_l2') else [.0001]);scores=[]
   for l,b in grid:
    rows=run(it,iv,m,10001,3,l,b);score=statistics.mean(float(r['macro_f1' if a.task=='classification' else 'test_mse']) for r in rows);scores.append((-score if a.task=='classification' else score,l,b))
   _,lam,alpha=min(scores)
  rows=run(tr,te,m,1,a.runs,lam,alpha)
  for r in rows:r.update(fold=fold,lambda_dead=lam,l2_alpha=alpha)
  tmp=dest.with_suffix('.tmp');f=tmp.open('w');w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows);f.close();tmp.replace(dest);print(f'{fold}/{a.folds} {m}',flush=True)
