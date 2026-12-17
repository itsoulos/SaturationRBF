#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
exec python3 -u - "${1:?Usage: ./monitor_rbf.sh dataset}" "${OUTPUT:-results_rbf}" <<'PY'
import sys,time,csv,pathlib,statistics as s,math
root=pathlib.Path(sys.argv[2])/sys.argv[1]
G='\033[32m';Y='\033[33m';C='\033[36m';R='\033[0m'
while True:
 print('\033[2J\033[H',end='')
 print(C+f' SaturationRBF | {sys.argv[1]} | {time.strftime("%H:%M:%S")}'+R)
 try:
  task,data,folds,runs,h,b,methods,tune,gamma=(root/'config.txt').read_text().strip().split('|'); target=int(folds)*int(runs)
 except (OSError,ValueError):
  print('Waiting for configuration...');time.sleep(3);continue
 metric='test_accuracy' if task=='classification' else 'test_mse'
 all_done=True
 for norm in ('no','yes'):
  print(C+'\n'+('RAW' if norm=='no' else 'NORMALIZED')+R)
  print(f'{"Method":28} {"Runs":>9} {"Acc %" if task=="classification" else "MSE":>10} {"SD":>9} {"Dead%":>7} {"Rank":>6} {"Fevals":>7} {"sec":>7}')
  records=[]
  for m in methods.split(','):
   rows=[]
   for fold in range(1,int(folds)+1):
    f=root/norm/'local'/'mse'/f'{fold}_{m}.tsv'
    if not f.exists(): continue
    with f.open() as fp: batch=list(csv.DictReader(fp,delimiter='\t'))
    if len(batch)!=int(runs) or any(r.get('method')!=m for r in batch) or {r.get('seed') for r in batch}!={str(i) for i in range(1,int(runs)+1)}:
     print(Y+f'Invalid result: {f}'+R);continue
    rows.extend(batch)
   records.append((m,rows))
  all_done=all_done and all(len(rows)==target for m,rows in records)
  complete=[s.mean(float(r[metric]) for r in rows) for m,rows in records if len(rows)==target]
  best=(max(complete) if task=='classification' else min(complete)) if complete else None
  for m,rows in records:
   n=len(rows)
   if not n: print(f'{m:28} {0:4}/{target:<4}  --');continue
   avg=lambda k:s.mean(float(r[k]) for r in rows)
   v=avg(metric);sd=s.stdev(float(r[metric]) for r in rows) if n>1 else 0
   color=G if n==target else Y
   star=' *' if n==target and v==best else ''
   print(f'{color}{m:28} {n:4}/{target:<4} {v:10.4f} {sd:9.4f} {avg("dead_pct"):7.2f} {avg("effective_rank"):6.2f} {avg("fevals"):7.0f} {avg("seconds"):7.3f}{star}{R}')
  log=root/f'{norm}.log'
  if log.exists():
   lines=log.read_text(errors='replace').splitlines();print('Last: '+(lines[-1] if lines else 'tuning / running'))
 if all_done:
  print(G+'\nCOMPLETE: all RAW and NORMALIZED runs finished.'+R,flush=True)
  break
 print('\nGreen: complete | Yellow: partial | * best complete | Ctrl+C exits monitor only',flush=True)
 try: time.sleep(3)
 except KeyboardInterrupt: break
PY
