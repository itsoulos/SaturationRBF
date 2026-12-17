#!/usr/bin/env python3
import sys,pathlib,csv,statistics,time
root=pathlib.Path(sys.argv[1]);
while True:
 groups={}
 for f in root.glob('*.tsv'):
  for r in csv.DictReader(f.open(),delimiter='\t'):groups.setdefault(r['method'],[]).append(r)
 print('\033[2J\033[H',end='');print(root)
 for m,rs in sorted(groups.items()):
  k='test_accuracy' if 'test_accuracy' in rs[0] else 'test_mse';v=[float(r[k]) for r in rs];print(f'\033[36m{m:18}\033[0m n={len(v):4} {k}={statistics.mean(v):.5g} ± {statistics.stdev(v) if len(v)>1 else 0:.4g} dead={statistics.mean(float(r["dead_pct"]) for r in rs):.2f}%')
 time.sleep(3)
