from pathlib import Path
import csv, hashlib, math, statistics
from collections import defaultdict
p=Path(__file__).resolve().parent
def rows(name):
    with (p/'data'/name).open(newline='') as f: return list(csv.DictReader(f))
def check(a,b): assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12),(a,b)
tr=rows('transfer_majority_summary.csv'); assert len(tr)==6
for r in tr:
    b,a=int(r['source_train_benign']),int(r['source_train_attack'])
    c='benign' if b>=a else 'attack'; assert r['reference_class']==c
    n=int(r['target_test_benign']); m=int(r['target_test_attack']); k=n if c=='benign' else m
    check(k/(n+m+k),r['majority_macro_f1'])
    check(m/(n+m+m),r['constant_attack_macro_f1'])
seed=rows('transfer_per_seed_scores.csv'); assert len(seed)==36
for r in tr:
    for view in ['sliding','session']:
        vals=[float(x['target_test_macro_f1']) for x in seed if x['table12_row']==r['row'] and x['view']==view]
        assert len(vals)==3
        check(statistics.mean(vals),r[view+'_mean']);check(statistics.stdev(vals),r[view+'_sample_sd'])
run=rows('original_pretrained_per_run_pooled_and_source_metrics.csv'); summary=rows('original_pretrained_seed_mean_sample_sd.csv')
for s in summary:
    v=[float(r[s['metric']]) for r in run if r['model']==s['model'] and r['source']==s['source']]; assert len(v)==3
    check(statistics.mean(v),s['mean']);check(statistics.stdev(v),s['sample_SD_ddof1'])
for s in ['modernbert','qwen']:
    r=[r for r in run if r['model']==s and r['source']=='pooled'];assert len(r)==3 and all(int(x['rows'])==86932 for x in r)
for line in (p/'SHA256SUMS.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
print('PASS: six transfer references, all pretrained run aggregates and file checksums.')
