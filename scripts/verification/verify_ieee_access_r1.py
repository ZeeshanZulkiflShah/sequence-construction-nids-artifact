#!/usr/bin/env python3
"""Read-only standard-library release checks; never run scientific experiments."""
from pathlib import Path, PurePosixPath
import csv
import hashlib
import io
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def main():
    failures = []
    proc = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=ROOT, capture_output=True, text=True, check=True)
    files = sorted(set(p for p in proc.stdout.splitlines() if (ROOT / p).is_file()))
    overlay = sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'revision_r1').rglob('*') if p.is_file())
    if len(overlay) != 63 or not set(overlay).issubset(files):
        failures.append('Overlay must contain exactly 63 tracked/trackable files')
    manifest = ROOT / 'revision_r1/SHA256SUMS.txt'
    named = []
    for line in manifest.read_text().splitlines():
        sha, name = line.split('  ', 1)
        if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
            failures.append('Unsafe overlay manifest path')
            continue
        p = ROOT / 'revision_r1' / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            failures.append('Overlay hash mismatch: ' + name)
        named.append('revision_r1/' + name)
    if set(named) != set(overlay) - {'revision_r1/SHA256SUMS.txt'}:
        failures.append('Overlay manifest scope mismatch')
    supplied = subprocess.run([sys.executable, 'verify_revision.py'], cwd=ROOT / 'revision_r1', capture_output=True, text=True)
    if supplied.returncode:
        failures.append('Supplied numerical verifier failed')
    mapping = rows(ROOT / 'manifest/revision_r1_paper_source_map.csv')
    expected = {f'Figure {n}' for n in range(1, 8)} | {f'Table {n}' for n in range(1, 13)} | {f'Table S{n}' for n in range(1, 24)}
    if {m['paper_item'] for m in mapping} != expected or len(mapping) != 42:
        failures.append('Final paper map coverage mismatch')
    for row in mapping:
        for rel in row['artifact_paths'].split(';'):
            path = ROOT / rel.split('#')[0]
            if not path.exists() or str(path.relative_to(ROOT)) not in files:
                failures.append('Missing mapped artifact: ' + rel)
    for doc in ['README.md', 'CHECKS.md', 'REPRODUCIBILITY.md', 'docs/IEEE_ACCESS_R1_SOURCE_MAP.md', 'docs/IEEE_ACCESS_R1_IMPLEMENTATION.md']:
        p = ROOT / doc
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', p.read_text()):
            if re.match(r'https?://', target):
                continue
            q = (p.parent / target.split('#')[0]).resolve()
            if ROOT.resolve() not in [q, *q.parents] or not q.exists():
                failures.append('Unresolved documentation link: ' + doc + ' -> ' + target)
    transfer = rows(ROOT / 'revision_r1/data/transfer_majority_summary.csv')
    identities = {r['row']: (r['actual_source_dataset'], r['actual_target_dataset']) for r in transfer}
    if identities.get('1') != ('NF-CICIDS2018-v3', 'NF-ToN-IoT-v3') or identities.get('4') != ('NF-ToN-IoT-v3', 'NF-CICIDS2018-v3'):
        failures.append('Incorrect ToN-IoT identity for public pair')
    for r in transfer:
        benign, attack = int(r['source_train_benign']), int(r['source_train_attack'])
        if benign == attack and (r['reference_class'] != 'benign' or 'tie' not in r['reference_rule']):
            failures.append('Balanced source must retain deterministic benign tie rule')
    banned_suffixes = {'.pcap', '.pcapng', '.parquet', '.npy', '.npz', '.pt', '.pth', '.ckpt', '.safetensors', '.bin', '.zip', '.gz', '.log'}
    private_patterns = [re.escape('/data/' + 'zeeshan'), re.escape('/home/' + 'zeeshan'), r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY', r'gh[pousr]_[A-Za-z0-9]{25,}', r'github_pat_[A-Za-z0-9_]{25,}', r'AKIA[0-9A-Z]{16}']
    for rel in files:
        p = ROOT / rel
        if p.is_symlink() or p.suffix.lower() in banned_suffixes:
            failures.append('Excluded artifact type: ' + rel)
        if p.suffix.lower() in {'.md', '.csv', '.json', '.yaml', '.yml', '.txt', '.tex', '.py'}:
            text = p.read_text()
            if any(re.search(pattern, text) for pattern in private_patterns):
                failures.append('Private-path/credential pattern: ' + rel)
        if p.suffix == '.py':
            try:
                compile(p.read_text(), rel, 'exec')
            except SyntaxError:
                failures.append('Python syntax failure: ' + rel)
    result = {'status': 'PASS' if not failures else 'FAIL', 'file_count': len(files), 'overlay_file_count': len(overlay),
              'paper_map_rows': len(mapping), 'figures': 7, 'tables': 12, 'supplementary_tables': 23,
              'supplied_numerical_verifier': supplied.stdout.strip(), 'transfer_identity_and_tie_checks': 'PASS' if not failures else 'see failures',
              'privacy_and_excluded_file_checks': 'PASS' if not failures else 'see failures',
              'python_checks': 'syntax only; no scientific module imported or executed',
              'qualifications': ['Figure 2 uses the reviewed supplied PDF; no separate numeric source CSV was supplied.',
                                 'Historical H100 precision and TF32 are unrecorded.',
                                 'Full replay requires external data/model assets and private orchestration; scientific components and aggregates are included.'],
              'failures': failures}
    print(json.dumps(result, indent=2))
    return 0 if not failures else 1

if __name__ == '__main__':
    raise SystemExit(main())
