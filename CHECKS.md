# Release checks

The current paper has Figures 1–7, Tables 1–12 and Supplementary Tables S1–S23. The final mapping is `manifest/revision_r1_paper_source_map.csv`; earlier numbering remains in the archived arXiv maps and tag.

Run only the read-only verifiers to check this release:

```bash
python revision_r1/verify_revision.py
python scripts/verification/verify_ieee_access_r1.py
python scripts/verification/verify_manifest_integrity.py
```

`revision_r1/SHA256SUMS.txt` is the author's unchanged overlay manifest. `manifest/artifact_manifest.csv` indexes every intended tracked file. Its own size/hash fields and those of `manifest/checksums_sha256.txt` are blank to avoid recursive hashing. The global checksum file hashes every tracked file except itself, including the artifact manifest. The existing integrity verifier enforces that policy.

Release verification checks links, exact overlay bytes, numerical summaries, task/source/tie qualifications and privacy exclusions. It does not execute experiments, train models, score predictions, regenerate figures or benchmark hardware. Historical verification reports under `outputs/` remain frozen records of the earlier artifact; current verification results are under `verification/reports/ieee_access_r1_verification.json`.
