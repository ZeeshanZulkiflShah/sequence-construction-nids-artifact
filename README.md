# Sequence construction for Transformer-based network intrusion detection

This repository accompanies *Beyond Model Scaling: Rethinking Sequence Construction for Transformer-Based Network Intrusion Detection*. The current scientific artifact is the IEEE Access R1 revision for manuscript Access-2026-56684.

## Start here

- [Final paper-to-artifact map: Figures 1–7, Tables 1–12, S1–S23](docs/IEEE_ACCESS_R1_SOURCE_MAP.md)
- [Reviewed 63-file revision overlay](revision_r1/README.md)
- [Exact scientific Supplementary Material](revision_r1/Supplementary_Material.pdf)
- [Implementation scope and available code](docs/IEEE_ACCESS_R1_IMPLEMENTATION.md)
- [Complete file index](manifest/artifact_manifest.csv)
- [Machine-readable final map](manifest/revision_r1_paper_source_map.csv)

Verify the aggregate evidence and complete release without training, inference or benchmark execution:

```bash
python revision_r1/verify_revision.py
python scripts/verification/verify_ieee_access_r1.py
python scripts/verification/verify_manifest_integrity.py
```

## Scientific scope

The native matched experiment scores common individual focal flows. The original shallow task uses pooled priority-window labels; the original pretrained task uses final-flow labels with a truncated window prefix. Chronological pretrained results score later target flows with complete focal records. Binary-transfer results retain their original source/target populations. Their metric denominators and targets must be read separately.

Table 12 explicitly uses **NF-ToN-IoT-v3** for the public-to-public CICIDS pair and **NF-UNSW-NB15-v3** for the separate MQCIDS-inclusive UNSW rows. Balanced MQCIDS source-training ties use benign class 0. Learned-model scores, average precision and transfer statistics are unchanged. Historical resource-benchmark precision and TF32 state are unrecorded; no end-to-end alert latency is claimed.

## Retained frozen artifact

The original [`arxiv-v1-artifact`](https://github.com/ZeeshanZulkiflShah/sequence-construction-nids-artifact/tree/arxiv-v1-artifact) remains frozen at commit `a81485152b2bd1353eccb8cec0c560680075f945`. Its [source map](manifest/arxiv_v1_paper_source_map.yaml) and [claim map](manifest/arxiv_v1_claim_to_file_map.csv) are retained separately from the revised numbering. Original structural/construction records, capacity/head/context studies, sanitized implementations and historical figures remain available. The new overlay supplements those records rather than overwriting them.

The release includes aggregate scientific evidence and reference implementation components. Private data, serialized windows, individual predictions, checkpoint weights, internal audits, correspondence and author-only workflow material are not included. Full-scale replay requires compatible external data/model assets; see [reproducibility](REPRODUCIBILITY.md), [data scope](DATA.md) and [metrics](METRICS.md).
