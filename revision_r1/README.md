# IEEE Access revision — aggregate artifact overlay

This staged release supports the 15 December 2026 revision of *Beyond Model Scaling: Rethinking Sequence Construction for Transformer-Based Network Intrusion Detection*. It supplements the original archived artifact; it does not replace or relabel historical runs. The repository must retain the original `arxiv-v1-artifact` tag.

The folder contains the exact scientific Supplementary Material, final figure PDFs, publication table extracts and aggregate evidence for the additional experiments. `data/evidence_index.csv` identifies the source archive members and their hashes. The aggregate files retain their distinct populations and target definitions. Native focal-flow, pooled priority-window, final-flow prefix and chronological target-flow tasks are not interchangeable. Original pretrained source results are stratifications of the pooled test set.

Table 12 uses the actual NF-ToN-IoT-v3/CICIDS transfer pair; the other public benchmark in MQCIDS comparisons is NF-UNSW-NB15-v3. The majority reference is computed from source-training counts and the corresponding target-test counts. Balanced MQCIDS training ties select benign (class 0). This is a deterministic reporting convention. The original model results are unchanged.

The H100 benchmark excludes loading, tokenization and explicit host-to-device transfers from the batch timer. Runtime precision/TF32 state was not recorded. Older inference timings were collected under model-specific protocols. No end-to-end alert latency is claimed.

Run `python verify_revision.py` to check the supplied six transfer references, original pooled AP/F1 means and sample SDs, source supports and recorded file hashes. The overlay contains aggregate results, not the full private datasets or pretrained checkpoint weights. Existing sanitized implementation and reproduction utilities in the repository should remain available; the release maintainer must update their paper-to-artifact mapping to the final table/figure numbering.
