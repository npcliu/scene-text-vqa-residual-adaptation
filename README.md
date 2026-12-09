# Task-supervised residual feature adaptation for scene-text visual question answering under image corruptions

This repository accompanies the Journal of Electronic Imaging manuscript by Jia Li. Download **JEI_Reproducibility.zip** from the repository's Releases page and extract it.

## Reproduce the reported scores

In the extracted directory containing the audit script, run:

    python -m pip install -r requirements-audit.txt
    python audit_scores.py

The CPU audit verifies the archived file hashes and rescores the saved model answers for the 2,789 registered evaluation conditions. It also recomputes the paired statistics, corruption-stratified comparisons, and latency summaries from the recorded outputs. It writes AUDIT_RESULT.json. The audit uses no GPU or model inference.

## Code and assets

- **source/** contains the training, inference, restoration, and analysis source snapshots, including the original copyright notices.
- **manifests/** contains the fixed training and evaluation case selections, image identifiers and hashes, and the corruption assignments.
- **weights/** contains the shared visual adapter, the three proposed modules for seeds 42, 43, and 44, and the trained experimental controls.
- **protocols/** and **provenance/** record the training and evaluation settings, external model revisions, and asset hashes.

The original benchmark images can be obtained from [TextVQA](https://textvqa.org/download/), [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html), and [R-Bench](https://github.com/Q-Future/R-Bench). Consult the archive's README and provenance files to locate the original model releases and match their revisions. The training and inference snapshots refer to paths from the original execution environment, which need to be configured for a new host.

For questions about access or the materials, contact Jia Li at lijiazmx@dlust.edu.cn.
