# Scene-text VQA residual adaptation

Code and data for **Task-Supervised Residual Feature Adaptation for Scene-Text Visual Question Answering under Image Corruptions**, by Jia Li.

## Browse the files

| Directory | Contents |
| --- | --- |
| [source](source/) | Original training, model, inference, restoration, and analysis code, with copyright notices |
| [manifests](manifests/) | Fixed case selections, original image IDs and hashes, and corruption assignments |
| [results](results/) | Saved model answers, per-case scores, statistics, and timing records |
| [training](training/) | Training targets and records for the matched controls |
| [protocols](protocols/) and [provenance](provenance/) | Experimental settings, external model revisions, and file hashes |
| [scoring](scoring/) | TextVQA scoring and answer-matching implementations |

Saved answers are grouped into one JSONL file per model in [results/predictions](results/predictions/). Each line contains the original file path and its JSON record. The [main results table](results/main_results.csv) lists the evaluation accuracy by benchmark and method. The [per-case score table](results/scores.csv) indexes predictions by condition and model. The original filenames in the table correspond to paths inside the release archive.

The benchmark images are available from [TextVQA](https://textvqa.org/download/), [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html), and [R-Bench](https://github.com/Q-Future/R-Bench).

## Download checkpoints and run the saved-answer audit

Download [JEI_Reproducibility.zip](https://github.com/npcliu/scene-text-vqa-residual-adaptation/releases/download/v1.0.0/JEI_Reproducibility.zip) for the adapter checkpoints and the original file layout used by the audit. Extract the archive and run these commands in the directory containing audit_scores.py.

    python -m pip install -r requirements-audit.txt
    python audit_scores.py

The audit uses the saved model answers for the 2,789 registered evaluation conditions and writes AUDIT_RESULT.json. The training and inference snapshots refer to paths from the original execution environment, which need to be configured for a new host. The recorded revisions and hashes identify the original external inputs.

For questions about the materials, contact Jia Li at lijiazmx@dlust.edu.cn.
