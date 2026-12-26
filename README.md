# Multilingual text detection with selective overrides

AIGCTrustDetect at COLING 2027 · Shared Task 1 · Phase 2

## Phase 2 release index

Select the version matching your technical report for its setup and reproduction instructions. Each link opens the exact revision for that release.

| Version | Source and instructions | Technical report | Final stage |
|---|---|---|---|
| V5 | [`phase2-v5`](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/44ec88f3126f4a411d9f7a14e98d312de9d8f95a) | [V5 PDF](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/blob/44ec88f3126f4a411d9f7a14e98d312de9d8f95a/technical_report.pdf) | `python reproduce.py merge-v5` |
| V4 | [`phase2-v4`](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/8849d86c0862aea4d46336ce12ab090b07b2a172) | [V4 PDF](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/blob/8849d86c0862aea4d46336ce12ab090b07b2a172/technical_report.pdf) | `python reproduce.py merge-v4` |
| V3 Plus | [`phase2-v3`](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/652df24246d0bfa5717725a43768ce9c5b7c73aa) | [V3 Plus PDF](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/blob/652df24246d0bfa5717725a43768ce9c5b7c73aa/technical_report.pdf) | `python reproduce.py merge-plus` |
| V2 | [`7fc8564`](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/7fc85644855c4eb94d54e4c802f3f78a5b4853d3) | [V2 PDF](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/blob/7fc85644855c4eb94d54e4c802f3f78a5b4853d3/technical_report.pdf) | `python reproduce.py merge` |
| V1 | [`c8c8b6a`](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/c8c8b6ab4d8df8c60825dd4faf10358a0b21fdad) | [V1 PDF](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/blob/c8c8b6ab4d8df8c60825dd4faf10358a0b21fdad/technical_report.pdf) | `python reproduce.py predict` |

## V2 on the main branch

[Task and rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1) · [Technical report](technical_report.pdf) · [Decision code](code/fusion_v2.py) · [Training evidence](code/audit_rules.py)

The system assigns one of three labels to each document. Label 0 means human-written, 1 means LLM-generated and 2 means human-written then refined by an LLM. We combine five mmBERT-base checkpoints and five XLM-RoBERTa-large checkpoints.

| Release | Decision rule | Report and code |
|---|---|---|
| V2 | Language-dependent fusion with restricted overrides | [PDF](technical_report.pdf) · [Run](reproduce.py) |
| V1 | Equal arithmetic mean | [Original PDF](v1/technical_report.pdf) · [Original code and instructions](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/c8c8b6ab4d8df8c60825dd4faf10358a0b21fdad) |

Expected SHA-256 digests of `prediction.json` from the original family scores

```text
V2  ebead91f6e373c6bb3e455b12a8f70513c8778925236e11cb7437c4889185a8a
V1  e71a7f872857e78348c0b3075d06ceb03194ea89d118d5135fb6d4a6812090b7
```

For the exact V1 workflow, check out commit `c8c8b6ab4d8df8c60825dd4faf10358a0b21fdad`. The two releases share the encoder runs. The current instructions reproduce V2. This repository contains no competition data, predictions or trained weights.

## Decision rule

1. Each family averages softmax probabilities over its five runs and the windows of this document. It exports three probabilities rounded to six decimals. Take the argmax of the equal arithmetic mean as the baseline. Preserve agreement. Break exact ties by the smaller class index.
2. Detect the language of the first 800 characters after basic normalization with Lingua restricted to Arabic, Chinese, English, French, German, Portuguese, Russian and Spanish. The encoders receive the separate clean view. IDs only align rows. No group voting, test statistics, retrieval or model adaptation enters prediction.
3. For Arabic, Chinese, English, French, German or Portuguese, propose the argmax of 0.75 times mmBERT plus 0.25 times XLM-R. Accept a change only for 1 to 2 or 2 to 0. Otherwise retain the baseline. Apply the rule once.
4. For Russian, Spanish or unrecognized input, select the largest class-wise product of the two probabilities after flooring each at 0.0000005. This gives the same label as the equal geometric mean. The covered-language permissions do not apply here.

## Reproduction

Use Linux, Python 3.11 and an NVIDIA GPU with BF16 support for training and encoder inference. The original runs used an A800 and CUDA 12.8. Start from a clean checkout and use a fresh output tree. Run commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
mkdir -p data/raw
python code/test_fusion_v2.py
```

Save the unmodified [training file](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) and [Phase 2 file](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1) under the organizers' terms as `data/raw/train.json` and `data/raw/testp2.json`. The wrapper checks the release digests.

```bash
python reproduce.py prepare
python reproduce.py fetch
python reproduce.py train
python reproduce.py audit
python reproduce.py predict
sha256sum outputs/prediction.json
```

- `prepare` writes formatting statistics to `outputs/audit/audit_report.json`, creates `data/processed/flat.jsonl` and writes `splits/splits_v1.csv`. Expect 57,600 texts with 57,391 retained. The five stratified group folds use seed 42.
- `fetch` downloads [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) and [XLM-RoBERTa-large](https://huggingface.co/FacebookAI/xlm-roberta-large) and verifies the base weight digests. If upstream files change, use a matching revision and tokenizer.
- `train` performs ten fine-tuning runs, three epochs each. Each folder `outputs/runs/<family>_clean_L512_f<fold>` contains the selected checkpoint under `best`, training settings, metrics and `val_predictions.jsonl`. Retraining may differ numerically due to GPU kernels or model and tokenizer versions.
- `audit` evaluates the direction rules on training predictions alone and writes `outputs/audit/rules.json`. It never changes the frozen inference rules. See the audit protocol below.
- `predict` requires five completed runs for each family. It uses their own tokenizers, writes the family JSONL files and runs the same merger as `merge`. The output is `outputs/prediction.json` in official ID order. With existing checkpoints, run this stage directly.

### Replay with existing family scores

V2 was generated from the original five-fold family score files. We used Python 3.12 on CPU. Only the Python standard library and `lingua-language-detector==2.1.1` are needed for this CPU step. Use the official Phase 2 input at the path above plus the following files from the encoder stage.

| File | Expected model_version |
|---|---|
| `outputs/predictions/mmbert-base/model_predictions_clean.jsonl` | `mmbert-base-5fold` |
| `outputs/predictions/xlmr-large/model_predictions_clean.jsonl` | `xlmr-large-5fold` |

Each JSONL row contains `id`, `probabilities` in label order, `predicted_label` and `model_version`. The merger rejects mismatched IDs, family versions and invalid probability triples. The legacy `make_submission.py` implements V1 arithmetic averaging only.

```bash
python -m pip install lingua-language-detector==2.1.1
python code/test_fusion_v2.py
python reproduce.py merge
sha256sum outputs/prediction.json
```

## Training-only audit

The merger audit retains `keep=1` rows and excludes a pre-existing reserve of 1,920 groups. The script reconstructs the subset from sorted source group IDs using Python's seeded shuffle (2027) and the largest remaining quota among 80%, 10%, 10%. It excludes the last role and verifies a digest of the included groups. This filter applies to the merger analysis only. The underlying encoders were trained on their respective fold complements.

For each held-out fold, count wins and losses for each proposed direction on the other four folds. A source group contributes at most one vote per direction, given by the sign of correct changes minus harmful changes. Ignore ties. Retain a direction when the upper binomial tail under equal odds is at most 0.05. This is an exploratory screen following prior comparisons. Each fold selected the same two directions. The audit reports both the re-estimated and frozen variants to expose any differences after retraining.

| Training comparison | Texts | Equal mean | Uniform 75/25 | Language rule | V2 |
|---|---:|---:|---:|---:|---:|
| Pooled out-of-fold | 51,649 | 0.975349 | 0.976634 | 0.976653 | 0.976962 |
| Arabic held out | 8,593 | 0.938120 | 0.920239 | 0.938655 | 0.938655 |
| Portuguese held out | 8,624 | 0.960238 | 0.956618 | 0.960705 | 0.960822 |

All values are development Macro-F1. The same data informed design and epoch selection. The two held-out languages are proxies for distribution shift and do not measure Russian or Spanish accuracy. No blind test scores are reported.

To reproduce the two language comparisons after the five-fold runs, use the following optional commands.

```bash
python reproduce.py validate
python reproduce.py audit-languages
```

These commands train four more models on language complements and write `outputs/audit/rules_languages.json`. The audit removes the held language from the covered set and excludes the target groups when screening permissions. The two language runs do not contribute checkpoints to Phase 2.
