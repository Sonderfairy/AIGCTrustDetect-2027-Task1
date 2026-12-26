# V3 Plus · Multilingual text detection with selective review

AIGCTrustDetect at COLING 2027 · Shared Task 1 · Phase 2 · branch `phase2-v3`

[Technical report](technical_report.pdf) · [Task rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#rules) · [V2 release](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/7fc85644855c4eb94d54e4c802f3f78a5b4853d3) · [V1 release](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/c8c8b6ab4d8df8c60825dd4faf10358a0b21fdad)

This branch reproduces V3 Plus. The earlier V2 submission has a separate report under [v2](v2/technical_report.pdf). No official examples, prediction files or encoder checkpoints are distributed. All decision parameters are frozen before inference. Labels 0, 1 and 2 denote human writing, LLM generation and LLM refinement of human writing.

```bash
git clone -b phase2-v3 https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1.git
cd AIGCTrustDetect-2027-Task1
```

## Output selection

| Stage | Output | Method |
|---|---|---|
| `predict` or `merge` | `outputs/prediction.json` | Window review with V2 fallback |
| **`merge-plus`** | **`outputs/plus/prediction.json`** | **Window review and transfer review** |

Run **merge-plus** for the V3 Plus archive. It reads the family scores directly. The previous stage's labels are never inputs. The expected SHA-256 for the V3 Plus file from the original family scores is

```text
e9af714cf2797cea461608133245a821457265e1187e76c4b2fc652d01c234c6
```

## Reproduction from the official data

Use Linux, Python 3.11 and a BF16-capable GPU. Original encoder training used an NVIDIA A800 with CUDA 12.8. Commands assume a fresh output directory and the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
mkdir -p data/raw
python code/test_fusion_v2.py
python code/test_review.py
```

Save the original [training data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) as `data/raw/train.json` and the official [Phase 2 data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1) as `data/raw/testp2.json` under the organizers' terms.

```bash
python reproduce.py prepare
python reproduce.py fetch
python reproduce.py train
python reproduce.py predict
python reproduce.py merge-plus
sha256sum outputs/plus/prediction.json
```

The wrapper checks data and base model digests. It downloads [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) and [XLM-RoBERTa-large](https://huggingface.co/FacebookAI/xlm-roberta-large). Use matching upstream revisions if weights or tokenizers change. Training produces ten fine-tuned checkpoints in `outputs/runs/<family>_clean_L512_f<fold>/best`. With those checkpoints available, start at predict. Fresh training may yield numerical differences due to random initialization, GPU kernels, tokenizers and model versions.

## CPU replay with existing family outputs

We ran the final merge on CPU with Python 3.12.7, Lingua 2.1.1 and zlib 1.3.1. Use the original test file and these outputs of predict, under `outputs/predictions/`.

- `mmbert-base/model_predictions_clean.jsonl` and `xlmr-large/model_predictions_clean.jsonl` contain three class probabilities in label order, the family decision, the official ID and the model version. The expected versions are `mmbert-base-5fold` and `xlmr-large-5fold`.
- `mmbert-base/windows_clean.jsonl` and `mmbert-base/windows_basic.jsonl` contain the document and per-window probabilities and five-run details. Basic uses the same checkpoints with the version suffix `_basic-input`.

```bash
python -m pip install lingua-language-detector==2.1.1
python reproduce.py merge-plus
sha256sum outputs/plus/prediction.json
```

## What can change a label

1. [V2](code/fusion_v2.py) preserves agreement. On disagreement a single-document language tag selects the branch. For Arabic, Chinese, English, French, German and Portuguese, a proposal from 75% mmBERT and 25% XLM-R may replace an equal arithmetic baseline only from 1 to 2 or 2 to 0. Other tags use an equal geometric mean with a probability floor of 0.0000005. Exact ties select the lower index.
2. [Window review](code/window_review.py) applies only to the six covered languages. Preserve V2 label 1 and agreements with both scores at least 0.90. A regularized binary calibration on the clean family scores and the two mmBERT views can revise 0 or 2 only if the absolute log odds exceed log(2). The basic view is correlated evidence from the same encoder.
3. [Transfer review](code/transfer_review.py) applies only for Russian and Spanish. Require that the two family winners are exactly 0 and 2 in either order, with a V2 decision in that pair. Require both absolute log odds above log(2) and a [style contribution](code/style.py) with matching sign. Unknown language tags keep V2.

Each branch uses a single document. IDs only join rows. There is no score normalization across test documents, group reconstruction or test-time fitting.

## Training evidence and parameter reconstruction

After training, run these optional checks. Validation trains four extra models for the transfer audit. None of these stages edits deployed parameters.

```bash
python reproduce.py audit
python reproduce.py oof
python reproduce.py audit-review
python reproduce.py validate
python reproduce.py audit-languages
python reproduce.py audit-transfer
```

- `prepare` produces `outputs/audit/audit_report.json` with training formatting statistics, the flattened training data and `splits/splits_v1.csv`. Five stratified group folds use seed 42. The filter retains 57,391 of 57,600 texts.
- [V2 audit](code/audit_rules.py) writes `rules.json` and `rules_languages.json` under `outputs/audit/`. For each target fold, the other four folds supply one vote per source group and proposed direction. Ignore ties. Retain directions with a one-sided binomial tail of at most 0.05 under equal odds. The audit excludes an existing reserve of 1,920 groups from merger studies using a seeded shuffle (2027), largest remaining 80/10/10 quota and an included-group digest. This filter applies only to the merger analysis.
- [V3 audit](code/audit_review.py) writes `review.json` and `review_transfer.json` in the same directory. It reconstructs standardization, coefficients, class metrics and correction counts using training records only. Compare the maximum differences with the embedded [window](code/calibration.json) and [transfer](code/transfer.json) parameters. The data used for the calculations are described in the report.
- The window study uses one held-out checkpoint per family per document. Transfer checks use held-language models. Deployment uses five checkpoints per family. The studies are exploratory and their gains cannot be added together or interpreted as a Phase 2 score.

| Development comparison | Documents | Baseline Macro-F1 | Candidate Macro-F1 |
|---|---:|---:|---:|
| Window review on folds 0 to 3, cross-fitted | 41,287 | 0.976601 | 0.978155 |
| Window review on fold 4 after freezing | 10,362 | 0.978401 | 0.979662 |
| Transfer review fitted on Portuguese, evaluated on Arabic | 8,593 | 0.938655 | 0.940345 |
| Transfer review fitted on Arabic, evaluated on Portuguese | 8,624 | 0.960705 | 0.962687 |
| Simulated fallback on four covered languages | 34,429 | 0.973486 | 0.973483 |

The last line compares a geometric baseline with the transfer rule on German, English, French and Chinese. The encoders had seen those languages. The rule corrected 36 decisions and damaged 36. We have no labeled Russian or Spanish evaluation. On the Arabic and Portuguese studies only the transfer step was tested. Language mismatches keep V2.
