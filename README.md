# V4 · Multilingual text detection with selective review

AIGCTrustDetect at COLING 2027 · Shared Task 1 · Phase 2 · branch `phase2-v4`

[Technical report](technical_report.pdf) · [Task rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#rules) · [V3 Plus](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/phase2-v3) · [V2 release](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/7fc85644855c4eb94d54e4c802f3f78a5b4853d3) · [V1 release](https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1/tree/c8c8b6ab4d8df8c60825dd4faf10358a0b21fdad)

This branch reproduces V4. The earlier V2 submission has a separate report under [v2](v2/technical_report.pdf). No official examples, prediction files or encoder checkpoints are distributed. All decision parameters are frozen before inference. Labels 0, 1 and 2 denote human writing, LLM generation and LLM refinement of human writing.

```bash
git clone -b phase2-v4 https://github.com/Sonderfairy/AIGCTrustDetect-2027-Task1.git
cd AIGCTrustDetect-2027-Task1
```

## Output selection

| Stage | Output | Method |
|---|---|---|
| `predict` or `merge` | `outputs/prediction.json` | Window review with V2 fallback |
| `merge-plus` | `outputs/plus/prediction.json` | V3 Plus with transfer review |
| **`merge-v4`** | **`outputs/v4/prediction.json`** | **V3 Plus with two targeted checks** |

Run **merge-v4** for the V4 archive. It reads the family scores directly. The previous stage's labels are never inputs. The expected SHA-256 for the V4 file from the original family scores is

```text
f86da174d71af31fe5525a9f79375af992f85c8681e760028d7d83b11ec12054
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
python code/test_risk.py
```

Save the original [training data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) as `data/raw/train.json` and the official [Phase 2 data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1) as `data/raw/testp2.json` under the organizers' terms.

```bash
python reproduce.py prepare
python reproduce.py fetch
python reproduce.py train
python reproduce.py predict
python reproduce.py merge-v4
sha256sum outputs/v4/prediction.json
```

The wrapper checks data and base model digests. It downloads [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) and [XLM-RoBERTa-large](https://huggingface.co/FacebookAI/xlm-roberta-large). Use matching upstream revisions if weights or tokenizers change. Training produces ten fine-tuned checkpoints in `outputs/runs/<family>_clean_L512_f<fold>/best`. With those checkpoints available, start at predict. Fresh training may yield numerical differences due to random initialization, GPU kernels, tokenizers and model versions.

## CPU replay with existing family outputs

We ran the final merge on CPU with Python 3.12.7, Lingua 2.1.1 and zlib 1.3.1. Use the original test file and these outputs of predict, under `outputs/predictions/`.

- `mmbert-base/model_predictions_clean.jsonl` and `xlmr-large/model_predictions_clean.jsonl` contain three class probabilities in label order, the family decision, the official ID and the model version. The expected versions are `mmbert-base-5fold` and `xlmr-large-5fold`.
- `mmbert-base/windows_clean.jsonl` and `mmbert-base/windows_basic.jsonl` contain the document and per-window probabilities and five-run details. Basic uses the same checkpoints with the version suffix `_basic-input`.

```bash
python -m pip install lingua-language-detector==2.1.1
python reproduce.py merge-v4
sha256sum outputs/v4/prediction.json
```

## What can change a label

1. [V2](code/fusion_v2.py) preserves agreement. On disagreement a single-document language tag selects the branch. For Arabic, Chinese, English, French, German and Portuguese, a proposal from 75% mmBERT and 25% XLM-R may replace an equal arithmetic baseline only from 1 to 2 or 2 to 0. Other tags use an equal geometric mean with a probability floor of 0.0000005. Exact ties select the lower index.
2. [Window review](code/window_review.py) applies only to the six covered languages. Preserve V2 label 1 and agreements with both scores at least 0.90. A regularized binary calibration on the clean family scores and the two mmBERT views can revise 0 or 2 only if the absolute log odds exceed log(2). The basic view is correlated evidence from the same encoder.
3. [Transfer review](code/transfer_review.py) applies only for Russian and Spanish. Require that the two family winners are exactly 0 and 2 in either order, with a V2 decision in that pair. Require both absolute log odds above log(2) and a [style contribution](code/style.py) with matching sign. Unknown language tags keep V2.

4. [V4](code/risk_review.py) adds two exclusive checks for the six covered languages. If V2 predicted 0 and V3 changed it to 2, center the six basic-view features at their training means. Require a positive residual logit to keep 2. When V2 and V3 both predicted 1, change to 2 only if the basic mmBERT score for 2 exceeds 0.50 and the [1 versus 2 review](code/refined.json) has a positive logit. This review uses six log contrasts from three scores and the first twelve style features. The two conditions share evidence. An uncalibrated input score above 0.50 does not imply a known probability of correction.

Each branch uses a single document. IDs only join rows. There is no score normalization across test documents, group reconstruction or test-time fitting.

## Training evidence and parameter reconstruction

After training, run these optional checks. Validation trains four extra models for the transfer audit. None of these stages edits deployed parameters.

```bash
python reproduce.py audit
python reproduce.py oof
python reproduce.py audit-review
python reproduce.py audit-v4
python reproduce.py validate
python reproduce.py audit-languages
python reproduce.py audit-transfer
```

- `prepare` produces `outputs/audit/audit_report.json` with training formatting statistics, the flattened training data and `splits/splits_v1.csv`. Five stratified group folds use seed 42. The filter retains 57,391 of 57,600 texts.
- [V2 audit](code/audit_rules.py) writes `rules.json` and `rules_languages.json` under `outputs/audit/`. For each target fold, the other four folds supply one vote per source group and proposed direction. Ignore ties. Retain directions with a one-sided binomial tail of at most 0.05 under equal odds. The audit excludes an existing reserve of 1,920 groups from merger studies using a seeded shuffle (2027), largest remaining 80/10/10 quota and an included-group digest. This filter applies only to the merger analysis.
- [V3 audit](code/audit_review.py) writes `review.json` and `review_transfer.json` in the same directory. It reconstructs standardization, coefficients, class metrics and correction counts using training records only. Compare the maximum differences with the embedded [window](code/calibration.json) and [transfer](code/transfer.json) parameters. The data used for the calculations are described in the report.
- [V4 audit](code/audit_v4.py) uses the same splits, data and window scores as the V3 audit. The output `outputs/audit/review_v4.json` gives paired changes, class scores, accuracy and parameter discrepancies. The review for 1 versus 2 excludes class 0. Both covered-language reviews fit on folds 0 through 3 for deployment, holding out the target fold for cross-fitting. We had seen fold 4 in previous studies. No test files are needed by this audit.
- The window study uses one held-out checkpoint per family per document. Transfer checks use held-language models. Deployment uses five checkpoints per family. The studies are exploratory and their gains cannot be added together or interpreted as a Phase 2 score.

| Development comparison | Documents | Baseline Macro-F1 | Candidate Macro-F1 |
|---|---:|---:|---:|
| V3 Plus vs V4, folds 0 to 3 | 41,287 | 0.978155 | 0.978722 |
| V3 Plus vs V4, fold 4 revisited | 10,362 | 0.979662 | 0.980445 |
| V3 Plus vs V4, all five development folds | 51,649 | 0.978457 | 0.979068 |
| Window review on folds 0 to 3, cross-fitted | 41,287 | 0.976601 | 0.978155 |
| Window review on fold 4 after freezing | 10,362 | 0.978401 | 0.979662 |
| Transfer review fitted on Portuguese, evaluated on Arabic | 8,593 | 0.938655 | 0.940345 |
| Transfer review fitted on Arabic, evaluated on Portuguese | 8,624 | 0.960705 | 0.962687 |
| Simulated fallback on four covered languages | 34,429 | 0.973486 | 0.973483 |

The last line compares a geometric baseline with the transfer rule on German, English, French and Chinese. The encoders had seen those languages. The rule corrected 36 decisions and damaged 36. We have no labeled Russian or Spanish evaluation. On the Arabic and Portuguese studies only the transfer step was tested. Language mismatches keep V2.

## Error accounting

On the five development folds V4 changed 40 V3 Plus decisions. It fixed 35, broke four and left one incorrect. With V2 as a common reference, V3 Plus fixed 103 and broke 26, while V4 fixed 128 and broke 20. The alternatives were explored on related development data. These are descriptive results.

We follow [Xie et al. at ACL 2021](https://aclanthology.org/2021.acl-long.515/) in counting negative flips. The option to retain the original decision draws on [selective classification](https://proceedings.mlr.press/v97/franc19a.html). We make no formal risk guarantee under language shift.
