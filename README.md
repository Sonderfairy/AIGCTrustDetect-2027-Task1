# Multilingual text detection with two encoder families

AIGCTrustDetect at COLING 2027 · Shared Task 1 · Phase 2

[Technical report](technical_report.pdf) · [Task and rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1)

The system independently classifies one document as human-written (0), LLM-generated (1) or LLM-refined (2). Five checkpoints of mmBERT-base and five of XLM-RoBERTa-large contribute equally within their families. Each family has weight 0.5. No language routing, label offsets, external retrieval or test-time fitting is used.

## Environment

Use Linux with Python 3.11 and an NVIDIA GPU supporting BF16. The original runs used an A800 with CUDA 12.8. Run commands from the repository root. Use a fresh output tree. The training stage runs ten fine-tunings sequentially and saves checkpoints locally.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
mkdir -p data/raw
```

Obtain the official unmodified [training file](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) and [Phase 2 file](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1) under the organizers' terms. Save them as `data/raw/train.json` and `data/raw/testp2.json`. No competition data, predictions or checkpoints are distributed here.

## Reproduce

```bash
python reproduce.py prepare
python reproduce.py fetch
python reproduce.py train
python reproduce.py predict
```

1. `prepare` verifies the training file, computes training-only artifact frequencies in `outputs/audit/audit_report.json`, produces `data/processed/flat.jsonl` and writes `splits/splits_v1.csv`. Expect 57,600 documents and 57,391 retained for fitting. The group split uses seed 42.
2. `fetch` downloads [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) and [XLM-RoBERTa-large](https://huggingface.co/FacebookAI/xlm-roberta-large) and checks their original weight digests. If upstream files change, use an earlier revision with matching weights and tokenizer files.
3. `train` runs three epochs for each fold and keeps the best validation checkpoint under `outputs/runs/<family>_clean_L512_f<fold>/best`. See `train_args.json` and `metrics.json` in each run. Original fine-tuned weights are not included. GPU kernels, base file revisions and tokenizer dependencies can cause differences on retraining.
4. `predict` checks the test file and requires all five completed folds per family. It uses each family's own tokenizer and exports `outputs/predictions/<family>/model_predictions_clean.jsonl`. The unmodified final merger writes `outputs/prediction.json` in official ID order. The original delivery used a copy with language metadata for logging. The wrapper passes the original file directly because only text enters the classifiers. The expected SHA-256 of the submitted prediction file is `e71a7f872857e78348c0b3075d06ceb03194ea89d118d5135fb6d4a6812090b7`.

With the original run directories, only the prediction stage is needed. With the two family outputs, replay the final merge alone as follows.

```bash
python code/make_submission.py --test data/raw/testp2.json \
  --preds outputs/predictions/mmbert-base/model_predictions_clean.jsonl \
  outputs/predictions/xlmr-large/model_predictions_clean.jsonl \
  --weights 0.5,0.5 --out outputs/prediction.json
```

## Optional development runs

After preparation and model download, `python reproduce.py validate` performs four additional training runs, holding out Arabic and Portuguese separately. For each language, use the two corresponding `outputs/lolo/<family>_<language>/val_predictions.jsonl` files, join on ID, retain rows with `keep=1`, average their three scores equally, then take the highest-scoring class and compute macro-F1 against `label`. The validation language was also used to select the epoch. These comparisons are exploratory and do not measure Phase 2 performance.

The release preserves the training, preprocessing, prediction and merging programs. The top-level wrapper reconstructs the run commands and requires ten completed runs before merging. The diagnostic formatting statistics are computed only on the training data. No explicit formatting rule changes a predicted class.
