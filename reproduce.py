"""Rebuild the Phase 2 system from the repository root. Run one stage at a time."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent / "code"
sys.path.insert(0, str(CODE))
TRAIN = Path("data/raw/train.json")
TEST = Path("data/raw/testp2.json")
TEST_SHA = "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139"
CONFIG = {
    "mmbert-base": ("jhu-clsp/mmBERT-base", "3e-5", "0.06", "pytorch_model.bin",
                    "8ea64ec1ea4eb8fca0fc14b69a2ae571de6bfbc25fd214bb932dd4aba6a3a04e"),
    "xlmr-large": ("FacebookAI/xlm-roberta-large", "1e-5", "0.1", "model.safetensors",
                   "2dfa19f172412917cab174da04b46e2134811b723666965fd0aabd97caa6e23b"),
}


def verify(path, digest):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Unexpected file version: {path}")


def call(script, *args):
    subprocess.run([sys.executable, str(CODE / (script + ".py")), *map(str, args)], check=True)


def folder(family, fold):
    return Path("outputs/runs") / f"{family}_clean_L512_f{fold}"


def prepare():
    verify(TRAIN, "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b")
    call("data_audit")
    call("make_splits")


def fetch():
    from huggingface_hub import snapshot_download
    for repo, _, _, weights, digest in CONFIG.values():
        dest = Path("models") / repo.split("/")[-1]
        files = ["config.json", "tokenizer.json", "tokenizer_config.json", weights]
        files.append("special_tokens_map.json" if weights.endswith(".bin") else "sentencepiece.bpe.model")
        snapshot_download(repo, local_dir=str(dest), allow_patterns=files)
        for filename in files:
            if not (dest / filename).is_file():
                raise FileNotFoundError(dest / filename)
        verify(dest / weights, digest)


def train(lolo=False):
    for family, (repo, lr, warmup, weights, digest) in CONFIG.items():
        model = Path("models") / repo.split("/")[-1]
        verify(model / weights, digest)
        for split in (("ar","pt") if lolo else range(5)):
            path = Path("outputs/lolo") / f"{family}_{split}" if lolo else folder(family, split)
            args = ["--holdout_lang", split, "--save_model", 0] if lolo else ["--fold", split]
            if path.exists():
                raise FileExistsError(f"Use a clean output directory: {path}")
            call("train_cls", "--model", model, "--out", path, "--text_norm", "clean",
                 "--bs", 32, "--epochs", 3, "--max_len", 512, "--eval_windows", 4,
                 "--seed", 42, "--lr", lr, "--warmup", warmup, *args)


def predict():
    verify(TEST, TEST_SHA)
    for family in CONFIG:
        runs = [folder(family, i) for i in range(5)]
        for fold, path in enumerate(runs):
            args = json.loads((path/"train_args.json").read_bytes())
            expected = CONFIG[family][0].split("/")[-1]
            if (args["fold"], args["text_norm"], Path(args["model"]).name) != (fold, "clean", expected):
                raise ValueError(f"Wrong run: {path}")
            if not (path/"metrics.json").is_file() or not (path/"best").is_dir():
                raise FileNotFoundError(f"Missing completed fold: {path}")
        output = Path("outputs/predictions") / family
        call("predict_windows", "--runs", *runs, "--input", TEST, "--views", "clean",
             "--model_version", family+"-5fold", "--out_dir", output)
    merge()


def merge():
    from fusion_v2 import FAMILIES, merge as merge_scores
    verify(TEST, TEST_SHA)
    paths = [Path("outputs/predictions") / f / "model_predictions_clean.jsonl" for f in FAMILIES]
    merge_scores(TEST, *paths, Path("outputs/prediction.json"))


if __name__ == "__main__":
    stages = {"prepare": prepare, "fetch": fetch, "train": train, "predict": predict,
              "merge": merge, "audit": lambda: call("audit_rules"),
              "validate": lambda: train(lolo=True),
              "audit-languages": lambda: call("audit_rules", "--languages")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
