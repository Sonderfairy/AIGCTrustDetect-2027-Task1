"""Per-document Phase 2 V5 replay from the same family outputs as V4."""
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from fusion_v2 import require, unique
from merge_v4 import merge
from review_v5 import predict_one


def parameters():
    raw = Path(__file__).with_name("boundary.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == "08c34f3c79b576da8532af9abfedd5e1d6fca9be6ae9a8523f4bf5fbe95dda1e",
            "Unexpected V5 parameters")
    return json.loads(raw, object_pairs_hook=unique)


if __name__ == "__main__":
    raw = Path("data/raw/testp2.json")
    require(sha256(raw.read_bytes()).hexdigest() == "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139",
            "Unexpected phase 2 data")
    merge(raw, Path("outputs/predictions"), Path("outputs/v5/prediction.json"),
          partial(predict_one, params=parameters()), "V5")
