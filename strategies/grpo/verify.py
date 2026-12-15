"""Verify archived files on CPU. Optionally replay one or both adapters on CUDA."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = ("sub02", "sub03")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def validation(path):
    rows = read_csv(path / "validation_outcomes.csv")
    m = read_json(path / "validation_metrics.json")
    require(len(rows) == len({r["id"] for r in rows}) == m["n"] == 300, f"{path}: validation IDs")
    require(all(r["correct"] in ("1", "0") for r in rows), "Invalid outcome")
    scores = {}
    for key in ("all", "easy", "medium", "hard"):
        group = [int(r["correct"]) for r in rows if key == "all" or r["difficulty"] == key]
        require(len(group) == (300 if key == "all" else 100), "Bad validation count")
        scores[key] = round(100 * sum(group) / len(group), 2)
        recorded = m["accuracy"] if key == "all" else m["by_difficulty"][key]
        require(scores[key] == recorded, f"{path}: {key} mismatch")
    return scores


def audit():
    for rel, expected in read_json(HERE / "sha256.json").items():
        require(digest(ROOT / rel) == expected, f"SHA-256 mismatch: {rel}")
    ids = None
    for name in NAMES:
        d = HERE / name
        cfg = read_json(d / "config.json")
        adapter = read_json(d / "adapter/adapter_config.json")
        require(adapter["r"] == cfg["rank"] == 1 and adapter["lora_alpha"] == cfg["alpha"]
                and set(adapter["target_modules"]) == set(cfg["targets"]), f"{name}: LoRA config")
        weights = (d / "adapter/adapter_model.safetensors").read_bytes()
        size = int.from_bytes(weights[:8], "little")
        header = json.loads(weights[8:8+size])
        header.pop("__metadata__", None)
        n = sum(math.prod(v["shape"]) for v in header.values())
        require(len(header) == 336 and all(v["dtype"] == "F32" for v in header.values())
                and 8 + size + 4*n == len(weights), f"{name}: weights")
        stats = read_json(d / "stats.json")
        require(n == stats["trainable_parameters"] == cfg["n_params"] == 549888, "Parameter count")
        rewards = read_csv(d / "reward.csv")
        require([int(r["step"]) for r in rewards] == list(range(1, stats["steps"]+1))
                and all(math.isfinite(float(r["reward"])) for r in rewards), "Reward history")
        rows = read_csv(d / "submission.csv")
        current = [r["id"] for r in rows]
        require(len(set(current)) == len(rows) == 600 and (ids is None or ids == current), "Test IDs")
        ids = current
        require(list(rows[0]) == ["id", "answer"] and all(int(r["answer"]) != -999999 for r in rows),
                "Submission format")
        require(digest(d / "submission.csv") == cfg["expected_sha256"], "Submission checksum")
        print(f"{name}: {n:,} trainable parameters | archived val (%) {validation(d)}")
        print("  submission SHA-256:", cfg["expected_sha256"])
    print("SFT only: archived val (%)", validation(HERE / "sub03/sft"))
    print("Archive checks passed. These checks do not run inference.")


def replay(name):
    d = HERE / name
    cfg = read_json(d / "config.json")
    for split in ("test", "validation"):
        require((ROOT / "data" / (split + ".csv")).is_file(), f"Missing data/{split}.csv")
    (ROOT / "runs").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=name + "_replay_", dir=ROOT / "runs"))
    print("Writing fresh outputs to", out, flush=True)
    subprocess.run([sys.executable, "-m", "src.evaluate", "--adapter", str(d / "adapter"),
                    "--prompt", cfg["prompt"], "--splits", "validation", "test",
                    "--batch", "32", "--max-new-tokens", "128", "--dtype", "bf16",
                    "--out", str(out)], cwd=ROOT, check=True)
    actual = digest(out / "test_predictions.csv")
    print("Fresh CSV SHA-256:", actual)
    require(actual == cfg["expected_sha256"], "Predictions differ; inspect the new output folder")
    new = read_json(out / "validation_metrics.json")
    old = read_json(d / "validation_metrics.json")
    for field in ("n", "accuracy", "by_difficulty", "by_template"):
        require(new[field] == old[field], f"Validation mismatch: {field}")
    print(name, "replay passed: exact test CSV and matching validation metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", choices=(*NAMES, "both"))
    args = parser.parse_args()
    audit()
    if args.replay:
        for name in NAMES if args.replay == "both" else [args.replay]:
            replay(name)
