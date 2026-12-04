"""Small run helpers: seeding, config loading, and the output folder every run writes.

Each run folder ends up with the config it used, progress.jsonl (one json line per log step)
and metrics.json (val accuracy, per difficulty, per shape, param count, versions, timing).
"""
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_config(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


class Run:
    def __init__(self, out_dir, config_path, seed, smoke=False):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        if config_path:
            shutil.copy(config_path, self.dir / Path(config_path).name)
        self.seed, self.smoke, self.t0 = seed, smoke, time.time()
        self._prog = open(self.dir / "progress.jsonl", "a", encoding="utf-8")

    def log(self, **kv):
        kv["t_min"] = round((time.time() - self.t0) / 60, 2)
        self._prog.write(json.dumps(kv) + "\n")
        self._prog.flush()

    def finish(self, fold_scores, oof, test_pred, correct=None, **extra):
        # oof.npy = val predictions, test.npy = test predictions, correct.npy = 0/1 per val row
        oof, test_pred = np.asarray(oof), np.asarray(test_pred)
        np.save(self.dir / "oof.npy", oof)
        if correct is not None:
            np.save(self.dir / "correct.npy", np.asarray(correct, dtype=np.int8))
        np.save(self.dir / "test.npy", test_pred)
        fs = [float(s) for s in fold_scores]
        m = {"run_id": self.dir.name, "seed": self.seed, "smoke": self.smoke,
             "cv": float(np.mean(fs)), "fold_scores": fs, "fold_std": float(np.std(fs)),
             "minutes": round((time.time() - self.t0) / 60, 2), **extra}
        (self.dir / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
        self._prog.close()
        return m
