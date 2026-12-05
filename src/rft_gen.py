"""Sample the frozen base model on train rows and keep its own correct, stepped answers (rejection sampling).

  python src/rft_gen.py --out runs/<out> --prompt <gen prompt> --n 8 --temp 0.8 --batch 32 [--only-shape "N*N-N"]

Each strategy README has its exact commands.
- Uses only data/train.csv minus splits/holdout_ids.txt. The 300 holdout rows never enter generation or training.
- Keep rule: the starter parser's FINAL answer equals the train label, there is at least one step line per
  operation, and the last step result equals FINAL. No step is computed in Python: every kept text is the
  model's own output.
- Appends after every batch, so it can resume: samples.jsonl (all samples), yield.json (counts per shape)
  and meta.json (the arguments and the holdout file's hash).
- Difficulty and id never enter the prompt.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "starter_kit"):
    sys.path.insert(0, str(p))

from prompts import get_prompt  # noqa: E402
from reward import INVALID, parse_answer  # noqa: E402
from rewards import n_ops, step_results  # noqa: E402
from train import load_base, py314_dill_patch  # noqa: E402


def template(e):
    return re.sub(r"\d+", "N", e.replace(" ", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--prompt", default="gen_v4")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=128); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-shape", default="", help="generate only this shape (e.g. N*N-N) with its own prompt")
    ap.add_argument("--data-dir", default=str(HERE.parent / "data"))
    ap.add_argument("--adapter", default="", help="sample from base + this LoRA adapter (expert iteration on train rows)")
    ap.add_argument("--only-missing", nargs="*", default=[],
                    help="samples.jsonl files: generate only for rows with no kept answer of >= --min-steps steps in them")
    ap.add_argument("--min-steps", type=int, default=0)
    ap.add_argument("--holdout", default=str(HERE.parent / "splits" / "holdout_ids.txt"))
    a = ap.parse_args()
    py314_dill_patch()
    import torch
    from transformers import set_seed
    set_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import hashlib
    hold = {x.strip() for x in open(a.holdout) if x.strip()}
    (out / "meta.json").write_text(json.dumps({**vars(a), "holdout_sha16": hashlib.sha256(open(a.holdout, "rb").read()).hexdigest()[:16],
                                               "holdout_n": len(hold)}, indent=1), encoding="utf-8")
    rows = [r for r in csv.DictReader(open(Path(a.data_dir) / "train.csv", newline="")) if r["id"] not in hold]
    if a.only_shape:
        rows = [r for r in rows if template(r["expression"]) == a.only_shape]
    if a.only_missing:
        have = set()
        for fp in a.only_missing:
            for l in open(fp, encoding="utf-8"):
                x = json.loads(l)
                if x.get("kept") and x.get("n_steps", 0) >= a.min_steps:
                    have.add(x["id"])
        rows = [r for r in rows if r["id"] not in have]
    if a.limit:
        rows = rows[:a.limit]
    done = set()
    sp = out / "samples.jsonl"
    if sp.exists():
        done = {json.loads(l)["id"] for l in open(sp, encoding="utf-8")}
    todo = [r for r in rows if r["id"] not in done]
    print(f"rows {len(rows)} (holdout {len(hold)} excluded), done {len(done)}, todo {len(todo)}", flush=True)
    model, tok, _ = load_base()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    msg = get_prompt(a.prompt)
    t0 = time.time()
    with open(sp, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch):
            b = todo[i:i + a.batch]
            prompts = [tok.apply_chat_template(msg(r["expression"]), tokenize=False, add_generation_prompt=True) for r in b]
            enc = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                ids = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=1.0,
                                     top_k=0, num_return_sequences=a.n, pad_token_id=tok.pad_token_id)
            gen = ids[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for j, t in enumerate(texts):
                r = b[j // a.n]
                p, st, k = parse_answer(t), step_results(t), n_ops(r["expression"])
                correct = p != INVALID and p == int(r["answer"])
                kept = correct and len(st) >= k and st[-1] == p
                f.write(json.dumps({"id": r["id"], "shape": template(r["expression"]), "completion": t, "pred": p,
                                    "correct": correct, "n_steps": len(st), "kept": kept,
                                    "gen_tokens": int((gen[j] != tok.pad_token_id).sum())}) + "\n")
            f.flush()
            print(f"{i + len(b)}/{len(todo)} rows, {(time.time() - t0) / 60:.1f} min", flush=True)
    summarize(out)
    print("GEN_DONE", flush=True)


def summarize(out):
    s = [json.loads(l) for l in open(out / "samples.jsonl", encoding="utf-8")]
    y = {}
    for x in s:
        d = y.setdefault(x["shape"], {"samples": 0, "correct": 0, "kept": 0, "rows": set(), "rows_kept": set()})
        d["samples"] += 1; d["correct"] += x["correct"]; d["kept"] += x["kept"]; d["rows"].add(x["id"])
        if x["kept"]:
            d["rows_kept"].add(x["id"])
    res = {k: {"samples": v["samples"], "correct": v["correct"], "kept": v["kept"], "rows": len(v["rows"]),
               "rows_with_a_kept_answer": len(v["rows_kept"])} for k, v in sorted(y.items())}
    (out / "yield.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
