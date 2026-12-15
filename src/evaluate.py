"""Greedy evaluation and prediction, under the competition's inference rules.

One greedy completion per question (do_sample=False), at most 128 new tokens, a fixed prompt template, and the
course's answer parser (starter/reward.py, unchanged). The prompt never depends on the row id or the difficulty.

    python -m src.evaluate --prompt steps --splits dev validation --out runs/base-steps
    python -m src.evaluate --adapter runs/x/adapter --prompt steps --splits validation test --out runs/x/eval
    python -m src.evaluate --adapter runs/x/adapter --prompt steps --splits /path/to/questions.csv --out preds
      (any CSV with columns id and expression, and optionally answer: e.g. a fresh hidden set)

Writes, per split, into --out: <split>_predictions.csv (id, answer: for test this is the Kaggle submission),
<split>_traces.jsonl (completion, parsed answer, error type, token count) and <split>_metrics.json; prints accuracy
overall, by difficulty and by template, the error types and the completion lengths.
"""
import argparse
import collections
import csv
import json
import os
import time

from src.common import (DTYPES, INVALID, MAX_NEW_TOKENS, TEMPLATE_ORDER, count_trainable, load_base, parse_answer,
                        prompt_messages, split_rows, template)


def error_type(text, n_tokens, max_new_tokens, prediction, answer):
    import re
    if prediction != INVALID:
        if answer is None:
            return "parsed"
        return "correct" if prediction == answer else "wrong"
    if n_tokens >= max_new_tokens:
        return "truncated"
    finals = len(re.findall(r"(?im)^\s*FINAL\s*:", text))
    if finals == 0:
        return "no_final"
    if finals > 1:
        return "multiple_final"
    return "bad_final_line"


def generate(model, tok, rows, prompt, batch, max_new_tokens, repetition_penalty, device):
    """Greedy completions for rows, in order: (text, number of generated tokens before the end-of-turn token)."""
    import torch
    from transformers import GenerationConfig
    stop = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
               else [model.generation_config.eos_token_id]) | {tok.pad_token_id}
    gen = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
                           pad_token_id=tok.pad_token_id, eos_token_id=sorted(stop), temperature=None, top_p=None,
                           top_k=None)
    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [tok.apply_chat_template(prompt_messages(prompt, r["expression"]), tokenize=False,
                                         add_generation_prompt=True) for r in chunk]
        inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, generation_config=gen, use_cache=True)
        new = ids[:, inputs["input_ids"].shape[1]:]
        for row_ids in new.tolist():
            n = next((k for k, t in enumerate(row_ids) if t in stop), len(row_ids))
            out.append((tok.decode(row_ids, skip_special_tokens=True), n))
    return out


def summarize(records, max_new_tokens):
    labelled = [r for r in records if r["answer"] is not None]
    m = {"n": len(records), "max_new_tokens": max_new_tokens}
    if labelled:
        acc = lambda rs: round(100 * sum(r["correct"] for r in rs) / len(rs), 2) if rs else None
        m["accuracy"] = acc(labelled)
        m["by_difficulty"] = {d: acc([r for r in labelled if r["difficulty"] == d]) for d in ("easy", "medium", "hard")}
        m["by_template"] = {t: acc([r for r in labelled if r["template"] == t]) for t in TEMPLATE_ORDER}
    m["errors"] = dict(collections.Counter(r["error"] for r in records))
    lengths = sorted(r["n_tokens"] for r in records)
    m["tokens"] = {"mean": round(sum(lengths) / len(lengths), 1), "p95": lengths[int(0.95 * (len(lengths) - 1))],
                   "max": lengths[-1]}
    return m


def load_split(split):
    """(name, rows) for a split name (train, train-dev, dev, validation, test) or a path to a CSV file with columns
    id and expression (difficulty and answer optional; the prompt never uses either)."""
    if split.endswith(".csv"):
        with open(split, newline="") as f:
            rows = list(csv.DictReader(f))
        return os.path.splitext(os.path.basename(split))[0], rows
    return split, split_rows(split)


def evaluate(model, tok, device, prompt, splits, out_dir, batch=32, max_new_tokens=MAX_NEW_TOKENS,
             repetition_penalty=1.0, limit=0, tag="", templates=None, dtype="auto"):
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for split in splits:
        split, rows = load_split(split)
        if templates:  # analysis screens only (e.g. the a*b-e questions of a split); submissions use every row
            rows = [r for r in rows if template(r["expression"]) in templates]
        if limit:
            rows = rows[:limit]
        t0 = time.monotonic()
        gens = generate(model, tok, rows, prompt, batch, max_new_tokens, repetition_penalty, device)
        records = []
        for r, (text, n) in zip(rows, gens):
            pred = parse_answer(text)
            answer = int(r["answer"]) if r.get("answer") not in (None, "") else None
            records.append({"id": r["id"], "expression": r["expression"], "difficulty": r.get("difficulty", ""),
                            "template": template(r["expression"]), "answer": answer, "prediction": pred,
                            "correct": answer is not None and pred == answer, "n_tokens": n,
                            "error": error_type(text, n, max_new_tokens, pred, answer), "completion": text})
        m = summarize(records, max_new_tokens)
        m.update({"split": split, "prompt": prompt, "repetition_penalty": repetition_penalty, "batch": batch,
                  "dtype": dtype, "templates": templates or "all", "seconds": round(time.monotonic() - t0, 1)})
        with open(os.path.join(out_dir, f"{split}{tag}_predictions.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "answer"])
            w.writerows([r["id"], r["prediction"]] for r in records)
        with open(os.path.join(out_dir, f"{split}{tag}_traces.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
        with open(os.path.join(out_dir, f"{split}{tag}_metrics.json"), "w") as f:
            json.dump(m, f, indent=2)
        line = f"[{split}{tag}] prompt={prompt} rep={repetition_penalty} dtype={dtype}"
        if "accuracy" in m:
            line += (f" accuracy {m['accuracy']:.2f}% | " + " ".join(f"{k} {v}" for k, v in m["by_difficulty"].items())
                     + " | " + " ".join(f"{k} {v}" for k, v in m["by_template"].items()))
        print(line + f" | errors {m['errors']} | tokens {m['tokens']} | {m['seconds']}s", flush=True)
        results[split] = m
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", nargs="*", default=[None], help="adapter folder(s); none = the frozen base model")
    ap.add_argument("--prompt", required=True, help="the prompt the adapter was trained with (src.common.PROMPTS)")
    ap.add_argument("--splits", nargs="+", default=["dev", "validation"],
                    help="split names (train, train-dev, dev, validation, test) or paths to CSV files")
    ap.add_argument("--out", required=True, help="output folder (one subfolder per adapter if several)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="1.0 = plain greedy (ours); the model's generation_config default is 1.1")
    ap.add_argument("--limit", type=int, default=0, help="first N rows per split (smoke tests)")
    ap.add_argument("--templates", nargs="*", default=None, help="only these templates, e.g. 'a*b-e' (screens)")
    ap.add_argument("--dtype", default="auto", choices=DTYPES, help="auto: bf16 on A100 (training's precision)")
    a = ap.parse_args()
    if a.max_new_tokens > MAX_NEW_TOKENS:
        raise SystemExit(f"the rules allow at most {MAX_NEW_TOKENS} new tokens")
    base, tok, device, _ = load_base(dtype=a.dtype)
    # one subfolder per adapter: its folder name, or <run>__<checkpoint> when names repeat (several runs' checkpoints)
    names = [os.path.basename(x.rstrip("/")) for x in a.adapter if x]
    full = len(set(names)) < len(names)
    for adapter in a.adapter:
        model = base
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, adapter)
            print(f"adapter {adapter}: {sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n):,} "
                  f"LoRA parameters", flush=True)
        model.eval()
        model.config.use_cache = True
        sub = os.path.basename(adapter.rstrip("/")) if adapter else "base"
        if adapter and full:
            sub = os.path.basename(os.path.dirname(adapter.rstrip("/"))) + "__" + sub
        out = a.out if len(a.adapter) == 1 else os.path.join(a.out, sub)
        evaluate(model, tok, device, a.prompt, a.splits, out, a.batch, a.max_new_tokens, a.repetition_penalty,
                 a.limit, templates=a.templates, dtype=a.dtype)
        if adapter:
            base = model.unload()  # back to the frozen base for the next adapter
    _ = count_trainable  # imported for interactive use


if __name__ == "__main__":
    main()
