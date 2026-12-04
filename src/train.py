"""LoRA + GRPO training (with an optional SFT warm start) and greedy inference.

  python src/train.py --config strategies/<name>/config.json --out runs/<name>_s0 --seed 0 [--smoke]
  python src/train.py --config strategies/<name>/config.json --out runs/<name>_reload --adapter <adapter dir>

The GRPO setup follows the course starter notebook. Config keys only change what a strategy needs.
Prompt templates are in prompts.py; the answer parser is parse_answer from starter_kit/reward.py, unchanged.
Difficulty is only read to weight training rows and to score val per difficulty. It never reaches the prompt.

Writes into --out: metrics.json, submission.csv, val/test traces (jsonl), progress.jsonl, adapter/ (if trained).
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

from harness import Run, load_config, seed_everything  # noqa: E402
from reward import INVALID, arithmetic_reward, parse_answer  # noqa: E402
from prompts import get_prompt  # noqa: E402
from rewards import get_reward, n_ops, step_results  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CAP = 1_000_000
TEMPLATES = ["N+N", "N-N", "N*N", "N+N*N", "N*N-N", "(N-N)*N"]


def py314_dill_patch():
    """On Python 3.14 dill (used by datasets for cache fingerprints) breaks.
    Fingerprints are only cache keys, so fall back to a random one. Does nothing on Python < 3.14."""
    if sys.version_info < (3, 14):
        return
    import uuid
    import datasets.fingerprint as fp
    orig = fp.Hasher.hash

    def safe_hash(value):
        try:
            return orig(value)
        except TypeError:
            return uuid.uuid4().hex
    fp.Hasher.hash = staticmethod(safe_hash)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def template(expr):
    return re.sub(r"\d+", "N", expr.replace(" ", ""))


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("needs a CUDA GPU")
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation="sdpa").to("cuda")
    return model, tok, bf16


def make_peft(cfg, model):
    from peft import LoraConfig, get_peft_model
    r = cfg.get("rank", 8)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=r, lora_alpha=cfg.get("alpha", 2 * r),
                                             target_modules=cfg.get("targets", ["q_proj", "v_proj"]),
                                             lora_dropout=0.0, bias="none"))
    for p in model.parameters():  # FP32 trainable adapters (starter: needed for FP16 grad scaling)
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n:,}", flush=True)
    assert 0 < n <= CAP, n
    return model, n


def sft(cfg, model, tok, bf16, train_ids, messages, run):
    """Optional SFT warm start on the model's own kept answers to train questions
    (cfg sft_data = samples.jsonl files from src/rft_gen.py). Loss on the answer tokens only."""
    import random
    import torch
    files = cfg["sft_data"] if isinstance(cfg["sft_data"], list) else [cfg["sft_data"]]
    rows = [json.loads(l) for fp in files for l in open(fp, encoding="utf-8")]
    rows = [r for r in rows if r.get("kept")]
    min_steps = cfg.get("sft_min_steps") or {}  # e.g. {"N*N-N": 4}: keep only split-product answers for that shape
    rows = [r for r in rows if r.get("n_steps", 0) >= int(min_steps.get(r["shape"], 0))]
    bad = [r["id"] for r in rows if r["id"] not in train_ids]
    assert not bad, f"SFT data has rows outside the allowed train ids (holdout/val/test?): {bad[:5]}"
    per = int(cfg.get("sft_max_per_row", 2))  # at most N distinct kept answers per question
    seen, data = {}, []
    for r in rows:
        key = (r["id"], r["completion"].strip())
        if key in seen or seen.get(r["id"], 0) >= per:
            continue
        seen[key] = 1; seen[r["id"]] = seen.get(r["id"], 0) + 1
        data.append(r)
    expr = train_ids
    rng = random.Random(int(cfg.get("sft_seed", 0)))
    cap = cfg.get("sft_max_per_shape", 0)  # int: same cap for every shape; dict: per-shape cap ("*" = default)
    if cap:
        by = {}
        for r in data:
            by.setdefault(r["shape"], []).append(r)
        cap_of = (lambda s: int(cap.get(s, cap.get("*", 10**9)))) if isinstance(cap, dict) else (lambda s: int(cap))
        data = [r for s, v in by.items() for r in (rng.sample(v, cap_of(s)) if len(v) > cap_of(s) else v)]
    ep, lr, bs = int(cfg.get("sft_epochs", 2)), float(cfg.get("sft_lr", 2e-4)), int(cfg.get("sft_bs", 16))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    total = ep * ((len(data) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 20)) * max(0.0, 1 - s / total))
    model.train(); model.config.use_cache = False
    tok_r = tok.padding_side; tok.padding_side = "right"
    dt = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16)
    step, t0 = 0, time.monotonic()
    for e in range(ep):
        rng.shuffle(data)
        for i in range(0, len(data), bs):
            b = data[i:i + bs]
            ids, labels = [], []
            for r in b:
                p = tok.apply_chat_template(messages(expr[r["id"]]), tokenize=True, add_generation_prompt=True)
                a = tok(r["completion"].strip() + tok.eos_token, add_special_tokens=False)["input_ids"]
                ids.append(p + a); labels.append([-100] * len(p) + a)
            L = max(len(x) for x in ids)
            inp = torch.full((len(b), L), tok.pad_token_id); lab = torch.full((len(b), L), -100); att = torch.zeros((len(b), L), dtype=torch.long)
            for j, (x, y) in enumerate(zip(ids, labels)):
                inp[j, :len(x)] = torch.tensor(x); lab[j, :len(y)] = torch.tensor(y); att[j, :len(x)] = 1
            with torch.autocast("cuda", dtype=dt):
                loss = model(input_ids=inp.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"SFT loss not finite at step {step}: {loss}")
            scaler.scale(loss).backward()  # fp16 (T4): GradScaler against gradient underflow; bf16: scaler disabled
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(); step += 1
            if step % 10 == 0:
                run.log(phase="sft", step=step, loss=round(float(loss), 4))
    tok.padding_side = tok_r
    model.eval()
    shapes = {}
    for r in data:
        shapes[r["shape"]] = shapes.get(r["shape"], 0) + 1
    return {"sft_examples": len(data), "sft_shapes": shapes, "sft_epochs": ep, "sft_lr": lr, "sft_steps": step,
            "sft_seconds": round(time.monotonic() - t0, 1)}


def train(cfg, model, tok, bf16, rows, out, seed, steps, run, messages, n=None, eval_sets=None):
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from transformers import TrainerCallback
    if n is None:
        model, n = make_peft(cfg, model)
    # reweighting: repeat train rows by difficulty (the rules allow it). Difficulty never enters the prompt.
    w = cfg.get("difficulty_weights") or {}
    rows = [x for x in rows for _ in range(int(w.get(x["difficulty"], 1)))]
    mpl = int(cfg.get("max_prompt_length", 128))
    plen = max(len(tok.apply_chat_template(messages(x["expression"]), tokenize=True, add_generation_prompt=True)) for x in rows)
    print(f"train rows {len(rows)} (weights {w or 'none'}), longest prompt {plen} tokens, max_prompt_length {mpl}", flush=True)
    assert plen <= mpl, f"prompt would be truncated in training: {plen} > max_prompt_length {mpl}"
    ds = Dataset.from_list([{"prompt": messages(x["expression"]), "answer": int(x["answer"]), "expression": x["expression"]}
                            for x in rows])

    # collapse stop: KL > kl_stop on kl_stop_n log steps in a row -> stop the run and record the step.
    kl_thr, kl_n = float(cfg.get("kl_stop", 0.5)), int(cfg.get("kl_stop_n", 3))
    trip = {"streak": 0, "collapse_step": None}

    class Log(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                run.log(step=state.global_step, **{k: v for k, v in logs.items() if isinstance(v, (int, float))})
                if isinstance(logs.get("kl"), (int, float)):
                    trip["streak"] = trip["streak"] + 1 if logs["kl"] > kl_thr else 0
                    if trip["streak"] >= kl_n and trip["collapse_step"] is None:
                        trip["collapse_step"] = state.global_step
                        print(f"COLLAPSE: kl > {kl_thr} for {kl_n} log steps at step {state.global_step}; stopping", flush=True)
                        control.should_training_stop = True

    # keep-best: every eval_every steps, score eval_sets greedily and save the adapter when the number of right
    # answers beats the best so far. Step 0 (SFT only) is never a candidate, since GRPO is required.
    ev = int(cfg.get("eval_every") or 0)
    sel = {"best": -1, "step": None, "history": []}

    class KeepBest(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if not ev or state.global_step % ev or not eval_sets:
                return
            tot, rec = 0, {"step": state.global_step}
            for name, rows_ in eval_sets.items():
                p, _ = predict(model, tok, rows_, int(cfg.get("infer_max_new_tokens", 128)), int(cfg.get("eval_batch", 64)), messages)
                a_, _, t_ = score(rows_, p)
                tot += round(a_ * len(rows_)); rec[name] = round(a_, 4); rec[name + "_NNN"] = t_.get("N*N-N")
            model.train(); model.config.use_cache = False
            rec["right"] = tot
            sel["history"].append(rec); run.log(phase="keep_best", **{k: v for k, v in rec.items() if v is not None})
            print(f"EVAL step {state.global_step}: {rec}", flush=True)
            if tot > sel["best"]:
                sel.update(best=tot, step=state.global_step)
                model.save_pretrained(str(out / "adapter_best"))

    gc = GRPOConfig(output_dir=str(out / "trainer"), max_steps=steps, per_device_train_batch_size=cfg.get("per_device_bs", 2),
                    gradient_accumulation_steps=cfg.get("grad_accum", 4), num_generations=cfg.get("G", 4),
                    max_prompt_length=mpl, max_completion_length=cfg.get("max_completion", 64),
                    learning_rate=cfg.get("lr", 2e-5), temperature=cfg.get("temperature", 0.9), top_p=1.0, top_k=None,
                    beta=cfg.get("beta", 0.02), loss_type="grpo", num_iterations=1, fp16=not bf16, bf16=bf16,
                    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
                    logging_steps=cfg.get("logging_steps", 5), report_to="none",
                    save_strategy="steps" if cfg.get("save_steps") else "no", save_steps=int(cfg.get("save_steps") or 500),
                    save_total_limit=2,
                    remove_unused_columns=False, seed=seed)
    tr = GRPOTrainer(model=model, args=gc, processing_class=tok, reward_funcs=get_reward(cfg), train_dataset=ds,
                     callbacks=[Log(), KeepBest()])
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    ck = sorted((out / "trainer").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if (out / "trainer").exists() else []
    tr.train(resume_from_checkpoint=str(ck[-1]) if ck else None)
    if ck:
        print(f"RESUMED from {ck[-1].name}", flush=True)
    tr.save_model(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    hist = tr.state.log_history
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    rew = [h["reward"] for h in hist if "reward" in h]
    k = max(1, len(rew) // 4)
    moved = bool(rew) and (max(rew) - min(rew) > 1e-6)
    if ev and sel["step"] is not None:
        KeepBest().on_step_end(None, type("S", (), {"global_step": steps})(), None) if steps % ev else None  # score the last step too
        if sel["step"] != steps and (out / "adapter_best").exists():
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(tr.model, load_file(str(out / "adapter_best" / "adapter_model.safetensors")))
            tr.model.save_pretrained(str(out / "adapter"))  # the submitted adapter = the selected step
        print(f"KEEP-BEST: step {sel['step']} ({sel['best']} right on {'+'.join(eval_sets)})", flush=True)
    info = {"selected_step": sel["step"], "select_on": "+".join(eval_sets or {}), "eval_history": sel["history"]} if ev else {}
    info["kl_collapse_step"] = trip["collapse_step"]
    info.update({"trainable_parameters": n, "train_seconds": round(time.monotonic() - t0, 1),
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "reward_moved": moved, "reward_first_q": round(sum(rew[:k]) / k, 4) if rew else None,
            "reward_last_q": round(sum(rew[-k:]) / k, 4) if rew else None})
    return tr.model, info


def predict(model, tok, rows, max_new, batch, messages):
    import torch
    model.eval()
    model.config.use_cache = True
    preds, traces = [], []
    for i in range(0, len(rows), batch):
        b = rows[i:i + batch]
        prompts = [tok.apply_chat_template(messages(x["expression"]), tokenize=False, add_generation_prompt=True) for x in b]
        enc = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            ids = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
        gen = ids[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for x, t, g in zip(b, texts, gen):
            p = parse_answer(t)
            ntok = int((g != tok.pad_token_id).sum())
            preds.append(p)
            traces.append({"id": x["id"], "completion": t, "prediction": p, "gen_tokens": ntok})
    return preds, traces


def score(rows, preds):
    ok = [int(x["answer"]) == p for x, p in zip(rows, preds)]
    acc = sum(ok) / len(ok)
    sl = {}
    for lv in ("easy", "medium", "hard"):
        v = [o for x, o in zip(rows, ok) if x["difficulty"] == lv]
        if v:
            sl[lv] = round(sum(v) / len(v), 6)
    tp = {}
    for t in TEMPLATES:
        v = [o for x, o in zip(rows, ok) if template(x["expression"]) == t]
        if v:
            tp[t] = round(sum(v) / len(v), 6)
    return acc, sl, tp


def step_stats(rows, traces):
    """Per template: share of answers with >= one step line per operation, and accuracy when they do."""
    out = {}
    for t in TEMPLATES:
        items = [(x, tr) for x, tr in zip(rows, traces) if template(x["expression"]) == t]
        if not items:
            continue
        stepped = [(x, tr) for x, tr in items if len(step_results(tr["completion"])) >= n_ops(x["expression"])]
        out[t] = {"step_rate": round(len(stepped) / len(items), 4),
                  "acc_when_stepped": round(sum(int(x["answer"]) == tr["prediction"] for x, tr in stepped) / len(stepped), 4)
                  if stepped else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-dir", default=str(HERE.parent / "data"))
    ap.add_argument("--adapter", default="", help="eval only: load a saved adapter onto a fresh base model")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed_everything(a.seed)
    from transformers import set_seed
    set_seed(a.seed)
    py314_dill_patch()
    import torch, transformers, trl, peft
    out = Path(a.out)
    run = Run(out, a.config, a.seed, a.smoke)
    dd = Path(a.data_dir)
    tr_rows, va_rows, te_rows = (read_rows(dd / f) for f in ("train.csv", "validation.csv", "test.csv"))
    steps = int(cfg.get("steps", 150))
    ho_rows = []
    if cfg.get("holdout"):  # frozen train holdout: never trained on, evaluated like val
        hold = {x.strip() for x in open(HERE.parent / cfg["holdout"]) if x.strip()}
        ho_rows = [r for r in tr_rows if r["id"] in hold]
        tr_rows = [r for r in tr_rows if r["id"] not in hold]
        assert len(ho_rows) == len(hold) and not ({r["id"] for r in tr_rows} & hold)
    if a.smoke:
        steps = min(steps, 2)
        if cfg.get("eval_every"):
            cfg = {**cfg, "eval_every": 1}  # exercise the keep-best path in the smoke
        va_rows = va_rows[:16]
        ho_rows = ho_rows[:16]
    messages = get_prompt(cfg.get("prompt", "starter"))
    t0 = time.time()
    model, tok, bf16 = load_base()
    info = {"trainable_parameters": 0}
    if a.adapter:  # exact inference path: fresh base + saved adapter, no training
        from peft import PeftModel
        steps = 0
        model = PeftModel.from_pretrained(model, a.adapter)
        info = {"adapter": a.adapter, "eval_only": True,
                "adapter_parameters": sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)}
    mx, bs = int(cfg.get("infer_max_new_tokens", 64)), int(cfg.get("infer_batch", 8))
    assert mx <= 128
    if not a.adapter and (steps > 0 or cfg.get("sft_data")):
        model, n = make_peft(cfg, model)
        info = {"trainable_parameters": n}
        if cfg.get("sft_data"):
            if a.smoke:
                cfg = {**cfg, "sft_epochs": 1}
            info.update(sft(cfg, model, tok, bf16, {r["id"]: r["expression"] for r in tr_rows}, messages, run))
            sv, _ = predict(model, tok, va_rows, mx, bs, messages)
            sacc, ssl, stp = score(va_rows, sv)
            info["sft_only"] = {"val": round(sacc, 6), "slices": ssl, "templates": stp}
            if ho_rows:
                hv, _ = predict(model, tok, ho_rows, mx, bs, messages)
                hacc, _, htp = score(ho_rows, hv)
                info["sft_only"].update({"holdout": round(hacc, 6), "holdout_templates": htp})
            print(f"SFT-ONLY {json.dumps(info['sft_only'])}", flush=True)
            model.save_pretrained(str(out / "adapter_sft"))
        if steps > 0:
            # select_on "holdout": pick the GRPO step on the holdout only, so val stays clean.
            if cfg.get("select_on") == "holdout":
                assert ho_rows, "select_on holdout needs a holdout split"
                es = {"holdout": ho_rows}
            else:  # default: val + holdout, which makes the val number a bit optimistic
                es = {"val": va_rows, "holdout": ho_rows} if ho_rows else {"val": va_rows}
            model, gi = train(cfg, model, tok, bf16, tr_rows, out, a.seed, steps, run, messages, n=n, eval_sets=es)
            info.update(gi)
    vp, vt = predict(model, tok, va_rows, mx, bs, messages)
    tp_, tt = predict(model, tok, te_rows, mx, bs, messages)
    acc, sl, tpl = score(va_rows, vp)
    if ho_rows:
        hp, ht = predict(model, tok, ho_rows, mx, bs, messages)
        hacc, _, htpl = score(ho_rows, hp)
        info.update({"holdout": round(hacc, 6), "holdout_templates": htpl,
                     "holdout_gap": {k: round(tpl.get(k, 0) - htpl.get(k, 0), 4) for k in htpl}})
        (out / "holdout_traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in ht), encoding="utf-8")
    run.log(phase="eval", val_acc=acc, **sl)
    (out / "val_traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in vt), encoding="utf-8")
    (out / "test_traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tt), encoding="utf-8")
    with open(out / "submission.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "answer"])
        for x, p in zip(te_rows, tp_):
            w.writerow([x["id"], p])
    extra = {"slices": sl, "templates": tpl, "template_steps": step_stats(va_rows, vt), "reward": cfg.get("reward", "starter"), "gpus": 1, "gpu": torch.cuda.get_device_name(), "n_val": len(va_rows),
             "val_invalid_rate": round(sum(p == INVALID for p in vp) / len(vp), 4),
             "test_invalid_rate": round(sum(p == INVALID for p in tp_) / len(tp_), 4),
             "val_hit_max_tokens": round(sum(t["gen_tokens"] >= mx for t in vt) / len(vt), 4),
             "infer_max_new_tokens": mx, "prompt": cfg.get("prompt", "starter"), "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                                                       "trl": trl.__version__, "peft": peft.__version__,
                                                       "python": sys.version.split()[0]},
             "total_seconds": round(time.time() - t0, 1), **info}
    if steps > 0:
        extra["steps"] = steps
    correct = [int(x["answer"]) == p for x, p in zip(va_rows, vp)]
    m = run.finish([acc], vp, tp_, correct=correct, **extra)
    print(f"VAL {acc:.4f} {sl} invalid {extra['val_invalid_rate']} -> {out}/metrics.json", flush=True)
    print("RUN_OK", flush=True)
    return m


if __name__ == "__main__":
    main()
