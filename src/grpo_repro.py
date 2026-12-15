"""Opt-in, config-driven reproduction of the historical BNPO GRPO runs.

The original training commits are d7a7f5a and 698e957. Shared model
loading, LoRA creation, data reader, scoring, prompt registry and the
unchanged course reward/parser are reused from the team runner.
"""
import csv
import gc
import hashlib
import json
import re
from pathlib import Path

from prompts import get_prompt
from reward import parse_answer
from rewards import get_reward

ROOT = Path(__file__).resolve().parent.parent
SHAPES = {"N2 + N2": "a+b", "N2 - N2": "a-b", "N2 * N1": "a*c",
          "N2 + N1 * N1": "a+c*d", "N2 * N2 - N2": "a*b-e", "(N2 - N2) * N1": "(a-b)*c"}


def historical_template(expression):
    shape = re.sub(r"\d+", lambda m: f"N{len(m.group())}", expression.strip())
    return SHAPES.get(shape, "other")


def training_items(rows, messages, include_qid=False):
    # Preserve the original Dataset columns and row order; no weighting.
    items = [{"prompt": messages(r["expression"]), "answer": int(r["answer"]),
              "template": historical_template(r["expression"])} for r in rows]
    if include_qid:
        for item, row in zip(items, rows):
            item["qid"] = row["id"]
    return items


def select_training_rows(rows, holdout, cfg):
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or not holdout <= ids:
        raise ValueError("Unexpected IDs in original training data/holdout")
    train = [r for r in rows if r["id"] not in holdout]
    if len(train) != cfg["n_questions"] or len(holdout) != 300:
        raise ValueError("Training/holdout counts do not match original run")
    return train


def train_checkpoint(cfg, a, rows, messages, load_base, make_peft, init_adapter=None):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(a.seed)  # before base model and adapter construction, as originally
    model, tok, bf16 = load_base()
    if init_adapter is None:
        model, n = make_peft(cfg, model)
    else:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n != cfg["n_params"]:
        raise ValueError(f"Expected {cfg['n_params']} trainable parameters; got {n}")
    ds = Dataset.from_list(training_items(rows, messages, include_qid=init_adapter is not None))
    longest = max(len(tok.apply_chat_template(p, tokenize=True, add_generation_prompt=True))
                  for p in ds["prompt"])
    if longest > cfg["max_prompt_length"]:
        raise ValueError("Prompt would be truncated")
    if cfg.get("longest_prompt_tokens") and longest != cfg["longest_prompt_tokens"]:
        raise ValueError("Original prompt token count differs; check tokenizer revision")
    grad_accum = cfg["num_generations"] * cfg["prompts_per_step"] // cfg["micro_batch"]
    if grad_accum != cfg["grad_accum"]:
        raise ValueError("Gradient accumulation does not match archived run")
    save_every = 2 if a.smoke else cfg["steps_per_epoch"]
    max_steps = 2 if a.smoke else cfg["max_steps"]
    train_dir = Path(a.out) / "trainer"
    if train_dir.exists() and any(train_dir.iterdir()):
        raise RuntimeError("Choose a fresh output path; no implicit resume")
    # Configuration matches the historical runners, not the team RFT defaults.
    gc_config = GRPOConfig(
        output_dir=str(train_dir), seed=a.seed, data_seed=a.seed,
        num_train_epochs=cfg["epochs"], max_steps=max_steps,
        per_device_train_batch_size=cfg["micro_batch"], gradient_accumulation_steps=grad_accum,
        num_generations=cfg["num_generations"],
        max_prompt_length=cfg["max_prompt_length"], max_completion_length=cfg["max_completion_length"],
        learning_rate=cfg["lr"], lr_scheduler_type=cfg["scheduler"], warmup_steps=cfg["warmup_steps"],
        weight_decay=0.0, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=None,
        repetition_penalty=cfg["repetition_penalty"], beta=cfg["beta"], loss_type=cfg["loss_type"],
        epsilon=cfg["epsilon"], epsilon_high=cfg["epsilon_high"], scale_rewards=not cfg["no_scale_rewards"],
        num_iterations=cfg["num_iterations"], mask_truncated_completions=cfg["mask_truncated"],
        bf16=bf16, fp16=not bf16, gradient_checkpointing=cfg["grad_ckpt"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg["grad_ckpt"] else None,
        use_vllm=False, logging_steps=1, disable_tqdm=True,
        save_strategy="steps", save_steps=save_every, save_only_model=True,
        report_to="none", remove_unused_columns=False,
    )
    trainer = GRPOTrainer(model=model, args=gc_config, processing_class=tok,
                          reward_funcs=get_reward(cfg), train_dataset=ds)
    trainer.train()
    trainer.save_model(str(train_dir / "adapter"))
    tok.save_pretrained(str(train_dir / "adapter"))
    (train_dir / "history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    chosen = train_dir / f"checkpoint-{2 if a.smoke else cfg['selected_checkpoint']}"
    if not chosen.is_dir():
        raise RuntimeError(f"Expected checkpoint missing: {chosen}")
    return train_dir / "adapter" if init_adapter is not None else chosen


def greedy(model, tok, rows, messages, cfg):
    """Match historical evaluator: fresh generation config and explicit EOS/PAD stops."""
    import torch
    from transformers import GenerationConfig
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos]) | {tok.pad_token_id}
    gen = GenerationConfig(do_sample=False, max_new_tokens=cfg["infer_max_new_tokens"],
                           repetition_penalty=cfg["repetition_penalty"], pad_token_id=tok.pad_token_id,
                           eos_token_id=sorted(stops), temperature=None, top_p=None, top_k=None)
    preds = []
    batch = cfg["infer_batch"]
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [tok.apply_chat_template(messages(r["expression"]), tokenize=False,
                                         add_generation_prompt=True) for r in chunk]
        inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            ids = model.generate(**inputs, generation_config=gen, use_cache=True)
        new = ids[:, inputs["input_ids"].shape[1]:]
        preds.extend(parse_answer(tok.decode(row_ids, skip_special_tokens=True)) for row_ids in new.tolist())
    return preds


def write_predictions(path, rows, preds):
    if len(rows) != len(preds):
        raise ValueError("Prediction count differs from input")
    # Original writer used csv.writer + newline="", preserving CRLF bytes.
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        writer.writerows((r["id"], p) for r, p in zip(rows, preds))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reproduce(cfg, a, load_base, make_peft, read_rows, score):
    import torch
    from peft import PeftModel
    from transformers import set_seed

    if a.seed != cfg["seed"]:
        raise ValueError("This config reproduces the archived seed only")
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8):
        raise RuntimeError("Use the original BF16-capable CUDA environment (A100 recommended)")
    if cfg["infer_max_new_tokens"] > 128:
        raise ValueError("Competition limit is 128 new tokens")
    if cfg["historical_only"]:
        print("Historical audit reproduction only; this prompt has a known validation overlap.", flush=True)

    data = Path(a.data_dir)
    train_rows = read_rows(data / "train.csv")
    holdout = set((ROOT / cfg["holdout"]).read_text().split())
    rows = select_training_rows(train_rows, holdout, cfg)
    val = read_rows(data / "validation.csv")
    test = read_rows(data / "test.csv")
    if len(val) != 300 or len(test) != 600 or any(r.get("answer") not in (None, "") for r in test):
        raise ValueError("Unexpected validation/test data")
    messages = get_prompt(cfg["prompt"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    if a.adapter:
        adapter = Path(a.adapter)
    else:
        init_adapter = None
        if cfg.get("sft_config"):
            from sft_repro import train_sft
            init_adapter = train_sft(cfg, a, rows, messages, load_base, make_peft)
            gc.collect()
            torch.cuda.empty_cache()
        adapter = train_checkpoint(cfg, a, rows, messages, load_base, make_peft, init_adapter)
        gc.collect()
        torch.cuda.empty_cache()
    set_seed(a.seed)
    base, tok, _ = load_base()
    model = PeftModel.from_pretrained(base, str(adapter))
    n = sum(p.numel() for name, p in model.named_parameters() if "lora_" in name)
    if n != cfg["n_params"]:
        raise ValueError(f"Expected {cfg['n_params']} adapter parameters; got {n}")
    model.eval()
    model.config.use_cache = True
    if a.smoke:
        val, test = val[:16], test[:16]
    vp = greedy(model, tok, val, messages, cfg)
    tp = greedy(model, tok, test, messages, cfg)
    acc, slices, templates = score(val, vp)
    actual_hash = write_predictions(out / "submission.csv", test, tp)
    metrics = {"accuracy": round(acc * 100, 2),
               "by_difficulty": {k: round(v * 100, 2) for k, v in slices.items()},
               "by_template": {k: round(v * 100, 2) for k, v in templates.items()},
               "n": len(val), "adapter_parameters": n, "adapter": str(adapter),
               "submission_sha256": actual_hash, "expected_sha256": cfg["expected_sha256"],
               "sha256_matches": actual_hash == cfg["expected_sha256"],
               "smoke": a.smoke}
    (out / "validation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    if not a.smoke and not metrics["sha256_matches"]:
        raise RuntimeError("Submission SHA-256 differs from original; reproduction is NOT verified")
    return metrics
