"""S3 SFT warm-start replay, adapted from training commit 48e9e85.
Uses shared model/PEFT loading, original completion-only loss and training-only targets.
"""
import json
import math
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

from grpo_repro import historical_template
from sft_working import solution

def encode(tok, messages, expression, target):
    """(prompt ids, target ids): the chat-template prompt with the generation header, then the target and the
    end-of-turn token, exactly the tokens the model reads and writes at inference."""
    msgs = messages(expression)
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": target}], tokenize=False)
    end = full[len(p) + len(target):]  # what the template writes after the answer: "<|im_end|>\n" for Qwen2.5
    if not full.startswith(p + target) or not end.strip():
        raise ValueError("unexpected chat template")
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    t_ids = tok(target + end.rstrip("\n"), add_special_tokens=False)["input_ids"]
    if tok(p + target + end.rstrip("\n"), add_special_tokens=False)["input_ids"] != p_ids + t_ids:
        raise ValueError("prompt and target do not tokenize apart cleanly")
    return p_ids, t_ids


def completion_loss(model, ids, mask, labels, n_tokens, autocast=None):
    """Summed cross-entropy of the target tokens (labels != -100), divided by n_tokens. The logits are computed only
    at the positions that predict a target token, from the first target's predecessor to the last target's (about
    110 of the ~580 positions here; the prompt's own positions carry no loss). Full logits for 16 examples of 580
    tokens take 5.6 GB per fp32 copy, and the first wave-6 SFT jobs ran out of GPU memory computing them. Same loss
    and gradients as the full computation (tests/test_sft.py)."""
    import contextlib
    import torch
    has = labels[:, 1:] != -100  # position j predicts token j + 1
    cols = has.any(0).nonzero().squeeze(1)
    start, end = int(cols.min()), int(cols.max()) + 1
    keep = torch.arange(start, end, device=ids.device)
    with autocast() if autocast else contextlib.nullcontext():
        logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits.float()
    target = labels[:, start + 1:end + 1]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                             ignore_index=-100, reduction="sum") / n_tokens


def train_sft(cfg, run, rows, messages, load_base, make_peft):
    import torch
    from transformers import get_scheduler, set_seed

    root = Path(__file__).resolve().parent.parent
    archived = json.loads((root / cfg["sft_config"]).read_text())
    a = SimpleNamespace(**archived)
    a.out = str(Path(run.out) / "sft")
    if Path(a.out).exists() and any(Path(a.out).iterdir()):
        raise RuntimeError("Choose a fresh output path; no implicit SFT resume")
    if a.seed != run.seed or a.prompt != cfg["prompt"]:
        raise ValueError("SFT and GRPO seed/prompt must match")
    if run.smoke:
        a.max_steps = 2
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    model, tok, bf16 = load_base()
    device, dtype = "cuda", torch.bfloat16 if bf16 else torch.float16
    model, n_params = make_peft(cfg, model)
    if n_params != a.n_params:
        raise ValueError("Unexpected SFT parameter count")
    if a.source != "script" or a.prompt != "v3_always" or a.weights != "a*b-e=2":
        raise ValueError("Only the archived S3 SFT recipe is supported")
    examples = []
    for r in rows:
        target = solution(r["expression"], r["answer"], a.prompt)
        w = 2 if historical_template(r["expression"]) == "a*b-e" else 1
        examples += [encode(tok, messages, r["expression"], target)] * w
    if len(rows) != a.n_questions or len(examples) != a.n_examples:
        raise ValueError("Unexpected archived SFT row or example count")
    longest = max(len(t) for _, t in examples)
    if longest != a.longest_target_tokens:
        raise ValueError(f"Archived maximum target length differs: {longest}")
    accum = a.batch_size // a.micro_batch
    steps_per_epoch = len(examples) // a.batch_size
    total = steps_per_epoch * a.epochs if a.max_steps < 0 else min(a.max_steps, steps_per_epoch * a.epochs)
    config = dict(vars(a), total_steps=total)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps(config), flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = get_scheduler(a.scheduler, opt, num_warmup_steps=a.warmup_steps, num_training_steps=total)
    pad = tok.pad_token_id

    def autocast():  # bf16 compute on the GPU, as in GRPO training (fp32 adapters); plain fp32 on the CPU
        if device == "cuda" and dtype != torch.float32:
            return torch.autocast("cuda", dtype=dtype)
        return torch.autocast("cpu", enabled=False)

    def batch_tensors(chunk):
        n = max(len(p) + len(t) for p, t in chunk)
        ids = torch.full((len(chunk), n), pad, dtype=torch.long)
        labels = torch.full((len(chunk), n), -100, dtype=torch.long)
        mask = torch.zeros((len(chunk), n), dtype=torch.long)
        for i, (p, t) in enumerate(chunk):  # right padding: training only
            ids[i, :len(p) + len(t)] = torch.tensor(p + t)
            labels[i, len(p):len(p) + len(t)] = torch.tensor(t)
            mask[i, :len(p) + len(t)] = 1
        return ids.to(device), mask.to(device), labels.to(device)

    rng = random.Random(a.seed)
    history, step = [], 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model.train()
    for epoch in range(a.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for s in range(steps_per_epoch):
            if step >= total:
                break
            batch = [examples[i] for i in order[s * a.batch_size:(s + 1) * a.batch_size]]
            n_tokens = sum(len(t) for _, t in batch)
            loss_sum = 0.0
            for k in range(accum):
                ids, mask, labels = batch_tensors(batch[k * a.micro_batch:(k + 1) * a.micro_batch])
                # token-level mean over the whole optimizer step (each target token counts once)
                loss = completion_loss(model, ids, mask, labels, n_tokens, autocast)
                loss.backward()
                loss_sum += loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            history.append({"step": step, "epoch": round(epoch + (s + 1) / steps_per_epoch, 3), "loss": loss_sum,
                            "grad_norm": grad_norm, "lr": sched.get_last_lr()[0], "target_tokens": n_tokens})
            if step % 10 == 0 or step == 1:
                print(json.dumps(history[-1]), flush=True)
        if step >= total:
            break
        if epoch < a.epochs - 1:  # the last epoch's adapter is adapter/
            model.save_pretrained(os.path.join(a.out, f"checkpoint-{step}"))
    seconds = time.monotonic() - start
    model.save_pretrained(os.path.join(a.out, "adapter"))
    tok.save_pretrained(os.path.join(a.out, "adapter"))
    with open(os.path.join(a.out, "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    stats = {"trainable_parameters": n_params, "seconds": round(seconds, 1), "steps": step,
             "final_loss": history[-1]["loss"] if history else math.nan,
             "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
             "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
             "torch": torch.__version__}
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats), flush=True)

    return Path(a.out) / "adapter"
