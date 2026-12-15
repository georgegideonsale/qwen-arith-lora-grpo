"""Compatibility layer for the original src.evaluate CLI.

Reuse the team prompt registry and unmodified course parser. Model loading,
split selection and expression classification follow the original dl-2 code.
"""
import csv
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "starter_kit"))
from reward import INVALID, parse_answer
from src.prompts import get_prompt

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CAP = 1_000_000  # trainable-parameter limit
MAX_NEW_TOKENS = 128  # inference limit in the rules
DATA = os.path.join(ROOT, "data")
DEV_IDS = os.path.join(ROOT, "strategies", "tarun", "dev_ids.txt")


# ---------------------------------------------------------------- data
def read_rows(name):
    """Rows of data/<name>.csv (train, validation or test) as dicts."""
    with open(os.path.join(DATA, f"{name}.csv"), newline="") as f:
        return list(csv.DictReader(f))


TEMPLATES = {"N2 + N2": "a+b", "N2 - N2": "a-b", "N2 * N1": "a*c", "N2 + N1 * N1": "a+c*d",
             "N2 * N2 - N2": "a*b-e", "(N2 - N2) * N1": "(a-b)*c"}
TEMPLATE_ORDER = ["a+b", "a-b", "a*c", "a+c*d", "a*b-e", "(a-b)*c"]


def template(expression):
    """The question's template (analysis only: it never enters a prompt)."""
    shape = re.sub(r"\d+", lambda m: f"N{len(m.group())}", expression.strip())
    return TEMPLATES.get(shape, "other")


def dev_ids():
    with open(DEV_IDS) as f:
        return set(line.strip() for line in f if line.strip())


def split_rows(split):
    """train (all 1,800) | train-dev (1,500: train minus dev) | dev (300) | validation | test."""
    if split in ("train", "validation", "test"):
        return read_rows(split)
    dev = dev_ids()
    rows = read_rows("train")
    if split == "dev":
        return [r for r in rows if r["id"] in dev]
    if split == "train-dev":
        return [r for r in rows if r["id"] not in dev]
    raise ValueError(f"unknown split {split}")


def prompt_messages(name, expression):
    return get_prompt(name)(expression)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


DTYPES = ("auto", "bf16", "fp16", "fp32")


def load_base(device=None, dtype="auto"):
    """The frozen base model and tokenizer (left padding, as in the starter). dtype "auto": bf16 on Ampere+, fp16 on
    older GPUs, fp32 on CPU (smoke tests only); or force "bf16" / "fp16" / "fp32" (e.g. full-precision inference)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dtype != "auto":
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    elif device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation="sdpa").to(device)
    return model, tok, device, dtype
