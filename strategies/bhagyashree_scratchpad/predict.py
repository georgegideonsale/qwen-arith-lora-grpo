import argparse
import re
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 128
SYSTEM_PROMPT = (
    "Solve the integer arithmetic problem step by step concisely, "
    "following standard order of operations.\n"
    "Show every intermediate calculation clearly. For two-digit multiplication, "
    "split numbers into tens and ones before adding.\n"
    "End your response with a separate final line in the exact format:\n"
    "FINAL: <integer>"
)
FINAL_LINE_RE = re.compile(r"FINAL:\s*([+-]?\d+)")


def format_prompt(tok, expr):
    return tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Calculate: {expr}"},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def parse_final_answer(text) -> Optional[int]:
    lines = [line.strip() for line in (text or "").strip().splitlines() if line.strip()]
    if not lines:
        return None
    match = FINAL_LINE_RE.fullmatch(lines[-1])
    return int(match.group(1)) if match else None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_dir", type=Path, default=Path("./final_adapter"))
    parser.add_argument("--test_csv", type=Path, default=Path("./test.csv"))
    parser.add_argument("--output_csv", type=Path, default=Path("./submission.csv"))
    args = parser.parse_args()

    major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    dtype = torch.bfloat16 if major >= 8 and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, dtype=dtype, device_map="auto")
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, torch_dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(base, str(args.adapter_dir))
    model.eval()

    test = pd.read_csv(args.test_csv)
    predictions = []
    for _, row in tqdm(test.iterrows(), total=len(test)):
        inputs = tokenizer(format_prompt(tokenizer, row["expression"]), return_tensors="pt").to(model.device)
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        answer = parse_final_answer(tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True))
        predictions.append({"id": row["id"], "answer": int(answer) if answer is not None else -999999})
    pd.DataFrame(predictions).to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
