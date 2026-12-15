import argparse, re
from pathlib import Path
from typing import Optional
import pandas as pd
import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_NAME = 'Qwen/Qwen2.5-0.5B-Instruct'
MAX_NEW_TOKENS = 128
SYSTEM_PROMPT = 'Solve the integer arithmetic problem step by step concisely, following standard order of operations.\nShow every intermediate calculation clearly. For two-digit multiplication, split numbers into tens and ones before adding.\nEnd your response with a separate final line in the exact format:\nFINAL: <integer>'
FINAL_LINE_RE = re.compile('FINAL:\\s*([+-]?\\d+)')

def format_prompt(tok, expr):
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": f"Calculate: {expr}"}], tokenize=False, add_generation_prompt=True)

def parse_final_answer(text) -> Optional[int]:
    lines = [l.strip() for l in (text or "").strip().splitlines() if l.strip()]
    if not lines: return None
    m = FINAL_LINE_RE.fullmatch(lines[-1])
    return int(m.group(1)) if m else None

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter_dir", type=Path, default=Path("./final_adapter"))
    p.add_argument("--test_csv", type=Path, default=Path("./test.csv"))
    p.add_argument("--output_csv", type=Path, default=Path("./submission.csv"))
    a = p.parse_args()
    maj, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    dtype = torch.bfloat16 if (maj >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    try: base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, dtype=dtype, device_map="auto")
    except TypeError: base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, torch_dtype=dtype, device_map="auto")
    mdl = PeftModel.from_pretrained(base, str(a.adapter_dir)); mdl.eval()
    df = pd.read_csv(a.test_csv)
    preds = []
    for _, r in tqdm(df.iterrows(), total=len(df)):
        inp = tok(format_prompt(tok, r["expression"]), return_tensors="pt").to(mdl.device)
        out = mdl.generate(**inp, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        ans = parse_final_answer(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))
        preds.append({"id": r["id"], "answer": int(ans) if ans is not None else -999999})
    pd.DataFrame(preds).to_csv(a.output_csv, index=False)

if __name__ == "__main__":
    main()
