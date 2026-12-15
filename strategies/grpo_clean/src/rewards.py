"""GRPO reward and step-line helpers.

All our runs train with the starter reward (starter_kit/reward.py arithmetic_reward):
1.0 if correct, 0.1 if the FINAL line parses but is wrong, 0.0 if it does not parse.
Inference never uses this file, only the starter parser.

A step line is "[Step k:] x op y = z" with integers. rft_gen.py uses these helpers to keep only
answers that show one step per operation.
"""
import re

from reward import arithmetic_reward

STEP_RE = re.compile(r"^\s*(?:step\s*\d+\s*:\s*)?\(?\s*-?\d+\s*[-+*x×]\s*-?\d+\s*\)?\s*=\s*(-?\d+)\s*$", re.IGNORECASE)


def n_ops(expression):
    # number of operations, read from the question text only
    return len(re.findall(r"[-+*]", expression))


def step_results(text):
    """Results z of the step lines, in order."""
    out = []
    for line in text.splitlines():
        m = STEP_RE.match(line)
        if m:
            out.append(int(m.group(1)))
    return out


def get_reward(cfg):
    name = cfg.get("reward", "starter")
    if name != "starter":
        raise KeyError(name)
    return arithmetic_reward

