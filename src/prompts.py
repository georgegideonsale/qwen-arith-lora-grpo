"""Prompt templates, picked with the config key `prompt`. A template only ever sees the expression,
never the row id or the difficulty.

starter   the starter kit prompt (starter_kit/reward.py messages)
steps_v1  one line per operation, then FINAL. Its one example, (43 - 17) * 6, is the example from
          the competition page, so it adds no new labeled problem
plain_v1  rules only, no numbers at all. Used for SFT and inference in the RFT runs

gen_v4c / gen_v5c are only used to sample the frozen base model in src/rft_gen.py. They are never
used at inference. We checked every worked example below with a script: no example expression and
no sub-step (like 67 * 9) is a train, val or test question, no intermediate or final value is a
train/val answer, and no product equals an N*N-N product in the data.
The answer parser is always parse_answer from starter_kit/reward.py, unchanged.
"""
from reward import messages as starter_messages

STEPS_V1 = ("Calculate {expr}. Use standard order of operations: work inside parentheses first, then multiplication, "
            "then addition and subtraction from left to right. Write one line per operation in the form a op b = c. "
            "Then end with a separate line FINAL: followed by the integer answer. For example, for (43 - 17) * 6 write:\n"
            "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156")


def steps_v1(expression):
    return [{"role": "user", "content": STEPS_V1.format(expr=expression)}]


# a two-digit x two-digit product gets split: a * bc = a * b0 + a * c
PLAIN_RULES = ("Work one operation per line, written as: Step k: x op y = z\n"
               "Order: parentheses first, then multiplication, then addition and subtraction from left to right.\n"
               "To multiply two two-digit numbers, split the second number into tens and ones, multiply each part, "
               "then add the two parts.\n"
               "End with a separate line FINAL: followed by the integer answer.")


def plain_v1(expression):
    return [{"role": "user", "content": f"Calculate {expression}.\n{PLAIN_RULES}"}]


def _chat(examples, rules):
    # rules in the system turn, each worked example as its own user/assistant pair, real question last
    def f(expression):
        m = [{"role": "system", "content": "You solve integer arithmetic.\n" + rules}]
        for q, a in examples:
            m += [{"role": "user", "content": f"Calculate {q}."}, {"role": "assistant", "content": a}]
        return m + [{"role": "user", "content": f"Calculate {expression}."}]
    return f


EX_ADD = ("58 + 61 * 8", "Step 1: 61 * 8 = 488\nStep 2: 58 + 488 = 546\nFINAL: 546")
EX_PAREN = ("(274 - 45) * 3", "Step 1: 274 - 45 = 229\nStep 2: 229 * 3 = 687\nFINAL: 687")
EX_67 = ("67 * 99 - 91", "Step 1: 67 * 90 = 6030\nStep 2: 67 * 9 = 603\nStep 3: 6030 + 603 = 6633\n"
                          "Step 4: 6633 - 91 = 6542\nFINAL: 6542")
EX_97 = ("97 * 83 - 36", "Step 1: 97 * 80 = 7760\nStep 2: 97 * 3 = 291\nStep 3: 7760 + 291 = 8051\n"
                          "Step 4: 8051 - 36 = 8015\nFINAL: 8015")
EX_71 = ("71 * 79 - 32", "Step 1: 71 * 70 = 4970\nStep 2: 71 * 9 = 639\nStep 3: 4970 + 639 = 5609\n"
                          "Step 4: 5609 - 32 = 5577\nFINAL: 5577")

gen_v4c = _chat([EX_ADD, EX_67, EX_PAREN], PLAIN_RULES)   # all shapes
gen_v5c = _chat([EX_67, EX_97, EX_71], PLAIN_RULES)       # N*N-N rows only (split product)

PROMPTS = {"starter": starter_messages, "steps_v1": steps_v1, "plain_v1": plain_v1,
           "gen_v4c": gen_v4c, "gen_v5c": gen_v5c}


def get_prompt(name="starter"):
    return PROMPTS[name]
