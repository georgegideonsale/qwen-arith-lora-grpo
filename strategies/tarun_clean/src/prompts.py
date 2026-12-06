"""Prompt templates, picked with the config key `prompt`. A template only ever sees the expression,
never the row id or the difficulty.

starter   the starter kit prompt (starter_kit/reward.py messages)
plain_v1  rules only, no numbers at all. Used for SFT, GRPO and inference in rft_v1

gen_v4 / gen_v5_mul are only used to sample the frozen base model in src/rft_gen.py. They are never
used for training prompts or at inference. They are kept exactly as they ran for rft_v1 (Kaggle
submission 3). After that submission we found that two sub-steps in these worked examples,
31 * 7 and 89 * 4, are test questions, shown here with their answers. See SUBMISSIONS.md.
The answer parser is always parse_answer from starter_kit/reward.py, unchanged.
"""
from reward import messages as starter_messages

# a two-digit x two-digit product gets split: a * bc = a * b0 + a * c
PLAIN_RULES = ("Work one operation per line, written as: Step k: x op y = z\n"
               "Order: parentheses first, then multiplication, then addition and subtraction from left to right.\n"
               "To multiply two two-digit numbers, split the second number into tens and ones, multiply each part, "
               "then add the two parts.\n"
               "End with a separate line FINAL: followed by the integer answer.")


def plain_v1(expression):
    return [{"role": "user", "content": f"Calculate {expression}.\n{PLAIN_RULES}"}]


# gen_v4: all shapes. Rules in the system turn, each worked example as its own user/assistant pair,
# the real question last.
GEN_EXAMPLES = [("58 + 61 * 8", "Step 1: 61 * 8 = 488\nStep 2: 58 + 488 = 546\nFINAL: 546"),
                ("31 * 27 - 32", "Step 1: 31 * 20 = 620\nStep 2: 31 * 7 = 217\nStep 3: 620 + 217 = 837\n"
                                 "Step 4: 837 - 32 = 805\nFINAL: 805"),
                ("(274 - 45) * 3", "Step 1: 274 - 45 = 229\nStep 2: 229 * 3 = 687\nFINAL: 687")]


def gen_v4(expression):
    m = [{"role": "system", "content": "You solve integer arithmetic.\n" + PLAIN_RULES}]
    for q, a in GEN_EXAMPLES:
        m += [{"role": "user", "content": f"Calculate {q}."}, {"role": "assistant", "content": a}]
    return m + [{"role": "user", "content": f"Calculate {expression}."}]


# gen_v5_mul: a * b - c rows only. gen_v4 gave 0 split-product answers among its 592 kept samples
# of this shape, so this prompt only shows the split format.
GEN_MUL_EXAMPLES = [("31 * 27 - 32", "Step 1: 31 * 20 = 620\nStep 2: 31 * 7 = 217\nStep 3: 620 + 217 = 837\n"
                                     "Step 4: 837 - 32 = 805\nFINAL: 805"),
                    ("89 * 44 - 25", "Step 1: 89 * 40 = 3560\nStep 2: 89 * 4 = 356\nStep 3: 3560 + 356 = 3916\n"
                                     "Step 4: 3916 - 25 = 3891\nFINAL: 3891"),
                    ("71 * 79 - 32", "Step 1: 71 * 70 = 4970\nStep 2: 71 * 9 = 639\nStep 3: 4970 + 639 = 5609\n"
                                     "Step 4: 5609 - 32 = 5577\nFINAL: 5577")]


def gen_v5_mul(expression):
    m = [{"role": "system", "content": "You solve integer arithmetic.\n" + PLAIN_RULES}]
    for q, a in GEN_MUL_EXAMPLES:
        m += [{"role": "user", "content": f"Calculate {q}."}, {"role": "assistant", "content": a}]
    return m + [{"role": "user", "content": f"Calculate {expression}."}]


PROMPTS = {"starter": starter_messages, "plain_v1": plain_v1, "gen_v4": gen_v4, "gen_v5_mul": gen_v5_mul}


def get_prompt(name="starter"):
    return PROMPTS[name]


# Historical GRPO prompts, kept verbatim from the training commits.

def steps_demo2(expression):
    messages = [{'role': 'system',
      'content': 'You are a careful arithmetic assistant. Work step by step, one operation per line, '
                 'written as `a op b = c`. Follow the order of operations: brackets first, then '
                 'multiplication, then addition and subtraction. To multiply by a two-digit number, '
                 'split it into tens and ones, for example 66 * 78 = 66 * 70 + 66 * 8 = 4620 + 528 = '
                 '5148. After the last step, write one final line `FINAL: <integer>` and stop.'},
     {'role': 'user', 'content': 'Calculate 47 + 38.'},
     {'role': 'assistant', 'content': '47 + 38 = 85\nFINAL: 85'},
     {'role': 'user', 'content': 'Calculate 23 * 14 - 37.'},
     {'role': 'assistant',
      'content': '23 * 14 = 23 * 10 + 23 * 4 = 230 + 92 = 322\n322 - 37 = 285\nFINAL: 285'}]
    return messages + [{"role": "user", "content": f"Calculate {expression}."}]

PROMPTS['steps_demo2'] = steps_demo2

def v2_plain4(expression):
    messages = [{'role': 'system',
      'content': 'You are a careful arithmetic assistant. Work step by step, one operation per line, '
                 'written as `a op b = c`. Follow the order of operations: brackets first, then '
                 'multiplication, then addition and subtraction. To multiply by a two-digit number, '
                 'split it into tens and ones, for example 23 * 14 = 23 * 10 + 23 * 4 = 230 + 92 = '
                 '322. After the last step, write one final line `FINAL: <integer>` and stop.'},
     {'role': 'user', 'content': 'Calculate 47 + 38.'},
     {'role': 'assistant', 'content': '47 + 38 = 85\nFINAL: 85'},
     {'role': 'user', 'content': 'Calculate 23 * 14 - 37.'},
     {'role': 'assistant',
      'content': '23 * 14 = 23 * 10 + 23 * 4 = 230 + 92 = 322\n322 - 37 = 285\nFINAL: 285'},
     {'role': 'user', 'content': 'Calculate 68 * 78 - 82.'},
     {'role': 'assistant',
      'content': '68 * 78 = 68 * 70 + 68 * 8 = 4760 + 544 = 5304\n5304 - 82 = 5222\nFINAL: 5222'}]
    return messages + [{"role": "user", "content": f"Calculate {expression}."}]

PROMPTS['v2_plain4'] = v2_plain4


# Clean version of v2_plain4, used by strategies/tarun_clean.

def v2_plain4c(expression):
    """v2_plain4 with new numbers in the system example and the worked examples (57 + 38, 29 * 19 - 36,
    64 * 83 - 88). No number or step in them matches a validation or test question. Same wording, format and count."""
    messages = [{'role': 'system',
      'content': 'You are a careful arithmetic assistant. Work step by step, one operation per line, '
                 'written as `a op b = c`. Follow the order of operations: brackets first, then '
                 'multiplication, then addition and subtraction. To multiply by a two-digit number, '
                 'split it into tens and ones, for example 29 * 19 = 29 * 10 + 29 * 9 = 290 + 261 = '
                 '551. After the last step, write one final line `FINAL: <integer>` and stop.'},
     {'role': 'user', 'content': 'Calculate 57 + 38.'},
     {'role': 'assistant', 'content': '57 + 38 = 95\nFINAL: 95'},
     {'role': 'user', 'content': 'Calculate 29 * 19 - 36.'},
     {'role': 'assistant',
      'content': '29 * 19 = 29 * 10 + 29 * 9 = 290 + 261 = 551\n551 - 36 = 515\nFINAL: 515'},
     {'role': 'user', 'content': 'Calculate 64 * 83 - 88.'},
     {'role': 'assistant',
      'content': '64 * 83 = 64 * 80 + 64 * 3 = 5120 + 192 = 5312\n5312 - 88 = 5224\nFINAL: 5224'}]
    return messages + [{"role": "user", "content": f"Calculate {expression}."}]

PROMPTS['v2_plain4c'] = v2_plain4c
