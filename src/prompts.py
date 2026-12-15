"""Prompt templates, picked with the config key `prompt`. A template only ever sees the expression,
never the row id or the difficulty.

starter   the starter kit prompt (starter_kit/reward.py messages)
plain_v1  rules only, no numbers at all. Used for SFT, GRPO and inference in rft_v1 and rft_clean

The gen_* prompts are only used to sample the frozen base model in src/rft_gen.py. They are never
used for training prompts or at inference.
gen_v4 / gen_v5_mul (rft_v1) are kept exactly as they ran for Kaggle submission 3. After that
submission we found that two sub-steps in these worked examples, 31 * 7 and 89 * 4, are test
questions, shown here with their answers. See SUBMISSIONS.md.
gen_v4c / gen_v5c (rft_clean) replace those examples. We checked every one with a script: no example
expression and no sub-step is a train, val or test question, no intermediate or final value is a
train/val answer, and no product equals an a * b - c product in the data.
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


def _chat(examples, rules):
    # same layout as gen_v4: rules in the system turn, one user/assistant pair per example, real question last
    def f(expression):
        m = [{"role": "system", "content": "You solve integer arithmetic.\n" + rules}]
        for q, a in examples:
            m += [{"role": "user", "content": f"Calculate {q}."}, {"role": "assistant", "content": a}]
        return m + [{"role": "user", "content": f"Calculate {expression}."}]
    return f


EX_67 = ("67 * 99 - 91", "Step 1: 67 * 90 = 6030\nStep 2: 67 * 9 = 603\nStep 3: 6030 + 603 = 6633\n"
                          "Step 4: 6633 - 91 = 6542\nFINAL: 6542")
EX_97 = ("97 * 83 - 36", "Step 1: 97 * 80 = 7760\nStep 2: 97 * 3 = 291\nStep 3: 7760 + 291 = 8051\n"
                          "Step 4: 8051 - 36 = 8015\nFINAL: 8015")
gen_v4c = _chat([GEN_EXAMPLES[0], EX_67, GEN_EXAMPLES[2]], PLAIN_RULES)   # all shapes
gen_v5c = _chat([EX_67, EX_97, GEN_MUL_EXAMPLES[2]], PLAIN_RULES)         # a * b - c rows only

PROMPTS = {"starter": starter_messages, "plain_v1": plain_v1, "gen_v4": gen_v4, "gen_v5_mul": gen_v5_mul,
           "gen_v4c": gen_v4c, "gen_v5c": gen_v5c}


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


# Exact wave-7 prompt (training commits 48e9e85 and 86990c9).
V3_SYSTEM_ALWAYS = ('You are a careful arithmetic assistant. Work step by step, one operation per line, without '
 'spaces. Multiply a two-digit number by one digit through its tens and its ones. To multiply by a '
 'two-digit number, multiply by its tens digit and by its ones digit, then add the two results, '
 'the first with a zero written after it. Add or subtract a number of three or four digits in two '
 'parts: first the last two digits, then the hundreds. To subtract a two-digit number from a '
 'number of three or four digits, always borrow a hundred: subtract it from 100, add the result to '
 'the last two digits, then take 1 from the hundreds and add the carry of that sum. After the last '
 'step, write one final line `FINAL: <integer>` and stop.')
V3_DEMOS_ALWAYS = (('47 + 38', '47+38=85\nFINAL: 85'),
 ('68 * 78 - 82',
  '68*7=420+56=476\n'
  '68*8=480+64=544\n'
  '4760+544:60+44=104,47+5+1=53,5304\n'
  '5304-82:100-82=18,04+18=22,53-1+0=52,5222\n'
  'FINAL: 5222'),
 ('55 * 69 - 28',
  '55*6=300+30=330\n'
  '55*9=450+45=495\n'
  '3300+495:00+95=95,33+4+0=37,3795\n'
  '3795-28:100-28=72,95+72=167,37-1+1=37,3767\n'
  'FINAL: 3767'))


def v3_always(expression):
    msgs = [{"role": "system", "content": V3_SYSTEM_ALWAYS}]
    for q, a in V3_DEMOS_ALWAYS:
        msgs += [{"role": "user", "content": f"Calculate {q}."}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": f"Calculate {expression}."}]

PROMPTS["v3_always"] = v3_always
