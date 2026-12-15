"""Training-only worked solutions, from 48e9e85/src/working.py. Never used at inference."""
import re

from grpo_repro import SHAPES as TEMPLATES

_SHAPE = re.compile(r"\d+")


def mul_digit(a, d):
    """A number below 100 times one digit, by its tens and ones: 57*7=350+49=399 (one-digit products, then a sum
    of a multiple of ten and a number below 100)."""
    if a < 10:
        return f"{a}*{d}={a * d}", a * d
    t, o = divmod(a, 10)
    return f"{a}*{d}={10 * t * d}+{o * d}={a * d}", a * d


def add_split(x, y):
    """x + y by the last two digits and then the hundreds: 3990+513:90+13=103,39+5+1=45,4503."""
    hx, lx = divmod(x, 100)
    hy, ly = divmod(y, 100)
    s = lx + ly
    carry, r = divmod(s, 100)
    h = hx + hy + carry
    return f"{x}+{y}:{lx:02d}+{ly:02d}={s:02d},{hx}+{hy}+{carry}={h},{h * 100 + r}", h * 100 + r


def sub_split(x, e):
    """x - e (e below 100, x at least 100) by the last two digits, with the borrow decision written out first:
    2236-32:36>=32,36-32=04,2204 / 4503-22:03<22,103-22=81,45-1=44,4481."""
    h, low = divmod(x, 100)
    if low >= e:
        return f"{x}-{e}:{low:02d}>={e},{low:02d}-{e}={low - e:02d},{x - e}", x - e
    r = 100 + low - e
    return f"{x}-{e}:{low:02d}<{e},{100 + low}-{e}={r:02d},{h}-1={h - 1},{(h - 1) * 100 + r}", (h - 1) * 100 + r


def sub_always(x, e):
    """x - e (e of two digits, x at least 100), always borrowing a hundred: e from 100, that added to the last two
    digits, then the hundreds less one plus the carry of that sum: 2236-32:100-32=68,36+68=104,22-1+1=22,2204 /
    5304-82:100-82=18,04+18=22,53-1+0=52,5222."""
    h, low = divmod(x, 100)
    c = 100 - e
    s = low + c
    k, r = divmod(s, 100)
    h1 = h - 1 + k
    return f"{x}-{e}:100-{e}={c:02d},{low:02d}+{c:02d}={s:02d},{h}-1+{k}={h1},{h1 * 100 + r}", h1 * 100 + r


SUBTRACTIONS = {"v3_split": sub_split, "v3_always": sub_always}  # the working's prompt -> its subtraction


def work(expression, prompt="v3_split"):
    """The worked solution (without the FINAL line) and its result, for one question of the six templates, in the
    form of `prompt` (v3_split or v3_always: they differ only in the subtraction of a*b-e)."""
    n = [int(x) for x in _SHAPE.findall(expression)]
    t = TEMPLATES.get(_SHAPE.sub(lambda m: f"N{len(m.group())}", expression.strip()))
    if t == "a+b":
        return f"{n[0]}+{n[1]}={n[0] + n[1]}", n[0] + n[1]
    if t == "a-b":
        return f"{n[0]}-{n[1]}={n[0] - n[1]}", n[0] - n[1]
    if t == "a*c":
        return mul_digit(n[0], n[1])
    if t == "a+c*d":
        p = n[1] * n[2]
        return f"{n[1]}*{n[2]}={p}\n{n[0]}+{p}={n[0] + p}", n[0] + p
    if t == "(a-b)*c":
        d = n[0] - n[1]
        line, v = mul_digit(d, n[2])
        return f"{n[0]}-{n[1]}={d}\n{line}", v
    if t == "a*b-e":  # a times the tens digit of b, a times its ones digit, their sum, then minus e: always 4 lines
        a, b, e = n
        tens, ones = divmod(b, 10)
        l1, p_tens = mul_digit(a, tens)
        l2, p_ones = mul_digit(a, ones)
        l3, x = add_split(10 * p_tens, p_ones)
        l4, v = SUBTRACTIONS[prompt](x, e)
        return "\n".join([l1, l2, l3, l4]), v
    raise ValueError(f"no worked solution for {expression!r}")


def solution(expression, answer, prompt="v3_split"):
    """The SFT target for a training question: the working (in the form of `prompt`) and the FINAL line. Refuses
    (raises) if the working does not reach the provided answer."""
    text, v = work(expression, prompt)
    if v != int(answer):
        raise ValueError(f"{expression}: working gives {v}, the provided answer is {answer}")
    return f"{text}\nFINAL: {v}"
