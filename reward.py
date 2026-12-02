import re


def last_boxed(text):
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = i + (len("\\boxed") if text.startswith("\\boxed", i) else len("\\fbox"))
    if text[j:j + 1] == " ":
        rest = text[j + 1:].split()
        return rest[0].rstrip(".$") if rest else None
    if text[j:j + 1] != "{":
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


def _norm(s):
    for a, b in (("\\left", ""), ("\\right", ""), ("\\!", ""), ("dfrac", "frac"), ("tfrac", "frac"), ("$", "")):
        s = s.replace(a, b)
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    return s.replace(" ", "").rstrip(".")


def math_reward(completion, answer):
    pred = last_boxed(completion)
    if pred is None:
        return 0.0
    if _norm(pred) == _norm(answer):
        return 1.0
    try:
        from math_verify import parse, verify
        return float(verify(parse("\\boxed{" + answer + "}"), parse("\\boxed{" + pred + "}")))
    except Exception:
        return 0.0
