"""Settlement rules as text: LAST_PRICE or a linear formula such as "2*A", "A - 0.5*B + 3" or
"A + rand(0, 10)".

Grammar (whitespace is ignored):
    formula := ["+" | "-"] term (("+" | "-") term)*
    term    := NUMBER | PRODUCT | NUMBER "*" PRODUCT | PRODUCT "*" NUMBER | "rand(" NUMBER "," NUMBER ")"
Products are names such as A, B, BASKET_1. Parentheses (other than rand's), division, and products of
two names are not supported. rand(lo, hi) is a uniform random number in [lo, hi], drawn once per
session at settlement; a formula has at most one, and "- rand(lo, hi)" is rand(-hi, -lo).
"""
from decimal import Decimal
import re

from rfq.models import CONSTANT, LAST_PRICE, RANDOM

_TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d*)?|\.\d+)|([A-Za-z_][A-Za-z0-9_]*)|(\S))")
GRAMMAR_HELP = "use terms like 2*A, A*2, -0.5*B, A, 3 or rand(0, 10), joined by + and -"


def exact_number(value):
    """The shortest plain decimal that parses back to exactly this float (12664.48, 0.00001, 2)."""
    return format(Decimal(repr(float(value))).normalize(), "f")


def format_settlement(rule, exact=False):
    """Rule text. By default numbers are written with 6 significant figures (%g), as Rounds 1-5 were
    published; exact=True writes every number at full precision, so the text parses back to exactly
    the same rule (Round 6 onwards)."""
    if rule == LAST_PRICE:
        return LAST_PRICE
    number = exact_number if exact else (lambda value: f"{value:g}")
    parts = []
    for ref, weight in rule.items():
        if ref == RANDOM:
            parts.append(f"+ rand({number(weight[0])}, {number(weight[1])})")
            continue
        sign = "-" if weight < 0 else "+"
        size = abs(weight)
        if ref == CONSTANT:
            text = number(size)
        else:
            text = ref if size == 1 else f"{number(size)}*{ref}"
        parts.append(f"{sign} {text}")
    result = " ".join(parts)
    return result[2:] if result.startswith("+ ") else "-" + result[2:]


def _tokens(text):
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if not match or match.end() == position:
            break
        number, name, symbol = match.groups()
        if number is not None:
            yield "number", float(number)
        elif name is not None:
            yield "name", name
        elif symbol is not None:
            yield symbol, symbol
        position = match.end()


def parse_settlement(text):
    """'LAST_PRICE' or a linear formula -> LAST_PRICE or {product or CONSTANT: weight}."""
    original = text
    text = text.strip()
    if text.upper() == LAST_PRICE:
        return LAST_PRICE

    def fail(reason):
        raise ValueError(f"cannot parse settlement formula {original!r}: {reason}; {GRAMMAR_HELP}")

    tokens = list(_tokens(text))
    if not tokens:
        fail("it is empty")
    rule, index = {}, 0
    while index < len(tokens):
        sign = 1.0
        if tokens[index][0] in "+-":
            sign = -1.0 if tokens[index][0] == "-" else 1.0
            index += 1
        elif index > 0:
            shown = f"{tokens[index][1]:g}" if tokens[index][0] == "number" else repr(tokens[index][1])
            fail(f"expected + or - before {shown}")
        if index >= len(tokens):
            fail("it ends with an operator")
        kind, value = tokens[index]
        index += 1
        coefficient, name = 1.0, None
        if kind == "name" and value.lower() == "rand" and index < len(tokens) and tokens[index][0] == "(":
            index = _parse_rand(tokens, index, sign, rule, fail)
            continue
        if kind == "number":
            coefficient = value
            if index < len(tokens) and tokens[index][0] == "*":
                if index + 1 >= len(tokens) or tokens[index + 1][0] != "name":
                    fail("'*' must be followed by a product name")
                name = tokens[index + 1][1]
                index += 2
            elif index < len(tokens) and tokens[index][0] == "name":
                follower = tokens[index][1]
                if follower[0] in "eE_":
                    fail("write numbers in plain decimal form (0.001, not 1e-3; 1000, not 1_000)")
                fail(f"write {value:g}*{follower} with an explicit '*'")
        elif kind == "name":
            name = value
            if index < len(tokens) and tokens[index][0] == "*":
                if index + 1 >= len(tokens) or tokens[index + 1][0] != "number":
                    fail("'*' after a product must be followed by a number")
                coefficient = tokens[index + 1][1]
                index += 2
        else:
            fail(f"unexpected {value!r}")
        key = CONSTANT if name is None else name
        rule[key] = rule.get(key, 0.0) + sign * coefficient
    return rule


def _parse_rand(tokens, index, sign, rule, fail):
    """tokens[index] is the "(" after rand: parse "(lo, hi)" into rule[RANDOM]; return the next index."""
    bounds, index = [], index + 1
    for closer in (",", ")"):
        negative = index < len(tokens) and tokens[index][0] == "-"
        if index < len(tokens) and tokens[index][0] in "+-":
            index += 1
        if index >= len(tokens) or tokens[index][0] != "number":
            fail("write rand(lo, hi) with two numbers")
        bounds.append(-tokens[index][1] if negative else tokens[index][1])
        if index + 1 >= len(tokens) or tokens[index + 1][0] != closer:
            fail(f"expected {closer!r} in rand(lo, hi)")
        index += 2
    low, high = bounds
    if not low < high:
        fail("rand(lo, hi) needs lo < hi")
    if RANDOM in rule:
        fail("a formula may use rand() only once")
    rule[RANDOM] = (low, high) if sign > 0 else (-high, -low)
    return index
