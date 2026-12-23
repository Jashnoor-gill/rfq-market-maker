"""Round 6 helpers: load history, rules, specs, groups."""
import csv, re, sys, collections
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
R6 = ROOT / "r6"

def load_prices():
    r = list(csv.reader(open(R6 / "r6_data.csv")))
    h = r[0]; d = np.array([[float(x) for x in row] for row in r[1:]])
    return h[3:], d[:, 0], d[:, 1].astype(int), d[:, 3:]

def load_rfqs():
    return list(csv.DictReader(open(R6 / "r6_rfqs.csv")))

def load_rules():
    rules = {}
    for row in csv.DictReader(open(R6 / "r6_settlement_rules.csv")):
        s = row["settlement"].strip()
        if s == "LAST_PRICE":
            rules[row["product"]] = None
            continue
        f = {}
        for term in s.split("+"):
            term = term.strip()
            m = re.fullmatch(r"(?:([0-9.]+)\*)?(A\d{3})", term)
            assert m, term
            f[m.group(2)] = f.get(m.group(2), 0.0) + float(m.group(1) or 1)
        rules[row["product"]] = f
    return rules

def load_specs():
    sys.path.insert(0, str(ROOT))
    src = (R6 / "r6_exchange.py").read_text()
    ns = {}
    body = src[src.index("\nPRODUCT_SPECS = {"):src.index("def build")]
    exec(body, ns)
    return ns["PRODUCT_SPECS"], ns["PRODUCT_GROUPS"]

def resolve(rules):
    """Each product as a linear combination of independent products."""
    out = {}
    def go(p):
        if p in out: return out[p]
        f = rules[p]
        if f is None: out[p] = {p: 1.0}; return out[p]
        acc = collections.defaultdict(float)
        for q, w in f.items():
            for b, v in go(q).items(): acc[b] += w * v
        out[p] = dict(acc); return out[p]
    for p in rules: go(p)
    return out

def depth(rules):
    dd = {}
    def go(p):
        if p not in dd:
            dd[p] = 0 if rules[p] is None else 1 + max(go(q) for q in rules[p])
        return dd[p]
    for p in rules: go(p)
    return dd
