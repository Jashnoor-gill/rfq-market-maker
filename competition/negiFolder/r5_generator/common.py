"""Shared loader: R5 history, settlement rules, expanded base weights. Reads ./r5 next to this file."""
import re, os, csv, numpy as np, pandas as pd
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r5")
D = pd.read_csv(os.path.join(DATA, "r5_data.csv")); P = [c for c in D.columns if c.startswith("P")]
X = D[P].values.astype(float)                       # (3001, 300)
R = pd.read_csv(os.path.join(DATA, "r5_rfqs.csv"))
rules = {r["product"]: r["settlement"] for r in csv.DictReader(open(os.path.join(DATA, "r5_settlement_rules.csv"), newline=""))}
idx = {p: i for i, p in enumerate(P)}
NP = len(P)
BASES = [p for p in P if rules[p] == "LAST_PRICE"]; NB = len(BASES); bi = {b: i for i, b in enumerate(BASES)}
assert NB == 50 and BASES == P[:NB]
CUSTOMERS = sorted(R.customer_id.unique())
def parse(rule):
    rand = (0.0, 0.0); m = re.search(r"rand\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", rule)
    if m: rand = (float(m.group(1)), float(m.group(2))); rule = rule.replace(m.group(0), "0")
    rule = rule.replace(" ", "").replace("-", "+-"); w = {}; c = 0.0
    for t in [t for t in rule.split("+") if t]:
        mm = re.fullmatch(r"(-?[\d.]*)\*?(P\d{3})", t)
        if mm:
            k = mm.group(1); k = 1.0 if k in ("", "+") else (-1.0 if k == "-" else float(k)); w[mm.group(2)] = w.get(mm.group(2), 0) + k
        else: c += float(t)
    return w, c, rand
exp = {}
def expand(p):
    if p in exp: return exp[p]
    if rules[p] == "LAST_PRICE": exp[p] = ({p: 1.0}, 0.0, (0.0, 0.0)); return exp[p]
    w, c, (lo, hi) = parse(rules[p]); W = {}; C = c; L = lo; H = hi
    for q, k in w.items():
        wq, cq, (l2, h2) = expand(q)
        for b, v in wq.items(): W[b] = W.get(b, 0) + k * v
        C += k * cq; L += k * l2 if k >= 0 else k * h2; H += k * h2 if k >= 0 else k * l2
    exp[p] = (W, C, (L, H)); return exp[p]
for p in P: expand(p)
A = np.zeros((NP, NB)); const = np.zeros(NP); rmid = np.zeros(NP)
for p in P:
    W, C, (lo, hi) = exp[p]; const[idx[p]] = C; rmid[idx[p]] = (lo + hi) / 2
    for b, v in W.items(): A[idx[p], bi[b]] = v
DIRECT = np.zeros((NP, NP)); DCONST = np.zeros(NP); LEVEL = np.zeros(NP, int)
for p in P[NB:]:
    w, c, (lo, hi) = parse(rules[p]); i = idx[p]; DCONST[i] = c + (lo + hi) / 2
    for q, k in w.items(): DIRECT[i, idx[q]] += k
for _ in range(30):
    for i in range(NB, NP): LEVEL[i] = 1 + max(LEVEL[j] for j in np.nonzero(DIRECT[i])[0])
