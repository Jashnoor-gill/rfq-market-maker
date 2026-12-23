"""Where else is there PnL in the R6 history? Every effect is sized in bp of expected move and set against the ~4 bp
round trip (2 bp fee each way) plus the walk, and checked on both halves of the history (out of sample).

 1. momentum / mean reversion: autocorrelation of returns at tick lags 1-10 and interval lags 1-5, variance ratios
 2. lead-lag: does any product's return predict another's next return (tick and interval lags 1-2)? top pairs, and
    whether they hold in the other half
 3. formula products vs their legs: does a formula product lag its legs (legs' return at t-1 -> product at t)?
    gap reversion in bp, tails of |gap|
 4. volatility: clustering (autocorrelation of squared returns), boundary tick vs inside ticks, largest jumps
 5. customer flow: all-customer imbalance, noise customers, quantity, informed RFQs on formula products predicting
    their resolved legs (pooling), stacked informed RFQs on one product
usage: python r6gen/alpha_scan.py > results/r6/alpha_scan.txt
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r6lib import load_prices, load_rules, load_rfqs, resolve   # noqa: E402

prods, t, rnd, P = load_prices()
rules = load_rules()
ix = {p: i for i, p in enumerate(prods)}
L = np.log(P)
R = np.diff(L, axis=0)                      # tick returns, 3000 x 300
NI, NP = 50, len(prods)
first = np.array([np.where(rnd == r)[0][0] for r in range(1, 301)])
RI = L[first[1:]] - L[first[:-1]]            # interval returns, 299 x 300
half = len(R) // 2


def ac(x, lag):
    x = x - x.mean(0)
    return (x[lag:] * x[:-lag]).sum(0) / (x * x).sum(0)


print("1. AUTOCORRELATION (mean over products; se ~ 1/sqrt(n))")
for name, X in (("tick", R), ("interval", RI)):
    for grp, cols in (("independent", slice(0, NI)), ("formula", slice(NI, None))):
        a = [ac(X[:, cols], k).mean() for k in range(1, 6 if name == "interval" else 11)]
        print(f"  {name:8s} {grp:11s} lags 1..: " + " ".join(f"{v:+.3f}" for v in a) + f"   (se of a mean ~{1 / np.sqrt(len(X) * (NI if grp == 'independent' else NP - NI)):.3f})")
vr = {}
for h in (5, 10, 50, 100):
    v = np.var(L[h:, :NI] - L[:-h, :NI], axis=0) / (h * np.var(R[:, :NI], axis=0))
    vr[h] = v.mean()
print("  variance ratio, independents (1 = random walk): " + " ".join(f"{h} ticks {v:.3f}" for h, v in vr.items()))

print("\n2. LEAD-LAG: corr(r_i(t-1), r_j(t)), all ordered pairs, ticks and intervals")
for name, X in (("tick", R), ("interval", RI)):
    Z = (X - X.mean(0)) / X.std(0)
    C = Z[:-1].T @ Z[1:] / (len(Z) - 1)
    np.fill_diagonal(C, 0)
    n = len(Z)
    thr = 4 / np.sqrt(n)
    big = np.argwhere(np.abs(C) > thr)
    print(f"  {name}: n {n}, |corr| > {thr:.3f} (4 se) in {len(big)} of {NP * (NP - 1)} pairs (chance ~{NP * (NP - 1) * 6e-5:.0f})")
    # out of sample: the 20 strongest pairs in the first half, in the second half
    h = len(Z) // 2
    Z1 = (X[:h] - X[:h].mean(0)) / X[:h].std(0)
    Z2 = (X[h:] - X[h:].mean(0)) / X[h:].std(0)
    C1 = Z1[:-1].T @ Z1[1:] / (h - 1)
    C2 = Z2[:-1].T @ Z2[1:] / (len(Z2) - 1)
    np.fill_diagonal(C1, 0)
    top = np.dstack(np.unravel_index(np.argsort(-np.abs(C1).ravel())[:20], C1.shape))[0]
    keep = np.mean([np.sign(C1[i, j]) * C2[i, j] for i, j in top])
    print(f"    top-20 first-half pairs: first-half mean |corr| {np.mean([abs(C1[i, j]) for i, j in top]):.3f}, "
          f"second half same sign {keep:+.3f}  (no lead-lag if ~0)")
    for i, j in top[:5]:
        print(f"      {prods[i]} -> {prods[j]}: {C1[i, j]:+.3f} / {C2[i, j]:+.3f}")

print("\n3. FORMULA PRODUCTS VS THEIR LEGS")
F = np.zeros_like(P)
for p, f in rules.items():
    F[:, ix[p]] = P[:, ix[p]] if f is None else sum(w * P[:, ix[q]] for q, w in f.items())
G = np.log(P[:, NI:] / F[:, NI:])           # gap, log
RF = np.diff(np.log(F[:, NI:]), axis=0)      # formula (legs) return
RP = R[:, NI:]                               # product return
b_lag = [np.polyfit(RF[:-1, j], RP[1:, j] - RF[1:, j], 1)[0] for j in range(NP - NI)]
print(f"  product return minus its legs' return at t, on the legs' return at t-1: mean slope {np.mean(b_lag):+.3f}"
      f" (a lag would show as > 0)")
g = G[:-1]
dg = np.diff(G, axis=0)
phi = np.array([np.polyfit(g[:, j], dg[:, j], 1)[0] for j in range(NP - NI)])
sdg = G.std(0) * 1e4
print(f"  gap: sd {np.median(sdg):.2f} bp (median), reversion per tick {np.median(-phi):.3f}; |gap| > 2 sd "
      f"{(np.abs(G) > 2 * G.std(0)).mean() * 100:.1f}% of ticks; 99th pct |gap| {np.median(np.percentile(np.abs(G), 99, axis=0)) * 1e4:.1f} bp")
print(f"  gap capture if traded at |gap| and closed at 0, before costs: 99th pct {np.median(np.percentile(np.abs(G), 99, axis=0)) * 1e4:.1f} bp"
      f" vs round trip 4 bp + walk")

print("\n4. VOLATILITY")
for grp, cols in (("independent", slice(0, NI)), ("formula", slice(NI, None))):
    a = [ac(R[:, cols] ** 2, k).mean() for k in (1, 2, 5, 10, 50)]
    print(f"  squared-return autocorr {grp:11s} lags 1,2,5,10,50: " + " ".join(f"{v:+.3f}" for v in a))
bnd = np.isin(np.arange(len(R)), first[1:] - 1)
print(f"  boundary tick sd / inside sd (independents): {(R[bnd, :NI].std(0) / R[~bnd, :NI].std(0)).mean():.3f}")
Z = R[:, :NI] / R[:, :NI].std(0)
big = np.argwhere(np.abs(Z) > 4)
print(f"  |z| > 4 ticks on independents: {len(big)} (Gaussian expects {Z.size * 6.3e-5:.1f}); "
      f"on boundary ticks {sum(bnd[i] for i, _ in big)}")
for i, j in big[np.argsort(-np.abs(Z[big[:, 0], big[:, 1]]))][:8]:
    print(f"    row {i + 1} interval {rnd[i + 1]} {prods[j]} {R[i, j] * 1e4:+.0f} bp (z {Z[i, j]:+.1f}){' boundary' if bnd[i] else ''}")

print("\n5. CUSTOMER FLOW (5-interval move from the RFQ interval's first row, in bp, signed by the customer's side)")
q = load_rfqs()
INF = {"UU9Y": 1, "FR3J": 1, "CJ2K": 1, "CE3M": -1, "TJ3G": -1, "TN8B": -1}
res = resolve(rules)
rows = []
for o in q:
    it = int(o["interval_id"])
    r0 = first[it - 1]
    if r0 + 50 >= len(L):
        continue
    j = ix[o["product_id"]]
    s = 1 if o["side"] == "BUY" else -1
    rows.append((it, j, s, o["customer_id"], int(o["quantity"]), (L[r0 + 50, j] - L[r0, j]) * 1e4))
it_, j_, s_, c_, q_, m_ = map(np.array, zip(*rows))
sm = s_ * m_
for name, mask in (("noise customers", ~np.isin(c_, list(INF))),
                   ("smart, qty 2/4/10", None), ("dumb, qty 2/4/10", None)):
    if mask is not None:
        print(f"  {name}: {sm[mask].mean():+.2f} bp (se {sm[mask].std() / np.sqrt(mask.sum()):.2f}, n {mask.sum()})")
for role, sg in (("smart", 1), ("dumb", -1)):
    cs = [c for c, v in INF.items() if v == sg]
    print(f"  {role} by qty: " + "  ".join(f"q{qq} {sm[np.isin(c_, cs) & (q_ == qq)].mean():+.1f}" for qq in (2, 4, 10))
          + "   by product: " + "  ".join(f"{nm} {sm[np.isin(c_, cs) & msk].mean():+.1f}" for nm, msk in
                                         (("indep", j_ < NI), ("formula", j_ >= NI))))
# stacking: informed net signal per (interval, product), same-sign stacks
net = {}
for it, j, s, c in zip(it_, j_, s_, c_):
    if c in INF:
        net[(it, j)] = net.get((it, j), 0) + s * INF[c]
mv = {(it, j): m for it, j, m in zip(it_, j_, m_)}
for k in (1, 2, 3):
    vals = [np.sign(v) * mv[key] for key, v in net.items() if abs(v) == k]
    if vals:
        print(f"  |net informed RFQs| = {k} on a product in one interval: {np.mean(vals):+.1f} bp (n {len(vals)})")
# pooling: informed RFQs on formula products predicting each resolved independent leg's move
bm, bw = [], []
for it, j, s, c in zip(it_, j_, s_, c_):
    if c not in INF or j < NI:
        continue
    r0 = first[it - 1]
    for b, w in res[prods[j]].items():
        bj = ix[b]
        bm.append(np.sign(w) * s * INF[c] * (L[r0 + 50, bj] - L[r0, bj]) * 1e4)
        bw.append(abs(w) * P[r0, bj] / P[r0, j])
bm, bw = np.array(bm), np.array(bw)
print(f"  pooling: informed RFQ on a formula product, signed move of each resolved leg: {bm.mean():+.2f} bp "
      f"(se {bm.std() / np.sqrt(len(bm)):.2f}, n {len(bm)}); legs that are >= 30% of the product's value: "
      f"{bm[bw >= .3].mean():+.2f} bp (n {(bw >= .3).sum()})")
# all-customer imbalance per product-interval
imb = {}
for it, j, s in zip(it_, j_, s_):
    imb[(it, j)] = imb.get((it, j), 0) + s
v = np.array([np.sign(x) * mv[k] for k, x in imb.items() if x])
print(f"  all customers' net side on a product in an interval: {v.mean():+.2f} bp (n {len(v)})")
cnt = np.bincount(it_, minlength=301)[1:300]
absr = np.abs(RI[:, :NI]).mean(1)[:299]
print(f"  RFQ count per interval vs that interval's |move| (independents): corr {np.corrcoef(cnt[:len(absr)], absr)[0, 1]:+.3f}")
