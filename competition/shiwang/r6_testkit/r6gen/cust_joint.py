"""Joint 12-customer fit (R3 method): product returns on every customer's flow at once.

Model (note.md): a customer's side agrees with the sign of the fair move over H intervals with prob x.
With per-interval returns standardised to sd 1 and H = 5, E[side x r_u] = (2x - 1) sqrt(2/pi) sqrt(H) / H for
each interval u in the window, so x = 0.5 + beta / (2 * 0.3568) for a per-RFQ coefficient beta.
Parts: A window regression (y = z-return of one interval, X = each customer's flow in the 5 intervals ending
there), B lag profile (one coefficient per customer per lag -3..8, leads are placebos), C halves and qty
weighting, D binomial fit of x with a common horizon, E equal-strength tests.
"""
import sys, collections; sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
import numpy as np
from r6lib import *

prods, t, rnd, P = load_prices(); q = load_rfqs(); rules = load_rules()
ix = {p: i for i, p in enumerate(prods)}; NP = len(prods); H = 5
first = np.array([np.where(rnd == r)[0][0] for r in range(1, rnd.max() + 1)])   # interval r -> row first[r-1]
L = np.log(P)
R = L[first[1:]] - L[first[:-1]]                      # R[u-1, p]: return over interval u (u = 1..300)
Z = (R - R.mean(0)) / R.std(0)                        # standardised per product
NI = R.shape[0]
cust = sorted({x["customer_id"] for x in q}); ci = {c: i for i, c in enumerate(cust)}; NC = len(cust)
F = np.zeros((NC, NI + 1, NP)); FQ = np.zeros_like(F)  # F[c, t-1, p] = sum of sides in interval t
for x in q:
    s = 1 if x["side"] == "BUY" else -1; k = (ci[x["customer_id"]], int(x["interval_id"]) - 1, ix[x["product_id"]])
    F[k] += s; FQ[k] += s * int(x["quantity"])
K = (2 / np.pi) ** 0.5 * H ** 0.5 / H                 # beta -> x conversion
SMART, CONTRA = ["UU9Y", "FR3J", "CJ2K"], ["TJ3G", "CE3M", "TN8B"]
role = lambda c: "smart" if c in SMART else "contra" if c in CONTRA else "noise"

def lagged(Fm, k):
    """Flow k intervals before each return interval u (k < 0: after), aligned to Z rows."""
    out = np.zeros((NC, NI, NP))
    for u in range(NI):
        tt = u - k
        if 0 <= tt < NI: out[:, u] = Fm[:, tt]
    return out

def ols(X, y):
    X = X - X.mean(0); y = y - y.mean()                 # demean both sides (R3 lesson)
    b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
    cov = np.linalg.inv(X.T @ X) * (e @ e) / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(cov))

def window(Fm, rows):
    W = sum(lagged(Fm, k) for k in range(H))           # flows of intervals u-4..u
    X = W[:, rows].reshape(NC, -1).T; y = Z[rows].reshape(-1)
    return ols(X, y)

rows = np.arange(H - 1, NI)                            # full windows only
print("A. joint window regression, sides counted (x = 0.5 + beta / %.4f)" % (2 * K))
bA, sA = window(F, rows)
one = {}
for c in cust:                                         # one-at-a-time, for comparison
    W = sum(lagged(F, k) for k in range(H))[ci[c]][rows].reshape(-1)
    b, s = ols(W[:, None], Z[rows].reshape(-1)); one[c] = b[0]
print(f"{'cust':6}{'x joint':>9}{'95% CI':>16}{'t':>7}{'x alone':>9}  role")
for c in sorted(cust, key=lambda c: -bA[ci[c]]):
    j = ci[c]; x = 0.5 + bA[j] / (2 * K); h = 1.96 * sA[j] / (2 * K)
    print(f"{c:6}{x:9.3f}   [{x - h:.3f}, {x + h:.3f}]{bA[j] / sA[j]:7.1f}{0.5 + one[c] / (2 * K):9.3f}  {role(c)}")

print("\nB. joint lag profile: implied x per lag (lag k = flow k intervals before the return interval; k < 0 placebo)")
lags = list(range(-3, 9))
X = np.concatenate([lagged(F, k)[:, 8:NI - 3].reshape(NC, -1) for k in lags]).T
bB, sB = ols(X, Z[8:NI - 3].reshape(-1))
print("lag    " + " ".join(f"{k:>6}" for k in lags))
for c in SMART + CONTRA + [c for c in cust if role(c) == "noise"]:
    print(f"{c:6} " + " ".join(f"{0.5 + bB[i * NC + ci[c]] / (2 * K):6.3f}" for i in range(len(lags))), role(c))
for g, cs in [("smart", SMART), ("contra", CONTRA)]:
    tt = [np.mean([bB[i * NC + ci[c]] / sB[i * NC + ci[c]] for c in cs]) * len(cs) ** .5 for i in range(len(lags))]
    print(f"{g:6} t" + " ".join(f"{v:6.1f}" for v in tt))
noise = [c for c in cust if role(c) == "noise"]
pl = [bB[i * NC + ci[c]] / sB[i * NC + ci[c]] for i, k in enumerate(lags) if k < 0 or k >= H for c in cust]
print(f"placebo lags (k<0 or k>=5), all customers: {len(pl)} t-stats, sd {np.std(pl):.2f}, max |t| {np.max(np.abs(pl)):.1f}")

print("\nC. stability: x by half, and qty-weighted vs side-count fit")
b1, s1 = window(F, rows[rows < 150]); b2, s2 = window(F, rows[rows >= 150]); bq, sq = window(FQ, rows)
print(f"{'cust':6}{'1-150':>8}{'151-300':>9}{'t qty-wtd':>11}{'t count':>9}")
for c in sorted(cust, key=lambda c: -bA[ci[c]]):
    j = ci[c]
    print(f"{c:6}{0.5 + b1[j] / (2 * K):8.3f}{0.5 + b2[j] / (2 * K):9.3f}{bq[j] / sq[j]:11.1f}{bA[j] / sA[j]:9.1f}")

print("\nD. binomial fit of x: side vs sign of the move from the RFQ interval's first row over h rows, common h")
rr = np.array([first[int(x["interval_id"]) - 1] for x in q]); cc = np.array([ix[x["product_id"]] for x in q])
ss = np.array([1 if x["side"] == "BUY" else -1 for x in q]); cu = np.array([ci[x["customer_id"]] for x in q])
best = None
for h in range(30, 75, 5):
    ok = rr + h < len(P); m = L[rr[ok] + h, cc[ok]] - L[rr[ok], cc[ok]]; a = (ss[ok] * np.sign(m)) > 0; u = cu[ok]
    ll = 0; xs = {}
    for j in range(NC):
        n = (u == j).sum(); k = a[u == j].sum(); x = k / n; xs[j] = (x, n); ll += k * np.log(x) + (n - k) * np.log(1 - x)
    ll0 = sum(a[u == j].sum() * np.log(.5) + (~a[u == j]).sum() * np.log(.5) for j in range(NC))
    print(f"  h {h:2d} rows ({h / 10:.1f} intervals): log-lik gain over x=.5 for all: {ll - ll0:6.1f}")
    if best is None or ll - ll0 > best[0]: best = (ll - ll0, h, xs)
print(f"best h = {best[1]} rows")
for j in sorted(range(NC), key=lambda j: -best[2][j][0]):
    x, n = best[2][j]; se = (x * (1 - x) / n) ** .5
    print(f"  {cust[j]} x {x:.3f} +- {1.96 * se:.3f}  ({(x - .5) / se:+.1f} se)  {role(cust[j])}")

print("\nE. equal-strength tests (chi2 on the binomial x, 2 dof each)")
for g, cs in [("smart", SMART), ("contra", CONTRA), ("noise vs .5 (6 dof)", noise)]:
    xs = np.array([best[2][ci[c]][0] for c in cs]); ns = np.array([best[2][ci[c]][1] for c in cs])
    ref = .5 if "noise" in g else (xs * ns).sum() / ns.sum()
    chi = ((xs - ref) ** 2 / (ref * (1 - ref) / ns)).sum()
    print(f"  {g}: pooled x {ref:.3f}, chi2 {chi:.1f}")
smart_pool = np.mean([best[2][ci[c]][0] for c in SMART]); con_pool = np.mean([best[2][ci[c]][0] for c in CONTRA])
print(f"  symmetry: smart pooled - .5 = {smart_pool - .5:+.3f}, .5 - contra pooled = {.5 - con_pool:+.3f}")
