"""Synthetic R5 session generator, design D (RFQ stream FIRST, causal customer overlay on the base prices, derived products = formula + AR(1) gap).
Writes per session: r5_data.csv (1004 rows x 303 columns) and r5_rfqs.csv (n_rfq x 100 rows) in the kit schemas, plus meta.json.
No look-ahead (R4 'dataset 2') generator: price paths never depend on how sides were chosen; RFQ -> price is the only causal link.
R5 vs R4 (see R5_synthetic_data.md): 300 products / 50 bases; 12 new customer ids with PER-CUSTOMER kernel and strength (fast / medium / slow); timing from RFQ creation,
plateau by ~20-30 updates; size effect proportional to lots; price-group tilt re-fitted; small positive base autocorrelation (base_ar); 150 RFQs per interval default.
"""
import os, sys, json, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from common import X, P, BASES, A as AEXP, rules, parse, idx, NB, NP, DIRECT, DCONST, LEVEL

# ---------------- calibration constants (all from the R5 history, see calibrate.py and R5_synthetic_data.md section 2) ----------------
S0 = X[0].copy()
REL = (np.diff(X[:, :NB], axis=0) / X[:-1, :NB]).std(0)        # relative one-update vol per base (0.19% .. 0.49%)
PREF = X.mean(0)
GAP_C = 0.0005                                                  # edge-gap sd = max(0.05, 5 bp of price): best fit 4.9 bp, cv 6.6%
SIGG = np.maximum(0.05, GAP_C * PREF)
RHO = 0.933                                                     # edge-gap AR(1) per update (history median 0.9329)
CUT = np.quantile(PREF[NB:], [1 / 3, 2 / 3])                    # derived price thirds: 487 / 1993
CAT = np.where(np.arange(NP) < NB, 0, 1 + (PREF >= CUT[0]).astype(int) + (PREF >= CUT[1]).astype(int))   # 0 base, 1 low, 2 mid, 3 high
# plateau of the aligned base-implied move for the average RFQ (vol units of the product), by price group: raw h20 .313/.338/.516/.849, half-shrunk to pooled
PLATEAU = 0.46
TILT_RAW = np.array([0.313, 0.338, 0.516, 0.849]); TILT_POOL = 0.526
TILT = 0.5 * (TILT_RAW / TILT_POOL) + 0.5                       # .80 / .82 / .99 / 1.31 (RFQ-weighted mean ~1.0)
# unit-plateau Weibull kernels K(h) = 1 - exp(-(h/tau)^k) fitted to per-customer aligned moves (section 2)
KERNELS = {"fast": dict(tau=10.0, k=1.6, scale=1.00),           # TC8R BL2Y PG1H YK3S VN9G MW1V: pooled fit A=.46 tau=10 k=1.6
           "medium": dict(tau=20.0, k=1.3, scale=0.91),         # UD5M: .15/.27/.36/.35/.44 at h10/20/30/40/60, plateau ~.42
           "slow": dict(tau=45.0, k=3.0, scale=0.83)}           # XF7A: .05/.05/.10/.25/.36 at h10/20/30/40/60, plateau ~.38
# customer: (direction sign, strength relative to the class, kernel)
CUST = {"TC8R": (1, 1.0, "fast"), "BL2Y": (1, 1.0, "fast"), "PG1H": (1, 1.0, "fast"), "UD5M": (1, 1.0, "medium"),
        "YK3S": (-1, 1.0, "fast"), "VN9G": (-1, 1.0, "fast"), "MW1V": (-1, 1.0, "fast"), "XF7A": (-1, 1.0, "slow"),
        "EK6B": (0, 0.0, "fast"), "JH4X": (0, 0.0, "fast"), "LR8E": (0, 0.0, "fast"), "QS3Z": (0, 0.0, "fast")}
CUSTOMERS = list(C.CUSTOMERS)
assert set(CUSTOMERS) == set(CUST)
BASE_AR = 0.01                                                   # per-update AR(1) of base returns: gives windowed VR10 ~1.03, VR50 ~1.04 (history windows 1.02 / 1.01, full path 1.02 / 1.08); real in file, not tradable
NEXT = dict(rows_final=3, n_int=100, ticks=10, n_rfq=150)

TIERS = {"none": dict(vol_s=0.00, vol_p=0.00, gap_s=0.00, rho_s=0.000, amp_s=0.00),     # R4 v0.5.3 tiers, kept (R1/R2 live evidence; no R5 live data)
         "tiny": dict(vol_s=0.005, vol_p=0.010, gap_s=0.01, rho_s=0.005, amp_s=0.10),
         "mild": dict(vol_s=0.010, vol_p=0.015, gap_s=0.02, rho_s=0.010, amp_s=0.20)}
TIER_CYCLE = ["none", "tiny", "mild", "none", "mild", "tiny", "none", "mild", "tiny", "none"]
def tier_of(seed): return TIER_CYCLE[seed % 10]

_BASE = dict(amp="tilt", smart_scale=1.0, dumb_scale=1.0, normal_scale=0.0, drift_mult=1.0, vol_mult=1.0, vol_jit_session=0.0, vol_jit_product=0.0,
             gap_rho=RHO, gap_mult=1.0, base_mu_sd=0.0, jitter="tiered", qty_exp=1.0, alloc="weight", base_ar=BASE_AR,
             flip=(), promote=(), weak_normals=0.0, n_rfq=150, all_fast=False)
_ADV_VOL = dict(vol_mult=1.3, vol_jit_session=0.15, vol_jit_product=0.2, jitter="fixed")
_ADV_GAP = dict(gap_mult=2.0, gap_rho=0.96)
_OVR = {
    "baseline": {}, "baseline_nojit": dict(jitter="none"),
    "informed_low": dict(smart_scale=0.5, dumb_scale=0.5), "informed_high": dict(smart_scale=2.0, dumb_scale=2.0),
    "dumb_not_dumb_0": dict(dumb_scale=0.0),
    "adverse_vol": dict(_ADV_VOL), "adverse_gap": dict(_ADV_GAP), "adverse_combined": dict(_ADV_VOL, **_ADV_GAP),
    "drift_zero": dict(drift_mult=0.0), "drift_inverted": dict(drift_mult=-1.0), "drift_x2": dict(drift_mult=2.0),
    "homogeneous_amp": dict(amp="homog"),
    "qty_flat": dict(qty_exp=0.0), "qty_half": dict(qty_exp=0.5), "alloc_var": dict(alloc="var"),
    "no_base_ar": dict(base_ar=0.0), "base_ar_x2": dict(base_ar=0.06),
    "rfq_100": dict(n_rfq=100),                                    # the density of the kit history
    "all_fast": dict(all_fast=True),                               # UD5M and XF7A as fast as the rest (no slow customers)
    "weak_normals": dict(weak_normals=0.25),                       # QS3Z and JH4X weakly smart (strength 0.25, the +0.1..0.2 plateau seen in history)
    "flip_TC8R": dict(flip=("TC8R",)),                             # roster-shift test: a smart customer behaves dumb (tests online learning)
    "promote_EK6B": dict(promote=("EK6B",)),                       # roster-shift test: a normal customer becomes smart, unlabelled in the table
}
SCEN = {k: dict(_BASE, **v) for k, v in _OVR.items()}
AMP_HOMOG = 1.0

def kern_inc(H, ker):
    h = np.arange(0, H + 1, dtype=float); k = ker["scale"] * (1 - np.exp(-(h / ker["tau"]) ** ker["k"])); return np.diff(k)

def simulate(seed, sc):
    rng = np.random.default_rng(seed)
    n_int, tk, nf, nr = NEXT["n_int"], NEXT["ticks"], NEXT["rows_final"], int(sc["n_rfq"]); rows = n_int * tk + 1 + nf; n = n_int * nr
    # ---- RFQ stream (drawn first, independent of prices): customer, product uniform; side 50/50; quantity uniform {2,4,10}
    cust = rng.integers(0, len(CUSTOMERS), n); prod = rng.integers(0, NP, n); buy = rng.random(n) < 0.5; qty = rng.choice([2, 4, 10], n)
    itv = np.repeat(np.arange(1, n_int + 1), nr)
    # ---- session config jitter (same stream order as R4 generator)
    zs = rng.standard_normal(); zp = rng.standard_normal(NB); zm = rng.standard_normal(NB)
    r2 = np.random.default_rng([seed, 99]); zg, zr, za = r2.standard_normal(3)
    jmode = sc["jitter"]; tier = tier_of(seed) if jmode == "tiered" else ("fixed" if jmode == "fixed" else "none")
    if jmode == "tiered": T = TIERS[tier]; cor = 1.0
    elif jmode == "fixed": T = dict(vol_s=sc["vol_jit_session"], vol_p=sc["vol_jit_product"], gap_s=0.0, rho_s=0.0, amp_s=0.0); cor = 0.0
    else: T = TIERS["none"]; cor = 0.0
    ln = lambda sg, z: np.exp(sg * z - cor * sg * sg / 2)
    vm = sc["vol_mult"] * ln(T["vol_s"], zs); relv = REL * vm * ln(T["vol_p"], zp); mu = sc["base_mu_sd"] * relv * zm
    amp_mult = float(ln(T["amp_s"], za))
    # ---- per-RFQ informed strength (vol units of the RFQ product's base-implied value, plateau) and direction
    sign = np.array([CUST[c][0] for c in CUSTOMERS], float); stren = np.array([CUST[c][1] for c in CUSTOMERS], float)
    kern = np.array([["fast", "medium", "slow"].index(CUST[c][2]) for c in CUSTOMERS])
    for c in sc["flip"]: sign[CUSTOMERS.index(c)] *= -1
    for c in sc["promote"]: j = CUSTOMERS.index(c); sign[j], stren[j] = 1.0, 1.0
    if sc["weak_normals"]:
        for c in ("QS3Z", "JH4X"): j = CUSTOMERS.index(c); sign[j], stren[j] = 1.0, sc["weak_normals"]
    if sc["all_fast"]: kern[:] = 0
    cls_scale = np.where(sign > 0, sc["smart_scale"], np.where(sign < 0, sc["dumb_scale"], sc["normal_scale"]))
    tilt = TILT if sc["amp"] == "tilt" else np.ones(4)
    g_q = float(sc["qty_exp"]); qfac = qty ** g_q / np.mean(np.array([2.0, 4.0, 10.0]) ** g_q)
    ampq = PLATEAU * tilt[CAT[prod]] * stren[cust] * cls_scale[cust] * sc["drift_mult"] * amp_mult * qfac
    dirn = np.where(buy, 1.0, -1.0) * sign[cust]                                     # direction of the push on the product's base-implied value
    # ---- base paths with additive overlay
    S = np.zeros((rows, NB)); S[0] = S0[:NB]
    ov = np.zeros((rows + 1, NB)); eps = rng.standard_normal((rows, NB)); e_prev = np.zeros(NB)
    kinc = [kern_inc(rows, KERNELS[k]) for k in ("fast", "medium", "slow")]; Ab = AEXP[:, :NB]; phi = float(sc["base_ar"]); sq = np.sqrt(1 - phi * phi)
    for t in range(rows - 1):
        if t % tk == 0 and t // tk < n_int:                                           # RFQs of interval (t//tk+1) go out at this row; the move starts here
            sel = np.nonzero(itv == t // tk + 1)[0]
            sb = relv * S[t]; Ap = Ab[prod[sel]]; sp2 = (Ap ** 2 * sb ** 2).sum(1); sp = np.sqrt(np.maximum(sp2, 1e-12)); d = dirn[sel]
            if sc["alloc"] == "var": coef = (d * ampq[sel] * sp / np.maximum(sp2, 1e-12))[:, None] * Ap * sb ** 2
            else: coef = (d * ampq[sel] * sp / np.maximum((Ap ** 2).sum(1), 1e-12))[:, None] * Ap
            H = rows - 1 - t
            for g in range(3):
                m = kern[cust[sel]] == g
                if m.any(): ov[t + 1:t + 1 + H] += np.outer(kinc[g][:H], coef[m].sum(0))
        e_prev = phi * e_prev + sq * eps[t + 1]
        S[t + 1] = S[t] * (1 + mu + relv * e_prev) + ov[t + 1]
    # ---- derived: formula on constituents + AR(1) gap
    rho = float(np.clip(sc["gap_rho"] + T["rho_s"] * zr, 0.80, 0.985)); gap_scale = float(ln(T["gap_s"], zg)); sg = SIGG * sc["gap_mult"] * gap_scale
    g = np.zeros((rows, NP)); z = rng.standard_normal((rows, NP))
    for t in range(1, rows): g[t] = rho * g[t - 1] + sg * np.sqrt(1 - rho ** 2) * z[t]
    Pm = np.zeros((rows, NP)); Pm[:, :NB] = S
    for lv in range(1, LEVEL.max() + 1):
        ii = np.nonzero(LEVEL == lv)[0]; Pm[:, ii] = Pm @ DIRECT[ii].T + DCONST[ii] + g[:, ii]
    tt = np.arange(rows) * 0.5
    data = pd.DataFrame(np.round(Pm, 4), columns=P); data.insert(0, "price_version", np.arange(1, rows + 1))
    data.insert(0, "round", (tt // 5 + 1).astype(int)); data.insert(0, "time_s", [f"{x:.1f}" for x in tt])
    r = pd.DataFrame(dict(interval_id=itv, order_id=[f"r{i}-{k+1}" for i, k in zip(itv, np.tile(np.arange(nr), n_int))],
                          customer_id=np.array(CUSTOMERS)[cust], product_id=np.array(P)[prod], side=np.where(buy, "BUY", "SELL"), quantity=qty))
    return data, r, dict(seed=seed, generator="D", jitter=jmode, tier=tier, vol_mult_session=float(vm), gap_scale=gap_scale, gap_rho_session=rho, amp_mult=amp_mult)

def write_to(folder, seed, sc_name, extra=None):
    d, r, meta = simulate(seed, SCEN[sc_name]); os.makedirs(folder, exist_ok=True)
    d.to_csv(folder + "/r5_data.csv", index=False, lineterminator="\r\n", float_format="%.4f")
    r.to_csv(folder + "/r5_rfqs.csv", index=False, lineterminator="\r\n")
    json.dump(dict(meta, scenario=sc_name, params={k: (list(v) if isinstance(v, tuple) else v) for k, v in SCEN[sc_name].items()}, **(extra or {})), open(folder + "/meta.json", "w"))

def write_rules_mid(path):
    """Settlement rules with every rand(lo,hi) replaced by its midpoint (the kit settlement parser cannot read rand())."""
    import re, csv
    rows = [dict(product=p, settlement=re.sub(r"rand\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", lambda m: repr((float(m.group(1)) + float(m.group(2))) / 2), rules[p])) for p in P]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["product", "settlement"], lineterminator="\r\n"); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scenario", default="baseline"); ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=1000); ap.add_argument("--out", default="out")
    a = ap.parse_args()
    for s in range(a.n): write_to(os.path.join(a.out, a.scenario, f"session_{s+1:03d}"), a.seed0 + s, a.scenario)
    write_rules_mid(os.path.join(a.out, "r5_settlement_rules_mid.csv")); print("wrote", a.n, "sessions to", os.path.join(a.out, a.scenario))
