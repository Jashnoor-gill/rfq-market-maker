"""Fingerprints of an r6gen set against the history (the numbers gen_r6 must reproduce): per-tick vol of independents,
formula gap phi and sd, RFQ count per interval, and each customer's accuracy at 5 intervals from its interval's first row
(the history's estimator). Prints PASS/FAIL per line.
usage: python r6gen/check_r6.py data/r6gen/<set> [--max 20]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_r6 import calibrate, fair_path, ACC, HORIZON, TICKS   # noqa: E402
from r6lib import resolve   # noqa: E402


def stats(P, rfqs, ix, fair_of, intervals, F=None):
    L = np.log(P)
    vol = np.diff(L[:, :50], axis=0).std(0)
    g = P[:, 50:] / fair_of(P)[:, 50:] - 1
    phi = np.median([np.corrcoef(g[1:, j], g[:-1, j])[0, 1] for j in range(250)])
    hits = {}
    for it, c, p, side in rfqs:
        r0 = (it - 1) * TICKS
        if r0 + HORIZON * TICKS >= len(P):
            continue
        F = P if F is None else F                    # sides are scored on the fair path (with events, gen --hidden)
        m = F[r0 + HORIZON * TICKS, ix[p]] - F[r0, ix[p]]
        if m:
            hits.setdefault(c, []).append((m > 0) == (side == "BUY"))
    counts = np.bincount([r[0] for r in rfqs], minlength=intervals + 1)[1:]
    return vol, g.std(0), phi, hits, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--max", type=int, default=20)
    a = ap.parse_args()
    prods, rules, ix, p0, vol_h, gsd_h = calibrate()
    res = resolve(rules)
    t = json.loads((Path(a.set) / "truth.json").read_text())

    def fair_of(P):
        F = P.copy()
        for p, f in rules.items():
            if f is not None:
                F[:, ix[p]] = sum(w * P[:, ix[q]] for q, w in f.items())
        return F
    vols, gsds, phis, hits, counts = [], [], [], {}, []
    for k in range(min(t["sessions"], a.max)):
        rows = list(csv.reader(open(Path(a.set) / f"data_{k}.csv")))
        P = np.array([[float(x) for x in r[3:]] for r in rows[1:]])
        rf = [(int(r["interval_id"]), r["customer_id"], r["product_id"], r["side"]) for r in csv.DictReader(open(Path(a.set) / f"rfqs_{k}.csv"))]
        ev = (t.get("events") or {}).get(str(k), [])
        F = fair_path(P, ev, prods, ix, res) if ev else None
        v, gs, ph, h, c = stats(P, rf, ix, fair_of, t["intervals"], F)
        vols.append(v); gsds.append(gs); phis.append(ph); counts.append(c)
        for cu, x in h.items():
            hits.setdefault(cu, []).extend(x)
    ok = True

    def line(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'} {name:34s} {got:9.4f}  want {want:.4f} +- {tol:g}")
    print(f"{a.set}: {len(vols)} sessions")
    line("vol ratio gen/history (median)", np.median(np.mean(vols, 0) / vol_h), 1.0, .02)
    line("gap sd ratio gen/history (median)", np.median(np.mean(gsds, 0) / gsd_h), 1.0, .05)
    line("gap phi per tick (median)", np.median(phis), .931, .01)
    cc = np.concatenate(counts)
    line("RFQs per interval mean", cc.mean(), 150, 3 * 87 / len(cc) ** .5)          # uniform 0..300: sd 87
    for cu in sorted(hits, key=lambda c: -t["acc"][c]):
        x = np.mean(hits[cu])
        line(f"accuracy {cu} (n {len(hits[cu])})", x, t["acc"][cu], 3 * (x * (1 - x) / len(hits[cu])) ** .5 + .002)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
