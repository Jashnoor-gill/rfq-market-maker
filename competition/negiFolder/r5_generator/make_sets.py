"""Build session sets. Baseline train (seeds 1000+) and test (seeds 9000+); each stress scenario re-uses the SAME seeds (paired, common random numbers).
usage: python make_sets.py --out sets --n-train 25 --n-test 10 --stress-n 5 [--scenarios a b c]"""
import os, sys, csv, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_r5 as G
DEFAULT = ["informed_low", "informed_high", "drift_zero", "drift_inverted", "qty_flat", "qty_half", "no_base_ar", "all_fast", "weak_normals",
           "flip_TC8R", "promote_EK6B", "adverse_vol", "adverse_gap", "rfq_100"]
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="sets"); ap.add_argument("--n-train", type=int, default=25); ap.add_argument("--n-test", type=int, default=10)
ap.add_argument("--stress-n", type=int, default=5); ap.add_argument("--scenarios", nargs="*", default=DEFAULT); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); man = []
def add(part, sc, seeds, pair):
    for i, s in enumerate(seeds):
        path = f"{part}/{sc}/session_{i+1:03d}"; G.write_to(os.path.join(a.out, path), s, sc, dict(set=part, path=path, paired_with=(f"{pair}/baseline/session_{i+1:03d}" if sc != "baseline" else None)))
        man.append(dict(path=path, set=part, scenario=sc, seed=s, paired_with=(f"{pair}/baseline/session_{i+1:03d}" if sc != "baseline" else "")))
tr = [1000 + i for i in range(a.n_train)]; te = [9000 + i for i in range(a.n_test)]
add("train", "baseline", tr, "train"); add("test", "baseline", te, "test")
for sc in a.scenarios:
    add("stress_train", sc, tr[:a.stress_n], "train"); add("stress_test", sc, te[:a.stress_n], "test")
G.write_rules_mid(os.path.join(a.out, "r5_settlement_rules_mid.csv"))
with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["path", "set", "scenario", "seed", "paired_with"]); w.writeheader(); w.writerows(man)
print("wrote", len(man), "sessions to", a.out)
