"""Run a Round 6 bot through the REAL demo (data/r6kit/r6/r6_demo.py: their exchange, runner and websockets) in parallel.
History windows of r6_data.csv (--starts = start rows) or the sessions of an r6gen set (--gen, --starts = session numbers).
The session seed is --seed + start (sim_r6.session_seed), so the same session in sim_r6 draws the same customer limits,
ties, impact half-lives and events. Always --interval 5 (live): impact decays per second.

usage (from D:/Inter IIT):
  python r6bots/run_r6.py --bot r6bots/probe_r6.py --starts 0,500 --intervals 12 --jobs 2 --out results/r6/golden/probe
  python r6bots/golden_r6.py results/r6/golden/probe/base --bot r6bots/probe_r6.py --intervals 12
"""
import argparse, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT / "data" / "r6kit"


def one(job):
    name, params, start, a, port = job
    out = Path(a.out).resolve() / name / f"s{start}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists() and (out / "stdout.txt").exists() and not a.rerun:
        return parse(name, start, out, (out / "stdout.txt").read_text(encoding="utf-8"))
    cmd = [sys.executable, "r6/r6_demo.py", "--bot", str(Path(a.bot).resolve()), "--skip-check", "--intervals", str(a.intervals),
           "--start-row", "0" if a.gen else str(start), "--seed", str(a.seed + start), "--port", str(port),
           "--output", str(out), "--params", json.dumps(params), "--opponents", str(a.opponents),
           "--rfq-mode", a.rfq_mode]
    for i, f in enumerate(a.opponent or []):              # extra rival bots (kit/run_demo.py --opponent, up to 6 in all)
        cmd += ["--opponent", str(Path(f).resolve())]
        if a.opponent_params and i < len(a.opponent_params):
            cmd += ["--opponent-params", a.opponent_params[i]]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if a.gen:
        cmd += ["--data", str(Path(a.gen).resolve() / f"data_{start}.csv")]
        env["RFQ_DEMO_RFQ_HISTORY"] = str(Path(a.gen).resolve() / f"rfqs_{start}.csv")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=KIT, capture_output=True, text=True, env=env, timeout=4 * 3600)
    (out / "stdout.txt").write_text(p.stdout + p.stderr, encoding="utf-8")
    (out / "wall_s.txt").write_text(f"{time.time() - t0:.1f}", encoding="utf-8")
    return parse(name, start, out, p.stdout + p.stderr)


def parse(name, start, out, text):
    try:
        res = json.loads((out / "results.json").read_text(encoding="utf-8"))["results"]["dealer_1"]
    except Exception:
        return name, start, None, text[-1500:]
    for key, pat in (("late", r"late messages\s+(\d+)"), ("rejects", r"rejected items\s+(\d+)")):
        m = re.search(pat, text)
        res[key] = int(m.group(1)) if m else -1
    res["stopped"] = next((l.strip() for l in text.splitlines() if "BOT STOPPED" in l or "SESSION PROBLEM" in l), None)
    res["skipped"] = "skipped" in text
    return name, start, res, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", required=True)
    ap.add_argument("--variants", default='{"base":{}}')
    ap.add_argument("--starts", default="0")
    ap.add_argument("--intervals", type=int, help="default 12 (history) or the --gen set's length; with --gen, a prefix")
    ap.add_argument("--gen")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--opponents", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--port-base", type=int, default=9300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--rfq-mode", default="history", choices=("history", "zero", "max"))
    ap.add_argument("--opponent", action="append", help="also run this bot file as a rival (repeatable)")
    ap.add_argument("--opponent-params", action="append", help="JSON params for the --opponent of the same position")
    a = ap.parse_args()
    variants = json.loads(a.variants)
    a.intervals = a.intervals or (None if a.gen else 12)
    if a.gen:
        a.intervals = a.intervals or json.loads((Path(a.gen) / "truth.json").read_text())["intervals"]
    starts = [int(s) for s in a.starts.split(",")] if "-" not in a.starts else \
        list(range(int(a.starts.split("-")[0]), int(a.starts.split("-")[1]) + 1, 1 if a.gen else a.intervals * 10))
    jobs = [(n, p, s, a, a.port_base + i) for i, (n, p, s) in enumerate((n, p, s) for n, p in variants.items() for s in starts)]
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        for name, start, res, err in ex.map(one, jobs):
            if res is None:
                print(f"FAILED {name} s{start}: {err}", flush=True)
                continue
            print(f"{name:>10} s{start}: pnl {res['pnl']:+10.2f} orders {res['customer_trades']:5d} exch {res['exchange_trades']:5d} "
                  f"pen {res['penalties_paid']:8.2f} breaches {res.get('breach_count')} late {res['late']} rej {res['rejects']}"
                  + (f"  STOPPED: {res['stopped']}" if res["stopped"] else ""), flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
