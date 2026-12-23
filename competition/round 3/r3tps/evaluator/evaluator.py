#!/usr/bin/env python3
"""Round 3 arena evaluator: every bot file directly in arena/<name>/ (default arena/arena/) plays in the SAME session on every session in a dataset
folder, on the organisers' Round 3 engine (src/rfq, unchanged from the IMC Round 3 kit; two-tier limits native,
named customers replayed).

Setup: Python >= 3.11, `pip install -r requirements.txt` (numpy 2.3.5 as in the competition, matplotlib, scipy).
matplotlib (graphs) and scipy (t quantiles) are optional at run time; without them the run still completes.
The competition import rule (stdlib, numpy, rfq.sdk) applies to bot files and is checked per bot.
Put every bot file (each defining a top-level class Dealer) directly in arena/arena/, then from this folder:
  python evaluator.py                               every dataset folder, one leaderboard each + summary.txt
  python evaluator.py --dataset dataset/v2k_post    one dataset only
  python evaluator.py --workers 2 --no-graphs --name my_run
  python evaluator.py --arena test2                 bots from arena/test2/ instead (any folder inside arena/)
  (re-using --name resumes; finished sessions are skipped; workers are capped at 6)

Dataset folder: <id>.csv (124 price rows: A,B,C) + <id>_rfqs.csv (interval_id 1..12, customer_id, product_id,
side, quantity). dataset/ holds five 40-session R3 scenarios: v2k_post, v2k_swap, v2k_weak,
v2k_true4, v2k_none.

Scoring = IMC Round 3 PARTICIPANTS.md section 9, LINEAR in rank:
  PnL      all N_t bots ranked by net PnL summed over the run's sessions   (N_t - i)/N_t * P
  volume   the N_p bots with net PnL > 0, by customer notional summed       (N_p - i)/N_p * P/2
  orders   the same N_p bots, by customer RFQs filled summed                (N_p - i)/N_p * P/2
  i counts from 0; tied bots share the points of the places they occupy. P = 1000.
Outputs results/<name>/: per_session.csv, per_customer.csv (fills by customer), report.txt, graphs/.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import datetime
import hashlib
import importlib.util
import io
import json
import math
import os
import statistics
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
import engine3 as E                                            # noqa: E402  (imports the R3 rfq kit from src/)

P_ROUND = 1000.0
# Competition import/file rules, verbatim from the IMC R3 kit pre-flight (kit/run_demo.py lines 53-59, 87-125):
# a bot breaking any of them is refused by the organisers, so the evaluator refuses it too.
ALLOWED_TOP_LEVEL = set(getattr(sys, "stdlib_module_names", ())) | {"numpy", "rfq"}
FORBIDDEN_STDLIB = {"socket", "subprocess", "threading", "multiprocessing", "concurrent", "asyncio",
                    "sqlite3", "urllib", "http", "ftplib", "smtplib", "shutil", "pathlib", "tempfile",
                    "glob", "pickle", "shelve", "ctypes", "importlib", "signal", "io"}
FILE_CALLS = {("os", name) for name in ("open", "fdopen", "listdir", "scandir", "walk", "remove", "unlink",
                                        "rename", "mkdir", "makedirs", "rmdir", "system", "popen", "chdir")}


def rule_violations(tree):
    """Same checks as the kit's static_checks(): imports outside stdlib/numpy/rfq.sdk, I/O modules, file and
    dynamic-code calls. Returns a list of messages (empty = allowed)."""
    bad = []

    def imp(name, lineno):
        top = name.split(".")[0]
        if top not in ALLOWED_TOP_LEVEL or (top == "rfq" and name not in ("rfq", "rfq.sdk")):
            bad.append(f"line {lineno}: import {name} is not allowed (standard library, numpy and rfq.sdk only)")
        elif top in FORBIDDEN_STDLIB:
            bad.append(f"line {lineno}: import {name} is not allowed (no files, network, threads, processes or "
                       f"dynamic imports)")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imp(alias.name, node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imp(node.module, node.lineno)
            if node.module == "rfq":
                bad += [f"line {node.lineno}: from rfq import {x.name} is not allowed (only rfq.sdk)"
                        for x in node.names if x.name != "sdk"]
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in ("open", "__import__", "exec", "eval", "compile"):
                bad.append(f"line {node.lineno}: {f.id}() is not allowed (no file reads or dynamic code)")
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and (f.value.id, f.attr) in FILE_CALLS:
                bad.append(f"line {node.lineno}: {f.value.id}.{f.attr}() is not allowed (no file or process access)")
    return bad


# ============================================================ bots
ARENAS = HERE / "arena"


def list_datasets():
    root = HERE / "dataset"
    return sorted(d for d in root.iterdir() if d.is_dir() and any(d.glob("*_rfqs.csv"))) if root.is_dir() else []


def resolve_dataset(arg):
    """--dataset accepts a path (from the current folder or this folder) or just the folder name inside dataset/."""
    for d in (Path(arg), HERE / arg, HERE / "dataset" / arg):
        if d.is_dir() and any(d.glob("*_rfqs.csv")):
            return d.resolve()
    raise SystemExit(f"--dataset {arg!r}: no dataset folder with <id>.csv + <id>_rfqs.csv files found. "
                     f"Available: {', '.join(d.name for d in list_datasets()) or 'none'}")


def list_arenas():
    if not ARENAS.is_dir():
        return []
    return sorted(d.name for d in ARENAS.iterdir() if d.is_dir() and not d.name.startswith((".", "_")))


def resolve_arena(name):
    """--arena NAME -> arena/NAME/. Accepts NAME, arena/NAME, ./arena/NAME/ (either slash); nothing outside arena/."""
    parts = [x for x in str(name).replace("\\", "/").split("/") if x not in ("", ".")]
    if len(parts) == 2 and parts[0] == "arena":
        parts = parts[1:]
    avail = ", ".join(list_arenas()) or "none"
    if len(parts) != 1 or parts[0] == ".." or ":" in parts[0] or parts[0].startswith((".", "_")):
        raise SystemExit(f"--arena takes the name of a folder inside arena/ (e.g. --arena arena); "
                         f"got {name!r}. Arenas found: {avail}")
    d = ARENAS / parts[0]
    if not d.is_dir():
        raise SystemExit(f"arena/{parts[0]}/ does not exist; create it and put bot files in it. Arenas found: {avail}")
    if ARENAS.resolve() not in d.resolve().parents:
        raise SystemExit(f"arena/{parts[0]}/ points outside arena/; not used")
    return d


def discover_bots(arena, only=None):
    """Every *.py directly inside the arena folder (arena/<name>/, no subfolders) defining a top-level class Dealer is one bot."""
    bots, problems = {}, []
    for path in sorted(arena.glob("*.py"), key=lambda p: p.name.casefold()):
        if path.name.startswith("_") or (only and path.stem not in only):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), feature_version=(3, 11))   # organisers run 3.11
        except Exception as ex:
            problems.append({"file": str(path), "reason": f"parse failed (Python 3.11 syntax): {ex!r}"[:300]})
            continue
        bad = rule_violations(tree)
        if bad:
            problems.append({"file": str(path), "reason": "breaks competition rules, not run: " + "; ".join(bad)[:600]})
            continue
        if not any(isinstance(n, ast.ClassDef) and n.name == "Dealer" for n in tree.body):
            problems.append({"file": str(path), "reason": "no top-level class Dealer"})
            continue
        bots[path.stem] = str(path)
    return bots, problems


_MODULES = {}


def load_module(bot_id, path):
    if bot_id not in _MODULES:
        spec = importlib.util.spec_from_file_location(f"arena3_bot_{bot_id}", path)
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
        _MODULES[bot_id] = mod
    return _MODULES[bot_id]


class CallTimeout(BaseException):
    pass


class _CallMonitor:
    def __init__(self, hard):
        import ctypes
        self.hard, self.started, self._ct = hard, None, ctypes
        self.tid = threading.main_thread().ident
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            time.sleep(0.1)
            s = self.started
            if s is not None and time.perf_counter() - s > self.hard:
                self.started = None
                self._ct.pythonapi.PyThreadState_SetAsyncExc(self._ct.c_ulong(self.tid), self._ct.py_object(CallTimeout))


_MONITOR = None


def finite_number(value):
    """Kit pre-flight rule (run_demo.py finite_number): a plain int/float, not bool, finite."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class Guard:
    """Live-runner semantics: exception, call > call_limit s, or invalid output disconnects the bot. Output values
    follow the kit pre-flight: prices None or positive finite numbers, trade quantities / limit prices finite."""

    def __init__(self, bot, call_limit):
        self.bot, self.limit = bot, call_limit
        self.dead, self.reason, self.worst = False, "", 0.0

    def _call(self, name, *args):
        if self.dead:
            return None
        fn = getattr(self.bot, name, None)
        if fn is None:
            return None
        t = time.perf_counter()
        if _MONITOR:
            _MONITOR.started = t
        try:
            out = fn(*args)
        except CallTimeout:
            self.dead, self.reason = True, f"{name}: hung (interrupted)"
            return None
        except Exception as ex:
            self.dead, self.reason = True, f"{name}: {type(ex).__name__}: {ex}"[:300]
            return None
        finally:
            if _MONITOR:
                _MONITOR.started = None
        dt = time.perf_counter() - t
        self.worst = max(self.worst, dt)
        if dt > self.limit:
            self.dead, self.reason = True, f"{name}: call took {dt:.2f}s > {self.limit}s"
            return None
        return out

    def quote(self, orders, market, portfolio):
        out = self._call("quote", orders, market, portfolio)
        if not isinstance(out, dict):
            if out is not None and not self.dead:
                self.dead, self.reason = True, f"quote returned {type(out).__name__}"
            return {}
        for oid, price in out.items():
            if price is not None and not (finite_number(price) and price > 0):
                self.dead, self.reason = True, f"quote price for {oid} must be a positive finite number or None, got {price!r}"[:300]
                return {}
        return out

    def hedge(self, market, portfolio):
        out = self._call("hedge", market, portfolio)
        if out is None:
            return []
        if not isinstance(out, (list, tuple)):
            self.dead, self.reason = True, f"hedge returned {type(out).__name__}"
            return []
        for item in out:
            raw = item if isinstance(item, dict) else dict(zip(("product_id", "side", "quantity", "limit_price"),
                                                              item if isinstance(item, (list, tuple)) else ()))
            q, lp = raw.get("quantity"), raw.get("limit_price")
            if (q is not None and q != 0 and (not finite_number(q) or q < 0)) or                     (lp is not None and not (finite_number(lp) and lp > 0)):
                self.dead, self.reason = True, f"hedge trade {item!r} needs a positive finite quantity / limit_price"[:300]
                return []
        return out

    def on_customer_result(self, result):
        self._call("on_customer_result", result)

    def on_market_info(self, market):
        self._call("on_market_info", market)

    def on_fill(self, fill, portfolio):
        self._call("on_fill", fill, portfolio)

    def on_reject(self, ack):
        self._call("on_reject", ack)

    def kill(self, reason):
        if not self.dead:
            self.dead, self.reason = True, reason[:300]


# ============================================================ one session (worker process)
def run_session(task):
    sid = task["sid"]
    done = threading.Event()

    def watchdog():
        if not done.wait(task["session_timeout"]):
            os._exit(17)
    threading.Thread(target=watchdog, daemon=True).start()
    global _MONITOR
    if _MONITOR is None:
        _MONITOR = _CallMonitor(task["hard_call_limit"])
    t0 = time.perf_counter()
    try:
        rows = E.load_prices(task["file"])
        need = E.rows_needed(task["intervals"])
        rows = rows[:need] + [dict(rows[-1])] * max(0, need - len(rows))
        rfqs = E.load_rfqs(task["rfq_file"])
        cfg = E.make_config(rows, rfqs, task["seed"], start_interval=0, limit_offset=task["limit_offset"])
        guards = {}
        for bid, path in task["bots"].items():
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    g = Guard(load_module(bid, path).Dealer(), task["call_limit"])
            except Exception as ex:
                g = Guard(None, task["call_limit"])
                g.dead, g.reason = True, f"Dealer(): {type(ex).__name__}: {ex}"[:300]
            guards[bid] = g
        sess = E.Session(cfg, guards, intervals=task["intervals"])
        with contextlib.redirect_stdout(io.StringIO()):
            res = sess.run()
        pnl = {b: r["pnl"] for b, r in res.items()}
        order = sorted(pnl, key=lambda b: -pnl[b])
        wins = {b: 0 for b in guards}
        quoted = {b: 0 for b in guards}
        by_cust = {}
        for r in sess.rfq_log:
            w = r.get("winner")
            if w in wins:
                wins[w] += 1
                k = (w, r["customer_id"])
                by_cust[k] = by_cust.get(k, 0) + 1
            for b in guards:
                if r.get(f"quote_{b}") is not None:
                    quoted[b] += 1
        out_rows = []
        for b, r in res.items():
            path = sess.paths.get(b, [])
            peak, mdd = -1e18, 0.0
            for x in path:
                peak = max(peak, x)
                mdd = max(mdd, peak - x)
            g = guards[b]
            out_rows.append({
                "session_id": sid, "dataset": Path(task["file"]).parent.name, "seed": task["seed"], "bot": b,
                "official_final_pnl": r["pnl"], "fees_paid": r["fees_paid"], "penalties_paid": r["penalties_paid"],
                "customer_trades": r["customer_trades"], "exchange_trades": r["exchange_trades"],
                "customer_notional": r["customer_notional"], "rfq_count": len(sess.rfq_log),
                "quoted_rfqs": quoted[b], "rfq_wins": wins[b], "mtm_max_drawdown": mdd,
                **{f"final_position_{p}": r["positions"].get(p, 0.0) for p in E.PRODUCTS},
                "rank_in_session": order.index(b) + 1, "n_bots": len(order),
                "disconnected": g.dead, "disconnect_reason": g.reason, "worst_call_s": round(g.worst, 4)})
        out = Path(task["out_dir"])
        (out / "parts" / f"{sid}_cust.json").write_text(json.dumps([[b, c, n] for (b, c), n in by_cust.items()]))
        if task["paths"]:
            (out / "parts" / f"{sid}_paths.json").write_text(
                json.dumps({b: [round(x, 3) for x in p] for b, p in sess.paths.items()}, separators=(",", ":")))
        (out / "sessions" / f"{sid}.json").write_text(json.dumps({"rows": out_rows, "secs": time.perf_counter() - t0}))
        return {"sid": sid, "ok": True, "secs": time.perf_counter() - t0}
    except (Exception, CallTimeout) as ex:
        return {"sid": sid, "ok": False, "error": f"{type(ex).__name__}: {ex}", "tb": traceback.format_exc()[-2000:]}
    finally:
        done.set()


# ============================================================ scoring + statistics
def _f(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _tq(df):
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, df))
    except Exception:
        return 1.96


def summarize(v):
    v = [x for x in v if math.isfinite(x)]
    n = len(v)
    if not n:
        return {"n": 0}
    s = sorted(v)
    m = statistics.mean(v)
    sd = statistics.stdev(v) if n > 1 else float("nan")
    h = _tq(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    k = max(1, math.ceil(0.05 * n))
    return {"n": n, "mean": m, "sd": sd, "ci_lo": m - h, "ci_hi": m + h, "median": s[n // 2],
            "cvar5": statistics.mean(s[:k]), "worst": s[0], "best": s[-1], "p_neg": sum(x < 0 for x in v) / n}


def _shared_rank_points(values, n, weight):
    """Linear points with ties sharing the places they occupy: place i (0 = best) pays (n - i)/n * weight."""
    out = {}
    for b, v in values.items():
        better = sum(1 for o in values.values() if o > v + 1e-9)
        tied = sum(1 for o in values.values() if abs(o - v) <= 1e-9)
        out[b] = statistics.mean([(n - i) / n * weight for i in range(better, better + tied)])
    return out


def r3_points(per_bot, P=P_ROUND):
    """per_bot: {bot: {pnl (summed), notional (summed), orders (summed)}} -> {bot: {total, pnl, vol, ord}}."""
    nt = len(per_bot)
    pts = {b: {"pnl": 0.0, "vol": 0.0, "ord": 0.0} for b in per_bot}
    for b, v in _shared_rank_points({b: d["pnl"] for b, d in per_bot.items()}, nt, P).items():
        pts[b]["pnl"] = v
    pos = {b: d for b, d in per_bot.items() if d["pnl"] > 0}
    if pos:
        for key, k2 in (("notional", "vol"), ("orders", "ord")):
            for b, v in _shared_rank_points({b: d[key] for b, d in pos.items()}, len(pos), P / 2).items():
                pts[b][k2] = v
    for b in pts:
        pts[b]["total"] = pts[b]["pnl"] + pts[b]["vol"] + pts[b]["ord"]
    return pts


def bootstrap_points(by_bot, sessions, reps=400, seed=7):
    """Session-bootstrap distribution of each bot's R3 points (the field is fixed; sessions resampled)."""
    import random as _r
    rng = _r.Random(seed)
    idx = {b: {r["session_id"]: r for r in rr} for b, rr in by_bot.items()}
    acc = {b: [] for b in by_bot}
    for _ in range(reps):
        pick = [rng.choice(sessions) for _ in sessions]
        agg = {b: {"pnl": sum(_f(idx[b][s]["official_final_pnl"]) for s in pick if s in idx[b]),
                   "notional": sum(_f(idx[b][s]["customer_notional"]) for s in pick if s in idx[b]),
                   "orders": sum(_f(idx[b][s]["customer_trades"]) for s in pick if s in idx[b])} for b in by_bot}
        for b, v in r3_points(agg).items():
            acc[b].append(v["total"])
    return {b: (statistics.mean(v), sorted(v)[int(0.025 * reps)], sorted(v)[int(0.975 * reps) - 1]) for b, v in acc.items()}


# ============================================================ driver
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arena", default="arena", help="arena name: bots are read from arena/<name>/ (default arena/arena/)")
    ap.add_argument("--only", default="", help="comma list of bot ids to field (default all)")
    ap.add_argument("--dataset", default=None, help="one dataset folder; omit to run every folder in dataset/")
    ap.add_argument("--name", default=None, help="run name -> results/<name>/ (default run_<arena>_<timestamp>); re-use to resume")
    ap.add_argument("--limit", type=int, default=0, help="max sessions (sorted); 0 = all")
    ap.add_argument("--intervals", type=int, default=12, help="intervals per session (R3 = 12)")
    ap.add_argument("--seeds", type=int, default=1, help="seeds per session (hidden customer limits, tie-breaks)")
    ap.add_argument("--seed-base", type=int, default=43000, help="first engine seed")
    ap.add_argument("--limit-offset", type=float, nargs=2, default=E.LIMIT_OFFSET, metavar=("LOW", "HIGH"), help="customer hidden limit: uniform distance from mid (default 0.05 0.25)")
    ap.add_argument("--call-limit", type=float, default=1.0, help="seconds per bot call; slower call disconnects the bot")
    ap.add_argument("--hard-call-limit", type=float, default=5.0, help="seconds after which a stuck call is interrupted")
    ap.add_argument("--session-timeout", type=float, default=900.0, help="seconds before a whole session is marked failed")
    ap.add_argument("--workers", type=int, default=4, help="parallel sessions, max 6 (keeps memory use light)")
    ap.add_argument("--no-paths", dest="paths", action="store_false", help="do not store per-session PnL paths (smaller results)")
    ap.add_argument("--no-graphs", action="store_true", help="skip the PNG graphs")
    a = ap.parse_args()
    lo, hi = a.limit_offset
    for bad, msg in ((a.limit < 0, "--limit must be >= 0"), (a.seeds < 1, "--seeds must be >= 1"),
                     (not 1 <= a.intervals <= 12, "--intervals must be 1..12 (R3 sessions have 12)"),
                     (not 0 <= lo <= hi, "--limit-offset needs 0 <= LOW <= HIGH"),
                     (a.call_limit <= 0 or a.hard_call_limit <= 0 or a.session_timeout <= 0,
                      "--call-limit, --hard-call-limit and --session-timeout must be > 0"),
                     (a.hard_call_limit < a.call_limit, "--hard-call-limit must be >= --call-limit")):
        if bad:
            ap.error(msg)
    if not 1 <= a.workers <= 6:
        print(f"note: --workers {a.workers} -> {max(1, min(6, a.workers))} (allowed 1..6)", flush=True)
    a.workers = max(1, min(6, a.workers))
    dataset = resolve_dataset(a.dataset) if a.dataset else None
    only = {x.strip() for x in a.only.split(",") if x.strip()} or None
    if sys.version_info < (3, 11):
        raise SystemExit(f"Python {sys.version.split()[0]} found; the competition runs Python 3.11 (need >= 3.11)")
    try:
        import numpy
        if numpy.__version__ != "2.3.5":
            print(f"warning: numpy {numpy.__version__} installed; the competition uses 2.3.5 "
                  f"(pip install -r requirements.txt)", flush=True)
    except ImportError:
        print("warning: numpy not installed (pip install -r requirements.txt); bots that import it will fail",
              flush=True)
    arena = resolve_arena(a.arena)
    a.arena_name = arena.name
    stray = sorted(f.name for f in ARENAS.glob("*.py"))
    if stray:
        print(f"note: {', '.join(stray)} directly in arena/ are not used; bots go in arena/<name>/ "
              f"(default arena/arena/)", flush=True)
    bots, problems = discover_bots(arena, only)
    if only and only - set(bots) - {Path(p["file"]).stem for p in problems}:
        print(f"note: --only names not found in arena/{arena.name}/: {', '.join(sorted(only - set(bots)))}", flush=True)
    print(f"arena arena/{arena.name}/ | bots: {', '.join(bots) or 'none'}", flush=True)
    for pr in problems:
        print(f"skipped {Path(pr['file']).name}: {pr['reason']}", flush=True)
    if not bots:
        raise SystemExit(f"no bots: put bot files (each with a top-level class Dealer) directly in arena/{arena.name}/ "
                         f"(arenas found: {', '.join(list_arenas())})")
    name = a.name
    if not name:
        name = base = f"run_{arena.name}_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        k = 2
        while (HERE / "results" / name).exists():
            name, k = f"{base}_{k}", k + 1
    elif any(c in name for c in r'\/:*?"<>|') or name.strip(". ") != name or not name:
        ap.error("--name must be a plain folder name (no slashes or special characters)")
    if dataset:
        run_dataset(a, bots, list(problems), dataset, name)
        return
    # no --dataset: every scenario folder in dataset/, each scored as its own round, then one summary table
    folders = list_datasets()
    if not folders:
        raise SystemExit("no dataset folders in dataset/")
    pts = {}
    for d in folders:
        print(f"\n===== dataset {d.name} =====", flush=True)
        run_dataset(a, bots, list(problems), d, f"{name}/{d.name}")
        pf = HERE / "results" / name / d.name / "points.json"
        if pf.exists():
            pts[d.name] = json.loads(pf.read_text())["points"]
    order = sorted(bots, key=lambda b: -sum(pts[s].get(b, {}).get("total", 0) for s in pts) / max(1, len(pts)))
    L = [f"SUMMARY: IMC R3 points (max 2000) per dataset, each dataset scored as its own round | arena {a.arena_name} | run {name}",
         f"{'#':>3} {'bot':34} " + " ".join(f"{s:>10}" for s in pts) + f" {'mean':>8}"]
    for i, b in enumerate(order, 1):
        v = [pts[s].get(b, {}).get("total", float("nan")) for s in pts]
        L.append(f"{i:>3} {b:34} " + " ".join(f"{x:10.1f}" for x in v) + f" {statistics.mean(v):8.1f}")
    (HERE / "results" / name / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"summary: {HERE / 'results' / name / 'summary.txt'}")


def run_dataset(a, bots, problems, dataset, name):
    files = sorted(f for f in dataset.glob("*.csv") if not f.stem.endswith("_rfqs"))
    if a.limit:
        files = files[: a.limit]
    out = HERE / "results" / name
    a.dataset_name = dataset.name
    for d in ("sessions", "parts"):
        (out / d).mkdir(parents=True, exist_ok=True)
    tasks = []
    for f in files:
        rq = f.with_name(f.stem + "_rfqs.csv")
        if not rq.exists():
            problems.append({"file": str(f), "reason": "missing _rfqs.csv"})
            continue
        for k in range(a.seeds):
            seed = a.seed_base + k
            tasks.append({"sid": f"{f.stem}_s{seed}", "file": str(f), "rfq_file": str(rq), "seed": seed, "bots": bots,
                          "limit_offset": list(a.limit_offset), "call_limit": a.call_limit, "intervals": a.intervals,
                          "hard_call_limit": a.hard_call_limit, "session_timeout": a.session_timeout,
                          "out_dir": str(out), "paths": a.paths})
    field = {"bots": {b: hashlib.sha256(Path(p).read_bytes()).hexdigest() for b, p in bots.items()},
             "arena": a.arena_name, "dataset": dataset.name, "intervals": a.intervals, "limit_offset": list(a.limit_offset)}
    fp = out / "field.json"
    if fp.exists() and json.loads(fp.read_text()) != field:
        raise SystemExit(f"results/{name} was produced by a different field or setup; use a new --name")
    fp.write_text(json.dumps(field, indent=1))
    todo = [t for t in tasks if not (out / "sessions" / f"{t['sid']}.json").exists()]
    print(f"bots {len(bots)} | sessions {len(tasks)} (to run {len(todo)}) | workers {a.workers}", flush=True)
    failures, attempts, queue, t_start = [], {}, list(todo), time.time()
    while queue:
        inflight = {}
        try:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                while queue or inflight:
                    while queue and len(inflight) < 2 * a.workers:
                        t = queue.pop(0)
                        attempts[t["sid"]] = attempts.get(t["sid"], 0) + 1
                        inflight[ex.submit(run_session, t)] = t
                    done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                    for fu in done:
                        r = fu.result()
                        t = inflight.pop(fu)
                        if not r["ok"]:
                            failures.append({"session_id": t["sid"], "error": r["error"], "traceback": r.get("tb", "")})
                        print(f"  {t['sid']} {'ok' if r['ok'] else 'FAILED ' + r['error'][:120]} {r.get('secs', 0):.1f}s", flush=True)
        except BrokenProcessPool:
            for t in list(inflight.values()):
                if attempts.get(t["sid"], 0) < 2:
                    queue.insert(0, t)
                else:
                    failures.append({"session_id": t["sid"], "error": "worker died twice", "traceback": ""})
    print(f"simulation finished in {time.time() - t_start:.0f}s", flush=True)
    aggregate(out, a, bots, problems, failures)


def aggregate(out, a, bots, problems, failures):
    rows = []
    for f in sorted((out / "sessions").glob("*.json")):
        rows.extend(json.loads(f.read_text())["rows"])
    if not rows:
        print("no sessions"); return
    with (out / "per_session.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    cust = {}
    for f in sorted((out / "parts").glob("*_cust.json")):
        for b, c, n in json.loads(f.read_text()):
            cust[(b, c)] = cust.get((b, c), 0) + n
    with (out / "per_customer.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["bot", "customer_id", "fills"])
        for (b, c), n in sorted(cust.items()):
            w.writerow([b, c, n])
    sessions = sorted({r["session_id"] for r in rows})
    by_bot = {b: [r for r in rows if r["bot"] == b] for b in bots}
    agg = {b: {"pnl": sum(_f(r["official_final_pnl"]) for r in rr), "notional": sum(_f(r["customer_notional"]) for r in rr),
               "orders": sum(_f(r["customer_trades"]) for r in rr)} for b, rr in by_bot.items()}
    pts = r3_points(agg)
    boot = bootstrap_points(by_bot, sessions) if len(sessions) > 3 else {}
    order = sorted(bots, key=lambda b: -pts[b]["total"])
    n = len(sessions)
    L = ["ROUND 3 ARENA EVALUATION - REPORT", "=" * 110,
         f"generated {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} | engine src/rfq (IMC R3 kit) | "
         f"arena {a.arena_name} | dataset {a.dataset_name} | sessions {n} | failed {len(failures)} | bots {len(bots)}", "",
         "1. ROUND 3 POINTS (IMC R3 PARTICIPANTS.md s9: linear ranks, P=1000; PnL over all bots, volume/orders over "
         "bots with summed PnL > 0; whole run = one round; 95% session-bootstrap interval)"]
    hdr = f"{'#':>3} {'bot':34} {'total':>7} {'pnl_pts':>7} {'vol_pts':>7} {'ord_pts':>7} {'boot95':>17} {'pnl/s':>8} {'orders/s':>8} {'notional/s':>10}"
    L += [hdr, "-" * len(hdr)]
    for i, b in enumerate(order, 1):
        bt = boot.get(b)
        L.append(f"{i:>3} {b:34} {pts[b]['total']:7.1f} {pts[b]['pnl']:7.1f} {pts[b]['vol']:7.1f} "
                 f"{pts[b]['ord']:7.1f} " + (f"[{bt[1]:7.1f},{bt[2]:7.1f}]" if bt else " " * 17) +
                 f" {agg[b]['pnl'] / n:8.2f} {agg[b]['orders'] / n:8.1f} {agg[b]['notional'] / n:10.0f}")
    L += ["", "2. PnL PER SESSION (Student-t 95% CI)"]
    hdr = f"{'bot':34} {'n':>4} {'mean':>8} {'95% CI':>19} {'sd':>7} {'P(<0)':>6} {'CVaR5':>8} {'fees':>6} {'penalty':>7} {'disc':>4} {'worst_call':>10}"
    L += [hdr, "-" * len(hdr)]
    for b in order:
        rr = by_bot[b]
        s = summarize([_f(r["official_final_pnl"]) for r in rr])
        if not s["n"]:
            continue
        m = lambda k: statistics.mean([_f(r[k]) for r in rr])
        L.append(f"{b:34} {s['n']:4d} {s['mean']:8.2f} [{s['ci_lo']:8.2f},{s['ci_hi']:8.2f}] {s['sd']:7.2f} {s['p_neg']:6.1%} "
                 f"{s['cvar5']:8.2f} {m('fees_paid'):6.2f} {m('penalties_paid'):7.2f} {sum(bool(r['disconnected']) for r in rr):4d} "
                 f"{max(_f(r['worst_call_s']) for r in rr):10.3f}")
    L += ["", "3. FAILURES / DISCONNECTS"]
    L += [f"  session {f['session_id']}: {f['error']}" for f in failures] or ["  no failed sessions"]
    for b in order:
        rs = sorted({r["disconnect_reason"] for r in by_bot[b] if r["disconnected"]})
        if rs:
            L.append(f"  {b}: disconnected in {sum(bool(r['disconnected']) for r in by_bot[b])} sessions; e.g. {rs[0]}")
    L += [f"  arena {p['file']}: {p['reason']}" for p in problems]
    (out / "report.txt").write_text("\n".join(L), encoding="utf-8")
    (out / "points.json").write_text(json.dumps({"points": pts, "agg": agg, "sessions": n}, indent=1))
    if not a.no_graphs:
        try:
            graphs(out, order, by_bot, pts)
        except Exception as ex:
            (out / "graph_error.txt").write_text(repr(ex))
    print("\n".join(L[: 8 + len(bots)]))
    print(f"report: {out / 'report.txt'}")


def graphs(out, order, by_bot, pts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = out / "graphs"
    g.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, max(5, 0.3 * len(order))))
    left = [0] * len(order)
    for k, c in (("pnl", "tab:blue"), ("vol", "tab:orange"), ("ord", "tab:green")):
        vals = [pts[b][k] for b in order[::-1]]
        ax.barh(order[::-1], vals, left=left, color=c, label=k)
        left = [x + y for x, y in zip(left, vals)]
    ax.legend(); ax.set(title="Round 3 points (linear ranks) by component", xlabel="points")
    fig.tight_layout(); fig.savefig(g / "points.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, max(5, 0.3 * len(order))))
    ax.boxplot([[_f(r["official_final_pnl"]) for r in by_bot[b]] for b in order[::-1]], vert=False, showmeans=True)
    ax.set_yticks(range(1, len(order) + 1)); ax.set_yticklabels(order[::-1]); ax.axvline(0, ls="--", lw=1)
    ax.set(title="Session PnL", xlabel="PnL"); fig.tight_layout(); fig.savefig(g / "pnl_boxplot.png", dpi=140); plt.close(fig)
    sess = sorted({r["session_id"] for b in order for r in by_bot[b]})
    fig, ax = plt.subplots(figsize=(12, 6))
    for b in order[:10]:
        m = {r["session_id"]: _f(r["official_final_pnl"]) for r in by_bot[b]}
        c, cum = 0.0, []
        for s in sess:
            c += m.get(s, 0.0); cum.append(c)
        ax.plot(cum, lw=1.5, label=b)
    ax.legend(fontsize=7); ax.grid(alpha=.3); ax.set(title="Cumulative PnL across sessions (top 10)", xlabel="session")
    fig.tight_layout(); fig.savefig(g / "cumulative_pnl.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
