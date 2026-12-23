"""Test a Round 6 bot end to end against the Round 6 demo exchange (r6_exchange.py).

From the kit folder, with the virtual environment active:

    python r6/r6_demo.py                                          # r6_participant.py vs 2 example dealers
    python r6/r6_demo.py --bot myteam_round6.py                 # your bot
    python r6/r6_demo.py --bot myteam_round6.py --check-only    # pre-flight check only
    python r6/r6_demo.py --bot myteam_round6.py --rfq-mode zero # no RFQs at all
    python r6/r6_demo.py --bot myteam_round6.py --rfq-mode max  # MAX_RFQS_PER_INTERVAL every interval

It is kit/run_demo.py with Round 6 defaults; every run_demo option works (python r6/r6_demo.py --help).
--rfq-mode history (the default) replays r6_rfqs.csv, whose count per interval varies like the live one.
The pre-flight check also times quote() on MAX_RFQS_PER_INTERVAL RFQs and hedge() in an interval with none.
"""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from kit import run_demo  # noqa: E402

DEFAULTS = {"--exchange": "r6.r6_exchange", "--data": str(HERE / "r6_data.csv"),
            "--rules": str(HERE / "r6_settlement_rules.csv"), "--bot": str(HERE / "r6_participant.py")}
MODES = ("history", "zero", "max")


def main():
    from r6.r6_exchange import MAX_RFQS_PER_INTERVAL
    args, mode = [], "history"
    rest = iter(sys.argv[1:])
    for arg in rest:
        if arg == "--rfq-mode" or arg.startswith("--rfq-mode="):
            mode = arg.split("=", 1)[1] if "=" in arg else next(rest, None)
            if mode not in MODES:
                sys.exit(f"--rfq-mode must be one of {', '.join(MODES)}")
        elif arg in ("-h", "--help"):
            print(__doc__)
            args.append(arg)
        else:
            args.append(arg)
    os.environ["RFQ_DEMO_RFQ_MODE"] = mode
    os.environ["RFQ_DEMO_RFQ_TEXT"] = {"history": f"0-{MAX_RFQS_PER_INTERVAL} RFQs per interval (replayed from the history)",
                                       "zero": "no RFQs (--rfq-mode zero)",
                                       "max": f"{MAX_RFQS_PER_INTERVAL} RFQs every interval (--rfq-mode max)"}[mode]
    # RFQs come from the mode; --rfqs only feeds run_demo's summary.
    DEFAULTS["--rfqs"] = str({"history": MAX_RFQS_PER_INTERVAL // 2, "zero": 0, "max": MAX_RFQS_PER_INTERVAL}[mode])
    given = {arg.split("=", 1)[0] for arg in args}
    for flag, value in DEFAULTS.items():
        if flag not in given:
            args += [flag, value]
    sys.argv[1:] = args
    run_demo.main()


if __name__ == "__main__":
    main()
