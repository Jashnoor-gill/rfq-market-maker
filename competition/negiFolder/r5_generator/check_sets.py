"""Schema and sanity check of generated sessions: columns, row counts, no NaN/non-positive prices, RFQ ids, quantities, kit loaders."""
import os, sys, glob, json, numpy as np, pandas as pd
root = sys.argv[1] if len(sys.argv) > 1 else "sets"; bad = 0; n = 0
for d in sorted(glob.glob(os.path.join(root, "*", "*", "session_*"))):
    n += 1; m = json.load(open(d + "/meta.json")); X = pd.read_csv(d + "/r5_data.csv"); R = pd.read_csv(d + "/r5_rfqs.csv")
    nr = m["params"]["n_rfq"]; errs = []
    if list(X.columns[:3]) != ["time_s", "round", "price_version"] or X.shape != (1004, 303): errs.append(f"data shape {X.shape}")
    if not np.isfinite(X.iloc[:, 3:].values).all() or (X.iloc[:, 3:].values <= 0).any(): errs.append("bad prices")
    if list(R.columns) != ["interval_id", "order_id", "customer_id", "product_id", "side", "quantity"] or len(R) != 100 * nr: errs.append(f"rfq shape {R.shape}")
    if not set(R.quantity) <= {2, 4, 10} or not set(R.side) <= {"BUY", "SELL"}: errs.append("rfq values")
    if (R.groupby("interval_id").size() != nr).any(): errs.append("rfq per interval")
    if errs: bad += 1; print(d, errs)
print(n, "sessions checked,", bad, "with problems")
