"""Compare generated R5 sessions with the R5 history (and the history's own 1004-row windows where length matters).
usage: python validate.py [n_sessions=6] [scenario=baseline] [seed0=5000]"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, gen_r5 as G
from common import NB, NP, A as AEXP, const, rmid, idx, P

def stats(Xm, R, tag):
    n = len(Xm); out = {}
    ret = np.diff(Xm[:, :NB], axis=0) / Xm[:-1, :NB]; out['rel_vol_med'] = np.median(ret.std(0))
    E = Xm[:, NB:] - (Xm @ C.DIRECT[NB:].T + C.DCONST[NB:]); out['edge_gap_sd_med'] = np.median(E.std(0))
    out['edge_gap_rho'] = np.median([np.corrcoef(E[1:, j], E[:-1, j])[0, 1] for j in range(NP - NB)])
    EX = Xm[:, NB:] - (Xm[:, :NB] @ AEXP[NB:].T + const[NB:] + rmid[NB:])
    for lo, hi in ((1, 1), (3, 4), (7, 8), (11, 12)):
        k = (C.LEVEL[NB:] >= lo) & (C.LEVEL[NB:] <= hi); out[f'exp_gap_sd_d{lo}-{hi}'] = np.median(EX[:, k].std(0))
    Sb = np.log(Xm[:, :NB])
    def vr(h):
        r1 = np.diff(Sb, axis=0); return np.median([np.var(Sb[h:, j] - Sb[:-h, j]) / (h * r1[:, j].var()) for j in range(NB)])
    out['VR10'] = vr(10); out['VR50'] = vr(50)
    F = Xm[:, :NB] @ AEXP.T; vF = np.diff(F, axis=0).std(0)
    cu = R.customer_id.values; iv = R.interval_id.values - 1; pj = np.array([idx[p] for p in R.product_id]); sd = np.where(R.side.values == 'BUY', 1, -1); q = R.quantity.values; t0 = iv * 10
    sg = np.array([{'TC8R': 1, 'BL2Y': 1, 'PG1H': 1, 'YK3S': -1, 'VN9G': -1, 'MW1V': -1}.get(c, 0) for c in cu])
    def aligned(mask, h, sign=sg):
        ok = mask & (t0 + h < n) & (t0 + h >= 0); return (sign[ok] * sd[ok] * (F[t0[ok] + h, pj[ok]] - F[t0[ok], pj[ok]]) / vF[pj[ok]])
    solid = sg != 0
    for h in (1, 5, 10, 20, 40, 60): out[f'solid_h{h}'] = aligned(solid, h).mean()
    out['solid_hit20'] = (aligned(solid, 20) > 0).mean()
    out['pre_h-20'] = aligned(solid, -20).mean() if False else np.nan
    pref = Xm.mean(0)[NB:]; cat = np.where(np.arange(NP) < NB, 0, 1 + (np.concatenate([np.zeros(NB), pref]) >= G.CUT[0]).astype(int) + (np.concatenate([np.zeros(NB), pref]) >= G.CUT[1]).astype(int))
    for g, nm in enumerate(['base', 'low', 'mid', 'high']): out[f'tilt_{nm}_h20'] = aligned(solid & (cat[pj] == g), 20).mean()
    for qq in (2, 4, 10): out[f'qty{qq}_h20'] = aligned(solid & (q == qq), 20).mean()
    one = lambda c, s: np.where(cu == c, s, 0)
    for c, s in (('UD5M', 1), ('XF7A', -1)):
        for h in (20, 60): out[f'{c}_h{h}'] = aligned(cu == c, h, one(c, s)).mean()
    nrm = np.isin(cu, ['EK6B', 'LR8E']); out['normal_h20'] = aligned(nrm, 20, np.where(nrm, 1, 0)).mean()
    out['rfq_per_interval'] = len(R) / R.interval_id.nunique(); out['buy_share'] = (R.side == 'BUY').mean()
    out['distinct_prod_per_int'] = R.groupby('interval_id').product_id.nunique().mean()
    return out

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6; scn = sys.argv[2] if len(sys.argv) > 2 else 'baseline'; s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
    hist = stats(C.X, C.R, 'history'); wins = [stats(C.X[a:a + 1004], C.R[(C.R.interval_id > a // 10) & (C.R.interval_id <= a // 10 + 100)].assign(interval_id=lambda d: d.interval_id - a // 10), 'w') for a in (0, 1000, 1997)]
    gens = []
    for s in range(n):
        d, r, _ = G.simulate(s0 + s, G.SCEN[scn]); gens.append(stats(d[P].values, r, 'gen'))
    G_ = pd.DataFrame(gens); Wn = pd.DataFrame(wins)
    rows = []
    for k in hist:
        rows.append((k, hist[k], Wn[k].mean(), G_[k].mean(), G_[k].std() / np.sqrt(len(G_))))
    df = pd.DataFrame(rows, columns=['stat', 'history_full', 'history_1004row_windows_mean', f'generated({scn},{n})', 'gen_se']); pd.set_option('display.width', 200)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
