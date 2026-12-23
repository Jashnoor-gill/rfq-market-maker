"""R5 calibration from the history (light). Prints the constants used by gen_r5.py."""
import sys, numpy as np; sys.path.insert(0, '/home/claude/synth5')
import common as C
from common import X, P, NB, NP, A, R, idx, DIRECT, DCONST
n = len(X)
# 1. relative vol per base
ret = np.diff(X[:, :NB], axis=0) / X[:-1, :NB]; REL = ret.std(0); print('REL range', REL.min().round(5), np.median(REL).round(5), REL.max().round(5))
# 2. edge gap sd vs price, rho
E = X[:, NB:] - (X @ DIRECT[NB:].T + DCONST[NB:]); pref = X.mean(0)[NB:]
rho = np.array([np.corrcoef(E[1:, j], E[:-1, j])[0, 1] for j in range(NP - NB)])
sd = E.std(0); innov = np.sqrt(1 - rho ** 2) * sd
print('edge-gap rho median', np.median(rho).round(4), ' sd/price median (bp)', (np.median(sd / pref) * 1e4).round(2))
for c in (0.0003, 0.0005, 0.0007):
    print(' model sd=max(0.05, %.4f*price): median ratio sd/model' % c, np.median(sd / np.maximum(0.05, c * pref)).round(3), ' cv', (np.std(sd / np.maximum(0.05, c * pref)) / np.mean(sd / np.maximum(0.05, c * pref))).round(3))
# best c via median-ratio=1 on log scale
cs = np.linspace(0.0001, 0.001, 91); best = min(cs, key=lambda c: abs(np.median(np.log(sd / np.maximum(0.05, c * pref)))))
print('best c', best.round(5)); np.savez('/home/claude/synth5/calib_gap.npz', best=best, rho=np.median(rho))
# 3. RFQ stream
print('rfq/interval', len(R) / R.interval_id.nunique(), 'BUY share', (R.side == 'BUY').mean().round(3), 'qty shares', R.quantity.value_counts(normalize=True).sort_index().round(3).to_dict())
print('customer shares', R.customer_id.value_counts(normalize=True).round(3).to_dict())
print('distinct products per interval', R.groupby('interval_id').product_id.nunique().mean().round(1), 'base share', R.product_id.str[1:].astype(int).le(NB).mean().round(3))
# 4. kernel: aligned base-implied move by horizon, solid informed
vol = np.diff(X, axis=0).std(0); F = X[:, :NB] @ A.T            # base-implied value per product
dF = F - F[0]
sign = {c: 1 for c in ('TC8R', 'BL2Y', 'PG1H')}; sign.update({c: -1 for c in ('YK3S', 'VN9G', 'MW1V')})
cu = R.customer_id.values; iv = R.interval_id.values - 1; pj = np.array([idx[p] for p in R.product_id]); sd_ = np.where(R.side.values == 'BUY', 1, -1); q = R.quantity.values
sg = np.array([sign.get(c, 0) for c in cu]); vF = np.diff(F, axis=0).std(0)
H = [1, 2, 3, 5, 7, 9, 10, 15, 20, 30, 40, 60, 80]
t0 = iv * 10; res = {}
for name, cs_ in (('smart', (1,)), ('dumb', (-1,))):
    k = np.isin(sg, cs_)
    out = []
    for h in H:
        ok = k & (t0 + h < n); mv = sg[ok] * sd_[ok] * (F[t0[ok] + h, pj[ok]] - F[t0[ok], pj[ok]]) / vF[pj[ok]]
        if name == 'dumb': mv = mv  # sg already flips (dumb = -1)
        out.append(mv.mean())
    res[name] = np.array(out)
pool = (res['smart'] + res['dumb']) / 2
print('kernel (aligned base-implied move, vol units) h:', H); print(' smart', res['smart'].round(3)); print(' dumb ', res['dumb'].round(3)); print(' pool ', pool.round(3))
# Weibull fit A(1-exp(-(h/tau)^k)) on pooled
from itertools import product as ip
best_ = None
for A_ in np.linspace(0.3, 0.8, 26):
    for tau in np.linspace(5, 60, 56):
        for kk in np.linspace(0.8, 3, 23):
            pr = A_ * (1 - np.exp(-(np.array(H) / tau) ** kk)); e = ((pr - pool) ** 2).sum()
            if best_ is None or e < best_[0]: best_ = (e, A_, tau, kk)
print('Weibull fit A=%.3f tau=%.1f k=%.2f (sse %.4f)' % (best_[1], best_[2], best_[3], best_[0]))
# 5. price-group tilt: aligned move h=20 by base / low / mid / high derived price third (solid informed)
cut = np.quantile(pref, [1 / 3, 2 / 3]); cat = np.where(np.arange(NP) < NB, 0, 1 + (np.concatenate([np.zeros(NB), pref]) >= cut[0]).astype(int) + (np.concatenate([np.zeros(NB), pref]) >= cut[1]).astype(int))
print('price cuts', cut.round(0))
h = 20; ok = (sg != 0) & (t0 + h < n); mv = sg * sd_ * (F[np.minimum(t0 + h, n - 1), pj] - F[t0, pj]) / vF[pj]
for g, nm in enumerate(['base', 'low', 'mid', 'high']):
    k = ok & (cat[pj] == g); print(' ', nm, 'n', k.sum(), 'aligned h20 %.3f' % mv[k].mean(), '(se %.3f)' % (mv[k].std() / np.sqrt(k.sum())))
# size effect pooled
for qq in (2, 4, 10):
    k = ok & (q == qq); print(' qty', qq, 'aligned h20 %.3f' % mv[k].mean())
# 6. base variance ratio
Sb = X[:, :NB]; lr = np.diff(np.log(Sb), axis=0)
def vr(h): return np.median([ (np.var(np.log(Sb[h:, j]) - np.log(Sb[:-h, j]))) / (h * lr[:, j].var()) for j in range(NB)])
print('VR h=10/50', vr(10).round(3), vr(50).round(3))
