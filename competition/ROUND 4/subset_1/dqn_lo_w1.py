"""Round 4 bot: joint gap engine on the exchange + every RFQ quoted off the exchange price.

hedge(): per call, an LP over all 200 positions (numpy Mehrotra interior point, ~10 ms; r4gen/gap_dual.py):
  max -d.dx - fee (1 + hurdle) |dx|  s.t. |x| <= interval limit (end limit in the closing window, 0 for products with a
  rand term wider than flat_rand) and zero net base exposure W^T x = 0; in the closing window also zero net exposure to every rand term
  (rand_neutral: the settled book does not depend on the draws). d = exchange price - formula resolved to base
  prices (rand at midpoint). Derived positions rounded, base = -round(exposure), clipped. Offline: ~12,600 per 10 intervals.
quote(): every RFQ, every call. Our edge per unit vs the exchange price (what the customer's limit is checked against):
  e = edge_a + edge_b / qty - shift_w * shift (negative = subsidy), shift = LP marginal value of the fill per unit
  (-sign x reduced cost, clipped to +-shift_cap x fee). On top of the gap engine a fill's gap is worth ~0
  (ROUND4_FINDINGS 4d), so orders/notional cost about qty x e. room: in the last room_ticks ticks before each match, while an RFQ is open (and holding room costs at most room_max:
  qty x the LP's marginal value of that capacity, from the last solve's reduced cost beyond fee x (1 + hurdle)), its product's limit is held back by its qty on the side the
  fill would push (live may make fills that worsen a breach ineligible: kit customer_fills_respect_limits). beat_max: a formula-fair rival (one-level formula on referenced prices +
  form_a + form_b/qty) is outbid by a tick when that costs at most beat_max per order beyond e. hold: a breach left by customer fills may stay until hold_end ticks into the interval (only checked at the
  boundary; exchange trades never worsen it). Fills that ADD to the book on the gap's favourable side are then worth
  ~val_k x |gap| - fee per unit (offline +3.7 per fill vs -0.6 on the other side): quote them at add_a + add_b/qty or
  val_share of that value, whichever is more aggressive. brake: if the fair-value PnL drops below brake_pnl,
  e >= 0 (no subsidy).
learn: the live price-to-beat. on_customer_result gives every RFQ's winner and price, so a lost RFQ is an exact sample
  of the best rival edge B (same sign as e) and a won one a censored sample (B > our edge). Per bucket (qty x price
  band) keep the last learn_keep samples with z = side x one-level gap; P(win at e) = share of the learn_k nearest in
  z that would lose to e. Once learn_min of them are usable, e becomes the most valuable of {e, B_j - tick} in
  [wtp, e]: max P(e) x qty x (e - wtp) (first-price auction at our willingness to pay wtp = wtp_a + wtp_b/qty, or
  val_share x the fill value on the add+fav side if more). learn_shade: candidates above e too (pay less where we
  overpay), fed by probes: a share learn_probe of RFQs (by order-id hash, so demo and sim agree) is quoted at the chosen
  edge + one of learn_steps per unit.
RULES is baked from r4/r4_settlement_rules.csv (bots may not read files): regenerate it with
  python -c "import csv;print({r['product']:r['settlement'] for r in csv.DictReader(open('r4/r4_settlement_rules.csv'))})"
"""
import re
import zlib
import numpy as np
from rfq.sdk import round_quote

RULES = {
    'P001': 'LAST_PRICE',
    'P002': 'LAST_PRICE',
    'P003': 'LAST_PRICE',
    'P004': 'LAST_PRICE',
    'P005': 'LAST_PRICE',
    'P006': 'LAST_PRICE',
    'P007': 'LAST_PRICE',
    'P008': 'LAST_PRICE',
    'P009': 'LAST_PRICE',
    'P010': 'LAST_PRICE',
    'P011': 'LAST_PRICE',
    'P012': 'LAST_PRICE',
    'P013': 'LAST_PRICE',
    'P014': 'LAST_PRICE',
    'P015': 'LAST_PRICE',
    'P016': 'LAST_PRICE',
    'P017': 'LAST_PRICE',
    'P018': 'LAST_PRICE',
    'P019': 'LAST_PRICE',
    'P020': 'LAST_PRICE',
    'P021': 'LAST_PRICE',
    'P022': 'LAST_PRICE',
    'P023': 'LAST_PRICE',
    'P024': 'LAST_PRICE',
    'P025': 'LAST_PRICE',
    'P026': 'LAST_PRICE',
    'P027': 'LAST_PRICE',
    'P028': 'LAST_PRICE',
    'P029': 'LAST_PRICE',
    'P030': 'LAST_PRICE',
    'P031': '2*P025 + 1.5*P017 + 0.25*P026 + rand(-5, 5)',
    'P032': '0.5*P029 + 2*P013 + 0.25*P031 + 1.5*P012 + 0.25*P002 + 47.09 + rand(0, 60)',
    'P033': '1.5*P002',
    'P034': '2*P031',
    'P035': '3*P014',
    'P036': 'P001 - 0.25*P024 + 27.96 + rand(0, 10)',
    'P037': 'P013 + 0.25*P009 + 1.5*P036 + 2*P028 + 2*P025',
    'P038': 'P022 - 0.5*P017 + 203.15',
    'P039': '0.5*P006 + 1.5*P025 + 0.5*P011 + 2*P037 + 2*P015 + 5.38',
    'P040': '2*P009 + 0.5*P005 + 0.5*P010 + 31.39',
    'P041': '0.5*P033',
    'P042': '1.5*P021 + 0.5*P029 + 2*P041 + rand(0, 50)',
    'P043': '1.5*P018 + 2*P006 + P019 + 0.25*P037 + 28.03',
    'P044': 'P016 - 0.25*P037 + 706.93',
    'P045': '2*P042 + P024 + 2*P017 + 24.89',
    'P046': 'P030 - P024 + 248.32',
    'P047': 'P031 - 0.5*P030 + 49.5',
    'P048': '0.25*P041 + 1.5*P002',
    'P049': '1.5*P042 + 0.5*P045',
    'P050': 'P031 - P034 + 2538.77',
    'P051': '0.25*P040 + 0.25*P036 + 0.25*P048 + 1.5*P003 + 0.25*P050',
    'P052': 'P017 + 1.5*P035 + P008 + 0.25*P039',
    'P053': 'P010 + 1.5*P036 + rand(-10, 10)',
    'P054': '1.5*P028 + rand(-6, 6)',
    'P055': '0.5*P035 + rand(-10, 10)',
    'P056': '3*P046 + rand(0, 20)',
    'P057': 'P049 - P001 + 404.57',
    'P058': '2*P045 + 0.5*P027 + P007 + 1.5*P016 + 0.5*P023 + 34.11',
    'P059': '0.25*P054 + 2*P045 + 2*P006',
    'P060': '0.5*P029 + 1.5*P054 + 2*P046',
    'P061': 'P040 - 0.5*P057 + 3292.54',
    'P062': 'P012 - P020 + 367.8',
    'P063': 'P035 - P051 + 3510.42',
    'P064': '0.25*P011 + 0.5*P004 + 0.5*P017 + rand(-7, 8)',
    'P065': '2*P025 + rand(-10, 10)',
    'P066': 'P009 - 0.25*P023 + 117.17',
    'P067': 'P046 - 0.5*P033 + 367.28 + rand(0, 20)',
    'P068': '0.5*P017 + 1.5*P034 + 0.5*P035',
    'P069': '3*P050',
    'P070': '1.5*P004',
    'P071': 'P002 - P001 + 745.71',
    'P072': 'P059 - 0.25*P043 + 120.76',
    'P073': '2*P044 + 2*P003 + 0.25*P022 + 1.5*P012 + 14.9',
    'P074': '1.5*P057 + 2*P007 + P016',
    'P075': 'P038 + 2*P028 + 0.5*P014 + 25.67',
    'P076': '0.25*P011 + 2*P046 + 1.5*P027 + 2*P060 + 0.5*P009 + rand(0, 20)',
    'P077': '1.5*P065',
    'P078': '0.25*P056 + 1.5*P021 + 1.5*P036 + 0.25*P011 + rand(0, 76)',
    'P079': '2*P018 + 1.5*P005 + 2*P024 + 2*P072 + rand(0, 20)',
    'P080': '3*P074',
    'P081': '0.5*P012 + 0.25*P023 + 21.85',
    'P082': 'P046 + 1.5*P024 + 0.5*P023 + 0.5*P010 + 0.5*P018 + 10.12',
    'P083': '2*P024',
    'P084': '0.25*P024 + P010 + P028 + 0.25*P030 + 0.25*P039',
    'P085': 'P021 + 2*P012 + 2*P041 + 49.24',
    'P086': 'P084 + 2*P054 + 2*P016 + 3.93',
    'P087': '3*P081',
    'P088': 'P045 - 0.25*P010 + 15.25',
    'P089': '0.5*P022',
    'P090': '1.5*P070 + P080 + 8.49',
    'P091': '2*P020 + 0.5*P030 + P087 + 47.24',
    'P092': '0.5*P002 + P050',
    'P093': 'P027 - 0.5*P019 + 290.26',
    'P094': '0.5*P008 + P038 + 0.5*P010 + 1.5*P045 + 0.5*P006',
    'P095': '0.5*P094 + 0.25*P009 + 0.25*P015 + P017',
    'P096': '0.25*P065 + 0.5*P002 + 1.5*P027 + 2*P013 + 2*P068',
    'P097': 'P019 - 0.5*P030 + 90.16',
    'P098': '0.5*P050 + 0.25*P002 + 2*P028',
    'P099': '3*P027 + rand(-5, 5)',
    'P100': 'P074 + 2*P083 + 0.5*P008',
    'P101': '3*P044 + rand(-10, 10)',
    'P102': 'P021 + 0.5*P028 + 0.5*P042 + P015',
    'P103': '0.25*P070 + 0.25*P004 + 0.5*P029',
    'P104': '0.5*P003 + 2*P028 + 20.05',
    'P105': 'P029 - 0.5*P005 + 127.18',
    'P106': 'P084 - 0.5*P028 + 16.31',
    'P107': 'P027 - 0.5*P105 + 473.71',
    'P108': '2*P064 + 0.5*P103 + 0.5*P026 + P063 + 45.3 + rand(-5, 5)',
    'P109': '0.25*P091 + P019 + 2*P015 + 1.5*P010',
    'P110': '2*P029 + 2*P066 + 2*P023',
    'P111': '0.25*P091 + 0.5*P093 + 1.5*P004 + 0.5*P021',
    'P112': 'P029 + 1.5*P016 + 0.5*P019 + 0.5*P014 + 0.25*P008',
    'P113': '1.5*P023 + 0.5*P009 + 1.5*P004 + 0.5*P030 + 35.82',
    'P114': 'P003 - 0.5*P006 + 206.79',
    'P115': '2*P032',
    'P116': '0.5*P008 + 0.25*P051 + P046 + 1.5*P035 + rand(0, 82)',
    'P117': '1.5*P010 + P001 + 2*P008 + 1.5*P017 + 0.5*P040 + rand(0, 86)',
    'P118': 'P090 - 0.25*P096 + 517.49',
    'P119': '2*P021 + P012 + 0.25*P014 + 2*P076 + 0.25*P006 + 2.98',
    'P120': '1.5*P098 + 0.25*P009',
    'P121': 'P083 - 0.5*P021 + 276.69',
    'P122': '2*P075 + 0.25*P004 + 0.5*P026 + 1.5*P107',
    'P123': '2*P044 + 0.25*P115 + P025',
    'P124': '1.5*P073',
    'P125': '0.5*P011 + P020 + 2*P013 + 2*P010',
    'P126': '0.25*P024 + 0.25*P004',
    'P127': '2*P003 + P018 + 0.5*P005',
    'P128': 'P025 - 0.25*P004 + 118.64',
    'P129': '1.5*P095',
    'P130': '1.5*P023',
    'P131': '0.5*P052',
    'P132': 'P021 + 1.5*P068 + 2*P010 + 2*P069 + 0.5*P018 + rand(-776, 777)',
    'P133': 'P019 + 1.5*P093',
    'P134': 'P015 + 2*P021 + 1.5*P003 + 0.5*P011 + rand(0, 71)',
    'P135': '0.25*P010 + 2*P013 + 0.25*P029 + 2*P007 + 2*P027 + 15.88 + rand(0, 10)',
    'P136': '0.25*P019 + 0.25*P064',
    'P137': 'P025 + 0.5*P038 + 0.5*P062 + 1.5*P043',
    'P138': 'P009 + 0.25*P007 + 2*P017 + 24.45',
    'P139': '0.5*P126 + 2*P014 + 2*P030 + 1.5*P005',
    'P140': 'P109 - 0.5*P069 + 13051.7',
    'P141': '3*P018',
    'P142': 'P102 - 0.25*P028 + 8.18',
    'P143': '2*P105',
    'P144': '2*P078 + 0.5*P139 + 0.25*P053 + P017',
    'P145': '0.25*P017 + 0.25*P081 + 1.5*P023 + 0.25*P053',
    'P146': '3*P014',
    'P147': '0.25*P132 + 0.5*P105 + 1.5*P074 + 0.5*P017 + 1.5*P086',
    'P148': '0.5*P028 + 1.5*P099 + P010 + 5.24',
    'P149': '0.5*P120 + P008 + 2*P018 + 2*P020',
    'P150': 'P039 - P082 + 1841.05',
    'P151': 'P013 - 0.5*P079 + 12664.5',
    'P152': '2*P111',
    'P153': '0.5*P063 + rand(0, 10)',
    'P154': 'P018 + 0.25*P110 + 1.5*P026 + P145',
    'P155': '0.25*P001 + P006 + 0.5*P012 + 1.5*P005',
    'P156': 'P002 + 0.25*P008 + 0.5*P021 + 11.37',
    'P157': 'P001 - P153 + 5660.02',
    'P158': '3*P067',
    'P159': 'P005 + 0.25*P015 + P016 + 1.5*P007 + 0.5*P082 + 21.26',
    'P160': 'P151 - 0.5*P014 + 12.4 + rand(0, 20)',
    'P161': 'P016 + 1.5*P097 + P021 + 10.72',
    'P162': '0.5*P150 + 1.5*P089 + 48.29',
    'P163': 'P111 + 1.5*P058 + P018 + 1.5*P025 + 0.5*P026 + 12.17 + rand(-10, 10)',
    'P164': '2*P007',
    'P165': 'P009 - 0.5*P030 + 103.56',
    'P166': '2*P015 + P033',
    'P167': '0.25*P003 + P024 + rand(0, 10)',
    'P168': 'P115 + 1.5*P012 + 0.25*P005 + 0.25*P003 + 2*P004 + 24.75',
    'P169': 'P106 - 0.5*P043 + 1517.21',
    'P170': '0.25*P160 + 1.5*P142 + 1.5*P027 + 43.01',
    'P171': '0.25*P009 + P025 + P127 + 0.25*P023 + P140',
    'P172': '0.25*P009 + 1.5*P112 + 1.5*P024',
    'P173': 'P119 + P131 + P112 + 0.5*P023 + rand(-5, 5)',
    'P174': 'P006 + 0.25*P014 + P013 + 1.5*P016 + 1.5*P113 + 4.61',
    'P175': '1.5*P077',
    'P176': 'P118 + P006 + 0.5*P051',
    'P177': '0.25*P018 + 0.5*P004',
    'P178': 'P020 - 0.25*P002 + 130.42',
    'P179': '0.5*P036',
    'P180': 'P003 - 0.25*P146 + 209.75 + rand(-12, 13)',
    'P181': '1.5*P013 + 2*P012',
    'P182': '1.5*P006 + P076 + 1.5*P003 + 2*P090',
    'P183': 'P023 - 0.25*P180 + 232.93 + rand(-5, 5)',
    'P184': 'P008 - P011 + 681.55',
    'P185': '0.25*P016 + 0.25*P072 + P030 + 2*P074 + 1.5*P023 + 25.95',
    'P186': '2*P021',
    'P187': '0.5*P009 + 0.5*P005 + 0.25*P002 + 2*P027 + 0.25*P046',
    'P188': 'P001 + P125 + 0.25*P011 + P025',
    'P189': '0.5*P005 + 0.5*P003 + 2*P098 + P021 + 0.5*P185',
    'P190': 'P068 + P027',
    'P191': '0.25*P026 + 1.5*P176',
    'P192': '3*P021',
    'P193': '1.5*P018 + 0.5*P097 + 1.5*P184 + 1.5*P118 + 2*P162',
    'P194': 'P006 + 2*P030 + P026 + P015 + 1.5*P029',
    'P195': 'P003 - 0.5*P030 + 109.11',
    'P196': '0.5*P016 + rand(-5, 5)',
    'P197': '0.5*P098',
    'P198': '0.5*P001 + 0.5*P004 + 2*P076',
    'P199': 'P009 + 0.25*P017 + 1.5*P005 + 1.5*P006 + 1.5*P047',
    'P200': '0.5*P177 + 2*P011 + 0.25*P084 + 0.5*P001 + P021',
}


def resolve(rules):
    """product -> (base weights, constant), rand terms at their midpoint; plus each product's own rand width."""
    raw, width = {}, {}
    for p, s in rules.items():
        s = s.strip()
        if s == "LAST_PRICE":
            raw[p] = None
            continue
        lo = hi = 0.0
        m = re.search(r"rand\(([-\d.]+),\s*([-\d.]+)\)", s)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            s = s[:m.start()] + "0" + s[m.end():]
        w, c = {}, (lo + hi) / 2
        for term in re.findall(r"[+-]?[^+-]+", s.replace(" ", "")):
            mm = re.fullmatch(r"([+-]?)(?:([\d.]+)\*)?(P\d{3})", term)
            if mm:
                w[mm.group(3)] = w.get(mm.group(3), 0.0) + (-1 if mm.group(1) == "-" else 1) * float(mm.group(2) or 1)
            else:
                c += float(term)
        raw[p], width[p] = (w, c), hi - lo
    res = {}

    def go(p):
        if p not in res:
            if raw[p] is None:
                res[p] = ({p: 1.0}, 0.0)
            else:
                w, c = {}, raw[p][1]
                for q, a in raw[p][0].items():
                    wq, cq = go(q)
                    c += a * cq
                    for b, v in wq.items():
                        w[b] = w.get(b, 0.0) + a * v
                if width[p] > 0:                    # own rand term: a pseudo base factor "~p" (zero price)
                    w["~" + p] = 1.0
                res[p] = (w, c)
        return res[p]
    for p in raw:
        go(p)
    return res, width, raw


BIG = 1e3


def ipm(a, A, b, ub, iters=80, tol=1e-7):
    """min a.w  s.t.  A w = b, 0 <= w <= ub  (ub > 0), Mehrotra predictor-corrector. Returns w, y (equality duals)."""
    n = len(a)
    w = ub / 2; t = ub - w; z = np.ones(n); s = np.ones(n); y = np.zeros(A.shape[0])
    scale = 1 + np.abs(a).max()
    for _ in range(iters):
        rp = b - A @ w
        rd = a - A.T @ y - z + s
        mu = (w @ z + t @ s) / (2 * n)
        if mu < tol * scale and np.abs(rp).max() < 1e-6 and np.abs(rd).max() < 1e-6 * scale:
            break
        theta = 1 / (z / w + s / t)
        M = (A * theta) @ A.T + 1e-12 * np.eye(A.shape[0])

        def direction(sig_mu, cw=0, ct=0):
            rhs = rd - (sig_mu - cw) / w + z + (sig_mu - ct) / t - s
            dy = np.linalg.solve(M, rp + (A * theta) @ rhs)
            dw = theta * (A.T @ dy - rhs)
            dz = (sig_mu - cw - w * z - z * dw) / w
            ds = (sig_mu - ct - t * s + s * dw) / t
            return dw, dy, dz, ds

        def steplen(dw, dz, ds):
            al = 1.0
            for v, dv in ((w, dw), (t, -dw), (z, dz), (s, ds)):
                m = dv < 0
                if m.any():
                    al = min(al, (-v[m] / dv[m]).min())
            return al
        dw, dy, dz, ds = direction(0.0)
        al = steplen(dw, dz, ds)
        mu_aff = ((w + al * dw) @ (z + al * dz) + (t - al * dw) @ (s + al * ds)) / (2 * n)
        sig = (mu_aff / mu) ** 3
        dw, dy, dz, ds = direction(sig * mu, dw * dz, -dw * ds)
        al = min(1.0, 0.995 * steplen(dw, dz, ds))
        w = w + al * dw; t = t - al * dw; z = z + al * dz; s = s + al * ds; y = y + al * dy
        t = np.maximum(t, 1e-14); w = np.maximum(w, 1e-14)
    return w, y


def solve(d, x0, ylo, yhi, c, W):
    """Book y maximising -d.(y - x0) - c|y - x0| with ylo <= y <= yhi and W^T y = 0 (slacks at cost BIG keep it feasible)."""
    N, K = W.shape
    lo, hi = ylo - x0, yhi - x0
    ulo, uhi = np.maximum(lo, 0), np.maximum(hi, 0)
    vlo, vhi = np.maximum(-hi, 0), np.maximum(-lo, 0)
    lw = np.concatenate([ulo, vlo, np.zeros(2 * K)])
    uw = np.concatenate([uhi, vhi, np.full(2 * K, BIG)])
    a = np.concatenate([d + c, c - d, np.full(2 * K, BIG)])
    A = np.hstack([W.T, -W.T, np.eye(K), -np.eye(K)])
    b = -W.T @ x0 - A @ lw
    free = uw - lw > 1e-9
    w = lw.copy()
    ydual = np.zeros(K)
    if free.any():
        wf, ydual = ipm(a[free], A[:, free], b, (uw - lw)[free])
        w[free] += wf
    return x0 + w[:N] - w[N:2 * N], ydual


class Dealer:
    def __init__(self, hurdle=4.0, flat_rand=1e9, rand_neutral=True, edge_a=-0.02, edge_b=-0.30, shift_w=1.0, shift_cap=1.0,
                 brake_pnl=-500.0, room=False, room_ticks=2, room_max=1e9, form_a=-0.02, form_b=-0.30, beat_max=0.0,
                 hold=True, hold_end=8, add_a=-0.65, add_b=-0.30, val_k=0.47, val_share=0.8, strict=False,
                 learn=False, learn_k=25, learn_min=10, learn_keep=300, wtp_a=-0.90, wtp_b=-0.40,
                 learn_shade=False, learn_probe=0.1, learn_steps=(0.1, 0.25, 0.5), learn_outbid=True,
                 learn_lossmin=0.0, learn_q=0.0, edge_n=0.0, wtp_n=0.0):
        self.hurdle, self.flat_rand, self.rand_neutral = hurdle, flat_rand, rand_neutral
        self.edge_a, self.edge_b, self.shift_w, self.shift_cap, self.brake_pnl = edge_a, edge_b, shift_w, shift_cap, brake_pnl
        self.form_a, self.form_b, self.beat_max = form_a, form_b, beat_max
        self.hold, self.hold_end, self.add_a, self.add_b, self.val_k, self.val_share = hold, hold_end, add_a, add_b, val_k, val_share
        self.strict, self.room, self.room_ticks, self.room_max = strict, room, room_ticks, room_max
        self.learn, self.learn_k, self.learn_min, self.learn_keep = learn, learn_k, learn_min, learn_keep
        self.wtp_a, self.wtp_b = wtp_a, wtp_b
        self.learn_shade, self.learn_probe, self.learn_steps = learn_shade, learn_probe, tuple(learn_steps)
        self.learn_outbid = learn_outbid           # False: never below the v2 edge (shading only)
        self.learn_lossmin, self.learn_q = learn_lossmin, learn_q   # damper: outbid only in pools we mostly lose, not past the q-quantile winner
        self.edge_n, self.wtp_n = edge_n, wtp_n    # per unit per unit of price (idea 2: notional is cheap on expensive products)
        self.seen = {}                             # order_id -> (bucket, z, sg, ref) at our latest quote
        self.obs = {}                              # bucket -> [(z, edge, censored)], the best rival edge samples
        self.iv = (None, 0)                        # (interval_id, its first price_version)
        self.errors = 0
        res, width, raw = resolve(RULES)
        self.names = sorted(RULES)
        self.ix = {p: i for i, p in enumerate(self.names)}
        self.base = [p for p in self.names if RULES[p].strip() == "LAST_PRICE"]
        self.nb = len(self.base)
        assert self.names[:self.nb] == self.base
        N = len(self.names)
        cols = self.base + sorted("~" + p for p, v in width.items() if v > 0)
        ci = {b: j for j, b in enumerate(cols)}
        self.W = np.zeros((N, len(cols))); self.C = np.zeros(N); self.randw = np.zeros(N)
        for p, (w, c) in res.items():
            self.C[self.ix[p]] = c
            self.randw[self.ix[p]] = width.get(p, 0.0)
            for b, v in w.items():
                self.W[self.ix[p], ci[b]] = v
        self.Wb = self.W[:, :self.nb]              # base exposure; self.W adds one column per rand term (closing window)
        self.W1 = np.zeros((N, N)); self.C1 = np.zeros(N)   # one-level formulas (referenced products): the obvious fair
        for p, r in raw.items():
            if r is not None:
                self.C1[self.ix[p]] = r[1]
                for q, a in r[0].items():
                    self.W1[self.ix[p], self.ix[q]] = a
        self.isder = np.array([raw[p] is not None for p in self.names])
        self.spec = None
        self.red = np.zeros(N)                     # reduced cost d - W.lambda of the last solve

    def _setup(self, market):
        pr = market["products"]
        self.spec = pr
        f = lambda k: np.array([float(pr[p].get(k) or 1e9) for p in self.names])
        self.L = np.minimum(f("interval_max_long"), f("interval_max_short"))
        self.E = np.minimum(f("max_long"), f("max_short"))
        self.E[self.randw > self.flat_rand] = 0
        self.fee = np.array([float(pr[p].get("fee_per_unit") or 0.0) for p in self.names])

    def _gap(self, market):
        px = np.array([float(market["prices"][p]) for p in self.names])
        return px - (self.C + self.Wb @ px[:self.nb])

    def _fail(self):
        self.errors += 1
        if self.strict:
            raise

    def hedge(self, market, portfolio):
        try:
            if self.spec is None:
                self._setup(market)
            x = np.array([float(portfolio["positions"].get(p, 0.0)) for p in self.names])
            d = self._gap(market)
            lim = self.E if market.get("closing") else self.L
            hi, lo = lim.copy(), -lim
            if market.get("interval_id") != self.iv[0]:
                self.iv = (market.get("interval_id"), market.get("price_version", 0))
            tick = market.get("price_version", 0) - self.iv[1]   # 0..9 within the interval; the match follows tick 9
            if self.room and tick >= 10 - self.room_ticks:   # keep room for the open RFQs, in case fills may not worsen a breach
                c = self.fee * (1 + self.hurdle)
                for o in market.get("active_orders") or ():
                    i = self.ix[o["product_id"]]
                    sg = 1.0 if o["side"] == "SELL" else -1.0      # we buy from a selling customer
                    if o["quantity"] * max(-sg * self.red[i] - c[i], 0.0) > self.room_max:
                        continue                   # capacity there is worth more than room_max: the LP keeps it
                    if o["side"] == "SELL":
                        hi[i] -= o["quantity"]
                    else:
                        lo[i] += o["quantity"]
                hi, lo = np.clip(hi, -lim, lim), np.clip(lo, -lim, lim)
                mid = np.round((hi + lo) / 2)
                hi, lo = np.where(lo > hi, mid, hi), np.where(lo > hi, mid, lo)
            if self.hold and not market.get("closing") and tick < self.hold_end:
                hi, lo = np.maximum(hi, x), np.minimum(lo, x)   # a customer-fill breach may stay until the next check
            Wc = self.W if market.get("closing") and self.rand_neutral else self.Wb   # settle rand-neutral
            y, lam = solve(d, x, lo, hi, self.fee * (1 + self.hurdle), Wc)
            self.red = d - Wc @ lam
            nb = self.nb
            y[nb:] = np.clip(np.round(y[nb:]), lo[nb:], hi[nb:])
            y[:nb] = np.clip(-np.round(self.Wb[nb:].T @ y[nb:]), lo[:nb], hi[:nb])
            dx = y - np.round(x)
            return [(p, "BUY" if dx[i] > 0 else "SELL", int(abs(dx[i]))) for i, p in enumerate(self.names) if dx[i]]
        except Exception:
            self._fail()
            return []

    def _learned(self, ob, z, e, wtp, tick, lo):
        """The most valuable edge in [wtp, e] given the samples of the best rival edge near z (see learn)."""
        a = np.array(ob)
        nn = a[np.argsort(np.abs(a[:, 0] - z), kind="stable")[:self.learn_k]]
        B, cens = nn[:, 1], nn[:, 2] > 0
        hi = np.inf if self.learn_shade else e
        ex = B[~cens]
        if len(ex) < self.learn_lossmin * len(B):
            lo = e                                 # a pool we mostly win: no outbidding, shading only
        elif len(ex) and self.learn_q > 0:
            lo = max(lo, float(np.quantile(ex, self.learn_q)) - tick)   # do not chase the most aggressive winners
        cand = np.append(B[~cens & (B - tick >= lo) & (B - tick < hi)] - tick, e)
        if self.learn_shade:
            cand = np.append(cand, B[cens & (B > e)])   # levels a probe has already won at
        best, best_s = e, None
        for c in cand:
            ok = ~cens | (B >= c)                  # a censored sample (B > our old edge) says nothing above it
            if ok.sum() < self.learn_min:
                continue
            s = ((B[ok] > c).sum() / ok.sum()) * (c - wtp)
            if best_s is None or s > best_s + 1e-12:
                best, best_s = c, s
        return best

    def on_customer_result(self, result):
        try:
            k = self.seen.pop(result.get("order_id"), None)
            if k is None or result.get("winner") is None or result.get("price") is None:
                return
            key, z, sg, ref = k
            ob = self.obs.setdefault(key, [])
            ob.append((z, sg * (ref - float(result["price"])), 1.0 if result.get("traded") else 0.0))
            if len(ob) > self.learn_keep:
                del ob[0]
        except Exception:
            self._fail()

    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            if self.spec is None:
                self._setup(market)
            x = np.array([float(portfolio["positions"].get(p, 0.0)) for p in self.names])
            dg = self._gap(market)
            brake = float(portfolio.get("pnl", 0.0)) - x @ dg < self.brake_pnl   # fair-value PnL
            px = np.array([float(market["prices"][p]) for p in self.names])
            dref = np.where(self.isder, px - (self.C1 + self.W1 @ px), 0.0)   # gap vs the one-level formula fair
            for o in orders:
                p, q = o["product_id"], float(o["quantity"])
                i = self.ix[p]
                sg = 1.0 if o["side"] == "SELL" else -1.0          # we buy from a selling customer
                cap = self.shift_cap * self.fee[i]
                shift = float(np.clip(-sg * self.red[i], -cap, cap))
                e = self.edge_a + self.edge_b / q + self.edge_n * px[i] - self.shift_w * shift
                if self.hold and x[i] * sg > 0 and -dg[i] * sg > 0:   # fill adds to the book on the gap's good side
                    val = self.val_k * abs(dg[i]) - self.fee[i]       # per unit, held until the check (R4 findings 11)
                    e = min(e, self.add_a + self.add_b / q, -self.val_share * val)
                rival = self.form_a + self.form_b / q + sg * dref[i]    # a formula-fair rival's edge vs the exchange
                beat = rival - self.spec[p]["tick_size"]
                if beat < e and q * (e - beat) <= self.beat_max:
                    e = beat                       # outbid it by a tick when that costs at most beat_max per order
                ref = float(market["prices"][p])
                key = (q, 0 if ref < 300 else 1 if ref < 2000 else 2)
                z = sg * dref[i]
                self.seen[o["order_id"]] = (key, z, sg, ref)
                if self.learn and key in self.obs:
                    wtp = self.wtp_a + self.wtp_b / q + self.wtp_n * ref
                    if self.hold and x[i] * sg > 0 and -dg[i] * sg > 0:
                        wtp = min(wtp, -self.val_share * (self.val_k * abs(dg[i]) - self.fee[i]))
                    e = self._learned(self.obs[key], z, e, wtp, self.spec[p]["tick_size"], wtp if self.learn_outbid else e)
                if self.learn and self.learn_shade:
                    h = zlib.crc32(str(o["order_id"]).encode())
                    if h % 1000 < 1000 * self.learn_probe:
                        e += self.learn_steps[(h // 1000) % len(self.learn_steps)]
                if brake:
                    e = max(e, 0.0)
                price = ref - e if sg > 0 else ref + e
                if price > 0:
                    out[o["order_id"]] = round_quote(price, self.spec[p]["tick_size"], o["side"])
        except Exception:
            self._fail()
        return out


# frozen variant: defaults = {"edge_a": -0.65, "beat_max": 5.0, "learn": true, "learn_shade": true, "learn_q": 0.5, "wtp_a": -0.75, "wtp_b": -0.35, "edge_n": -5e-05, "wtp_n": -0.00015}
_DEFAULTS = {'edge_a': -0.65, 'beat_max': 5.0, 'learn': True, 'learn_shade': True, 'learn_q': 0.5, 'wtp_a': -0.75, 'wtp_b': -0.35, 'edge_n': -5e-05, 'wtp_n': -0.00015}
_Base = Dealer


class Dealer(_Base):
    def __init__(self, **kw):
        super().__init__(**{**_DEFAULTS, **kw})
