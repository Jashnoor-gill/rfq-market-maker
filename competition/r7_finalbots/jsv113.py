"""jsv113 (built by make_jsv113.py core=1 sg=1 kp=10.0 sgz=1.0 sgmin=0.3): best-of r7_finalbots hybrid.
jsv109 v5 customer engine + bot2_core exchange overlay (V15_Core pattern) + r7_v11_beast skill gate."""
"""jsv112 = jsv109 v5 + bot2_core exchange overlay (team R7_V15_FINAL_Core pattern). Built by make_jsv112.py.
Customer side: jsv109 v5 unchanged (V11 FINAL_3 + C3 volume + 7%% RFQ-share pace + screen floor 30/15 bp).
Exchange side: the V11 band overlay is replaced by bot2_core's Bayesian customer-drift overlay, bounded by the
FINAL breach governor, product/group interval limits and all outstanding RFQs."""
"""JSV109 (Round 7) = R7_V11_FINAL engine (r7_m8v5_s1 + V11 edits, the live-kit winner) + jsv103-style customer
volume (PnL-ramped notional bonus, -6 bp floor, wider on 10+ lot RFQs) + jsv message-rate guard.
Built by make_jsv109_v11.py. Research and results: R7_JSV109_NOTES.md, R7_IDEAS_AND_LOG_INSIGHTS.md, ideas.pdf.
"""

import os as _os_j
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os_j.environ.setdefault(_k, "1")
import math
import time

import numpy as np

from rfq.sdk import breach_count, impact_fill_price, risk_groups, round_info, round_lot, round_quote


import bisect as _bisect_j
_TKC = {}


def _fast_round_quote(price, tick, side):
    """Exactly rfq.sdk.round_quote (falls back to it near ties / unusual ticks) without Decimal on the common path."""
    t = _TKC.get(tick)
    if t is None:
        s = str(tick)
        d = len(s.split(".")[1].rstrip("0")) if ("." in s and "e" not in s.lower()) else None
        t = (float(tick), d)
        _TKC[tick] = t
    tf, d = t
    p = float(price)
    x = p / tf
    if d is None or not math.isfinite(x) or abs(x - round(x)) < 1e-6:
        return round_quote(p, tick, side)
    return round((math.ceil(x) if side == "BUY" else math.floor(x)) * tf, d)

IND = ["K001", "K002", "K003", "K004", "K005", "K006", "K007", "K008", "K009", "K010", "K011", "K012", "K013", "K014", "K015", "K016", "K017", "K018", "K019", "K020", "K021", "K022", "K023", "K024", "K025", "K026", "K027", "K028", "K029", "K030", "K031", "K032", "K033", "K034", "K035", "K036", "K037", "K038", "K039", "K040", "K041", "K042", "K043", "K044", "K045", "K046", "K047", "K048", "K049", "K050"]
XF = {"K051":{"K033":2.0},"K052":{"K014":2.0},"K053":{"K027":0.25,"K001":0.5,"K033":4.0,"K028":0.25},"K054":{"K049":1.0,"K030":2.0},"K055":{"K012":2.0,"K024":1.0,"K045":0.25,"K033":0.5},"K056":{"K014":4.0,"K027":0.25,"K036":2.0,"K032":1.5},"K057":{"K028":0.5,"K041":0.5,"K033":0.5},"K058":{"K050":2.0,"K048":1.5,"K024":2.0,"K002":0.25,"K049":1.5,"K030":3.0},"K059":{"K021":2.0},"K060":{"K033":1.0,"K049":1.5},"K061":{"K007":0.5},"K062":{"K011":2.0,"K048":0.25,"K014":4.0,"K027":0.25,"K036":2.0,"K032":1.5,"K034":1.5,"K029":1.5},"K063":{"K031":2.0,"K037":1.5,"K045":1.5},"K064":{"K037":1.0,"K005":1.0,"K049":0.5,"K030":1.0,"K043":0.25},"K065":{"K031":4.0,"K037":3.0,"K045":3.0},"K066":{"K049":1.5,"K040":0.5,"K020":2.0,"K035":1.5,"K032":1.0},"K067":{"K028":0.125,"K041":0.125,"K033":0.125,"K014":2.0,"K027":0.25,"K011":2.0,"K018":2.0},"K068":{"K017":0.5,"K028":2.0,"K007":0.5},"K069":{"K028":0.125,"K041":0.125,"K033":0.125,"K037":1.5},"K070":{"K031":1.0,"K032":0.5,"K043":0.5,"K020":1.5,"K028":0.1875,"K041":0.1875,"K033":0.1875,"K037":2.25},"K071":{"K018":1.5,"K027":1.0,"K047":0.25,"K049":1.5,"K002":0.25},"K072":{"K006":0.25,"K025":0.5,"K039":2.0,"K011":2.0,"K048":0.25,"K014":4.0,"K027":0.25,"K036":2.0,"K032":1.5,"K034":1.5,"K029":1.5,"K005":1.5},"K073":{"K012":1.5},"K074":{"K028":1.5,"K039":1.5},"K075":{"K049":3.0},"K076":{"K030":2.0,"K023":1.5,"K016":1.0,"K050":0.25,"K008":0.25},"K077":{"K023":1.5},"K078":{"K028":0.5,"K017":0.5,"K001":0.25,"K016":1.0},"K079":{"K035":0.5,"K033":0.5,"K031":0.25,"K029":2.0},"K080":{"K003":2.0,"K034":0.25,"K020":0.25,"K014":2.0,"K012":0.25},"K081":{"K014":4.0,"K044":1.5,"K012":0.25,"K026":0.25,"K040":1.5},"K082":{"K043":1.0,"K024":0.25},"K083":{"K014":2.0,"K044":0.75,"K012":0.875,"K026":0.125,"K040":0.75},"K084":{"K027":0.25,"K011":0.5},"K085":{"K040":2.25,"K027":0.5,"K033":2.5,"K049":0.75,"K020":1.0,"K035":0.75,"K032":0.5},"K086":{"K047":0.25,"K013":0.5,"K050":1.0,"K042":1.0,"K038":2.0},"K087":{"K038":1.5,"K023":1.25,"K030":1.0,"K016":0.5,"K050":0.125,"K008":0.125,"K007":0.5,"K020":1.0},"K088":{"K010":2.0,"K031":0.25,"K019":0.25},"K089":{"K042":0.25,"K033":0.5},"K090":{"K026":1.5},"K091":{"K010":0.5,"K031":0.0625,"K019":0.0625,"K014":1.0,"K044":0.375,"K012":0.4375,"K026":0.0625,"K040":0.375},"K092":{"K013":0.5},"K093":{"K041":2.0,"K028":1.0,"K033":1.0},"K094":{"K028":1.25,"K017":0.75,"K001":0.375,"K016":1.5,"K039":2.0,"K011":3.0,"K048":0.375,"K014":6.0,"K027":0.375,"K036":3.0,"K032":2.25,"K034":2.25,"K029":2.25},"K095":{"K033":0.5,"K006":0.25,"K007":1.0,"K005":1.0},"K096":{"K047":2.0,"K005":0.5,"K024":2.0,"K037":2.0,"K043":1.0},"K097":{"K008":0.25,"K036":2.0,"K012":0.5,"K024":0.25},"K098":{"K021":1.0,"K031":0.25,"K020":1.0},"K099":{"K043":0.25,"K007":1.0,"K050":1.0,"K026":0.5,"K039":0.5},"K100":{"K018":3.0},"K101":{"K029":0.5,"K027":1.0,"K019":1.0},"K102":{"K041":1.5,"K038":0.75,"K023":0.625,"K030":0.5,"K016":0.25,"K050":0.0625,"K008":0.0625,"K007":0.25,"K020":0.5,"K048":2.0,"K012":0.5,"K039":2.0},"K103":{"K050":2.0,"K010":1.0,"K001":2.25,"K028":0.5,"K017":0.5,"K016":1.0,"K026":2.0},"K104":{"K047":4.0,"K005":1.0,"K024":4.0,"K037":4.0,"K043":2.0,"K012":1.5,"K049":0.25,"K030":0.5,"K018":0.5},"K105":{"K028":0.25,"K041":0.25,"K033":0.25,"K037":3.0},"K106":{"K044":1.5},"K107":{"K013":0.25,"K005":2.0},"K108":{"K019":0.25,"K007":0.125},"K109":{"K002":1.5,"K026":4.5,"K012":2.0,"K011":0.5,"K048":0.0625,"K014":1.0,"K027":0.0625,"K036":0.5,"K032":0.375,"K034":0.375,"K029":0.375},"K110":{"K032":0.5,"K050":0.5,"K048":1.5},"K111":{"K004":1.5},"K112":{"K014":2.0,"K044":0.75,"K012":0.875,"K026":0.125,"K040":0.75,"K021":2.0,"K024":1.5},"K113":{"K015":0.25,"K006":2.0,"K037":2.25,"K047":2.0,"K005":0.5,"K024":2.0,"K043":1.0,"K012":0.75,"K049":0.125,"K030":0.25,"K018":0.25,"K036":1.0},"K114":{"K038":0.5,"K002":2.0,"K027":0.5},"K115":{"K012":0.25,"K017":2.0,"K032":0.25},"K116":{"K033":0.5,"K025":0.25},"K117":{"K015":0.5,"K025":1.0,"K006":1.0},"K118":{"K022":3.0},"K119":{"K050":0.5,"K010":0.25,"K001":0.5625,"K028":0.125,"K017":0.125,"K016":0.25,"K026":0.5,"K037":1.0},"K120":{"K018":0.5625,"K015":0.0625,"K006":0.5,"K037":0.5625,"K047":0.5,"K005":0.125,"K024":0.5,"K043":0.25,"K012":1.6875,"K049":0.03125,"K030":0.0625,"K036":0.25,"K010":2.5,"K031":0.25,"K019":0.25},"K121":{"K032":0.25,"K039":1.5,"K001":2.0},"K122":{"K008":1.5},"K123":{"K023":0.25,"K019":1.5,"K022":2.0},"K124":{"K041":1.5,"K027":0.5,"K001":1.0,"K033":8.5,"K028":0.5,"K018":1.0},"K125":{"K003":3.0},"K126":{"K032":0.25,"K050":0.25,"K048":0.75,"K047":2.0},"K127":{"K045":3.0},"K128":{"K011":1.5,"K049":2.0,"K045":0.25,"K047":1.5},"K129":{"K001":1.5,"K006":0.25,"K017":0.25,"K038":0.5},"K130":{"K023":1.5,"K019":2.0},"K131":{"K037":1.0,"K032":1.5,"K017":2.0},"K132":{"K011":1.0,"K015":2.0},"K133":{"K047":1.0,"K016":1.5},"K134":{"K032":1.5,"K020":0.25,"K028":3.0,"K039":3.0,"K042":0.25,"K004":0.5},"K135":{"K025":1.5,"K005":0.25,"K028":0.625,"K017":0.375,"K001":0.1875,"K016":0.75,"K039":1.0,"K011":1.5,"K048":0.1875,"K014":3.0,"K027":0.1875,"K036":1.5,"K032":1.125,"K034":1.125,"K029":1.125},"K136":{"K028":0.625,"K017":0.375,"K001":0.1875,"K016":0.75,"K039":1.0,"K011":1.5,"K048":0.1875,"K014":3.0,"K027":0.1875,"K036":1.5,"K032":1.125,"K034":1.125,"K029":1.125},"K137":{"K014":0.5,"K046":1.0},"K138":{"K025":1.5,"K015":1.0,"K041":0.75,"K038":0.625,"K023":0.3125,"K030":0.25,"K016":0.125,"K050":0.03125,"K008":0.03125,"K007":0.125,"K020":0.25,"K048":1.0,"K012":0.25,"K039":1.0,"K001":0.75,"K006":0.125,"K017":0.125},"K139":{"K048":1.5,"K019":1.5,"K002":1.5,"K012":3.0,"K024":1.5,"K045":0.375,"K033":0.75,"K008":1.5},"K140":{"K050":1.5,"K010":0.75,"K001":1.6875,"K028":0.375,"K017":0.375,"K016":0.75,"K026":1.5,"K037":2.0,"K030":2.0,"K011":1.5,"K003":2.0,"K034":0.25,"K020":0.25,"K014":2.0,"K012":0.25},"K141":{"K010":1.5,"K004":2.25,"K019":0.125,"K007":0.0625,"K033":1.5},"K142":{"K007":1.5,"K046":1.0,"K047":0.25,"K013":0.5},"K143":{"K034":2.0},"K144":{"K050":1.5,"K027":1.5,"K002":0.5,"K010":1.0,"K036":1.5},"K145":{"K039":3.0},"K146":{"K035":0.5,"K033":2.0,"K031":4.25,"K029":2.0,"K046":2.0,"K037":3.0,"K045":3.0},"K147":{"K030":3.0},"K148":{"K005":1.5},"K149":{"K011":3.0},"K150":{"K040":0.5,"K005":1.5},"K151":{"K007":2.0,"K002":1.0},"K152":{"K033":9.0,"K041":1.5,"K027":0.5,"K001":1.0,"K028":0.5,"K018":1.0,"K015":2.0},"K153":{"K019":1.0,"K004":2.0,"K039":0.25,"K021":0.25},"K154":{"K014":0.25,"K024":0.25},"K155":{"K035":0.5,"K022":1.5,"K029":0.25,"K039":1.5,"K016":0.25},"K156":{"K041":6.0,"K028":3.0,"K033":3.0},"K157":{"K047":2.0},"K158":{"K030":1.5},"K159":{"K021":1.5,"K005":0.5,"K023":0.5,"K004":0.75},"K160":{"K009":2.0,"K029":2.0,"K043":1.0,"K027":2.0},"K161":{"K004":2.0,"K027":1.0,"K011":0.5,"K035":0.5},"K162":{"K017":0.25,"K042":1.5,"K013":0.5,"K005":0.25,"K009":0.5},"K163":{"K007":0.75,"K021":1.5},"K164":{"K029":0.5,"K027":1.25,"K019":1.0,"K002":0.25,"K018":1.0,"K025":0.5},"K165":{"K013":1.5,"K019":0.5},"K166":{"K037":0.5,"K005":0.5,"K049":0.25,"K030":0.5,"K043":0.125,"K018":1.0},"K167":{"K012":0.5,"K037":0.5,"K003":2.0,"K038":1.0,"K009":1.5},"K168":{"K018":1.125,"K015":0.125,"K006":1.0,"K037":1.125,"K047":1.0,"K005":0.25,"K024":1.5,"K043":0.5,"K012":4.375,"K049":0.0625,"K030":0.125,"K036":0.75,"K010":5.0,"K031":0.5,"K019":0.5,"K002":0.75,"K026":2.25,"K011":0.25,"K048":0.03125,"K014":0.5,"K027":0.03125,"K032":0.1875,"K034":0.1875,"K029":0.1875},"K169":{"K050":3.0},"K170":{"K026":0.25,"K030":1.5,"K027":1.0,"K041":1.0},"K171":{"K025":1.0,"K030":1.0,"K047":0.25},"K172":{"K037":2.0},"K173":{"K041":13.5,"K028":6.0,"K033":6.0,"K020":0.5,"K007":0.375,"K046":0.25,"K047":0.0625,"K013":0.125,"K002":0.25},"K174":{"K035":1.0,"K032":0.5,"K001":1.5,"K022":6.0,"K027":2.0},"K175":{"K017":2.0,"K022":2.0,"K007":0.1875,"K021":0.375},"K176":{"K049":3.0},"K177":{"K030":0.25,"K003":0.25,"K046":1.5,"K047":0.25},"K178":{"K048":1.5},"K179":{"K022":0.25,"K044":0.5,"K001":0.25},"K180":{"K031":3.0},"K181":{"K017":0.5,"K030":1.0},"K182":{"K023":1.5,"K037":2.0},"K183":{"K001":1.5,"K032":0.5,"K049":0.5},"K184":{"K001":2.25,"K006":0.375,"K017":0.375,"K038":0.75,"K026":0.5,"K003":0.25,"K045":0.25},"K185":{"K045":2.0},"K186":{"K007":1.5,"K014":1.0},"K187":{"K024":1.5},"K188":{"K041":6.0,"K028":3.0,"K033":6.0,"K039":1.5,"K023":0.5},"K189":{"K021":2.0,"K007":3.0,"K002":1.5},"K190":{"K048":2.0,"K031":0.5,"K032":0.25,"K043":0.25,"K020":0.75,"K028":0.84375,"K041":1.59375,"K033":0.84375,"K037":1.125,"K012":0.5},"K191":{"K023":2.40625,"K020":0.625,"K041":0.375,"K038":0.1875,"K030":0.125,"K016":0.0625,"K050":0.015625,"K008":0.015625,"K007":0.0625,"K048":0.5,"K012":0.125,"K039":0.5},"K192":{"K040":2.25,"K027":0.5,"K033":2.5,"K049":0.75,"K020":1.0,"K035":0.75,"K032":0.5,"K043":2.0},"K193":{"K032":1.0,"K050":1.0,"K048":3.0,"K040":2.0,"K035":0.25,"K001":0.5},"K194":{"K044":3.0},"K195":{"K016":0.25,"K018":1.5},"K196":{"K015":0.25,"K049":0.75,"K040":0.25,"K020":1.0,"K035":0.75,"K032":0.5,"K043":2.0,"K042":0.25,"K003":1.5},"K197":{"K005":2.0,"K015":0.5,"K021":0.25,"K017":1.5},"K198":{"K030":4.0,"K023":3.0,"K016":2.0,"K050":0.5,"K008":0.5,"K012":0.25,"K015":0.25,"K037":0.25,"K048":0.5},"K199":{"K036":0.25,"K045":0.25},"K200":{"K006":0.125,"K025":0.25,"K039":1.0,"K011":1.0,"K048":0.125,"K014":2.0,"K027":0.125,"K036":1.0,"K032":0.75,"K034":0.75,"K029":0.75,"K005":0.75},"K201":{"K046":0.5},"K202":{"K049":1.5,"K004":0.25,"K035":0.25,"K028":0.3125,"K017":0.1875,"K001":0.09375,"K016":0.375,"K039":0.5,"K011":0.75,"K048":0.09375,"K014":1.5,"K027":0.09375,"K036":0.75,"K032":0.5625,"K034":0.5625,"K029":0.5625},"K203":{"K050":2.0,"K011":2.0,"K035":0.5,"K033":0.5},"K204":{"K009":2.0,"K041":0.375,"K038":0.1875,"K023":0.15625,"K030":0.125,"K016":0.0625,"K050":0.015625,"K008":0.015625,"K007":0.0625,"K020":1.625,"K048":0.5,"K012":0.125,"K039":2.0,"K043":0.25},"K205":{"K005":0.25,"K007":2.0,"K022":1.5,"K013":2.0,"K046":0.25},"K206":{"K049":3.5,"K004":0.25,"K035":0.25,"K028":0.3125,"K017":0.1875,"K001":0.09375,"K016":0.375,"K039":0.5,"K011":0.75,"K048":0.09375,"K014":1.5,"K027":0.09375,"K036":0.75,"K032":0.5625,"K034":0.5625,"K029":0.5625,"K015":2.0},"K207":{"K028":0.25,"K045":1.0,"K035":1.0,"K032":0.5,"K001":1.5,"K022":6.0,"K027":2.25,"K020":0.5},"K208":{"K004":4.0,"K027":2.0,"K011":1.0,"K035":1.0},"K209":{"K019":1.5,"K006":1.5,"K048":3.0,"K031":0.75,"K032":0.375,"K043":0.375,"K020":1.125,"K028":1.265625,"K041":2.390625,"K033":1.265625,"K037":1.6875,"K012":0.75},"K210":{"K003":0.5},"K211":{"K039":3.0,"K037":1.0,"K022":0.25},"K212":{"K017":1.0,"K019":1.0,"K038":1.0,"K010":0.25},"K213":{"K047":1.5,"K028":0.25,"K022":0.5,"K039":1.5},"K214":{"K020":0.5,"K013":0.25,"K001":0.75,"K006":0.125,"K017":0.125,"K038":0.25,"K014":2.0,"K048":1.0},"K215":{"K032":1.5},"K216":{"K012":1.5,"K003":1.5},"K217":{"K031":3.0,"K037":2.25,"K045":2.25},"K218":{"K007":1.0,"K009":2.0},"K219":{"K044":1.0,"K029":0.5,"K027":1.0,"K019":1.0},"K220":{"K049":0.25,"K047":2.0},"K221":{"K014":1.0},"K222":{"K040":1.0,"K036":0.5,"K016":0.25,"K007":1.5},"K223":{"K046":3.0},"K224":{"K014":2.0,"K022":1.0,"K025":1.0,"K039":0.5,"K013":1.0},"K225":{"K017":2.0,"K042":0.25,"K033":1.0,"K024":0.25},"K226":{"K021":0.5,"K026":0.25},"K227":{"K011":2.0,"K035":0.5},"K228":{"K021":2.75,"K017":4.0,"K022":4.0,"K007":0.375},"K229":{"K033":1.0,"K018":0.5,"K030":1.0,"K046":0.25,"K025":3.0,"K015":2.0,"K041":1.5,"K038":1.25,"K023":0.625,"K016":0.25,"K050":0.0625,"K008":0.0625,"K007":0.25,"K020":0.5,"K048":2.0,"K012":0.5,"K039":2.0,"K001":1.5,"K006":0.25,"K017":0.25},"K230":{"K038":2.0,"K018":0.75,"K027":0.5,"K047":0.125,"K049":0.75,"K002":0.125},"K231":{"K014":1.0,"K044":0.5,"K028":1.5,"K012":3.0,"K024":1.5,"K045":0.375,"K033":0.75},"K232":{"K005":0.5,"K019":0.5,"K011":4.0,"K035":1.0,"K012":2.0,"K027":1.5},"K233":{"K012":0.5,"K037":0.25,"K017":1.75,"K033":0.25,"K006":0.375,"K007":0.5,"K005":0.5,"K001":1.5,"K038":0.5},"K234":{"K015":1.0,"K030":0.5},"K235":{"K007":1.5,"K006":0.0625,"K025":0.125,"K039":0.5,"K011":0.5,"K048":0.0625,"K014":1.0,"K027":0.0625,"K036":0.5,"K032":0.375,"K034":0.375,"K029":0.375,"K005":0.625,"K049":0.25,"K017":0.25,"K042":1.5,"K013":0.5,"K009":0.5,"K024":1.5},"K236":{"K014":2.0,"K008":0.25,"K047":0.25},"K237":{"K038":0.75,"K002":3.0,"K027":0.75,"K035":2.0,"K045":1.0},"K238":{"K007":2.0},"K239":{"K026":0.5,"K031":2.0,"K008":0.25,"K045":2.0,"K037":2.0},"K240":{"K017":5.5,"K022":4.0,"K007":0.375,"K021":0.75,"K027":1.125,"K011":6.75,"K028":2.5,"K001":0.75,"K016":3.0,"K039":4.0,"K048":0.75,"K014":12.0,"K036":6.0,"K032":4.5,"K034":4.5,"K029":4.5},"K241":{"K001":0.5,"K008":1.0,"K016":0.5,"K044":2.0},"K242":{"K034":0.25,"K050":0.5,"K010":0.25,"K001":0.5625,"K028":0.125,"K017":0.125,"K016":0.25,"K026":0.5,"K037":1.0,"K038":2.0},"K243":{"K049":7.0,"K004":0.5,"K035":0.5,"K028":0.625,"K017":0.375,"K001":0.1875,"K016":0.75,"K039":1.0,"K011":1.5,"K048":0.1875,"K014":3.0,"K027":0.1875,"K036":1.5,"K032":1.125,"K034":1.125,"K029":1.125,"K015":4.0,"K044":1.5},"K244":{"K038":0.5,"K039":1.5},"K245":{"K041":1.5},"K246":{"K029":0.5,"K045":1.5,"K007":1.5,"K005":2.0,"K018":1.5,"K027":1.0,"K047":0.25,"K049":1.5,"K002":0.25},"K247":{"K040":1.5,"K003":2.0},"K248":{"K036":1.0,"K009":2.0,"K027":0.0625,"K011":0.125},"K249":{"K034":0.5,"K030":1.5,"K040":2.0,"K047":2.0,"K016":3.0},"K250":{"K048":2.0},"K251":{"K029":3.0},"K252":{"K036":1.5,"K024":1.5,"K039":0.5},"K253":{"K028":0.9375,"K017":0.5625,"K001":0.28125,"K016":1.125,"K039":1.5,"K011":2.25,"K048":0.28125,"K014":4.5,"K027":0.28125,"K036":2.25,"K032":1.6875,"K034":1.6875,"K029":1.6875},"K254":{"K038":3.0},"K255":{"K049":1.5},"K256":{"K033":0.5},"K257":{"K039":1.5,"K011":0.25,"K012":0.25},"K258":{"K008":0.5,"K032":1.0,"K042":1.5},"K259":{"K006":2.0,"K005":0.25,"K043":0.0625,"K007":0.25,"K050":0.25,"K026":0.125,"K039":0.125,"K028":0.25,"K041":0.25,"K033":0.25,"K037":3.0,"K023":0.25},"K260":{"K002":0.375,"K026":1.125,"K012":0.5,"K011":0.125,"K048":0.015625,"K014":0.25,"K027":0.015625,"K036":0.125,"K032":0.09375,"K034":0.09375,"K029":0.09375,"K039":1.5},"K261":{"K023":0.25,"K005":0.25,"K013":0.5,"K046":0.25,"K035":1.0,"K033":1.0,"K031":0.5,"K029":4.0},"K262":{"K050":1.5,"K016":1.5,"K030":1.0,"K004":1.0,"K005":0.5},"K263":{"K047":0.5},"K264":{"K017":3.0},"K265":{"K001":0.5},"K266":{"K006":0.125,"K025":0.25,"K039":1.0,"K011":1.0,"K048":0.125,"K014":2.0,"K027":1.125,"K036":1.0,"K032":0.75,"K034":0.75,"K029":1.25,"K005":0.75,"K007":1.0,"K002":0.5,"K044":1.0,"K019":1.0},"K267":{"K030":0.9375,"K013":0.5,"K033":0.5,"K018":0.25,"K046":0.125,"K025":1.5,"K015":1.0,"K041":1.3125,"K038":0.90625,"K023":3.921875,"K016":0.21875,"K050":0.054688,"K008":0.054688,"K007":0.21875,"K020":1.1875,"K048":1.75,"K012":0.4375,"K039":1.75,"K001":0.75,"K006":0.125,"K017":0.125,"K035":1.5},"K268":{"K046":1.0,"K006":0.125,"K025":0.25,"K039":1.0,"K011":1.0,"K048":0.125,"K014":2.0,"K027":1.125,"K036":1.0,"K032":0.75,"K034":0.75,"K029":1.25,"K005":0.75,"K007":1.1875,"K002":0.5,"K044":1.0,"K019":1.0,"K021":1.375,"K017":2.0,"K022":2.0},"K269":{"K017":1.0,"K022":1.0,"K007":0.09375,"K021":0.1875},"K270":{"K020":1.5,"K032":1.5},"K271":{"K030":2.0,"K023":1.5,"K016":1.0,"K050":0.25,"K008":0.25,"K013":1.0,"K040":1.5,"K021":1.0,"K042":1.0},"K272":{"K025":0.25,"K005":0.25,"K019":0.25,"K004":1.0},"K273":{"K006":1.5},"K274":{"K036":1.5,"K032":0.5},"K275":{"K049":0.5,"K023":0.5,"K027":0.5,"K042":1.0},"K276":{"K006":2.0},"K277":{"K024":2.0,"K041":0.25,"K003":1.5,"K005":2.0},"K278":{"K010":2.0},"K279":{"K033":0.25,"K032":0.25,"K010":0.25,"K023":0.25},"K280":{"K028":2.0,"K014":2.0},"K281":{"K022":2.0},"K282":{"K006":1.0,"K019":0.375,"K007":0.1875,"K014":2.0},"K283":{"K022":2.0,"K035":1.0,"K033":4.0,"K031":8.5,"K029":4.0,"K046":4.0,"K037":6.0,"K045":6.0,"K040":2.0},"K284":{"K034":1.0,"K041":20.25,"K028":9.0,"K033":9.0,"K020":0.75,"K007":0.5625,"K046":0.375,"K047":0.09375,"K013":0.1875,"K002":0.375,"K030":0.5,"K027":1.5},"K285":{"K039":1.0,"K022":1.0,"K007":1.5,"K040":4.5,"K027":1.0,"K033":5.0,"K049":1.5,"K020":2.0,"K035":1.5,"K032":1.0},"K286":{"K015":2.0,"K034":2.0},"K287":{"K049":0.5,"K048":2.0,"K038":0.25},"K288":{"K001":0.25,"K002":0.25,"K022":2.0,"K047":0.25},"K289":{"K035":0.5,"K036":0.5,"K014":1.5},"K290":{"K017":2.0,"K028":0.125,"K045":0.5,"K035":0.5,"K032":0.25,"K001":0.75,"K022":3.0,"K027":1.125,"K020":0.25,"K009":1.5},"K291":{"K033":0.5,"K022":0.5,"K006":1.0},"K292":{"K034":2.0},"K293":{"K012":0.5,"K015":2.0,"K044":2.0,"K009":0.25},"K294":{"K027":3.0},"K295":{"K007":1.0,"K032":0.25,"K020":0.5},"K296":{"K035":0.75,"K036":0.75,"K014":2.25,"K037":0.5,"K019":2.0,"K030":0.25},"K297":{"K007":4.0,"K002":2.0},"K298":{"K015":0.25,"K046":0.5,"K006":0.0625,"K025":0.125,"K039":0.5,"K011":0.5,"K048":0.0625,"K014":1.0,"K027":0.5625,"K036":0.5,"K032":0.375,"K034":0.375,"K029":0.625,"K005":0.375,"K007":0.59375,"K002":1.75,"K044":0.5,"K019":0.5,"K021":0.6875,"K017":1.0,"K022":1.0,"K033":1.5,"K001":0.5},"K299":{"K012":1.0,"K017":2.0,"K039":0.5},"K300":{"K043":2.0}}
SIG_IND_BPS = {"K001": 37.41, "K002": 40.217, "K003": 18.569, "K004": 34.108, "K005": 44.801, "K006": 32.077, "K007": 27.124, "K008": 43.707, "K009": 27.221, "K010": 27.345, "K011": 31.297, "K012": 30.412, "K013": 32.953, "K014": 36.205, "K015": 32.054, "K016": 36.263, "K017": 19.316, "K018": 28.166, "K019": 19.088, "K020": 32.605, "K021": 20.155, "K022": 23.792, "K023": 34.229, "K024": 34.186, "K025": 45.662, "K026": 31.636, "K027": 21.085, "K028": 41.58, "K029": 44.357, "K030": 46.033, "K031": 37.465, "K032": 41.123, "K033": 27.063, "K034": 29.689, "K035": 28.541, "K036": 32.597, "K037": 19.411, "K038": 43.82, "K039": 20.864, "K040": 47.295, "K041": 21.293, "K042": 46.256, "K043": 23.513, "K044": 37.793, "K045": 43.916, "K046": 37.332, "K047": 39.208, "K048": 26.74, "K049": 45.926, "K050": 31.558}
CUST_X = {"FO6W": 0.5044, "GN9K": 0.4567, "GW3U": 0.4356, "LG9T": 0.4916, "OY0D": 0.5017, "TC6O": 0.4938, "UA9J": 0.5197, "UK4Z": 0.4941, "VE4H": 0.5609, "VS9Y": 0.4456, "XC0Y": 0.5406, "YW1W": 0.5352}
H_TICKS = 40
AS_C = math.sqrt(2.0 / (math.pi * H_TICKS))
LN2 = math.log(2.0)


class Dealer:
    def __init__(self, use_customers=True, hedge_mode="warehouse", informed_policy="cheapest",
                 L_lo=2.0, L_hi=15.0, d_min=-15.0, d_max=40.0, lam_bps=0.0,
                 qfree_frac=0.95, int_frac=1.0, mr_frac=0.85, glide=30, slice_m=2.5, slice_scale=1.0,
                 beta_hold=0.5, beta_hedge=0.07, basis_clip=6.0, robust_fair=True,
                 learn_comp=False, learn_x=False, prior_n=400, cust_x=None, min_value=0.0,
                 fair_mode='xs', xs_tau=4.0, xs_c=2.5, price_mode='auction', explore_bps=0.5, prior_obs=40, km_all=True,
                 alpha=True, alpha_spill=True, alpha_quote=True, alpha_cap_frac=0.4, alpha_min_k=0.0,
                 alpha_glide=15, ts_prior_c=1.5, ts_prior_b=0.3, risk_mode="excess", gamma=4e-5,
                 fac_horizon=400, fac_budget=0.3, as_scale=1.0, strict=False, guard=True, guard_n=150, guard_z=2.5, time_budget=0.6,
                 oit=True, oit_fade=False, oit_thresh_bps=0.3, oit_max_changed=60, alpha_hyst=1.0,
                 lam_count=1.0, lam_notional=0.0, oit_endgame=True, endgame_margin_bps=1.0,
                 alpha_mode='band', u_size='rt', u_cap=0.9, early_signal=True,
                 w_inf=0.8, w_neu=0.0, neu_band=0.02, internalize=True, int_w=1.0, lim_tol_bps=None,
                 tick_clock=True, lim_margin_bps=1.0, oit_clock_frac=0.87, gov=True,
                 learn_kappa=True, kappa_prior=100.0, kappa_lo=0.0, kappa_hi=1.6,
                 crowd_aware=False, crowd_alpha=0.02, crowd_cap_bps=30.0,
                 quote_hold_bps=1.0, early_fill_adjust=True, band_fade_cap=0.0, band_fade_rho=False, band_skew_bps=0.0, unwind_guard=False, keep_exit=False, adapt_tol=0.0, adapt_min=0.3, market_once=False, path_cond=True, path_cap=2.0, kernel_rev=0.0, rev_ticks=100, grid_lo=-10.0,
                 cust_edge_floor_bps=None, cvb_lo_bps=0.0, cvb_hi_bps=0.0, cvb_ramp_pnl=15000.0,
                 cust_big_q=None, cust_big_bps=0.0, cvb_formula_mult=1.0, cvb_small_q=2.0, cvb_small_bps=0.0):
        # iteration 4 (own derivations, analysis_r7/s14_signal_response.py):
        # alpha_mode="unified": one book. Every product's TOTAL position is moved by the marginal-lot rule
        #   buy lot l while  mu_rem - fee - premium - l/k > 0  (entry cost only: positions inside the session caps
        #   settle at the impact-free fair, and a fading signal is no reason to pay an exit walk). No separate
        #   alpha book, no unwind when a signal expires, all tradable products, up to u_cap of the binding cap.
        # kernel_rev: empirical response kernel. A signal's drift lasts H ticks, then reverses at rate
        #   -kernel_rev x drift for the next rev_ticks - H ticks (data: ~0.15-0.2; shrunk).
        # grid_lo: deepest quote edge (bps vs fair) the pricer may choose when the fill is worth it.
        # alpha_mode="band": position-aware fix of "unified" (which ratchets as own impact decays). The signal sets
        #   a LEVEL n(mu) (u_size "entry": k(|mu|-fee-prem)/1e4, "rt": the round-trip R1 size); the total position is
        #   moved up to that level only (no-trade region beyond it, no unwind when the signal fades).
        self.alpha_mode, self.u_cap, self.u_size = alpha_mode, float(u_cap), u_size
        self.cap_stats = {"cand": 0, "cand_aligned": 0, "rej": 0, "rej_aligned": 0}
        # iteration 5 (analysis_r7/s15_signal_structure.py): signal weight per customer group. Contrarian flow is
        #   stable across history halves (weight ~1.0); informed flow drifts (0.92 / 0.65) -> w_inf; near-neutral
        #   customers (|2x-1| <= neu_band) flip sign between halves -> w_neu. Only the signal uses these weights.
        self.w_inf, self.w_neu, self.neu_band = float(w_inf), float(w_neu), float(neu_band)
        # internalize: before buying a band level on the exchange, count the expected fills (P(win) x size) of our
        #   live quotes that move us toward it (customers pay us for that inventory; the exchange charges walk).
        self.internalize, self.int_w = bool(internalize), float(int_w)
        # lim_tol_bps: signal (band) trades carry a limit price = expected average walk price from the screen we
        #   decided on + this tolerance. In a crowded race (first come, first served) a rival may move the price
        #   before our trade lands; the exchange then rejects it instead of filling us at their pushed price.
        self.lim_tol = None if lim_tol_bps is None else float(lim_tol_bps)
        
        self.tick_clock, self.oit_clock_frac, self.gov = bool(tick_clock), oit_clock_frac, bool(gov)
        self.lim_margin = None if lim_margin_bps is None else float(lim_margin_bps)
        self._clk_iid, self._clk_w0, self.sim_now = None, 0.0, 0.0
        self._lim_px, self.own_dimp, self._bc = {}, {}, 0
        # learn_kappa: one shared customer-strength factor kappa per session, x_c = 0.5 + kappa (x_hat_c - 0.5).
        #   Every scored RFQ (side vs the 40-tick fair move) updates the pooled weighted-least-squares estimate
        #   kappa = (sum (h_c - n_c/2)(x_hat_c - 1/2) + W0) / (sum n_c (x_hat_c - 1/2)^2 + W0), shrunk to 1 with
        #   W0 = kappa_prior x sum_c (x_hat_c - 1/2)^2 (kappa_prior pseudo-RFQs per customer), clipped.
        self.learn_kappa, self.kappa_prior = bool(learn_kappa), float(kappa_prior)
        self.kappa_lo, self.kappa_hi, self.kappa = float(kappa_lo), float(kappa_hi), 1.0
        # crowd_aware: implementation shortfall of our own signal trades. For every pure signal order we remember the
        #   average price we expected (walk from the screen we decided on); each fill updates an EWMA of
        #   side x (fill / expected - 1) in bps. Its positive part is added to the cost in the band sizing, so in a
        #   crowded race (rivals land first, or our price view is stale) we only trade signals with edge to spare.
        self.crowd_aware, self.crowd_alpha, self.crowd_cap = bool(crowd_aware), float(crowd_alpha), float(crowd_cap_bps)
        self.slip, self.band_expect = 0.0, {}
        # quote_hold_bps: only the latest quote before the match counts, and the exchange serves one message at a
        #   time. Keep the price already sent for an RFQ unless our fair has moved >= this many bps since it was
        #   sent; always send withdrawals and every quote in the last two ticks before the match.
        # early_fill_adjust: on_market's portfolio may not yet include the last match's fills; add the expected
        #   fills (P(win) x size) of last interval's quotes before sizing the early signal batch.
        self.quote_hold = None if quote_hold_bps is None else float(quote_hold_bps)
        self.early_fill_adjust = bool(early_fill_adjust)
        self.q_sent, self._qh_iid, self.exp_fill_all = {}, None, (None, None)
        # path_cond: a side reports the SIGN of the 40-tick fair move (prob x). Given the fair move m already seen
        #   since publication (signed by the side), the remaining move is (Doob h-transform)
        #     E[R | m] = (2x-1) tau phi(m/tau) / (x Phi(m/tau) + (1-x) Phi(-m/tau)),  tau = sigma sqrt(ticks left)
        #   instead of the linear taper (2x-1) sigma sqrt(2H/pi) (ticks left)/H. Each RFQ's spill vector is scaled
        #   by the ratio (capped at path_cap); m is measured on the impact-free fair F. History test: s16.
        self.path_cond, self.path_cap = bool(path_cond), float(path_cap)
        self.pc = {}             # (t_start, t_end) -> list of (V rows, product idx, side, x, log F0, sigma_tick)
        self.band_q = {}
        self.exp_fill = (None, None)
        self.q_pf = {}
        self.early_signal = bool(early_signal)       # band signal trades already in on_market() (see there)
        self.kernel_rev, self.rev_ticks, self.grid_lo = float(kernel_rev), float(rev_ticks), float(grid_lo)
        self.u_last = {}
        # R1 alpha: trade/price the public RFQ stream as a drift signal (spill over the factor structure).
        # R2 price_mode="thompson": Bayesian logistic win model (customer/class/size/side), Thompson sampled,
        #   Lambert-W optimal edge. R3 risk_mode="factor": inventory cost = gamma/2 E' Sigma E on the 50-factor
        #   exposure E (netting-aware skew) and factor hedging through the independents.
        self.alpha, self.alpha_spill, self.alpha_quote = bool(alpha), bool(alpha_spill), bool(alpha_quote)
        self.alpha_cap_frac, self.alpha_min_k, self.alpha_glide = float(alpha_cap_frac), float(alpha_min_k), int(alpha_glide)
        self.signals = []        # [t_start, t_end, summed move vector over all products (log)], one per publication time
        self._mu_cache = {}
        self.alpha_seen = set()
        self.ts_prior_c, self.ts_prior_b = float(ts_prior_c), float(ts_prior_b)
        self.risk_mode, self.gamma = risk_mode, float(gamma)
        self.fac_horizon, self.fac_budget = float(fac_horizon), float(fac_budget)
        self.cache_w = None
        # guard: score every customer online (sign of the fair move 4 intervals after each RFQ); keep the prior
        # x unless the live hit rate contradicts it by more than guard_z standard errors after guard_n RFQs,
        # then switch that customer to the live estimate (protects against a changed roster)
        self.guard, self.guard_n, self.guard_z = bool(guard), int(guard_n), float(guard_z)
        # time_budget (s): fail-safe for an overloaded host. quote() stops pricing further RFQs once this much
        # wall time has passed in the call (the rest get None this tick; they are priced again next tick).
        self.time_budget = None if time_budget is None else float(time_budget)
        # oit: others'-impact tracker. Rival exchange trades publish impact updates that move only the traded
        #   product; those jumps (not on our own pending trades) are accumulated, decayed with the product's
        #   mean half-life and removed from the fair price (customers judge quotes against the impact-free fair).
        #   oit_fade: trade the expected reversion (-I_others) with the same impact-aware sizing as R1.
        self.oit, self.oit_fade = bool(oit), bool(oit_fade)
       
        self.band_fade_cap = float(band_fade_cap)
        # band_fade_rho (r6_bot_v5fast's G = E - rho I): a displacement AGAINST the drift (a push to fade, or one
        #   with no signal) is credited only by the share that decays over the hold, rho = 1 - 0.5^(hold / half-life),
        #   hold = the 4-interval horizon; a displacement WITH the drift (chasing) still counts in full.
        self.band_fade_rho = bool(band_fade_rho)
        # band_skew_bps (8511 mode, ROUND6_FINDINGS 12g): inventory skew in the band edge, -band_skew_bps x position /
        #   session limit (8511's fitted rule: a full-limit position is worth ~7 bp of mispricing). Needs band_fade_cap > 0.
        self.band_skew_bps = float(band_skew_bps)
        # v5 ports (r6_bot_v5fast, ROUND7_FINDINGS 28):
        # unwind_guard: hedge-plan (externalised informed fills) and slice trades wait while the screen is pushed
        #   against their direction (rival + own impact > 1 bp), unless the position is within 15% of its cap or the
      
        self.unwind_guard, self.keep_exit = bool(unwind_guard), bool(keep_exit)
        self.adapt_tol, self.adapt_min = float(adapt_tol), float(adapt_min)
        # market_once (ROUND7_FINDINGS 38): one on_market signal batch per interval. At start the runner calls on_market
        #   for the snapshot and again for the market exchange.start() re-sends, before any fill reaches the portfolio, so
        #   the second call re-sent the batch: positions doubled past max risk in interval 1 (tmT s55: 11 breaches, halt).
        self.market_once, self._om_iv = bool(market_once), None
        self._pnl = 0.0
        self.oit_thresh, self.oit_max_changed = float(oit_thresh_bps) / 1e4, int(oit_max_changed)
        self.alpha_hyst = float(alpha_hyst)
        # oit_endgame: in the closing window, trade against rival impact (e.g. rivals dumping inventory): settlement
        #   is at the impact-free fair price, so a displacement D earns |D| - fee - walk per lot with no exit cost
        self.oit_endgame, self.endgame_margin = bool(oit_endgame), float(endgame_margin_bps)
        # points bonuses (non-informed flow only): lam_count cash per filled RFQ (favours small RFQs, order-count
        #   ranking), lam_notional bps of notional (customer-notional ranking)
        self.lam_count, self.lam_notional = float(lam_count), float(lam_notional)
        self.cust_floor = None if cust_edge_floor_bps is None else float(cust_edge_floor_bps)
        self.cvb_lo, self.cvb_hi, self.cvb_ramp = float(cvb_lo_bps), float(cvb_hi_bps), float(cvb_ramp_pnl)
        self.cust_big_q = None if cust_big_q is None else float(cust_big_q)
        self.cust_big_bps = float(cust_big_bps)
        self.cvb_fmult, self.cvb_small_q, self.cvb_small = float(cvb_formula_mult), float(cvb_small_q), float(cvb_small_bps)
        self.stats = {}
        self.oth = None
        self.prev_screen, self.prev_pv = None, None
        self.own_pending = set()
        self.strict = bool(strict)               # tests only: re-raise internal errors instead of failing safe
        self.as_scale = float(as_scale)          # scales the customer adverse-selection term (challengers)
        # fair_mode: "basic" (screen minus own impact, formula basis clipped) or "xs" (also removes other
        #   dealers' impact on independents with a robust cross-sectional fit over all formula screens).
        # price_mode: "uniform" (fixed uniform limit prior), "km" (prior limit x learned competitor curve),
        #   "auction" (customer-limit curve learned by Turnbull EM x competitor curve by Kaplan-Meier);
        #   "auto" = "km" if learn_comp else "uniform".
        self.fair_mode, self.xs_tau, self.xs_c = fair_mode, float(xs_tau) / 1e4, float(xs_c)
        self.price_mode = price_mode if price_mode != "auto" else ("km" if learn_comp else "uniform")
        if self.price_mode in ("km", "auction", "thompson"):
            learn_comp = True
        self.explore, self.prior_obs = float(explore_bps), int(prior_obs)
        self.km_all = bool(km_all)   # False: competitor curve only from RFQs we quoted (the tested V4a behaviour)
        self.lim_obs = []        # (lo, hi) bps intervals containing a customer's limit
        self.curves = {}         # refitted once per interval: "L" -> S_L on the grid, class -> S_C
        self.curve_interval = None
        self.curve_dirty = True  # set when new RFQ results arrive: refit before the next quote
        self.rng_explore = np.random.default_rng(12345)
        self.use_customers = bool(use_customers)
        self.hedge_mode = hedge_mode
        self.informed_policy = informed_policy
        self.L_lo, self.L_hi, self.d_min, self.d_max = float(L_lo), float(L_hi), float(d_min), float(d_max)
        self.lam = float(lam_bps)
        self.qfree_frac, self.int_frac, self.mr_frac = float(qfree_frac), float(int_frac), float(mr_frac)
        self.glide, self.slice_m, self.slice_scale = int(glide), float(slice_m), float(slice_scale)
        self.beta_hold, self.beta_hedge = float(beta_hold), float(beta_hedge)
        self.basis_clip, self.robust_fair = float(basis_clip), bool(robust_fair)
        self.learn_comp, self.learn_x, self.prior_n = bool(learn_comp), bool(learn_x), float(prior_n)
        self.cust_x = dict(CUST_X if cust_x is None else cust_x)
        self.min_value = float(min_value)
        self.ready = False
        self.plans = {}          # order_id -> (plan, product index, dealer signed qty, publication interval)
        self.holds = []          # [product index, signed qty, expiry interval]
        self.hedge_q = {}        # product index -> signed qty still to trade for hedge-plan fills
        self.cache_pv = None
        self.x_obs = {}          # customer -> [hits, n]
        self.pending_x = []      # (customer, product index, side, interval, fair at publication)
        self.seen_orders = set()
        self.comp = {}           # class -> list of (edge, exact?) for competitor best edge
        self.last_fair = {}      # order_id -> (latest fair, side, class) for every RFQ seen
        self.our_delta = {}      # order_id -> our currently quoted edge (bps)
        self.legacy = {}         # order_id -> (fair, side, class, edge) at our last accepted quote (km_all=False)
        self.cur_interval = None

    # ------------------------------------------------------------------ setup
    def _setup(self, market):
        prods = market["products"]
        self.P = list(prods)
        self.idx = {p: i for i, p in enumerate(self.P)}
        n = len(self.P)
        g = lambda f, d=0.0: np.array([float(prods[p].get(f) if prods[p].get(f) is not None else d) for p in self.P])
        self.k = g("liquidity", 1e9)
        self.hl = g("impact_half_life", 10.0)
        self.fee = g("fee_rate", 0.0) * 1e4
        self.tick = g("tick_size", 0.01)
        self.lot = g("lot_size", 1.0)
        big = 1e9
        self.int_long, self.int_short = g("interval_max_long", big), g("interval_max_short", big)
        self.ses_long, self.ses_short = g("max_long", big), g("max_short", big)
        self.mr = g("max_risk", big)
        self.ind = [p for p in IND if p in self.idx]
        ii = {b: j for j, b in enumerate(self.ind)}
        self.X = np.zeros((n, len(self.ind)))
        for p, i in self.idx.items():
            if p in ii:
                self.X[i, ii[p]] = 1.0
            else:
                for b, w in XF.get(p, {}).items():
                    if b in ii:
                        self.X[i, ii[b]] = w
        self.has_formula = self.X.sum(axis=1) > 0
        self.is_ind = np.array([p in ii for p in self.P])
        self.ind_idx = np.array([self.idx[b] for b in self.ind])
        self.sig_ind = np.array([SIG_IND_BPS.get(b, 30.0) / 1e4 for b in self.ind])
        # class for the learned win curve: independent / session limit of a formula product
        self.cls = ["I" if self.is_ind[i] else "L%d" % int(self.ses_long[i]) for i in range(n)]
        self.groups = []
        for gr in risk_groups(market):
            members = [(self.idx[p], float(w)) for p, w in gr["weights"].items() if p in self.idx]
            if not members:
                continue
            lim = lambda f: float(gr[f]) if gr.get(f) is not None else big
            self.groups.append({"m": members, "int": lim("interval_limit"), "ses": lim("limit"), "mr": lim("max_risk"),
                                "gross": gr.get("measure") == "gross"})
        self.p_groups = [[] for _ in range(n)]
        for gi, gr in enumerate(self.groups):
            for i, w in gr["m"]:
                self.p_groups[i].append((gi, w))
        self.Gm = np.zeros((len(self.groups), n))           # dense group weights (for running exposures in _band)
        for gi, gr in enumerate(self.groups):
            for i, w in gr["m"]:
                self.Gm[gi, i] += w
        self.imp = np.zeros(n)
        self.imp_t = None
        info = round_info(market)
        self.N = int(info.get("NUM_INTERVALS", 400))
        self.max_breaches = int(info.get("MAX_BREACHES", 10))
        self.hcost = {}
        self.alpha_book = np.zeros(n)
        self.oth = np.zeros(n)
        self.tick_s = float(market.get("interval_seconds", 5.0)) / 10.0
        # R2: logistic win model  logit P(win) = c(class) + c(customer) + c(size) + c(side) - b(class) * edge
        self.cls_list = sorted(set(self.cls))
        self.cust_list = sorted(self.cust_x) + ["?"]
        nc, nu = len(self.cls_list), len(self.cust_list)
        self.ts_off = {"cls": 0, "cust": nc, "size": nc + nu, "side": nc + nu + 3, "slope": nc + nu + 5}
        d = nc + nu + 5 + nc
        self.ts_m = np.zeros(d)
        self.ts_m[:nc] = self.ts_prior_c
        self.ts_m[self.ts_off["slope"]:] = self.ts_prior_b
        var = np.full(d, 1.0)
        var[self.ts_off["slope"]:] = 0.01
        self.ts_S = np.diag(var)
        self.ts_theta, self.ts_interval = self.ts_m.copy(), None
        self.ts_meta = {}
        self.ts_rng = np.random.default_rng(777)
        self.ready = True

    # ------------------------------------------------------------------ fair value
    def _clock(self, market):
        """Market time in seconds: interval start + wall time inside the interval (clipped to one interval)."""
        w = time.time()
        if not self.tick_clock:
            return w
        iid = int(market.get("interval_id") or 0)
        if iid != self._clk_iid:
            self._clk_iid, self._clk_w0 = iid, w
        isec = 10.0 * self.tick_s
        return iid * isec + min(max(w - self._clk_w0, 0.0), isec)

    def _fair(self, market):
        pv = (market.get("price_version"), market.get("interval_id"))
        now = time.time()
        self.sim_now = self._clock(market)
        if self.cache_pv == pv and now - self.cache_t < 0.05:
            return self.cache
        dt = 0.0 if self.imp_t is None else max(0.0, self.sim_now - self.imp_t)
        dec = np.exp(-LN2 * dt / np.maximum(self.hl, 0.1))
        self.imp *= dec
        self.imp_t = self.sim_now
        prices = market["prices"]
        screen = np.array([float(prices.get(p, 0.0) or 0.0) for p in self.P])
        screen = np.where(screen > 0, screen, np.nan)
        if self.oit:
            self.oth *= dec
            pvn = market.get("price_version")
            if self.oit_clock_frac is not None:
                if self.prev_screen is not None and pvn is not None and self.prev_pv is not None and pvn > self.prev_pv:
                    dl = np.log(screen / self.prev_screen)
                    dl = np.where(np.isfinite(dl), dl, 0.0)
                    moved = np.nonzero(np.abs(dl) > self.oit_thresh)[0]
                    if len(moved) >= self.oit_clock_frac * len(self.P):      # a clock tick (rival impact inseparable)
                        self.own_pending = set()
                        self.own_dimp = {}
                    else:                                                   # rival impact, net of our own trades
                        for i in moved:
                            x = dl[i] - self.own_dimp.pop(i, 0.0)
                            if abs(x) > self.oit_thresh:
                                self.oth[i] += x
            elif self.prev_screen is not None and pvn is not None and self.prev_pv is not None and pvn == self.prev_pv + 1:
                dl = np.log(screen / self.prev_screen)
                dl = np.where(np.isfinite(dl), dl, 0.0)
                moved = np.nonzero(np.abs(dl) > self.oit_thresh)[0]
                if 0 < len(moved) <= self.oit_max_changed:       # an impact update, not a clock tick
                    for i in moved:
                        if i not in self.own_pending:
                            self.oth[i] += dl[i]
                elif len(moved) > self.oit_max_changed:          # a clock tick: our earlier jumps are all seen
                    self.own_pending = set()
            self.prev_screen, self.prev_pv = screen, pvn
            F0 = screen * np.exp(-self.imp - self.oth)
        else:
            F0 = screen * np.exp(-self.imp)
        if self.fair_mode == "xs":
            F0 = self._xs_adjust(F0)
        f_ind = F0[self.ind_idx]
        V = self.X @ f_ind
        V = np.where(V > 0, V, F0)
        b = np.log(F0 / V) * 1e4
        b = np.where(self.is_ind | ~np.isfinite(b), 0.0, b)
        if self.robust_fair:
            bc = np.clip(b, -self.basis_clip, self.basis_clip)
            F = np.where(self.is_ind, F0, V * np.exp(bc / 1e4))
            b = bc
        else:
            F = F0
        w = self.X * f_ind[None, :] / V[:, None]
        self.cache_w = w
        sig = np.sqrt((w ** 2) @ (self.sig_ind ** 2)) * 1e4
        sig = np.where(self.has_formula, sig, 30.0)
        self.cache = (F, V, b, sig, screen)
        self.cache_pv, self.cache_t = pv, now
        return self.cache

    def _xs_adjust(self, F0):
        """Remove other dealers' impact from the independents' screens.
        Model, per formula product f:  e_f = log F0_f - log V_f(F0_ind) = sum_j w_fj u_j + b_f + eta_f,
        with u_j = log(fair_j / F0_j) (impact on independent j, prior N(0, tau^2)), b_f the formula basis
        (sd ~2 bps) and eta_f impact on f itself (heavy-tailed: Huber weights). Ridge IRLS, 3 iterations."""
        f_ind = F0[self.ind_idx]
        V0 = self.X @ f_ind
        rows = self.has_formula & ~self.is_ind & np.isfinite(F0) & (V0 > 0)
        if rows.sum() < 20 or not np.all(np.isfinite(f_ind)):
            return F0
        e = np.log(F0[rows] / V0[rows])
        W = self.X[rows] * f_ind[None, :] / V0[rows][:, None]
        sb = 2e-4
        omega = np.ones(len(e))
        ridge = np.eye(W.shape[1]) / self.xs_tau ** 2
        u = np.zeros(W.shape[1])
        for _ in range(3):
            Wo = W * omega[:, None]
            u = np.linalg.solve(Wo.T @ W / sb ** 2 + ridge, Wo.T @ e / sb ** 2)
            r = np.abs(e - W @ u) / sb
            omega = np.minimum(1.0, self.xs_c / np.maximum(r, 1e-12))
        u = np.clip(u, -0.005, 0.005)
        F = F0.copy()
        F[self.ind_idx] = f_ind * np.exp(u)
        return F

    def diag_fair(self):
        """Diagnostics for the test harness: the current fair estimate per product."""
        if not self.ready or self.cache_pv is None:
            return None
        F = self.cache[0]
        return {p: float(F[i]) for i, p in enumerate(self.P) if np.isfinite(F[i])}

    # ------------------------------------------------------------------ R1 order-flow signal
    def _add_signal(self, i, s, a, sig):
        """A public RFQ (side s, customer accuracy a = 2x - 1) predicts product i's log move over its 40-tick
        horizon: M = a s sigma_i H sqrt(2/(pi H)). Other products move by beta_gi M with
        beta_gi = Cov(g, i) / Var(i) from the factor model (log weights W, independent variances)."""
        M = a * s * sig[i] / 1e4 * H_TICKS * AS_C
        if self.alpha_spill and self.cache_w is not None:
            wi = self.cache_w[i] * (self.sig_ind ** 2)
            vi = float(self.cache_w[i] @ wi)
            vec = M * (self.cache_w @ wi) / vi if vi > 0 else np.zeros(len(self.P))
        else:
            vec = np.zeros(len(self.P))
            vec[i] = M
        now = self.sim_now if self.tick_clock else time.time()
        self._push_signal(now, vec)

    def _push_signal(self, now, vec):
        """Signals published at the same moment share one time window and the drift is linear in them, so they are
        kept as ONE summed vector per publication time (~10 cohorts instead of up to ~500 single signals)."""
        end = now + H_TICKS * self.tick_s
        if self.signals and self.signals[-1][0] == now and self.signals[-1][1] == end:
            self.signals[-1][2] += vec
        else:
            self.signals.append((now, end, np.array(vec, dtype=float)))
        self._mu_cache = {}

    def _mu_over(self, m_ticks=None):
        """Expected log move per product over the next m ticks (None: all remaining) from live signals."""
        if self.tick_clock:
            key = (self.sim_now, m_ticks, self.cache_pv if self.path_cond else None)
            hit = self._mu_cache.get(key)
            if hit is not None:
                return hit
            out = self._mu_over_calc(m_ticks)
            if len(self._mu_cache) > 16:
                self._mu_cache = {}
            self._mu_cache[key] = out
            return out
        return self._mu_over_calc(m_ticks)

    def _mu_over_calc(self, m_ticks=None):
        if not self.signals:
            return np.zeros(len(self.P))
        now = self.sim_now if self.tick_clock else time.time()
        if self.kernel_rev > 0:
            span = (self.rev_ticks - H_TICKS) * self.tick_s
            self.signals = [sg for sg in self.signals if sg[1] + span > now]
        else:
            self.signals = [sg for sg in self.signals if sg[1] > now]
        if not self.signals:
            return np.zeros(len(self.P))
        rem = np.array([(sg[1] - now) / self.tick_s for sg in self.signals])
        horizon = rem if m_ticks is None else np.minimum(rem, m_ticks)
        wts = np.clip(horizon, 0.0, None) / H_TICKS
        if self.path_cond and self.kernel_rev <= 0 and self.pc:
            return self._mu_path(wts, rem)
        if self.kernel_rev > 0:
            # reversal phase [H, rev_ticks) after publication, intersected with [now, now + m]
            m = 1e9 if m_ticks is None else float(m_ticks)
            a0 = np.maximum(rem, 0.0)                              # ticks until the reversal phase starts
            a1 = rem + (self.rev_ticks - H_TICKS)                  # ticks until it ends
            ov = np.clip(np.minimum(a1, m) - np.minimum(a0, m), 0.0, None)
            wts = wts - self.kernel_rev * ov / H_TICKS
        return wts @ np.vstack([sg[2] for sg in self.signals])

    def _mu_remaining(self):
        return self._mu_over(None)

    @staticmethod
    def _ncdf_pair(z):
        """(_ncdf(z), _ncdf(-z)) with the shared terms computed once: |-z| = |z|, so x, t and y are identical."""
        x = np.abs(z) / math.sqrt(2.0)
        t = 1.0 / (1.0 + 0.3275911 * x)
        y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
            * np.exp(-x * x)
        return 0.5 * (1.0 + np.sign(z) * y), 0.5 * (1.0 + np.sign(-z) * y)

    @staticmethod
    def _ncdf(z):
        """Standard normal cdf, vectorised (Abramowitz-Stegun 7.1.26, |error| < 1.5e-7)."""
        x = np.abs(z) / math.sqrt(2.0)
        t = 1.0 / (1.0 + 0.3275911 * x)
        y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
            * np.exp(-x * x)
        return 0.5 * (1.0 + np.sign(z) * y)

    def _mu_path(self, wts, rem):
        """_mu_over with every RFQ's linear weight replaced by the path-conditioned one (see path_cond)."""
        live = {(sg[0], sg[1]) for sg in self.signals}
        for key in [k for k in self.pc if k not in live]:
            del self.pc[key]
        cache = getattr(self, "cache", None)
        F = cache[0] if cache is not None else None
        lF = np.log(np.where(np.isfinite(F) & (F > 0), F, np.nan)) if F is not None else None
        out = np.zeros(len(self.P))
        for (sg, w, r) in zip(self.signals, wts, rem):
            if w <= 0:
                continue
            chunks = self.pc.get((sg[0], sg[1]))
            if not chunks or lF is None:
                out += w * sg[2]
                continue
            rr = max(float(r), 0.5)
            for (V, ii, sd, xx, lf0, sgi) in chunks:
                m = sd * (lF[ii] - lf0)
                tau = sgi * math.sqrt(rr)
                z = np.where(np.isfinite(m) & (tau > 0), m / np.where(tau > 0, tau, 1.0), 0.0)
                phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
                nz, nmz = self._ncdf_pair(z)
                D = xx * nz + (1.0 - xx) * nmz
                scale = phi / np.maximum(D, 1e-12) * math.sqrt(math.pi * H_TICKS / 2.0) / math.sqrt(rr)
                scale = np.clip(scale, 0.0, self.path_cap)
                out += w * (scale @ V)
        return out

    # ------------------------------------------------------------------ R2 Bayesian logistic win model
    def _ts_feat(self, i, c, q, s):
        o = self.ts_off
        ci = self.cls_list.index(self.cls[i])
        ui = self.cust_list.index(c) if c in self.cust_list else len(self.cust_list) - 1
        zi = {2.0: 0, 4.0: 1}.get(float(q), 2)
        return (o["cls"] + ci, o["cust"] + ui, o["size"] + zi, o["side"] + (0 if s > 0 else 1), o["slope"] + ci)

    def _ts_update(self, meta, edge, y):
        phi = np.zeros(len(self.ts_m))
        for k in meta[:4]:
            phi[k] = 1.0
        phi[meta[4]] = -edge
        z = float(phi @ self.ts_m)
        p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        Sphi = self.ts_S @ phi
        r = p * (1 - p)
        self.ts_S = self.ts_S - np.outer(Sphi, Sphi) * r / (1.0 + r * float(phi @ Sphi))
        self.ts_m = self.ts_m + (self.ts_S @ phi) * (y - p)

    def _ts_edge(self, meta, kappa):
        """Thompson-sampled logistic model, optimal edge  delta* = kappa + (1 + W(e^(c - 1 - b kappa))) / b."""
        th = self.ts_theta
        c = sum(th[k] for k in meta[:4])
        b = max(0.05, th[meta[4]])
        x = c - 1.0 - b * kappa
        if x > 40:
            w = x - math.log(x)
        else:
            zz = math.exp(x)
            w = math.log1p(zz)
            for _ in range(6):
                ew = math.exp(w)
                w -= (w * ew - zz) / (ew * (w + 1.0))
        delta = kappa + (1.0 + w) / b
        pf = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, c - b * delta))))
        return delta, pf

    # ------------------------------------------------------------------ helpers
    def _hedge_bps(self, i, q):
        key = (i, int(q))
        c = self.hcost.get(key)
        if c is None:
            k = self.k[i]
            c = 1e4 * (impact_fill_price(1.0, "BUY", q, k) - 1.0) if k < 1e8 else 0.0
            c += self.fee[i]
            self.hcost[key] = c
        return c

    def _positions(self, portfolio):
        pos = portfolio.get("positions", {}) if portfolio else {}
        return np.array([float(pos.get(p, 0.0)) for p in self.P])

    def _phase(self, market):
        t = int(market.get("interval_id", 1))
        left = max(0, self.N - t)
        return t, left

    def _qfree(self, left, closing):
        intc = np.minimum(self.int_long, self.int_short)
        ses = np.minimum(self.ses_long, self.ses_short)
        base = self.qfree_frac * intc
        if closing:
            return ses
        if left <= self.glide and self.glide > 0:
            f = left / self.glide
            return f * base + (1 - f) * 0.9 * ses
        return base

    def _x(self, c):
        x0 = self.cust_x.get(c, 0.5)
        if self.learn_kappa:
            x0 = 0.5 + self.kappa * (x0 - 0.5)
        if self.learn_x:
            h, n = self.x_obs.get(c, (0, 0))
            return (self.prior_n * x0 + h) / (self.prior_n + n)
        if self.guard:
            h, n = self.x_obs.get(c, (0, 0))
            if n >= self.guard_n:
                se = math.sqrt(max(x0 * (1 - x0), 1e-6) / n)
                if abs(h / n - x0) > self.guard_z * se:
                    return (h + 10.0) / (n + 20.0)          # live estimate, lightly shrunk to 0.5
        return x0

    def _phi(self, i, Q, qfree):
        n = max(0.0, abs(Q) - qfree)
        return n * (n + 1.0) / (2.0 * self.slice_m * self.k[i])

    def _surv_comp(self, cls, grid):
        obs = self.comp.get(cls)
        if not obs or sum(1 for _, e in obs if e) < 30:
            return None
        v = np.array([o[0] for o in obs])
        e = np.array([o[1] for o in obs], dtype=bool)
        order = np.argsort(v)
        v, e = v[order], e[order]
        n = len(v)
        at_risk = n - np.arange(n)
        factors = np.where(e, 1.0 - 1.0 / at_risk, 1.0)
        surv = np.cumprod(factors)
        pos = np.searchsorted(v, grid, side="right") - 1
        return np.where(pos >= 0, surv[np.clip(pos, 0, n - 1)], 1.0)

    # ------------------------------------------------------------------ quote
    def quote(self, orders, market, portfolio):
        try:
            out = self._quote(orders, market, portfolio)
            if self.quote_hold is not None and self.tick_clock:
                out = self._hold_quotes(out, market)
            return out
        except Exception:
            if self.strict:
                raise
            try:
                return {o["order_id"]: None for o in orders}
            except Exception:
                return {}

    def _hold_quotes(self, out, market):
        iid = int(market.get("interval_id") or 0)
        if iid != self._qh_iid:
            self._qh_iid, self.q_sent = iid, {}
        isec = 10.0 * self.tick_s
        final = (self.sim_now - iid * isec) >= isec - 2.0 * self.tick_s - 1e-9
        for oid, px in out.items():
            if px is None:
                self.q_sent.pop(oid, None)
                continue
            lf = self.last_fair.get(oid)
            f = float(lf[0]) if lf else 0.0
            prev = self.q_sent.get(oid)
            if prev is not None and not final and f > 0 and prev[1] > 0 \
                    and abs(math.log(f / prev[1])) * 1e4 < self.quote_hold and (prev[0]/f-1.)*1e4*lf[1]>=self.v11_floor.get(oid, -math.inf):
                out[oid] = prev[0]
            else:
                self.q_sent[oid] = (px, f)
            if f>0 and lf is not None:
                self.our_delta[oid]=float(lf[1]*(out[oid]/f-1.)*1e4)
        return out

    def _quote(self, orders, market, portfolio):
        if not self.ready:
            self._setup(market)
        F, V, b, sig, screen = self._fair(market)
        self._interval_tick(market, F)
        Q = self._positions(portfolio)
        t, left = self._phase(market)
        qfree = self._qfree(left, False)
        bc = breach_count(portfolio or {})
        self._bc = int(bc)
        if self.gov:
            shrink = 0.5 if bc >= 4 else (0.85 if bc >= 2 else 1.0)
            only_reduce = bc >= 6
        else:
            shrink = 0.5 if bc >= 5 else 1.0
            only_reduce = bc >= 8
        settle_row = 10 * self.N + 13
        deadline = 10 * t - 1
        m_hold = max(1, min(H_TICKS - 9, settle_row - deadline))
        grid = np.arange(self.grid_lo, 40.01, 0.5)
        _gl = grid.tolist()
        cands = []
        out = {}
        if self.price_mode == "thompson" and self.ts_interval != t:     # one posterior draw per interval
            self.ts_interval = t
            S = 0.5 * (self.ts_S + self.ts_S.T) + 1e-9 * np.eye(len(self.ts_m))
            try:
                self.ts_theta = self.ts_m + np.linalg.cholesky(S) @ self.ts_rng.standard_normal(len(self.ts_m))
            except np.linalg.LinAlgError:
                self.ts_theta = self.ts_m.copy()
        if self.alpha:                                      # R1: register the new public signals first
            self._register_signals(orders, F, sig)
            mu_hold = self._mu_over(m_hold) * 1e4 if self.alpha_quote else None
            mu_one = self._mu_over(1) * 1e4 if self.alpha_quote else None
        if self.risk_mode == "factor" and self.cache_w is not None:
            Sig_h = (self.sig_ind ** 2) * self.fac_horizon
            E = (Q * F) @ self.cache_w
            SE = Sig_h * E
        t_call = time.perf_counter()
        self._refit_curves(t, grid) if self.price_mode in ("km", "auction") else None
        # Native alpha level, convex inventory cost and factor netting: bounded quote-only adjustment.
        mu_rem = self._mu_remaining()*1e4 if self.alpha else np.zeros(len(Q))
        with np.errstate(divide="ignore", invalid="ignore"):
            premium = np.clip(np.log(screen/F)*1e4, -self.band_fade_cap, self.band_fade_cap)
        premium = np.nan_to_num(premium)
        rho=1.-np.exp(-LN2*H_TICKS*self.tick_s/np.maximum(self.hl,.1))
        edge=mu_rem-np.where(mu_rem*premium>0,premium,rho*premium)
        qcap=np.maximum(1.,np.minimum(np.minimum(self.int_long,self.int_short),self.mr))
        desired=np.sign(edge)*np.minimum(.75*qcap, np.maximum(0.,self.k*(np.abs(edge)-2*self.fee)/2e4-.5))
        fac=self.hy_E*(F[self.ind_idx]*self.sig_ind)[None,:]
        fe=Q@fac
        fnorm=np.maximum(np.einsum('ij,ij->i',fac,fac),1e-12)
        risk_slope=(fac@fe)/fnorm
        baseS=np.clip((self.L_hi-grid)/max(self.L_hi-self.L_lo,1e-9),0.,1.)
        SL=self.curves.get("L") if self.price_mode=="auction" else None
        quote_prob={c:(baseS if SL is None else SL)*(1. if self.curves.get(c) is None else self.curves[c]) for c in self.cls_list}
        for o in orders:
            oid = o["order_id"]
            out[oid] = None
            if self.time_budget is not None and time.perf_counter() - t_call > self.time_budget:
                continue
            p = o["product_id"]
            i = self.idx.get(p)
            if i is None or not np.isfinite(F[i]):
                continue
            s = 1.0 if o["side"] == "BUY" else -1.0
            q = float(o["quantity"])
            c = o.get("customer_id", "")
            self.last_fair[oid] = (F[i], s, self.cls[i])
            self.our_delta.pop(oid, None)
            if oid not in self.seen_orders:
                self.seen_orders.add(oid)
                if self.learn_x or self.guard:
                    self.pending_x.append((c, i, s, t, F[i]))
            a = self.as_scale * (2.0 * self._x(c) - 1.0) if self.use_customers else 0.0
            sg = sig[i]
            if self.alpha and self.alpha_quote:
                as_hold, as_now = s * mu_hold[i], s * mu_one[i]   # all live signals, this RFQ's included
            else:
                as_hold = a * sg * m_hold * AS_C
                as_now = a * sg * 1.0 * AS_C
            hc = self._hedge_bps(i, q)
            d = -s * q                                     # dealer position change
            basis_gain = s * b[i]
            if self.risk_mode == "factor" and self.cache_w is not None:
                g = F[i] * self.cache_w[i]
                dr = 0.5 * self.gamma * (2.0 * d * float(g @ SE) + d * d * float(g @ (Sig_h * g)))
                dphi = 1e4 * dr / (q * F[i])
            else:
                dphi = 1e4 * (self._phi(i, Q[i] + d, qfree[i]) - self._phi(i, Q[i], qfree[i])) / q
            hold_cost = as_hold + dphi - self.beta_hold * basis_gain
            hedge_cost = as_now + hc - self.beta_hedge * basis_gain
            old=Q[i]-desired[i]; new=old+d
            target_change=(new*new-old*old)/(2*q*qcap[i])
            factor_change=(2*d*risk_slope[i]+d*d)/(2*q*qcap[i])
            inventory_skew=float(min(max(getattr(self, 'v11_shadow', V11_SHADOW)*(.75*target_change+.25*factor_change),-min(hc,3.)),4.))
            hold_cost += inventory_skew
            hedge_cost += float(min(max(float(s*premium[i]),-3.),5.))
            if a>0.005 and abs(Q[i]+d)<abs(Q[i]):
                hold_cost-=min(1.,hc*.25)*min(1.,abs(Q[i])/q)
            if self.hedge_mode == "now":
                plan, kappa = "hedge", hedge_cost
            elif a > 0.005 and self.informed_policy == "hedge":
                plan, kappa = "hedge", hedge_cost
            elif a > 0.005:
                plan, kappa = ("hedge", hedge_cost) if hedge_cost < hold_cost else ("hold", hold_cost)
            else:
                plan, kappa = "hold", hold_cost
            if a <= 0.005:
                kappa -= self.lam + self.lam_notional + (1e4 * self.lam_count * getattr(self, 'pace_s', 1.0) / (F[i] * q) if self.lam_count else 0.0)
                if self.cvb_lo or self.cvb_hi or self.cvb_small:   # CVB: notional bonus ramped by session PnL (jsv103)
                    fr = min(max(self._pnl / max(self.cvb_ramp, 1e-9), 0.0), 1.0)
                    bon = self.cvb_lo + (self.cvb_hi - self.cvb_lo) * fr
                    if not hasattr(self, '_indset'):
                        self._indset = set(self.ind)
                    if self.P[i] not in self._indset:        # formula products: costlier customer fills (logs)
                        bon *= self.cvb_fmult
                    if q <= self.cvb_small_q:                # 1-2 lot RFQs: cheapest fills, buy the orders rank
                        bon += self.cvb_small * fr
                    kappa -= bon * getattr(self, 'pace_s', 1.0)
            if self.cust_big_q is not None and q >= self.cust_big_q:   # BIG: 10+ lot RFQs were the worst bucket
                kappa += self.cust_big_bps
            if only_reduce and abs(Q[i] + d) >= abs(Q[i]):
                continue
            # edge
            S_c, S_L = None, None
            if self.price_mode == "thompson":
                meta = self._ts_feat(i, c, q, s)
                self.ts_meta[oid] = meta
                delta, pf = self._ts_edge(meta, kappa)
                if delta <= kappa:
                    continue
            elif self.price_mode in ("km", "auction"):
                S_c = self.curves.get(self.cls[i])
                if self.price_mode == "auction":
                    S_L = self.curves.get("L")
            if self.price_mode == "thompson":
                pass
            elif S_c is not None or S_L is not None:
                if S_L is None:
                    S_L = np.clip((self.L_hi - grid) / max(self.L_hi - self.L_lo, 1e-9), 0.0, 1.0)
                if S_c is None:
                    S_c = 1.0
                prob=quote_prob[self.cls[i]]
                val = prob * (grid - kappa)
                j = int(np.argmax(val))
                if val[j] <= 0:
                    continue
                delta = grid[j]
                if self.explore > 0:
                    delta = delta + self.rng_explore.uniform(-self.explore, self.explore)
                    j = min(max(_bisect_j.bisect_left(_gl, delta), 0), len(_gl) - 1)
                    if delta <= kappa:
                        continue
                pf = float(prob[j])
            else:
                if kappa >= self.L_hi:
                    continue
                delta = max(self.L_lo, 0.5 * (self.L_hi + kappa))
                pf = min(1.0, (self.L_hi - delta) / max(self.L_hi - self.L_lo, 1e-9))
            delta = min(max(delta, self.d_min), self.d_max)
            if self.cust_floor is not None and a <= 0.005 and delta < self.cust_floor:
                delta = self.cust_floor                    # FLOOR: never deeper than this through fair
                if delta <= kappa:
                    continue
                if self.price_mode in ('km', 'auction'):
                    pf = float(prob[min(max(_bisect_j.bisect_left(_gl, delta), 0), len(_gl) - 1)])
                self.stats['floor_hits'] = self.stats.get('floor_hits', 0) + 1
            value = pf * (delta - kappa) * F[i] * q / 1e4
            if value <= self.min_value:
                continue
            price = F[i] * (1.0 + s * delta / 1e4)
            if not price > 0:
                continue
            px = _fast_round_quote(price, self.tick[i], o["side"])
            cands.append((value / q, oid, i, d, plan, px, delta, s))
            self.q_pf[oid] = pf
            self.v11_floor[oid]=kappa
        # worst-case capacity check: every accepted same-side quote fills at once
        cands.sort(key=lambda z: -z[0])
        up = {}
        dn = {}
        gup, gdn = {}, {}
        G = [sum(w * Q[i] for i, w in gr["m"]) for gr in self.groups]
        cs = self.cap_stats                          # diagnostics only (no effect on behaviour)
        mu_c = self._mu_over(None) * 1e4 if self.alpha else np.zeros(len(self.P))
        for _, oid, i, d, plan, px, delta, s in cands:
            al = bool(mu_c[i] * d > 2.0 * abs(d))
            cs["cand"] += 1
            cs["cand_aligned"] += al
            cs["rej"] += 1
            cs["rej_aligned"] += al
            capL = shrink * min(self.int_frac * self.int_long[i], self.mr_frac * self.mr[i])
            capS = shrink * min(self.int_frac * self.int_short[i], self.mr_frac * self.mr[i])
            if d > 0:
                new = Q[i] + up.get(i, 0.0) + d
                if new > capL + 1e-9:
                    continue
            else:
                new = Q[i] - dn.get(i, 0.0) + d
                if new < -capS - 1e-9:
                    continue
            ok = True
            for gi, w in self.p_groups[i]:
                gr = self.groups[gi]
                gcap = shrink * min(self.int_frac * gr["int"], self.mr_frac * gr["mr"])
                if w * d > 0:
                    if G[gi] + gup.get(gi, 0.0) + w * d > gcap + 1e-9:
                        ok = False
                        break
                else:
                    if G[gi] - gdn.get(gi, 0.0) + w * d < -gcap - 1e-9:
                        ok = False
                        break
            if not ok:
                continue
            cs["rej"] -= 1                              # accepted after all
            cs["rej_aligned"] -= al
            if d > 0:
                up[i] = up.get(i, 0.0) + d
            else:
                dn[i] = dn.get(i, 0.0) - d
            for gi, w in self.p_groups[i]:
                if w * d > 0:
                    gup[gi] = gup.get(gi, 0.0) + w * d
                else:
                    gdn[gi] = gdn.get(gi, 0.0) - w * d
            out[oid] = px
            self.plans[oid] = (plan, i, d, t)
            self.our_delta[oid] = delta
            self.legacy[oid] = (F[i], s, self.cls[i], delta)
        if self.internalize or self.early_fill_adjust:
            E = np.zeros(len(self.P))
            Ea = np.zeros(len(self.P))
            for oid, px in out.items():
                pl = self.plans.get(oid)
                if px is None or pl is None or pl[3] != t:
                    continue
                i, d = pl[1], pl[2]
                ef = self.q_pf.get(oid, 0.0) * d
                Ea[i] += ef
                if mu_c[i] * d > 0:                      # only fills that move us toward the signal
                    E[i] += ef
            self.exp_fill = (t, E)
            self.exp_fill_all = (t, Ea)
        if len(self.q_pf) > 20000:
            self.q_pf = {}
        return out

    # ------------------------------------------------------------------ interval bookkeeping
    def _interval_tick(self, market, F):
        t = market.get("interval_id")
        if t == self.cur_interval:
            return
        self.cur_interval = t
        self.v11_floor.clear()
        # forget old plans; score customers whose 4-interval horizon has passed
        if len(self.plans) > 5000:
            self.plans = {k: v for k, v in self.plans.items() if v[3] >= t - 2}
        if len(self.last_fair) > 5000:
            self.last_fair, self.our_delta = {}, {}
        if len(self.ts_meta) > 5000:
            self.ts_meta = {}
        if len(self.alpha_seen) > 20000:
            self.alpha_seen = set()
        if len(self.legacy) > 5000:
            self.legacy = {}
        if len(self.seen_orders) > 20000:
            self.seen_orders = set()
        if (self.learn_x or self.guard) and self.pending_x:
            keep = []
            for c, i, s, t0, f0 in self.pending_x:
                if t >= t0 + 4:
                    mv = s * (F[i] - f0)
                    if mv != 0 and np.isfinite(mv):
                        h, n = self.x_obs.get(c, (0, 0))
                        self.x_obs[c] = (h + (1 if mv > 0 else 0), n + 1)
                else:
                    keep.append((c, i, s, t0, f0))
            self.pending_x = keep
            if self.learn_kappa:
                num = den = w0 = 0.0
                for c, x0 in self.cust_x.items():
                    d = x0 - 0.5
                    w0 += d * d
                    h, n = self.x_obs.get(c, (0, 0))
                    num += (h - 0.5 * n) * d
                    den += n * d * d
                w0 *= self.kappa_prior
                if den + w0 > 0:
                    self.kappa = float(min(max((num + w0) / (den + w0), self.kappa_lo), self.kappa_hi))
                    self.kappa_den = den + w0
        self.holds = [h for h in self.holds if h[2] > t]

    # ------------------------------------------------------------------ hedge
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            if self.strict:
                raise
            return []

    def _hedge(self, market, portfolio):
        if not self.ready:
            self._setup(market)
        F, V, b, sig, screen = self._fair(market)
        self._interval_tick(market, F)
        Q = self._positions(portfolio)
        t, left = self._phase(market)
        closing = bool(market.get("closing"))
        qfree = self._qfree(left, closing)
        trades = {}
        self.band_q, self._lim_px, self.band_expect = {}, {}, {}
        try:
            self._pnl = float((portfolio or {}).get("pnl", 0.0) or 0.0)
        except Exception:
            pass
        disp_now = (self.oth + self.imp) if self.oit else self.imp      # log displacement of the screen vs F (+ = pushed up)

        def guard_ok(i, amt):
            if not self.unwind_guard or closing:
                return True
            cap = capL[i] if tgt[i] > 0 else capS[i]
            if abs(tgt[i]) > 0.85 * cap:
                return True
            return not (amt * disp_now[i] > 1e-4)                      # buying into an up-push / selling into a down-push
        self._bc = int(breach_count(portfolio or {}))
        tgt = Q.copy()                                     # total position after this call's trades
        A = self.alpha_book                                # alpha-book share of each position (R1)
        n = len(self.P)

        def add(i, signed, alpha_part=0.0):
            signed = round_lot(abs(signed), self.lot[i]) * (1 if signed > 0 else -1)
            if signed:
                trades[i] = trades.get(i, 0.0) + signed
                tgt[i] += signed
                if alpha_part:
                    A[i] += signed

        def slice_ok(i):
            sl = max(1.0, round(self.slice_scale * (1 if self.k[i] <= 5000 else (2 if self.k[i] <= 10000 else 3))))
            return sl, abs(self.imp[i]) * self.k[i] < 0.5 * sl

        if self.hedge_mode == "now":
            for i in np.nonzero(Q)[0]:
                add(i, -Q[i])
            self.hedge_q = {}
        else:
            capL = np.where(closing, self.ses_long, self.int_long)
            capS = np.where(closing, self.ses_short, self.int_short)
            capL = np.minimum(capL, self.mr)
            capS = np.minimum(capS, self.mr)
            # 1. hedge-plan fills (informed flow we chose to externalise), on the customer book
            self.hy_customer_hedges=dict(self.hedge_q)
            later = {}
            for i, qh in list(self.hedge_q.items()):
                cb = tgt[i] - A[i]
                if qh and cb * qh < 0:
                    amt = -min(abs(qh), abs(cb)) * (1 if cb > 0 else -1)
                    if guard_ok(i, amt):
                        add(i, amt)
                    else:
                        later[i] = qh                              # unwind_guard: retry when the push is gone
            self.hedge_q = later
            # 2. hard caps for the next checkpoint (interval caps; session caps in the closing window)
            if self.gov and self._bc >= 6 and not closing:       # governor: hedge toward 0.6 x the caps
                capL, capS = 0.6 * capL, 0.6 * capS
            for i in np.nonzero((tgt > capL) | (tgt < -capS))[0]:
                amt = (capL[i] - tgt[i]) if tgt[i] > 0 else (-capS[i] - tgt[i])
                if A[i] * amt < 0:                         # the alpha book gives way first
                    A[i] -= np.sign(A[i]) * min(abs(A[i]), abs(amt))
                add(i, amt)
            # 3. band on the customer book: slice the excess over Q_free, keeping held lots until their horizon ends
            prot = np.zeros(n)
            if not closing:
                for i, qty, exp in self.holds:
                    prot[i] += qty
            band_on = self.risk_mode != "factor" or closing or left <= self.glide
            if band_on:
                cbook = tgt - A
                for i in np.nonzero(np.abs(cbook) > qfree + 1e-9)[0]:
                    keep = qfree[i]
                    if prot[i] * cbook[i] > 0:
                        keep = max(keep, abs(prot[i]))
                    excess = abs(cbook[i]) - keep
                    if excess < self.lot[i]:
                        continue
                    if closing or left <= 1:
                        q = excess
                    else:
                        sl, ok = slice_ok(i)
                        if not ok:
                            continue
                        q = min(sl, excess)
                        if not guard_ok(i, -q if cbook[i] > 0 else q):
                            continue
                    add(i, -q if cbook[i] > 0 else q)
            # 3b. R3: hedge the 50-factor exposure through the independents (cheap, deep) when over budget
            if self.risk_mode == "factor" and not closing and self.cache_w is not None:
                E = (tgt * F) @ self.cache_w
                for jj, i in enumerate(self.ind_idx):
                    budget = self.fac_budget * min(self.int_long[i], self.int_short[i]) * F[i]
                    if abs(E[jj]) <= budget:
                        continue
                    sl, ok = slice_ok(i)
                    if not ok:
                        continue
                    q = min(sl, (abs(E[jj]) - budget) / F[i])
                    signed = -q if E[jj] > 0 else q
                    if abs(tgt[i] + signed) <= 0.8 * min(capL[i], capS[i]):
                        add(i, signed)
            # 3c'. unified book: marginal-lot rule on the total position (entry cost only)
            if self.alpha_mode in ("unified", "band") and self.alpha and not closing:
                self._band(market, F, screen, tgt, capL, capS, left, add)
            # 3c. R1: trade the public order-flow signal (target size per product, hysteresis, caps)
            elif (self.alpha or self.oit_fade) and not closing:
                mu = (self._mu_remaining() if self.alpha else np.zeros(n)) * 1e4   # expected remaining move, bps
                if self.oit_fade:
                    mu = mu - self.oth * 1e4                  # rival impact reverts in full
                unwind = left <= self.alpha_glide
                for i in range(n):
                    if unwind:
                        T = 0.0
                    else:
                        m_abs = abs(mu[i])
                        nstar = math.floor((self.k[i] * (m_abs - 2 * self.fee[i]) / 1e4 - 1.0) / 2.0)                             if self.k[i] >= self.alpha_min_k and self.k[i] < 1e8 else 0
                        nstar = min(max(nstar, 0), math.floor(self.alpha_cap_frac * min(self.int_long[i], self.int_short[i])))
                        T = float(np.sign(mu[i]) * nstar)
                    if abs(T - A[i]) < max(1.0, self.alpha_hyst) and T != 0:
                        continue
                    if abs(T - A[i]) < 1:
                        continue
                    if abs(T) < abs(A[i]) and T != 0 and abs(A[i]) - abs(T) < 2:
                        continue                                # hysteresis on partial exits
                    if unwind and A[i] != 0:
                        sl, ok = slice_ok(i)
                        if not ok:
                            continue
                        delta = -np.sign(A[i]) * min(abs(A[i]), sl)
                    else:
                        delta = T - A[i]
                    lim = 0.8 * min(capL[i] if tgt[i] + delta > 0 else capS[i], self.mr[i])
                    if abs(tgt[i] + delta) > lim and abs(tgt[i] + delta) > abs(tgt[i]):
                        room = max(0.0, lim - abs(tgt[i])) if tgt[i] * delta >= 0 else abs(delta)
                        delta = np.sign(delta) * math.floor(room)
                    # group caps too (interval limit and max-risk, 0.8 margin): shrink the trade until it fits
                    for gi, w in self.p_groups[i]:
                        if abs(delta) < 1:
                            break
                        gr = self.groups[gi]
                        glim = 0.8 * min(gr["int"], gr["mr"])
                        Gv = sum(ww * tgt[jj] for jj, ww in gr["m"])
                        if abs(Gv + w * delta) > glim and abs(Gv + w * delta) > abs(Gv):
                            room = max(0.0, glim - abs(Gv)) / abs(w) if Gv * w * delta >= 0 else abs(delta)
                            delta = np.sign(delta) * math.floor(min(abs(delta), room))
                    if abs(delta) >= 1:
                        add(i, delta, alpha_part=1.0)
        # 3d. end game: fade rival displacement into settlement (inside session caps and group limits)
        if closing and self.oit and self.oit_endgame and self.hedge_mode != "now":
            for i in np.nonzero(np.abs(self.oth) * 1e4 > self.fee + self.endgame_margin)[0]:
                if self.k[i] >= 1e8 or i in self.own_pending:
                    continue
                D = abs(self.oth[i]) * 1e4
                nstar = math.floor(self.k[i] * (D - self.fee[i] - self.endgame_margin) / 1e4 - 0.5)
                if nstar < 1:
                    continue
                side = -1.0 if self.oth[i] > 0 else 1.0          # pushed up -> sell, pushed down -> buy
                cap = self.ses_long[i] if side > 0 else self.ses_short[i]
                room = cap - side * tgt[i]
                q = min(nstar, math.floor(max(0.0, room)))
                for gi, w in self.p_groups[i]:
                    gr = self.groups[gi]
                    Gv = sum(ww * tgt[jj] for jj, ww in gr["m"])
                    groom = (0.95 * min(gr["ses"], gr["mr"]) - side * np.sign(w) * Gv) / abs(w)
                    q = min(q, math.floor(max(0.0, groom)))
                if q >= 1:
                    add(i, side * q)
        # 4. groups: bring every group inside its next-checkpoint limit
        for gr in self.groups:
            lim = gr["ses"] if closing else gr["int"]
            lim = min(lim, gr["mr"])
            for _ in range(4):
                Gv = sum(w * tgt[i] for i, w in gr["m"])
                if abs(Gv) <= 0.95 * lim:
                    break
                cand = [(abs(w * tgt[i]), i, w) for i, w in gr["m"] if w * tgt[i] * Gv > 0]
                if not cand:
                    break
                _, i, w = max(cand)
                need = math.ceil((abs(Gv) - 0.95 * lim) / abs(w))
                q = min(need, abs(tgt[i]))
                if q < 1:
                    break
                add(i, -q if tgt[i] > 0 else q)
        if self.hy_route and not closing and self._bc < 2 and self.hy_customer_hedges:
            self._hy_routes_apply(market,Q,trades,F,screen,capL,capS)
        out = []
        for i, signed in trades.items():
            qty = round_lot(abs(signed), self.lot[i])
            if qty > 0:
                side = "BUY" if signed > 0 else "SELL"
                lim = self._limit(i, side, qty, screen, signed)
                out.append((self.P[i], side, float(qty)) if lim is None else (self.P[i], side, float(qty), lim))
                self.own_pending.add(i)
                self._own_move(i, signed)
                self._expect(i, side, qty, screen, signed)
        return out

    def _own_move(self, i, signed):
        # An order intent has no confirmed impact. Book impact from on_fill instead.
        return

    def _slip_cost(self):
        return min(max(self.slip, 0.0), self.crowd_cap) if self.crowd_aware else 0.0

    def _expect(self, i, side, qty, screen, signed):
        """Remember the average price we expect for a pure signal order (for the shortfall estimate)."""
        if not self.crowd_aware or abs(self.band_q.get(i, 0.0) - signed) > 1e-9 or self.k[i] >= 1e8:
            return
        if not np.isfinite(screen[i]):
            return
        avg = impact_fill_price(float(screen[i]), side, float(qty), float(self.k[i]), float(self.lot[i]))
        self.band_expect[self.P[i]] = (side, float(avg))

    def _limit(self, i, side, qty, screen, signed):
        """Limit price for a pure signal trade (None for anything else: caps, glide, closing must always fill)."""
        if abs(self.band_q.get(i, 0.0) - signed) > 1e-9:
            return None
        if self.lim_margin is not None:
            lp = self._lim_px.get(i)
            return None if lp is None or not np.isfinite(lp) else float(lp)
        if self.lim_tol is None or not np.isfinite(screen[i]):
            return None
        if self.k[i] >= 1e8:
            return None
        avg = impact_fill_price(float(screen[i]), side, float(qty), float(self.k[i]), float(self.lot[i]))
        return float(avg * (1.0 + (1 if side == "BUY" else -1) * self.lim_tol / 1e4))

    def _register_signals(self, orders, F, sig):
        """All new RFQs of a call in ONE linear-algebra step: sum_k M_k beta_.k = W (sum_k (M_k / v_k) w_k), with
        w_k = W_k * sigma_ind^2 and v_k = W_k . w_k (the same algebra as _add_signal, one RFQ at a time)."""
        ii, mm, ss, aa_l = [], [], [], []
        for o in orders:
            oid = o["order_id"]
            if oid in self.alpha_seen:
                continue
            self.alpha_seen.add(oid)
            i = self.idx.get(o["product_id"])
            aa = 2.0 * self._x(o.get("customer_id", "")) - 1.0
            aa *= self.w_inf if aa > self.neu_band else (1.0 if aa < -self.neu_band else self.w_neu)
            if i is not None and abs(aa) > 0.005 and np.isfinite(F[i]):
                s = 1.0 if o["side"] == "BUY" else -1.0
                ii.append(i)
                mm.append(aa * s * sig[i] / 1e4 * H_TICKS * AS_C)
                ss.append(s)
                aa_l.append(aa)
        if not ii:
            return
        ii = np.asarray(ii, dtype=int)
        mm = np.asarray(mm, dtype=float)
        n = len(self.P)
        V = None
        if self.alpha_spill and self.cache_w is not None:
            Wk = self.cache_w[ii]
            WS = Wk * (self.sig_ind ** 2)
            vi = np.einsum("ij,ij->i", Wk, WS)
            coef = np.where(vi > 0, mm / np.where(vi > 0, vi, 1.0), 0.0)
            vec = self.cache_w @ (coef @ WS)
            if self.path_cond:
                V = (coef[:, None] * WS) @ self.cache_w.T
        else:
            vec = np.zeros(n)
            np.add.at(vec, ii, mm)
            if self.path_cond:
                V = np.zeros((len(ii), n))
                V[np.arange(len(ii)), ii] = mm
        now = self.sim_now if self.tick_clock else time.time()
        self._push_signal(now, vec)
        if self.path_cond and V is not None:
            sd = np.asarray(ss, dtype=float)
            xx = np.clip(0.5 + 0.5 * np.asarray(aa_l, dtype=float), 0.01, 0.99)
            lf0 = np.log(np.asarray(F, dtype=float)[ii])
            sgi = np.asarray(sig, dtype=float)[ii] / 1e4
            self.pc.setdefault((now, now + H_TICKS * self.tick_s), []).append((V, ii, sd, xx, lf0, sgi))

    def on_market(self, market, portfolio=None, exchange=None):
        """early_signal: trade the fresh RFQ signal here. The runner calls on_market() first on every new market,
        before quote(); hedge() waits for the match's fills. The exchange serves messages in arrival order, so these
        trades land before any dealer that trades the signal from hedge(). Positions passed here may not yet include
        the last match's fills; the band is level-based, so hedge() later only tops up or trims."""
        try:
            if not (self.early_signal and exchange is not None and self.alpha and self.alpha_mode == "band"):
                return None
            if not self.ready:
                self._setup(market)
            orders = market.get("active_orders") or []
            if not orders or market.get("closing"):
                return None
            if self.market_once and self._om_iv == market.get("interval_id"):
                return None
            F, V, b, sig, screen = self._fair(market)
            self._interval_tick(market, F)
            self._register_signals(orders, F, sig)
            Q = self._positions(portfolio)
            t, left = self._phase(market)
            if self.early_fill_adjust and portfolio is not None and int(portfolio.get("interval_id", t)) < t and self.exp_fill_all[0] == t - 1 and self.exp_fill_all[1] is not None:
                Q = Q + self.exp_fill_all[1]
            capL = np.minimum(self.int_long, self.mr)
            capS = np.minimum(self.int_short, self.mr)
            tgt = Q.copy()
            trades = {}

            def add(i, signed):
                signed = round_lot(abs(signed), self.lot[i]) * (1 if signed > 0 else -1)
                if signed:
                    trades[i] = trades.get(i, 0.0) + signed
                    tgt[i] += signed

            self.band_q, self._lim_px, self.band_expect = {}, {}, {}
            self._bc = int(breach_count(portfolio or {}))
            if self.gov and self._bc >= 4:
                return None
            self._band(market, F, screen, tgt, capL, capS, left, add)
            batch = []
            for i, q in trades.items():
                qty = float(round_lot(abs(q), self.lot[i]))
                if qty > 0:
                    side = "BUY" if q > 0 else "SELL"
                    item = {"product_id": self.P[i], "side": side, "quantity": qty}
                    lim = self._limit(i, side, qty, screen, q)
                    if lim is not None:
                        item["limit_price"] = lim
                    batch.append(item)
                    self.own_pending.add(i)
                    self._own_move(i, q)
                    self._expect(i, side, qty, screen, q)
            if batch:
                # ONE batched action (one exchange message, one impact update). Separate exchange.buy() calls would
                # publish an impact update per trade, each a fresh cue for every rival, and risk the 200-action cap.
                self._om_iv = market.get("interval_id")
                return [{"type": "trades", "trades": batch}]
        except Exception:
            if self.strict:
                raise
        return None

    def _band(self, market, F, screen, tgt, capL, capS, left, add):
        """Unified/band signal trades on the total position (alpha_mode "unified" or "band")."""
        ucap = self.u_cap
        if self.gov:                                       # breach governor: halve, then stop, signal trading
            if self._bc >= 4:
                return
            if self._bc >= 2:
                ucap *= 0.5
        mu_arr = self._mu_remaining() * 1e4
        skew = self._hy_inventory(tgt,mu_arr,capL,capS,market) if self.hy_ric else np.zeros_like(mu_arr)
        pvk = market.get("price_version")
        endgame = left <= self.alpha_glide
        bf = self.band_fade_cap > 0.0
        ascale = 1.0
        if self.adapt_tol > 0.0 and self._pnl < 0.0:            # v5 adapt: shrink while losing
            ascale = max(self.adapt_min, 1.0 + self._pnl / self.adapt_tol)
        if bf:                                             # total edge vs the impact-free fair, displacement capped
            with np.errstate(divide="ignore", invalid="ignore"):
                disp = np.log(screen / F) * 1e4
            disp = np.clip(np.where(np.isfinite(disp), disp, 0.0), -self.band_fade_cap, self.band_fade_cap)
            if self.band_fade_rho:
                rho = 1.0 - 0.5 ** (H_TICKS * self.tick_s / np.maximum(self.hl, 0.1))
                disp = np.where(mu_arr * disp > 0, disp, rho * disp)
            e_arr = mu_arr - disp - skew
            if self.keep_exit:                             # v5 keep level: only the decaying share of any displacement
                rho_k = 1.0 - 0.5 ** (H_TICKS * self.tick_s / np.maximum(self.hl, 0.1))
                with np.errstate(divide="ignore", invalid="ignore"):
                    dk = np.log(screen / F) * 1e4
                dk = np.where(np.isfinite(dk), dk, 0.0)
                e_keep = mu_arr - rho_k * np.clip(dk, -self.band_fade_cap, 50.0) - skew
                if self.band_skew_bps:
                    e_keep = e_keep - self.band_skew_bps * np.asarray(tgt, float) / np.maximum(self.ses_long, 1.0)
                keep = (np.abs(e_keep) + self.fee) * self.k / 1e4 / 2.0
                pos_now = np.asarray(tgt, float)
                over = np.nonzero((pos_now * e_keep > 0) & (np.abs(pos_now) > keep + max(1.0, self.alpha_hyst)) & (self.k < 1e8))[0]
                for i in over.tolist():
                    tr = -np.sign(pos_now[i]) * min(3.0, math.floor(abs(pos_now[i]) - keep[i]))
                    if tr and not (tr * ((self.oth[i] + self.imp[i]) if self.oit else self.imp[i]) > 1e-4):
                        before=float(tgt[i]); add(i,tr); actual=float(tgt[i])-before
                        if self.hy_exit and actual:
                            px=impact_fill_price(float(screen[i]),"BUY" if actual>0 else "SELL",abs(actual),float(self.k[i]),float(self.lot[i]))
                            self.band_q[i]=self.band_q.get(i,0.)+actual
                            self._lim_px[i]=px*math.exp(math.copysign(1.,actual)*2e-4)
                            self.hy_exit_attempts+=1
            if self.band_skew_bps:
                e_arr = e_arr - self.band_skew_bps * np.asarray(tgt, float) / np.maximum(self.ses_long, 1.0)
            cand = np.nonzero(np.abs(e_arr) > self.fee + 0.5)[0].tolist()
            el = e_arr.tolist()
        else:
            cand = np.nonzero(np.abs(mu_arr) > self.fee + 0.5)[0].tolist()
        if not cand:
            return
        # per-product scalars as Python floats (numpy scalar ops cost ~10x more in this loop)
        mu, kk, fee, mr = mu_arr.tolist(), self.k.tolist(), self.fee.tolist(), self.mr.tolist()
        scr, Fl = screen.tolist(), F.tolist()
        capLl, capSl = capL.tolist(), capS.tolist()
        sesL, sesS = self.ses_long.tolist(), self.ses_short.tolist()
        slip = self._slip_cost()
        rt = self.u_size == "rt"
        ef = None
        if self.alpha_mode == "band" and self.internalize and self.exp_fill[0] == market.get("interval_id") \
                and self.exp_fill[1] is not None:
            ef = self.exp_fill[1]
        gv = None                                          # group exposures G.tgt, kept current as trades are added
        for i in cand:
            if kk[i] >= 1e8 or kk[i] < self.alpha_min_k or self.u_last.get(i) == pvk:
                continue
            si, fi = scr[i], Fl[i]
            if bf:
                m = el[i] * ascale
                side = 1.0 if m > 0 else -1.0
                prem = 0.0                                 # the displacement is already in m
            else:
                m = mu[i]
                side = 1.0 if m > 0 else -1.0
                prem = 0.0
                if si == si and fi > 0:                    # screen finite (not NaN) and fair positive
                    prem = min(max(side * math.log(si / fi) * 1e4, -5.0), 50.0)
            if rt:
                nlot = math.floor((kk[i] * (abs(m) - 2 * fee[i] - prem - slip) / 1e4 - 1.0) / 2.0)
            else:
                nlot = math.floor(kk[i] * (abs(m) - fee[i] - prem - slip) / 1e4)
            if nlot < 1:
                continue
            ti = float(tgt[i])
            if self.alpha_mode == "band":              # move the total position up to the level only
                pos_eff = ti
                if ef is not None:
                    pos_eff += self.int_w * ef[i]
                nlot = math.floor(nlot - side * pos_eff)
                if nlot < max(1.0, self.alpha_hyst):
                    continue
            cap_side = capLl[i] if side > 0 else capSl[i]
            lim = ucap * min(cap_side, mr[i])
            if endgame:
                lim = min(lim, sesL[i] if side > 0 else sesS[i])
            room = lim - side * ti
            q = min(nlot, math.floor(max(0.0, room)))
            pg = self.p_groups[i]
            if pg and q >= 1:
                if gv is None:
                    gv = (self.Gm @ tgt).tolist()
                for gi, w in pg:
                    if q < 1:
                        break
                    gr = self.groups[gi]
                    glim = ucap * min(gr["ses"] if endgame else gr["int"], gr["mr"])
                    Gv = gv[gi]
                    sg = 1.0 if w * side > 0 else (-1.0 if w * side < 0 else 0.0)
                    if (Gv + w * side * q) * sg > glim:
                        q = math.floor(max(0.0, (glim - Gv * sg) / abs(w)))
            if q >= 1:
                before = float(tgt[i])
                add(i, side * q)
                if gv is not None:
                    d = float(tgt[i]) - before
                    for gi, w in pg:
                        gv[gi] += w * d
                self.band_q[i] = self.band_q.get(i, 0.0) + side * q
                if self.lim_margin is not None:
                    if bf:                                 # break-even vs F for any side: buy <= F e^(mu - fee - m)
                        self._lim_px[i] = float(F[i] * math.exp((mu[i] - side * (self.fee[i] + self.lim_margin)) / 1e4))
                    else:
                        self._lim_px[i] = float(F[i] * math.exp(side * (abs(mu[i]) - self.fee[i] - self.lim_margin) / 1e4))
                self.u_last[i] = pvk

    # ------------------------------------------------------------------ callbacks
    def on_fill(self, fill, portfolio=None, exchange=None):
        try:
            if not self.ready:
                return
            fid=fill.get("action_id") if fill.get("source")=="exchange" else fill.get("order_id")
            if fid is not None:
                fid=(fill.get("source"),fid)
                if fid in self.v11_fills:return
                self.v11_fills.add(fid)
                if len(self.v11_fills)>100000:
                    self.v11_fills={fid}
            i = self.idx.get(fill.get("product_id"))
            if i is None:
                return
            q = float(fill.get("quantity", 0.0))
            signed = q if fill.get("side") == "BUY" else -q
            if fill.get("source") == "exchange":
                if self.crowd_aware:
                    ex = self.band_expect.pop(fill.get("product_id"), None)
                    px = fill.get("price")
                    if ex is not None and px and ex[0] == fill.get("side") and ex[1] > 0:
                        sgn = 1.0 if ex[0] == "BUY" else -1.0
                        s_bps = float(np.clip(sgn * (float(px) / ex[1] - 1.0) * 1e4, -50.0, 50.0))
                        self.slip += self.crowd_alpha * (s_bps - self.slip)
                if self.k[i] < 1e8:
                    expected=signed/(self.k[i]*self.lot[i])
                    move=expected
                    before,after=fill.get("price_before"),fill.get("price_after")
                    if before and after and before>0 and after>0:
                        observed=math.log(after/before)
                        err=self.tick[i]/min(before,after)
                        if abs(observed)+err<abs(expected):
                            move=math.copysign(max(0.,abs(observed)),expected)
                    self.imp[i]+=move
                    pv=fill.get("price_version")
                    if self.prev_pv is None or pv is None or self.prev_pv<=pv:
                        self.own_dimp[i]=self.own_dimp.get(i,0.)+move
                    elif self.prev_pv==pv+1 and fill.get("interval_id")==self.cur_interval:
                        self.oth[i]-=move
                    self.v11_confirmed+=1
                return
            plan = self.plans.get(fill.get("order_id"))
            if plan is None:
                return
            kind, _, d, t0 = plan
            if kind == "hedge":
                self.hedge_q[i] = self.hedge_q.get(i, 0.0) - signed
            else:
                self.holds.append([i, signed, t0 + 4])
        except Exception:
            pass

    def on_customer_result(self, result):
        """Censored observations for the win curves (edges in bps vs our fair at the last quote):
        filled by us at w      -> competitors' best edge C > w (censored), customer limit L >= w
        filled by another at w -> C = w (exact), L >= w
        expired, we quoted d   -> L < d   (other quotes are not revealed)"""
        try:
            if not self.learn_comp:
                return
            oid = result.get("order_id")
            self.curve_dirty = True
            if not self.km_all:
                # the tested V4a behaviour, kept bit-for-bit: competitor curve from RFQs we quoted
                leg = self.legacy.get(oid)
                if leg is not None and result.get("status") == "filled":
                    f, s, cls, delta = leg
                    lst = self.comp.setdefault(cls, [])
                    if result.get("traded"):
                        lst.append((delta, False))
                    elif result.get("price") is not None and f > 0:
                        lst.append((s * (float(result["price"]) - f) / f * 1e4, True))
                    if len(lst) > 3000:
                        del lst[:1000]
            info = self.last_fair.get(oid)
            if info is None:
                return
            f, s, cls = info
            if self.price_mode == "thompson":
                meta = self.ts_meta.pop(oid, None)
                if meta is not None:
                    if oid in self.our_delta:                       # our own outcome at our edge
                        self._ts_update(meta, self.our_delta[oid], 1.0 if result.get("traded") else 0.0)
                    if result.get("status") == "filled" and not result.get("traded") and f > 0                             and result.get("price") is not None:
                        w = s * (float(result["price"]) - f) / f * 1e4  # 0.5 bps better would have won
                        self._ts_update(meta, w - 0.5, 1.0)
            if result.get("status") == "filled" and result.get("price") is not None and f > 0:
                w = s * (float(result["price"]) - f) / f * 1e4
                if self.km_all:
                    lst = self.comp.setdefault(cls, [])
                    lst.append((w, not result.get("traded")))
                    if len(lst) > 3000:
                        del lst[:1000]
                self.lim_obs.append((w, np.inf))
            elif result.get("status") == "expired" and oid in self.our_delta:
                self.lim_obs.append((-np.inf, self.our_delta[oid]))
            if len(self.lim_obs) > 4000:
                del self.lim_obs[:1000]
        except Exception:
            if self.strict:
                raise

    def _refit_curves(self, t, grid):
        """Once per interval: competitor curves per class (Kaplan-Meier) and the pooled customer-limit curve
        (Turnbull EM on a grid >= 0, shrunk to a uniform U(L_lo, L_hi) prior worth prior_obs observations)."""
        if self.curve_interval == t and not self.curve_dirty:
            return
        self.curve_interval, self.curve_dirty = t, False
        for cls in set(self.cls):
            self.curves[cls] = self._surv_comp(cls, grid)
        if self.price_mode != "auction" or len(self.lim_obs) < 30:
            self.curves["L"] = None
            return
        g = grid[grid >= 0]
        lo = np.array([o[0] for o in self.lim_obs])
        hi = np.array([o[1] for o in self.lim_obs])
        # each observation is a contiguous grid range [k_lo, k_hi): collapse identical ranges into weights
        k_lo = np.searchsorted(g, lo, side="left")
        k_hi = np.searchsorted(g, hi, side="left")
        ok = k_hi > k_lo
        pairs, counts = np.unique(np.stack([k_lo[ok], k_hi[ok]], axis=1), axis=0, return_counts=True)
        A = (np.arange(len(g))[None, :] >= pairs[:, :1]) & (np.arange(len(g))[None, :] < pairs[:, 1:])
        A = A.astype(float)
        wts = counts.astype(float)
        p0 = ((g >= self.L_lo) & (g <= self.L_hi)).astype(float)
        p0 /= p0.sum()
        p = p0.copy()
        n = wts.sum()
        for _ in range(30):
            denom = A @ p
            num = (A * p[None, :]) * (wts / np.maximum(denom, 1e-300))[:, None]
            p = (self.prior_obs * p0 + num.sum(axis=0)) / (self.prior_obs + n)
        surv_g = p[::-1].cumsum()[::-1]                    # P(L >= g_k)
        pos = np.searchsorted(g, grid, side="left")
        self.curves["L"] = np.where(grid <= 0, 1.0, np.where(pos < len(g), surv_g[np.clip(pos, 0, len(g) - 1)], 0.0))


# frozen variant: defaults = {"band_fade_cap": 50.0, "band_fade_rho": true, "unwind_guard": true, "keep_exit": true, "adapt_tol": 15000.0, "adapt_min": 0.3, "market_once": true}
_DEFAULTS = {'band_fade_cap': 50.0, 'band_fade_rho': True, 'unwind_guard': True, 'keep_exit': True, 'adapt_tol': 15000.0, 'adapt_min': 0.3, 'market_once': True}
_Base = Dealer


class Dealer(_Base):
    def __init__(self, **kw):
        super().__init__(**{**_DEFAULTS, **kw})


# M8V5 engine supplied by user; V8 inventory and hedge methods.
DIRECT_LEGS = {'K051': {'K033': 2.0}, 'K052': {'K014': 2.0}, 'K053': {'K027': 0.25, 'K001': 0.5, 'K051': 2.0, 'K028': 0.25}, 'K054': {'K049': 1.0, 'K030': 2.0}, 'K055': {'K012': 2.0, 'K024': 1.0, 'K045': 0.25, 'K051': 0.25}, 'K056': {'K052': 2.0, 'K027': 0.25, 'K036': 2.0, 'K032': 1.5}, 'K057': {'K028': 0.5, 'K041': 0.5, 'K051': 0.25}, 'K058': {'K050': 2.0, 'K048': 1.5, 'K024': 2.0, 'K002': 0.25, 'K054': 1.5}, 'K059': {'K021': 2.0}, 'K060': {'K033': 1.0, 'K049': 1.5}, 'K061': {'K007': 0.5}, 'K062': {'K011': 2.0, 'K048': 0.25, 'K056': 1.0, 'K034': 1.5, 'K029': 1.5}, 'K063': {'K031': 2.0, 'K037': 1.5, 'K045': 1.5}, 'K064': {'K037': 1.0, 'K005': 1.0, 'K054': 0.5, 'K043': 0.25}, 'K065': {'K063': 2.0}, 'K066': {'K049': 1.5, 'K040': 0.5, 'K020': 2.0, 'K035': 1.5, 'K032': 1.0}, 'K067': {'K057': 0.25, 'K014': 2.0, 'K027': 0.25, 'K011': 2.0, 'K018': 2.0}, 'K068': {'K017': 0.5, 'K028': 2.0, 'K061': 1.0}, 'K069': {'K057': 0.25, 'K037': 1.5}, 'K070': {'K031': 1.0, 'K032': 0.5, 'K043': 0.5, 'K020': 1.5, 'K069': 1.5}, 'K071': {'K018': 1.5, 'K027': 1.0, 'K047': 0.25, 'K049': 1.5, 'K002': 0.25}, 'K072': {'K006': 0.25, 'K025': 0.5, 'K039': 2.0, 'K062': 1.0, 'K005': 1.5}, 'K073': {'K012': 1.5}, 'K074': {'K028': 1.5, 'K039': 1.5}, 'K075': {'K049': 3.0}, 'K076': {'K030': 2.0, 'K023': 1.5, 'K016': 1.0, 'K050': 0.25, 'K008': 0.25}, 'K077': {'K023': 1.5}, 'K078': {'K028': 0.5, 'K017': 0.5, 'K001': 0.25, 'K016': 1.0}, 'K079': {'K035': 0.5, 'K033': 0.5, 'K031': 0.25, 'K029': 2.0}, 'K080': {'K003': 2.0, 'K034': 0.25, 'K020': 0.25, 'K014': 2.0, 'K012': 0.25}, 'K081': {'K052': 2.0, 'K044': 1.5, 'K012': 0.25, 'K026': 0.25, 'K040': 1.5}, 'K082': {'K043': 1.0, 'K024': 0.25}, 'K083': {'K081': 0.5, 'K073': 0.5}, 'K084': {'K027': 0.25, 'K011': 0.5}, 'K085': {'K040': 2.0, 'K027': 0.5, 'K051': 0.25, 'K066': 0.5, 'K033': 2.0}, 'K086': {'K047': 0.25, 'K013': 0.5, 'K050': 1.0, 'K042': 1.0, 'K038': 2.0}, 'K087': {'K038': 1.5, 'K023': 0.5, 'K076': 0.5, 'K007': 0.5, 'K020': 1.0}, 'K088': {'K010': 2.0, 'K031': 0.25, 'K019': 0.25}, 'K089': {'K042': 0.25, 'K051': 0.25}, 'K090': {'K026': 1.5}, 'K091': {'K088': 0.25, 'K083': 0.5}, 'K092': {'K013': 0.5}, 'K093': {'K041': 1.0, 'K057': 2.0}, 'K094': {'K078': 1.5, 'K039': 2.0, 'K062': 1.5, 'K028': 0.5}, 'K095': {'K033': 0.5, 'K006': 0.25, 'K007': 1.0, 'K005': 1.0}, 'K096': {'K047': 2.0, 'K005': 0.5, 'K024': 2.0, 'K037': 2.0, 'K043': 1.0}, 'K097': {'K008': 0.25, 'K036': 2.0, 'K012': 0.5, 'K024': 0.25}, 'K098': {'K021': 1.0, 'K031': 0.25, 'K020': 1.0}, 'K099': {'K043': 0.25, 'K007': 1.0, 'K050': 1.0, 'K026': 0.5, 'K039': 0.5}, 'K100': {'K018': 3.0}, 'K101': {'K029': 0.5, 'K027': 1.0, 'K019': 1.0}, 'K102': {'K041': 1.5, 'K087': 0.5, 'K048': 2.0, 'K012': 0.5, 'K039': 2.0}, 'K103': {'K050': 2.0, 'K010': 1.0, 'K001': 2.0, 'K078': 1.0, 'K026': 2.0}, 'K104': {'K096': 2.0, 'K012': 1.5, 'K054': 0.25, 'K018': 0.5}, 'K105': {'K069': 2.0}, 'K106': {'K044': 1.5}, 'K107': {'K013': 0.25, 'K005': 2.0}, 'K108': {'K019': 0.25, 'K061': 0.25}, 'K109': {'K002': 1.5, 'K026': 1.5, 'K090': 2.0, 'K012': 2.0, 'K062': 0.25}, 'K110': {'K032': 0.5, 'K050': 0.5, 'K048': 1.5}, 'K111': {'K004': 1.5}, 'K112': {'K083': 1.0, 'K021': 2.0, 'K024': 1.5}, 'K113': {'K015': 0.25, 'K006': 2.0, 'K037': 0.25, 'K104': 0.5, 'K036': 1.0}, 'K114': {'K038': 0.5, 'K002': 2.0, 'K027': 0.5}, 'K115': {'K012': 0.25, 'K017': 2.0, 'K032': 0.25}, 'K116': {'K051': 0.25, 'K025': 0.25}, 'K117': {'K015': 0.5, 'K025': 1.0, 'K006': 1.0}, 'K118': {'K022': 3.0}, 'K119': {'K103': 0.25, 'K037': 1.0}, 'K120': {'K018': 0.5, 'K113': 0.25, 'K010': 0.5, 'K012': 1.5, 'K088': 1.0}, 'K121': {'K032': 0.25, 'K039': 1.5, 'K001': 2.0}, 'K122': {'K008': 1.5}, 'K123': {'K023': 0.25, 'K019': 1.5, 'K022': 2.0}, 'K124': {'K041': 1.5, 'K053': 2.0, 'K033': 0.5, 'K018': 1.0}, 'K125': {'K003': 3.0}, 'K126': {'K110': 0.5, 'K047': 2.0}, 'K127': {'K045': 3.0}, 'K128': {'K011': 1.5, 'K049': 2.0, 'K045': 0.25, 'K047': 1.5}, 'K129': {'K001': 1.5, 'K006': 0.25, 'K017': 0.25, 'K038': 0.5}, 'K130': {'K023': 1.5, 'K019': 2.0}, 'K131': {'K037': 1.0, 'K032': 1.5, 'K017': 2.0}, 'K132': {'K011': 1.0, 'K015': 2.0}, 'K133': {'K047': 1.0, 'K016': 1.5}, 'K134': {'K032': 1.5, 'K020': 0.25, 'K074': 2.0, 'K042': 0.25, 'K004': 0.5}, 'K135': {'K025': 1.5, 'K005': 0.25, 'K094': 0.5}, 'K136': {'K094': 0.5}, 'K137': {'K052': 0.25, 'K046': 1.0}, 'K138': {'K025': 1.5, 'K015': 1.0, 'K102': 0.5, 'K129': 0.5}, 'K139': {'K048': 1.5, 'K019': 1.5, 'K002': 1.5, 'K055': 1.5, 'K122': 1.0}, 'K140': {'K119': 2.0, 'K030': 2.0, 'K011': 1.5, 'K103': 0.25, 'K080': 1.0}, 'K141': {'K010': 1.5, 'K111': 1.5, 'K108': 0.5, 'K033': 1.5}, 'K142': {'K007': 1.5, 'K046': 1.0, 'K047': 0.25, 'K013': 0.5}, 'K143': {'K034': 2.0}, 'K144': {'K050': 1.5, 'K027': 1.5, 'K002': 0.5, 'K010': 1.0, 'K036': 1.5}, 'K145': {'K039': 3.0}, 'K146': {'K079': 1.0, 'K046': 2.0, 'K033': 1.5, 'K065': 1.0}, 'K147': {'K030': 3.0}, 'K148': {'K005': 1.5}, 'K149': {'K011': 3.0}, 'K150': {'K040': 0.5, 'K005': 1.5}, 'K151': {'K007': 2.0, 'K002': 1.0}, 'K152': {'K033': 0.5, 'K124': 1.0, 'K015': 2.0}, 'K153': {'K019': 1.0, 'K004': 2.0, 'K039': 0.25, 'K021': 0.25}, 'K154': {'K014': 0.25, 'K024': 0.25}, 'K155': {'K035': 0.5, 'K118': 0.5, 'K029': 0.25, 'K039': 1.5, 'K016': 0.25}, 'K156': {'K093': 3.0}, 'K157': {'K047': 2.0}, 'K158': {'K147': 0.5}, 'K159': {'K021': 1.5, 'K005': 0.5, 'K023': 0.5, 'K111': 0.5}, 'K160': {'K009': 2.0, 'K029': 2.0, 'K043': 1.0, 'K027': 2.0}, 'K161': {'K004': 2.0, 'K027': 1.0, 'K011': 0.5, 'K035': 0.5}, 'K162': {'K017': 0.25, 'K042': 1.5, 'K013': 0.5, 'K005': 0.25, 'K009': 0.5}, 'K163': {'K061': 1.5, 'K021': 1.5}, 'K164': {'K101': 1.0, 'K027': 0.25, 'K002': 0.25, 'K018': 1.0, 'K025': 0.5}, 'K165': {'K013': 1.5, 'K019': 0.5}, 'K166': {'K064': 0.5, 'K018': 1.0}, 'K167': {'K012': 0.5, 'K037': 0.5, 'K003': 2.0, 'K038': 1.0, 'K009': 1.5}, 'K168': {'K120': 2.0, 'K024': 0.5, 'K109': 0.5}, 'K169': {'K050': 3.0}, 'K170': {'K026': 0.25, 'K030': 1.5, 'K027': 1.0, 'K041': 1.0}, 'K171': {'K025': 1.0, 'K030': 1.0, 'K047': 0.25}, 'K172': {'K037': 2.0}, 'K173': {'K156': 2.0, 'K020': 0.5, 'K041': 1.5, 'K142': 0.25, 'K002': 0.25}, 'K174': {'K035': 1.0, 'K032': 0.5, 'K001': 1.5, 'K118': 2.0, 'K027': 2.0}, 'K175': {'K017': 2.0, 'K022': 2.0, 'K163': 0.25}, 'K176': {'K049': 3.0}, 'K177': {'K030': 0.25, 'K003': 0.25, 'K046': 1.5, 'K047': 0.25}, 'K178': {'K048': 1.5}, 'K179': {'K022': 0.25, 'K044': 0.5, 'K001': 0.25}, 'K180': {'K031': 3.0}, 'K181': {'K017': 0.5, 'K030': 1.0}, 'K182': {'K023': 1.5, 'K037': 2.0}, 'K183': {'K001': 1.5, 'K032': 0.5, 'K049': 0.5}, 'K184': {'K129': 1.5, 'K026': 0.5, 'K003': 0.25, 'K045': 0.25}, 'K185': {'K045': 2.0}, 'K186': {'K007': 1.5, 'K014': 1.0}, 'K187': {'K024': 1.5}, 'K188': {'K156': 1.0, 'K039': 1.5, 'K051': 1.5, 'K023': 0.5}, 'K189': {'K021': 2.0, 'K151': 1.5}, 'K190': {'K048': 2.0, 'K070': 0.5, 'K156': 0.25, 'K012': 0.5}, 'K191': {'K077': 1.5, 'K020': 0.5, 'K102': 0.25}, 'K192': {'K085': 1.0, 'K043': 2.0}, 'K193': {'K110': 2.0, 'K040': 2.0, 'K035': 0.25, 'K001': 0.5}, 'K194': {'K044': 3.0}, 'K195': {'K016': 0.25, 'K018': 1.5}, 'K196': {'K015': 0.25, 'K066': 0.5, 'K043': 2.0, 'K042': 0.25, 'K003': 1.5}, 'K197': {'K005': 2.0, 'K015': 0.5, 'K021': 0.25, 'K017': 1.5}, 'K198': {'K076': 2.0, 'K012': 0.25, 'K015': 0.25, 'K037': 0.25, 'K048': 0.5}, 'K199': {'K036': 0.25, 'K045': 0.25}, 'K200': {'K072': 0.5}, 'K201': {'K046': 0.5}, 'K202': {'K049': 1.5, 'K004': 0.25, 'K035': 0.25, 'K136': 0.5}, 'K203': {'K050': 2.0, 'K011': 2.0, 'K035': 0.5, 'K051': 0.25}, 'K204': {'K009': 2.0, 'K102': 0.25, 'K020': 1.5, 'K043': 0.25, 'K039': 1.5}, 'K205': {'K005': 0.25, 'K007': 2.0, 'K118': 0.5, 'K013': 2.0, 'K046': 0.25}, 'K206': {'K049': 2.0, 'K202': 1.0, 'K015': 2.0}, 'K207': {'K028': 0.25, 'K045': 1.0, 'K174': 1.0, 'K027': 0.25, 'K020': 0.5}, 'K208': {'K161': 2.0}, 'K209': {'K019': 1.5, 'K006': 1.5, 'K190': 1.5}, 'K210': {'K003': 0.5}, 'K211': {'K145': 1.0, 'K037': 1.0, 'K022': 0.25}, 'K212': {'K017': 1.0, 'K019': 1.0, 'K038': 1.0, 'K010': 0.25}, 'K213': {'K047': 1.5, 'K028': 0.25, 'K022': 0.5, 'K039': 1.5}, 'K214': {'K020': 0.5, 'K013': 0.25, 'K129': 0.5, 'K014': 2.0, 'K048': 1.0}, 'K215': {'K032': 1.5}, 'K216': {'K012': 1.5, 'K003': 1.5}, 'K217': {'K063': 1.5}, 'K218': {'K007': 1.0, 'K009': 2.0}, 'K219': {'K044': 1.0, 'K101': 1.0}, 'K220': {'K049': 0.25, 'K047': 2.0}, 'K221': {'K052': 0.5}, 'K222': {'K040': 1.0, 'K036': 0.5, 'K016': 0.25, 'K007': 1.5}, 'K223': {'K046': 3.0}, 'K224': {'K221': 2.0, 'K022': 1.0, 'K025': 1.0, 'K039': 0.5, 'K013': 1.0}, 'K225': {'K017': 2.0, 'K042': 0.25, 'K033': 1.0, 'K024': 0.25}, 'K226': {'K021': 0.5, 'K026': 0.25}, 'K227': {'K011': 2.0, 'K035': 0.5}, 'K228': {'K021': 2.0, 'K175': 2.0}, 'K229': {'K033': 1.0, 'K018': 0.5, 'K030': 0.5, 'K046': 0.25, 'K138': 2.0}, 'K230': {'K038': 2.0, 'K071': 0.5}, 'K231': {'K014': 1.0, 'K044': 0.5, 'K028': 1.5, 'K055': 1.5}, 'K232': {'K005': 0.5, 'K019': 0.5, 'K227': 2.0, 'K012': 2.0, 'K027': 1.5}, 'K233': {'K012': 0.5, 'K037': 0.25, 'K017': 1.5, 'K095': 0.5, 'K129': 1.0}, 'K234': {'K015': 1.0, 'K030': 0.5}, 'K235': {'K007': 1.5, 'K200': 0.5, 'K049': 0.25, 'K162': 1.0, 'K024': 1.5}, 'K236': {'K014': 2.0, 'K008': 0.25, 'K047': 0.25}, 'K237': {'K114': 1.5, 'K035': 2.0, 'K045': 1.0}, 'K238': {'K007': 2.0}, 'K239': {'K026': 0.5, 'K031': 2.0, 'K008': 0.25, 'K045': 2.0, 'K037': 2.0}, 'K240': {'K175': 2.0, 'K084': 1.5, 'K094': 2.0}, 'K241': {'K001': 0.5, 'K008': 1.0, 'K016': 0.5, 'K044': 2.0}, 'K242': {'K034': 0.25, 'K119': 1.0, 'K038': 2.0}, 'K243': {'K206': 2.0, 'K044': 1.5}, 'K244': {'K038': 0.5, 'K039': 1.5}, 'K245': {'K041': 1.5}, 'K246': {'K029': 0.5, 'K045': 1.5, 'K007': 1.5, 'K005': 2.0, 'K071': 1.0}, 'K247': {'K040': 1.5, 'K003': 2.0}, 'K248': {'K036': 1.0, 'K009': 2.0, 'K084': 0.25}, 'K249': {'K034': 0.5, 'K030': 1.5, 'K040': 2.0, 'K133': 2.0}, 'K250': {'K048': 2.0}, 'K251': {'K029': 3.0}, 'K252': {'K036': 1.5, 'K024': 1.5, 'K039': 0.5}, 'K253': {'K136': 1.5}, 'K254': {'K038': 3.0}, 'K255': {'K049': 1.5}, 'K256': {'K033': 0.5}, 'K257': {'K039': 1.5, 'K011': 0.25, 'K012': 0.25}, 'K258': {'K008': 0.5, 'K032': 1.0, 'K042': 1.5}, 'K259': {'K006': 2.0, 'K005': 0.25, 'K099': 0.25, 'K105': 1.0, 'K023': 0.25}, 'K260': {'K109': 0.25, 'K039': 1.5}, 'K261': {'K023': 0.25, 'K005': 0.25, 'K013': 0.5, 'K046': 0.25, 'K079': 2.0}, 'K262': {'K050': 1.5, 'K016': 1.5, 'K030': 1.0, 'K004': 1.0, 'K005': 0.5}, 'K263': {'K047': 0.5}, 'K264': {'K017': 3.0}, 'K265': {'K001': 0.5}, 'K266': {'K072': 0.5, 'K151': 0.5, 'K219': 1.0}, 'K267': {'K030': 0.25, 'K013': 0.5, 'K229': 0.5, 'K035': 1.5, 'K191': 1.5}, 'K268': {'K046': 1.0, 'K266': 1.0, 'K228': 0.5}, 'K269': {'K175': 0.5}, 'K270': {'K020': 1.5, 'K032': 1.5}, 'K271': {'K076': 1.0, 'K013': 1.0, 'K040': 1.5, 'K021': 1.0, 'K042': 1.0}, 'K272': {'K025': 0.25, 'K005': 0.25, 'K019': 0.25, 'K004': 1.0}, 'K273': {'K006': 1.5}, 'K274': {'K036': 1.5, 'K032': 0.5}, 'K275': {'K049': 0.5, 'K023': 0.5, 'K027': 0.5, 'K042': 1.0}, 'K276': {'K006': 2.0}, 'K277': {'K024': 2.0, 'K041': 0.25, 'K003': 1.5, 'K005': 2.0}, 'K278': {'K010': 2.0}, 'K279': {'K033': 0.25, 'K032': 0.25, 'K010': 0.25, 'K023': 0.25}, 'K280': {'K028': 2.0, 'K014': 2.0}, 'K281': {'K022': 2.0}, 'K282': {'K006': 1.0, 'K108': 1.5, 'K014': 2.0}, 'K283': {'K022': 2.0, 'K146': 2.0, 'K040': 2.0}, 'K284': {'K034': 1.0, 'K173': 1.5, 'K030': 0.5, 'K027': 1.5}, 'K285': {'K039': 1.0, 'K281': 0.5, 'K007': 1.5, 'K085': 2.0}, 'K286': {'K015': 2.0, 'K034': 2.0}, 'K287': {'K049': 0.5, 'K048': 2.0, 'K038': 0.25}, 'K288': {'K001': 0.25, 'K002': 0.25, 'K022': 2.0, 'K047': 0.25}, 'K289': {'K035': 0.5, 'K036': 0.5, 'K014': 1.5}, 'K290': {'K017': 2.0, 'K207': 0.5, 'K009': 1.5}, 'K291': {'K033': 0.5, 'K022': 0.5, 'K006': 1.0}, 'K292': {'K034': 2.0}, 'K293': {'K012': 0.5, 'K015': 2.0, 'K044': 2.0, 'K009': 0.25}, 'K294': {'K027': 3.0}, 'K295': {'K007': 1.0, 'K032': 0.25, 'K020': 0.5}, 'K296': {'K289': 1.5, 'K037': 0.5, 'K019': 2.0, 'K030': 0.25}, 'K297': {'K151': 2.0}, 'K298': {'K015': 0.25, 'K268': 0.5, 'K033': 1.5, 'K002': 1.5, 'K001': 0.5}, 'K299': {'K012': 1.0, 'K017': 2.0, 'K039': 0.5}, 'K300': {'K043': 2.0}}
V11_SHADOW = 3.0
HY_RIC, HY_ROUTE, HY_EXIT = (True, True, True)
_M8 = Dealer
class Dealer(_M8):
    @staticmethod
    def _riccati_path(x0, forecast, diag, rho, persistence, horizon):
        # Exact affine finite-horizon LQ recursion for the diagonal-product approximation.
        # State y=(normalized inventory, own future transient impact stock).
        # y_next=A*y+B*u, A=diag(1,persistence), B=(1,1), u=normalized trade.
        # Stage loss = .5*diag*x_next^2 - alpha*x_next + .5*qz*z_next^2 + .5*R*u^2.
        # Existing market premium is handled separately by the unchanged follow/fade forecast.
        # No causal estimate of own past impact is assumed: start z=0.
        forecast=forecast[:max(1,int(horizon))];H,n=forecast.shape
        P=np.zeros((n,2,2));p=np.zeros((n,2));K=np.zeros((H,n,2));k=np.zeros((H,n))
        a=np.column_stack((np.ones(n),persistence))
        Q=np.zeros_like(P);Q[:,0,0]=diag;Q[:,1,1]=rho*(1.-persistence**2)
        R=rho+1.5
        for t in range(H-1,-1,-1):
            M=P+Q;v=p.copy();v[:,0]-=forecast[t]
            g=M.sum(axis=1)*a;den=np.maximum(R+M.sum(axis=(1,2)),1e-9)
            b=v.sum(axis=1);K[t]=g/den[:,None];k[t]=b/den
            P=M*a[:,:,None]*a[:,None,:]-g[:,:,None]*g[:,None,:]/den[:,None,None]
            p=v*a-g*k[t,:,None]
        state=np.column_stack((x0,np.zeros(n)));path=np.empty((H,n))
        for t in range(H):
            u=-(K[t]*state).sum(axis=1)-k[t]
            state=state*a+u[:,None];path[t]=state[:,0]
        return path, P[:,0,0]

    def __init__(self,**kw):
        super().__init__(**kw)
        self.hy_ric=HY_RIC;self.hy_route=HY_ROUTE;self.hy_exit=False
        self.hy_iv=None;self.hy_target=None;self.hy_routes=[]
        self.hy_route_attempts=0;self.hy_route_savings=0.;self.hy_exit_attempts=0
        self.v11_fills=set();self.v11_floor={};self.v11_confirmed=0

    def _setup(self,market):
        super()._setup(market)
        p=market['products'];self.hy_mult=np.array([float(p[x].get('multiplier',1.)) for x in self.P]);self.hy_fixed=np.array([float(p[x].get('fee_per_unit',0.)) for x in self.P]);self.hy_E=self.X*self.hy_mult[:,None]
        # Exact recursively expanded public settlement coefficients (avoid rounded XF constants).
        expanded={b:np.eye(len(self.ind))[i] for i,b in enumerate(self.ind)}
        def expand(p):
            if p not in expanded:expanded[p]=sum((w*expand(z) for z,w in DIRECT_LEGS[p].items()),np.zeros(len(self.ind)))
            return expanded[p]
        self.hy_E=np.array([expand(x) for x in self.P])*self.hy_mult[:,None]
        self.hy_routes=[[] for x in self.P];groups={}
        if not self.hy_route:return
        for j,row in enumerate(self.hy_E):
            a=float(np.max(abs(row)))
            if a>0:groups.setdefault(tuple(np.round(row/a,11)),[]).append((j,a))
        for gg in groups.values():
            for j,a in gg:
                for z,b in gg:
                    if j!=z and np.allclose(self.hy_E[j],a/b*self.hy_E[z],rtol=1e-9,atol=1e-9):self.hy_routes[j].append(((z,a/b),))
        for j,x in enumerate(self.P):
            candidates=[];nz=np.flatnonzero(abs(self.hy_E[j])>1e-10)
            if 1<len(nz)<=4:candidates.append(tuple((int(self.ind_idx[b]),float(self.hy_E[j,b]/self.hy_E[self.ind_idx[b],b])) for b in nz))
            if x in DIRECT_LEGS and all(z in self.idx for z in DIRECT_LEGS[x]):candidates.append(tuple((self.idx[z],float(w*self.hy_mult[j]/self.hy_mult[self.idx[z]])) for z,w in DIRECT_LEGS[x].items()))
            for r in candidates:
                if 1<len(r)<=4 and r not in self.hy_routes[j] and np.allclose(sum((w*self.hy_E[z] for z,w in r)),self.hy_E[j],rtol=1e-9,atol=1e-9):self.hy_routes[j].append(r)

    def _hy_inventory(self,pos,mu,capL,capS,market):
        # Four-stage affine Riccati planner on normalized inventory. Soft excess-inventory penalty only.
        cap=np.maximum(np.minimum(capL,capS),1.)
        if self.hy_iv!=market.get('interval_id'):
            persistence=np.clip(np.exp(-LN2*5./np.maximum(self.hl,.1)),.01,.999)
            forecast=np.array([.4,.3,.2,.1])[:,None]*mu[None,:]
            risk=8.*np.clip(self.cache[3]/30.,.7,2.)
            rho=2.+np.clip(cap/np.maximum(self.k,1.)*1e4*.15,0.,12.)
            path,_=self._riccati_path(np.clip(pos/cap,-1.5,1.5),forecast,risk,rho,persistence,4)
            self.hy_target=np.clip(path[0],-1.,1.)*cap;self.hy_iv=market.get('interval_id')
        excess=np.maximum(0.,abs(pos)-np.maximum(0.,np.sign(pos)*self.hy_target))
        return np.sign(pos)*np.minimum(.75,1.*excess/cap)

    def _hy_routes_apply(self,market,Q,trades,F,screen,capL,capS):
        # Only optional risk-reducing hedges, not pure signal trades or mandatory liquidation.
        # Check all independent partial-fill subsets together with live quote reservations.
        if not trades or not self.hy_routes:return
        qlo=np.zeros(len(Q));qhi=qlo.copy();iid=market.get('interval_id')
        for oid in self.q_sent:
            plan=self.plans.get(oid)
            if plan is not None and plan[3]==iid:
                i,d=plan[1:3];qlo[i]+=min(0.,d);qhi[i]+=max(0.,d)
        def safe(plan):
            mn=qlo.copy();pl=qhi.copy()
            for i,d in plan.items():mn[i]+=min(0.,d);pl[i]+=max(0.,d)
            lo=Q+mn;hi=Q+pl
            if np.any(lo<-capS-1e-8) or np.any(hi>capL+1e-8):return False
            for gr in self.groups:
                if gr['gross']:z=sum(abs(w)*max(abs(lo[i]),abs(hi[i])) for i,w in gr['m'])
                else:z=max(abs(sum(w*(hi[i] if w>=0 else lo[i]) for i,w in gr['m'])),abs(sum(w*(lo[i] if w>=0 else hi[i]) for i,w in gr['m'])))
                if z>min(gr['int'],gr['mr'])+1e-8:return False
            return True
        if not safe(trades):return
        E=self.hy_E*F[self.ind_idx][None,:]*self.sig_ind[None,:]; exposure=Q@E;base=float(exposure@exposure)
        def cost(i,d):
            sign=math.copysign(1.,d);px=impact_fill_price(max(self.tick[i]*.5,screen[i]+sign*self.tick[i]*.5),'BUY' if d>0 else 'SELL',abs(d),self.k[i],self.lot[i]);return abs(d)*(sign*(px-F[i])*self.hy_mult[i]+px*self.hy_mult[i]*self.fee[i]/1e4+self.hy_fixed[i]),px
        done=0
        for j,d in list(trades.items()):
            if done>=2:break
            qh=getattr(self,"hy_customer_hedges",{}).get(j,0.)
            if qh*d<=0 or abs(d)>abs(qh)+1e-8:continue
            if not self.hy_routes[j] or Q[j]*d>=0 or abs(Q[j])<abs(d) or abs(self.band_q.get(j,0.))>1e-9:continue
            if Q[j]+qlo[j]<-self.ses_short[j] or Q[j]+qhi[j]>self.ses_long[j]:continue
            dest=d*E[j]
            if (exposure+dest)@(exposure+dest)>=base-1e-8:continue
            c0,_=cost(j,d);best=None
            for route in self.hy_routes[j]:
                candidate=dict(trades);candidate.pop(j);delta=[];total=0.;legs=[]
                for z,w in route:
                    raw=d*w;amt=round(raw/self.lot[z])*self.lot[z]
                    if z in trades or abs(amt-raw)>1e-8 or abs(amt)<self.lot[z] or self.k[z]>=1e8 or not np.isfinite(screen[z]):break
                    if Q[z]+qlo[z]+min(amt,0.)<-self.ses_short[z] or Q[z]+qhi[z]+max(amt,0.)>self.ses_long[z]:break
                    c,px=cost(z,amt);total+=c+abs(amt)*F[z]*self.hy_mult[z]*1e-4;candidate[z]=amt;delta.append(amt*E[z]);legs.append((z,amt,px))
                if len(legs)!=len(route):continue
                subsets=[np.zeros_like(exposure)]
                for x in delta:subsets += [v+x for v in subsets]
                if any((exposure+x)@(exposure+x)>base+1e-8 for x in subsets):continue
                saving=c0-total
                if saving<=max(.01,abs(d)*F[j]*self.hy_mult[j]*.5e-4) or not safe(candidate):continue
                if best is None or saving>best[0]:best=(saving,candidate,legs)
            if best:
                saving,candidate,legs=best;trades.clear();trades.update(candidate)
                for z,amt,px in legs:
                    self.band_q[z]=amt;self._lim_px[z]=px+math.copysign(.5*saving/(len(legs)*abs(amt)*self.hy_mult[z]),amt)
                self.hy_route_attempts+=1;self.hy_route_savings+=saving;done+=1
                exposure=exposure+dest;base=float(exposure@exposure)


# ---- JSV109 layer: V11 configuration knobs + defaults + message-rate guard ----
_J109_DEFAULTS = {'v11_shadow': 3.0, 'hy_ric': True, 'hy_route': True, 'lam_count': 5.0,
             'cvb_lo_bps': 6.0, 'cvb_hi_bps': 12.0, 'cvb_ramp_pnl': 15000.0, 'cust_edge_floor_bps': -6.0,
             'cust_big_q': 10.0, 'cust_big_bps': 3.0, 'cvb_formula_mult': 0.5, 'cvb_small_bps': 4.0, 'pace_target': 0.07, 'pace_share': True, 'pace_lo': 0.0, 'sf_ind_bps': 30.0, 'sf_frm_bps': 15.0}
_V11 = Dealer


class Dealer(_V11):
    def __init__(self, msg_cap=240, v11_shadow=None, hy_ric=None, hy_route=None, **kw):
        kw = {**_J109_DEFAULTS, **kw}
        v11_shadow = kw.pop('v11_shadow') if v11_shadow is None else v11_shadow
        hy_ric = kw.pop('hy_ric') if hy_ric is None else hy_ric
        hy_route = kw.pop('hy_route') if hy_route is None else hy_route
        kw.pop('v11_shadow', None); kw.pop('hy_ric', None); kw.pop('hy_route', None)
        # PACE: customer-fill pace controller. The volume bonus (lam_count + CVB) is scaled by pace_s, which tracks a
        # target number of customer fills per interval (EMA), so the bot lands on the same volume whatever the field
        # (the live kit gives this engine ~2.8x the sim's fills: fixed knobs tuned in the sim overshoot live).
        self.pace_target = kw.pop('pace_target', None)
        self.pace_gain = float(kw.pop('pace_gain', 0.15))
        self.pace_lo, self.pace_hi = float(kw.pop('pace_lo', 0.2)), float(kw.pop('pace_hi', 2.0))
        self.pace_ema_a = float(kw.pop('pace_ema', 0.25))
        self.pace_loss = float(kw.pop('pace_loss', -3000.0))   # session PnL below this: pace_s capped at 1
        self.pace_log = bool(kw.pop('pace_log', False))
        self.pace_share = bool(kw.pop('pace_share', False))    # target = share of RFQs won, not fills/interval
        # SCREEN FLOOR: never quote a customer more than sf_*_bps through the current screen price. Live logs
        # (30 sessions, 1.4M customer fills): fills > 30 bp through the screen lose ~ -8.8 $/fill for every bot; on
        # formula products even 15-30 bp through loses (-9.5 $/fill for the FINAL engine). None = off.
        self.sf_ind = kw.pop('sf_ind_bps', None)
        self.sf_frm = kw.pop('sf_frm_bps', None)
        super().__init__(**kw)
        self.v11_shadow, self.hy_ric, self.hy_route = float(v11_shadow), bool(hy_ric), bool(hy_route)
        self.msg_cap = int(msg_cap)
        self._mg_t0, self._mg_n, self.mg_dropped = -1e18, 0, 0
        self.pace_s, self._pc_iv, self._pc_n, self._pc_ema, self._pc_ids = 1.0, None, 0, None, set()
        self._pc_r, self._pc_rids, self._pc_fe, self._pc_re, self._pc_fs, self._pc_rs = 0, set(), None, None, 0, 0

    def _pace(self, market):
        if self.pace_target is None or not market:
            return
        iv = market.get('interval_id')
        if iv is None or iv == self._pc_iv:
            return
        if self._pc_iv is not None:                     # close the last interval: EMA, multiplicative step
            if self.pace_share:                         # share mode: fills / RFQs seen (flow-invariant)
                self._pc_fs += self._pc_n
                self._pc_rs += self._pc_r
                a = self.pace_ema_a
                self._pc_fe = self._pc_n if self._pc_fe is None else self._pc_fe + a * (self._pc_n - self._pc_fe)
                self._pc_re = self._pc_r if self._pc_re is None else self._pc_re + a * (self._pc_r - self._pc_re)
                self._pc_ema = self._pc_fe / max(self._pc_re, 1.0)
            else:
                n = float(self._pc_n)
                self._pc_ema = n if self._pc_ema is None else self._pc_ema + self.pace_ema_a * (n - self._pc_ema)
            tg = float(self.pace_target)
            self.pace_s *= math.exp(self.pace_gain * max(min((tg - self._pc_ema) / tg, 1.0), -1.0))
            hi = self.pace_hi if getattr(self, '_pnl', 0.0) > self.pace_loss else min(self.pace_hi, 1.0)
            self.pace_s = min(max(self.pace_s, self.pace_lo), hi)
            if self.pace_log and int(iv) % 5 == 0:
                import sys as _sys
                print(f"PACE iv {iv} ema {self._pc_ema:.4f} pace_s {self.pace_s:.3f} pnl {getattr(self, '_pnl', 0.0):.0f}",
                      file=_sys.stderr, flush=True)
        self._pc_iv, self._pc_n, self._pc_r = iv, 0, 0
        if len(self._pc_ids) > 50000:
            self._pc_ids = set()
        if len(self._pc_rids) > 50000:
            self._pc_rids = set()

    def _mg(self, out):
        if not out:
            return out
        now = time.time()
        if now - self._mg_t0 >= 1.0:
            self._mg_t0, self._mg_n = now, 0
        if self._mg_n >= self.msg_cap:
            self.mg_dropped += 1
            self.stats['msg_guard'] = self.stats.get('msg_guard', 0) + 1
            return [] if isinstance(out, list) else None
        self._mg_n += 1
        return out

    def quote(self, orders, market, portfolio):
        if self.pace_target is not None:
            try:
                self._pace(market)
                if self.pace_share:
                    for o in orders or ():
                        oid = o.get('order_id')
                        if oid is not None and oid not in self._pc_rids:
                            self._pc_rids.add(oid)
                            self._pc_r += 1
            except Exception:
                pass
        out = super().quote(orders, market, portfolio)
        if out and (self.sf_ind is not None or self.sf_frm is not None):
            try:
                self._screen_floor(out, orders, market)
            except Exception:
                pass
        if out:
            self._mg([1])
        return out

    def _screen_floor(self, out, orders, market):
        pr = market.get('prices') or {}
        ind = getattr(self, '_indset', None)
        if ind is None:
            ind = self._indset = set(getattr(self, 'ind', ()))
        for o in orders:
            oid = o.get('order_id')
            px = out.get(oid)
            if px is None:
                continue
            scr = pr.get(o.get('product_id'))
            if not scr or scr <= 0:
                continue
            x = self.sf_ind if o.get('product_id') in ind else self.sf_frm
            if x is None:
                continue
            x = float(x)
            if o.get('side') == 'BUY':                    # customer buys, we sell: not below screen*(1-x)
                lo = math.ceil(scr * (1.0 - x / 1e4) * 100.0 - 1e-9) / 100.0
                if px < lo:
                    out[oid] = lo
                    self.stats['sfloor'] = self.stats.get('sfloor', 0) + 1
            else:                                         # customer sells, we buy: not above screen*(1+x)
                hi = math.floor(scr * (1.0 + x / 1e4) * 100.0 + 1e-9) / 100.0
                if px > hi:
                    out[oid] = hi
                    self.stats['sfloor'] = self.stats.get('sfloor', 0) + 1

    def hedge(self, market, portfolio):
        return self._mg(super().hedge(market, portfolio))

    def on_market(self, market, portfolio=None, exchange=None):
        return self._mg(super().on_market(market, portfolio, exchange))

    def on_fill(self, fill, portfolio=None, exchange=None):
        if self.pace_target is not None and fill and fill.get('source') != 'exchange':
            oid = fill.get('order_id')
            if oid is not None and oid not in self._pc_ids:
                self._pc_ids.add(oid)
                self._pc_n += 1
        return self._mg(super().on_fill(fill, portfolio, exchange))


# ===================================================================== jsv112: bot2_core overlay (private module)
_JSV112_CORE_SRC = r'''
"""Round 7 dealer bot (K001-K300).

Signal: customer sides are scored against the fair move over a 40-tick window (4 intervals). On the released R7 history
the informed and wrong-way edges peak at 40 ticks (0.546 / 0.446 pooled) and are weaker at 50 (0.537 / 0.460), so the
window is 40 and the history priors are 0.546 / 0.446.
Quote: one markup per RFQ from the learned win curve of its bucket, reserve = -expected drift + inventory cost + margin.
Capacity: pending-quote and group-aware guard, glide to session limits at the end, breach guard.
Exchange: per product overlay sized by the marginal-cost rule, cooled down, inside a share of capacity.
Profile: CORE. Heavier customer prior plus the three tested volume levers (wrong-way bonus x2, win floor 10%%, reduce credit x4).
Only stdlib, numpy and rfq.sdk. Every callback is wrapped and never raises.
"""
import math
import re
import time as _t
from collections import deque

import numpy as np

try:
    from rfq.sdk import round_lot, round_quote
except Exception:  # pragma: no cover - only used when the sdk is absent (local tests)
    def round_lot(qty, lot=1.0):
        lot = float(lot) if lot else 1.0
        return math.floor(float(qty) / lot + 1e-9) * lot

    def round_quote(price, tick, side):
        tick = float(tick) if tick else 0.01
        n = float(price) / tick
        n = math.ceil(n - 1e-9) if side == "BUY" else math.floor(n + 1e-9)
        return round(n * tick, 10)
try:
    from rfq.sdk import round_info, intervals_left
except Exception:  # pragma: no cover
    def round_info(market):
        return dict(market.get("round") or {})
    def intervals_left(market):
        total = round_info(market).get("NUM_INTERVALS")
        return None if total is None else max(0, total - market.get("interval_id", 1))

try:
    from rfq.sdk import risk_groups
except Exception:  # pragma: no cover
    risk_groups = None
try:
    from rfq.sdk import breach_count
except Exception:  # pragma: no cover
    breach_count = None

# RULES-BEGIN
SIG_E_BPS = [
    1.64, 2.86, 1.12, 1.75, 1.38, 1.12, 0.80, 1.84, 2.04, 1.50,
    1.11, 1.42, 1.67, 0.97, 1.95, 2.32, 1.02, 1.07, 1.63, 3.54,
    1.39, 1.02, 1.23, 1.23, 3.04, 1.49, 1.66, 1.21, 1.78, 1.04,
    1.72, 1.42, 0.93, 1.33, 3.00, 1.33, 1.27, 1.27, 1.00, 2.96,
    1.97, 4.15, 1.52, 1.23, 1.06, 1.27, 0.94, 1.16, 0.93, 1.54
]

class FairEstimator:
    """Robust cross-sectional estimate of the 50 base fairs from the 250 formula screens."""

    def __init__(self, W, is_base, sig_e_bps=SIG_E_BPS, tau_sd=2.5, guard=0.35, sig_f=2.1e-4, c=1.345, iters=6):
        self.W = W
        self.fm = ~is_base
        self.Wf = W[self.fm]
        self.sig_e = np.asarray(sig_e_bps, float) * 1e-4
        self.tau_sd, self.guard, self.sig_f, self.c, self.iters = float(tau_sd), float(guard), sig_f, c, int(iters)
        self.last_frac = 0.0

    def _wls(self, Sf, w):
        sw = np.sqrt(w)
        A = (self.Wf / Sf[:, None]) * sw[:, None]
        ATA = A.T @ A
        np.fill_diagonal(ATA, ATA.diagonal() + 1e-8)
        return np.linalg.solve(ATA, A.T @ sw)

    def estimate(self, px, bcol):
        """px: all 300 screens. Returns (fair[300], impact[300]); impact = ln(screen/fair), + means screen too high."""
        Sb, Sf = px[bcol], px[self.fm]
        F = self._wls(Sf, np.ones(len(Sf)))
        for _ in range(self.iters):
            a = np.abs((Sf - self.Wf @ F) / Sf) / self.sig_f
            F = self._wls(Sf, np.where(a <= self.c, 1.0, self.c / np.maximum(a, 1e-12)))
        F = np.maximum(F, 1e-6)
        r = np.log(np.maximum(Sb, 1e-6) / F)
        Ih = np.sign(r) * np.maximum(np.abs(r) - self.tau_sd * self.sig_e, 0.0)
        F3 = Sb * np.exp(-Ih)
        denom = np.maximum(self.Wf @ F, 1e-6)
        self.last_frac = float((np.abs(np.log(np.maximum(Sf, 1e-6) / denom)) > 3 * self.sig_f).mean())
        if self.last_frac > self.guard:
            F3 = Sb.copy()
        fair = np.maximum(self.W @ F3, 1e-6)
        return fair, np.log(np.maximum(px, 1e-6) / fair)



RULES = {
    "K001": "LAST_PRICE",
    "K002": "LAST_PRICE",
    "K003": "LAST_PRICE",
    "K004": "LAST_PRICE",
    "K005": "LAST_PRICE",
    "K006": "LAST_PRICE",
    "K007": "LAST_PRICE",
    "K008": "LAST_PRICE",
    "K009": "LAST_PRICE",
    "K010": "LAST_PRICE",
    "K011": "LAST_PRICE",
    "K012": "LAST_PRICE",
    "K013": "LAST_PRICE",
    "K014": "LAST_PRICE",
    "K015": "LAST_PRICE",
    "K016": "LAST_PRICE",
    "K017": "LAST_PRICE",
    "K018": "LAST_PRICE",
    "K019": "LAST_PRICE",
    "K020": "LAST_PRICE",
    "K021": "LAST_PRICE",
    "K022": "LAST_PRICE",
    "K023": "LAST_PRICE",
    "K024": "LAST_PRICE",
    "K025": "LAST_PRICE",
    "K026": "LAST_PRICE",
    "K027": "LAST_PRICE",
    "K028": "LAST_PRICE",
    "K029": "LAST_PRICE",
    "K030": "LAST_PRICE",
    "K031": "LAST_PRICE",
    "K032": "LAST_PRICE",
    "K033": "LAST_PRICE",
    "K034": "LAST_PRICE",
    "K035": "LAST_PRICE",
    "K036": "LAST_PRICE",
    "K037": "LAST_PRICE",
    "K038": "LAST_PRICE",
    "K039": "LAST_PRICE",
    "K040": "LAST_PRICE",
    "K041": "LAST_PRICE",
    "K042": "LAST_PRICE",
    "K043": "LAST_PRICE",
    "K044": "LAST_PRICE",
    "K045": "LAST_PRICE",
    "K046": "LAST_PRICE",
    "K047": "LAST_PRICE",
    "K048": "LAST_PRICE",
    "K049": "LAST_PRICE",
    "K050": "LAST_PRICE",
    "K051": "2*K033",
    "K052": "2*K014",
    "K053": "0.25*K027 + 0.5*K001 + 2*K051 + 0.25*K028",
    "K054": "K049 + 2*K030",
    "K055": "2*K012 + K024 + 0.25*K045 + 0.25*K051",
    "K056": "2*K052 + 0.25*K027 + 2*K036 + 1.5*K032",
    "K057": "0.5*K028 + 0.5*K041 + 0.25*K051",
    "K058": "2*K050 + 1.5*K048 + 2*K024 + 0.25*K002 + 1.5*K054",
    "K059": "2*K021",
    "K060": "K033 + 1.5*K049",
    "K061": "0.5*K007",
    "K062": "2*K011 + 0.25*K048 + K056 + 1.5*K034 + 1.5*K029",
    "K063": "2*K031 + 1.5*K037 + 1.5*K045",
    "K064": "K037 + K005 + 0.5*K054 + 0.25*K043",
    "K065": "2*K063",
    "K066": "1.5*K049 + 0.5*K040 + 2*K020 + 1.5*K035 + K032",
    "K067": "0.25*K057 + 2*K014 + 0.25*K027 + 2*K011 + 2*K018",
    "K068": "0.5*K017 + 2*K028 + K061",
    "K069": "0.25*K057 + 1.5*K037",
    "K070": "K031 + 0.5*K032 + 0.5*K043 + 1.5*K020 + 1.5*K069",
    "K071": "1.5*K018 + K027 + 0.25*K047 + 1.5*K049 + 0.25*K002",
    "K072": "0.25*K006 + 0.5*K025 + 2*K039 + K062 + 1.5*K005",
    "K073": "1.5*K012",
    "K074": "1.5*K028 + 1.5*K039",
    "K075": "3*K049",
    "K076": "2*K030 + 1.5*K023 + K016 + 0.25*K050 + 0.25*K008",
    "K077": "1.5*K023",
    "K078": "0.5*K028 + 0.5*K017 + 0.25*K001 + K016",
    "K079": "0.5*K035 + 0.5*K033 + 0.25*K031 + 2*K029",
    "K080": "2*K003 + 0.25*K034 + 0.25*K020 + 2*K014 + 0.25*K012",
    "K081": "2*K052 + 1.5*K044 + 0.25*K012 + 0.25*K026 + 1.5*K040",
    "K082": "K043 + 0.25*K024",
    "K083": "0.5*K081 + 0.5*K073",
    "K084": "0.25*K027 + 0.5*K011",
    "K085": "2*K040 + 0.5*K027 + 0.25*K051 + 0.5*K066 + 2*K033",
    "K086": "0.25*K047 + 0.5*K013 + K050 + K042 + 2*K038",
    "K087": "1.5*K038 + 0.5*K023 + 0.5*K076 + 0.5*K007 + K020",
    "K088": "2*K010 + 0.25*K031 + 0.25*K019",
    "K089": "0.25*K042 + 0.25*K051",
    "K090": "1.5*K026",
    "K091": "0.25*K088 + 0.5*K083",
    "K092": "0.5*K013",
    "K093": "K041 + 2*K057",
    "K094": "1.5*K078 + 2*K039 + 1.5*K062 + 0.5*K028",
    "K095": "0.5*K033 + 0.25*K006 + K007 + K005",
    "K096": "2*K047 + 0.5*K005 + 2*K024 + 2*K037 + K043",
    "K097": "0.25*K008 + 2*K036 + 0.5*K012 + 0.25*K024",
    "K098": "K021 + 0.25*K031 + K020",
    "K099": "0.25*K043 + K007 + K050 + 0.5*K026 + 0.5*K039",
    "K100": "3*K018",
    "K101": "0.5*K029 + K027 + K019",
    "K102": "1.5*K041 + 0.5*K087 + 2*K048 + 0.5*K012 + 2*K039",
    "K103": "2*K050 + K010 + 2*K001 + K078 + 2*K026",
    "K104": "2*K096 + 1.5*K012 + 0.25*K054 + 0.5*K018",
    "K105": "2*K069",
    "K106": "1.5*K044",
    "K107": "0.25*K013 + 2*K005",
    "K108": "0.25*K019 + 0.25*K061",
    "K109": "1.5*K002 + 1.5*K026 + 2*K090 + 2*K012 + 0.25*K062",
    "K110": "0.5*K032 + 0.5*K050 + 1.5*K048",
    "K111": "1.5*K004",
    "K112": "K083 + 2*K021 + 1.5*K024",
    "K113": "0.25*K015 + 2*K006 + 0.25*K037 + 0.5*K104 + K036",
    "K114": "0.5*K038 + 2*K002 + 0.5*K027",
    "K115": "0.25*K012 + 2*K017 + 0.25*K032",
    "K116": "0.25*K051 + 0.25*K025",
    "K117": "0.5*K015 + K025 + K006",
    "K118": "3*K022",
    "K119": "0.25*K103 + K037",
    "K120": "0.5*K018 + 0.25*K113 + 0.5*K010 + 1.5*K012 + K088",
    "K121": "0.25*K032 + 1.5*K039 + 2*K001",
    "K122": "1.5*K008",
    "K123": "0.25*K023 + 1.5*K019 + 2*K022",
    "K124": "1.5*K041 + 2*K053 + 0.5*K033 + K018",
    "K125": "3*K003",
    "K126": "0.5*K110 + 2*K047",
    "K127": "3*K045",
    "K128": "1.5*K011 + 2*K049 + 0.25*K045 + 1.5*K047",
    "K129": "1.5*K001 + 0.25*K006 + 0.25*K017 + 0.5*K038",
    "K130": "1.5*K023 + 2*K019",
    "K131": "K037 + 1.5*K032 + 2*K017",
    "K132": "K011 + 2*K015",
    "K133": "K047 + 1.5*K016",
    "K134": "1.5*K032 + 0.25*K020 + 2*K074 + 0.25*K042 + 0.5*K004",
    "K135": "1.5*K025 + 0.25*K005 + 0.5*K094",
    "K136": "0.5*K094",
    "K137": "0.25*K052 + K046",
    "K138": "1.5*K025 + K015 + 0.5*K102 + 0.5*K129",
    "K139": "1.5*K048 + 1.5*K019 + 1.5*K002 + 1.5*K055 + K122",
    "K140": "2*K119 + 2*K030 + 1.5*K011 + 0.25*K103 + K080",
    "K141": "1.5*K010 + 1.5*K111 + 0.5*K108 + 1.5*K033",
    "K142": "1.5*K007 + K046 + 0.25*K047 + 0.5*K013",
    "K143": "2*K034",
    "K144": "1.5*K050 + 1.5*K027 + 0.5*K002 + K010 + 1.5*K036",
    "K145": "3*K039",
    "K146": "K079 + 2*K046 + 1.5*K033 + K065",
    "K147": "3*K030",
    "K148": "1.5*K005",
    "K149": "3*K011",
    "K150": "0.5*K040 + 1.5*K005",
    "K151": "2*K007 + K002",
    "K152": "0.5*K033 + K124 + 2*K015",
    "K153": "K019 + 2*K004 + 0.25*K039 + 0.25*K021",
    "K154": "0.25*K014 + 0.25*K024",
    "K155": "0.5*K035 + 0.5*K118 + 0.25*K029 + 1.5*K039 + 0.25*K016",
    "K156": "3*K093",
    "K157": "2*K047",
    "K158": "0.5*K147",
    "K159": "1.5*K021 + 0.5*K005 + 0.5*K023 + 0.5*K111",
    "K160": "2*K009 + 2*K029 + K043 + 2*K027",
    "K161": "2*K004 + K027 + 0.5*K011 + 0.5*K035",
    "K162": "0.25*K017 + 1.5*K042 + 0.5*K013 + 0.25*K005 + 0.5*K009",
    "K163": "1.5*K061 + 1.5*K021",
    "K164": "K101 + 0.25*K027 + 0.25*K002 + K018 + 0.5*K025",
    "K165": "1.5*K013 + 0.5*K019",
    "K166": "0.5*K064 + K018",
    "K167": "0.5*K012 + 0.5*K037 + 2*K003 + K038 + 1.5*K009",
    "K168": "2*K120 + 0.5*K024 + 0.5*K109",
    "K169": "3*K050",
    "K170": "0.25*K026 + 1.5*K030 + K027 + K041",
    "K171": "K025 + K030 + 0.25*K047",
    "K172": "2*K037",
    "K173": "2*K156 + 0.5*K020 + 1.5*K041 + 0.25*K142 + 0.25*K002",
    "K174": "K035 + 0.5*K032 + 1.5*K001 + 2*K118 + 2*K027",
    "K175": "2*K017 + 2*K022 + 0.25*K163",
    "K176": "3*K049",
    "K177": "0.25*K030 + 0.25*K003 + 1.5*K046 + 0.25*K047",
    "K178": "1.5*K048",
    "K179": "0.25*K022 + 0.5*K044 + 0.25*K001",
    "K180": "3*K031",
    "K181": "0.5*K017 + K030",
    "K182": "1.5*K023 + 2*K037",
    "K183": "1.5*K001 + 0.5*K032 + 0.5*K049",
    "K184": "1.5*K129 + 0.5*K026 + 0.25*K003 + 0.25*K045",
    "K185": "2*K045",
    "K186": "1.5*K007 + K014",
    "K187": "1.5*K024",
    "K188": "K156 + 1.5*K039 + 1.5*K051 + 0.5*K023",
    "K189": "2*K021 + 1.5*K151",
    "K190": "2*K048 + 0.5*K070 + 0.25*K156 + 0.5*K012",
    "K191": "1.5*K077 + 0.5*K020 + 0.25*K102",
    "K192": "K085 + 2*K043",
    "K193": "2*K110 + 2*K040 + 0.25*K035 + 0.5*K001",
    "K194": "3*K044",
    "K195": "0.25*K016 + 1.5*K018",
    "K196": "0.25*K015 + 0.5*K066 + 2*K043 + 0.25*K042 + 1.5*K003",
    "K197": "2*K005 + 0.5*K015 + 0.25*K021 + 1.5*K017",
    "K198": "2*K076 + 0.25*K012 + 0.25*K015 + 0.25*K037 + 0.5*K048",
    "K199": "0.25*K036 + 0.25*K045",
    "K200": "0.5*K072",
    "K201": "0.5*K046",
    "K202": "1.5*K049 + 0.25*K004 + 0.25*K035 + 0.5*K136",
    "K203": "2*K050 + 2*K011 + 0.5*K035 + 0.25*K051",
    "K204": "2*K009 + 0.25*K102 + 1.5*K020 + 0.25*K043 + 1.5*K039",
    "K205": "0.25*K005 + 2*K007 + 0.5*K118 + 2*K013 + 0.25*K046",
    "K206": "2*K049 + K202 + 2*K015",
    "K207": "0.25*K028 + K045 + K174 + 0.25*K027 + 0.5*K020",
    "K208": "2*K161",
    "K209": "1.5*K019 + 1.5*K006 + 1.5*K190",
    "K210": "0.5*K003",
    "K211": "K145 + K037 + 0.25*K022",
    "K212": "K017 + K019 + K038 + 0.25*K010",
    "K213": "1.5*K047 + 0.25*K028 + 0.5*K022 + 1.5*K039",
    "K214": "0.5*K020 + 0.25*K013 + 0.5*K129 + 2*K014 + K048",
    "K215": "1.5*K032",
    "K216": "1.5*K012 + 1.5*K003",
    "K217": "1.5*K063",
    "K218": "K007 + 2*K009",
    "K219": "K044 + K101",
    "K220": "0.25*K049 + 2*K047",
    "K221": "0.5*K052",
    "K222": "K040 + 0.5*K036 + 0.25*K016 + 1.5*K007",
    "K223": "3*K046",
    "K224": "2*K221 + K022 + K025 + 0.5*K039 + K013",
    "K225": "2*K017 + 0.25*K042 + K033 + 0.25*K024",
    "K226": "0.5*K021 + 0.25*K026",
    "K227": "2*K011 + 0.5*K035",
    "K228": "2*K021 + 2*K175",
    "K229": "K033 + 0.5*K018 + 0.5*K030 + 0.25*K046 + 2*K138",
    "K230": "2*K038 + 0.5*K071",
    "K231": "K014 + 0.5*K044 + 1.5*K028 + 1.5*K055",
    "K232": "0.5*K005 + 0.5*K019 + 2*K227 + 2*K012 + 1.5*K027",
    "K233": "0.5*K012 + 0.25*K037 + 1.5*K017 + 0.5*K095 + K129",
    "K234": "K015 + 0.5*K030",
    "K235": "1.5*K007 + 0.5*K200 + 0.25*K049 + K162 + 1.5*K024",
    "K236": "2*K014 + 0.25*K008 + 0.25*K047",
    "K237": "1.5*K114 + 2*K035 + K045",
    "K238": "2*K007",
    "K239": "0.5*K026 + 2*K031 + 0.25*K008 + 2*K045 + 2*K037",
    "K240": "2*K175 + 1.5*K084 + 2*K094",
    "K241": "0.5*K001 + K008 + 0.5*K016 + 2*K044",
    "K242": "0.25*K034 + K119 + 2*K038",
    "K243": "2*K206 + 1.5*K044",
    "K244": "0.5*K038 + 1.5*K039",
    "K245": "1.5*K041",
    "K246": "0.5*K029 + 1.5*K045 + 1.5*K007 + 2*K005 + K071",
    "K247": "1.5*K040 + 2*K003",
    "K248": "K036 + 2*K009 + 0.25*K084",
    "K249": "0.5*K034 + 1.5*K030 + 2*K040 + 2*K133",
    "K250": "2*K048",
    "K251": "3*K029",
    "K252": "1.5*K036 + 1.5*K024 + 0.5*K039",
    "K253": "1.5*K136",
    "K254": "3*K038",
    "K255": "1.5*K049",
    "K256": "0.5*K033",
    "K257": "1.5*K039 + 0.25*K011 + 0.25*K012",
    "K258": "0.5*K008 + K032 + 1.5*K042",
    "K259": "2*K006 + 0.25*K005 + 0.25*K099 + K105 + 0.25*K023",
    "K260": "0.25*K109 + 1.5*K039",
    "K261": "0.25*K023 + 0.25*K005 + 0.5*K013 + 0.25*K046 + 2*K079",
    "K262": "1.5*K050 + 1.5*K016 + K030 + K004 + 0.5*K005",
    "K263": "0.5*K047",
    "K264": "3*K017",
    "K265": "0.5*K001",
    "K266": "0.5*K072 + 0.5*K151 + K219",
    "K267": "0.25*K030 + 0.5*K013 + 0.5*K229 + 1.5*K035 + 1.5*K191",
    "K268": "K046 + K266 + 0.5*K228",
    "K269": "0.5*K175",
    "K270": "1.5*K020 + 1.5*K032",
    "K271": "K076 + K013 + 1.5*K040 + K021 + K042",
    "K272": "0.25*K025 + 0.25*K005 + 0.25*K019 + K004",
    "K273": "1.5*K006",
    "K274": "1.5*K036 + 0.5*K032",
    "K275": "0.5*K049 + 0.5*K023 + 0.5*K027 + K042",
    "K276": "2*K006",
    "K277": "2*K024 + 0.25*K041 + 1.5*K003 + 2*K005",
    "K278": "2*K010",
    "K279": "0.25*K033 + 0.25*K032 + 0.25*K010 + 0.25*K023",
    "K280": "2*K028 + 2*K014",
    "K281": "2*K022",
    "K282": "K006 + 1.5*K108 + 2*K014",
    "K283": "2*K022 + 2*K146 + 2*K040",
    "K284": "K034 + 1.5*K173 + 0.5*K030 + 1.5*K027",
    "K285": "K039 + 0.5*K281 + 1.5*K007 + 2*K085",
    "K286": "2*K015 + 2*K034",
    "K287": "0.5*K049 + 2*K048 + 0.25*K038",
    "K288": "0.25*K001 + 0.25*K002 + 2*K022 + 0.25*K047",
    "K289": "0.5*K035 + 0.5*K036 + 1.5*K014",
    "K290": "2*K017 + 0.5*K207 + 1.5*K009",
    "K291": "0.5*K033 + 0.5*K022 + K006",
    "K292": "2*K034",
    "K293": "0.5*K012 + 2*K015 + 2*K044 + 0.25*K009",
    "K294": "3*K027",
    "K295": "K007 + 0.25*K032 + 0.5*K020",
    "K296": "1.5*K289 + 0.5*K037 + 2*K019 + 0.25*K030",
    "K297": "2*K151",
    "K298": "0.25*K015 + 0.5*K268 + 1.5*K033 + 1.5*K002 + 0.5*K001",
    "K299": "K012 + 2*K017 + 0.5*K039",
    "K300": "2*K043",
}
# RULES-END

# Fallback copy of the risk groups (used only if rfq.sdk.risk_groups is unavailable): (weights, session limit, interval limit, max_risk)
GROUPS_FALLBACK = [
    ({'K103': 2.25, 'K184': 2.25, 'K121': 2.0}, 50, 100, 150),
    ({'K237': 3.0, 'K114': 2.0, 'K297': 2.0}, 50, 100, 150),
    ({'K125': 3.0, 'K080': 2.0, 'K140': 2.0}, 50, 100, 150),
    ({'K208': 4.0, 'K141': 2.25, 'K153': 2.0}, 50, 100, 150),
    ({'K107': 2.0, 'K197': 2.0, 'K246': 2.0}, 50, 100, 150),
    ({'K113': 2.0, 'K259': 2.0, 'K276': 2.0}, 50, 100, 150),
    ({'K297': 4.0, 'K189': 3.0, 'K151': 2.0}, 50, 100, 150),
    ({'K122': 1.5, 'K139': 1.5, 'K241': 1.0}, 50, 100, 150),
    ({'K160': 2.0, 'K204': 2.0, 'K218': 2.0}, 50, 100, 150),
    ({'K168': 5.0, 'K120': 2.5, 'K088': 2.0}, 50, 100, 150),
    ({'K240': 6.75, 'K232': 4.0, 'K094': 3.0}, 50, 100, 150),
    ({'K168': 4.38, 'K139': 3.0, 'K231': 3.0}, 50, 100, 150),
    ({'K205': 2.0, 'K165': 1.5, 'K224': 1.0}, 50, 100, 150),
    ({'K240': 12.0, 'K094': 6.0, 'K253': 4.5}, 50, 100, 150),
    ({'K243': 4.0, 'K132': 2.0, 'K152': 2.0}, 50, 100, 150),
    ({'K240': 3.0, 'K249': 3.0, 'K198': 2.0}, 50, 100, 150),
    ({'K240': 5.5, 'K228': 4.0, 'K264': 3.0}, 50, 100, 150),
    ({'K100': 3.0, 'K067': 2.0, 'K071': 1.5}, 50, 100, 150),
    ({'K130': 2.0, 'K296': 2.0, 'K123': 1.5}, 50, 100, 150),
    ({'K066': 2.0, 'K285': 2.0, 'K204': 1.62}, 50, 100, 150),
    ({'K228': 2.75, 'K059': 2.0, 'K112': 2.0}, 50, 100, 150),
    ({'K174': 6.0, 'K207': 6.0, 'K228': 4.0}, 50, 100, 150),
    ({'K267': 3.92, 'K198': 3.0, 'K191': 2.41}, 50, 100, 150),
    ({'K104': 4.0, 'K058': 2.0, 'K096': 2.0}, 50, 100, 150),
    ({'K229': 3.0, 'K135': 1.5, 'K138': 1.5}, 50, 100, 150),
    ({'K109': 4.5, 'K168': 2.25, 'K103': 2.0}, 50, 100, 150),
    ({'K294': 3.0, 'K207': 2.25, 'K160': 2.0}, 50, 100, 150),
    ({'K284': 9.0, 'K173': 6.0, 'K134': 3.0}, 50, 100, 150),
    ({'K240': 4.5, 'K261': 4.0, 'K283': 4.0}, 50, 100, 150),
    ({'K198': 4.0, 'K058': 3.0, 'K147': 3.0}, 50, 100, 150),
    ({'K283': 8.5, 'K146': 4.25, 'K065': 4.0}, 50, 100, 150),
    ({'K240': 4.5, 'K094': 2.25, 'K253': 1.69}, 50, 100, 150),
    ({'K152': 9.0, 'K284': 9.0, 'K124': 8.5}, 50, 100, 150),
    ({'K240': 4.5, 'K094': 2.25, 'K143': 2.0}, 50, 100, 150),
    ({'K237': 2.0, 'K066': 1.5, 'K267': 1.5}, 50, 100, 150),
    ({'K240': 6.0, 'K094': 3.0, 'K253': 2.25}, 50, 100, 150),
    ({'K283': 6.0, 'K104': 4.0, 'K065': 3.0}, 50, 100, 150),
    ({'K254': 3.0, 'K086': 2.0, 'K230': 2.0}, 50, 100, 150),
    ({'K240': 4.0, 'K134': 3.0, 'K145': 3.0}, 50, 100, 150),
    ({'K285': 4.5, 'K085': 2.25, 'K192': 2.25}, 50, 100, 150),
    ({'K284': 20.25, 'K173': 13.5, 'K156': 6.0}, 50, 100, 150),
    ({'K162': 1.5, 'K235': 1.5, 'K258': 1.5}, 50, 100, 150),
    ({'K104': 2.0, 'K192': 2.0, 'K196': 2.0}, 50, 100, 150),
    ({'K194': 3.0, 'K241': 2.0, 'K293': 2.0}, 50, 100, 150),
    ({'K283': 6.0, 'K065': 3.0, 'K127': 3.0}, 50, 100, 150),
    ({'K283': 4.0, 'K223': 3.0, 'K146': 2.0}, 50, 100, 150),
    ({'K104': 4.0, 'K096': 2.0, 'K113': 2.0}, 50, 100, 150),
    ({'K193': 3.0, 'K209': 3.0, 'K102': 2.0}, 50, 100, 150),
    ({'K243': 7.0, 'K206': 3.5, 'K075': 3.0}, 50, 100, 150),
    ({'K169': 3.0, 'K058': 2.0, 'K103': 2.0}, 50, 100, 150),
]

INFORMED = ("VE4H", "XC0Y", "YW1W")
WRONG_WAY = ("GN9K", "GW3U", "VS9Y")
GROUP_OF = {c: 0 for c in INFORMED}
GROUP_OF.update({c: 1 for c in WRONG_WAY})  # everything else: 2 (noise)

_TERM = re.compile(r"([+-]?)\s*(?:(\d+\.?\d*)\*)?(K\d{3})")


def _parse(text):
    s = text.strip().replace(" ", "")
    if s == "LAST_PRICE":
        return None
    out = {}
    for sign, coef, pid in _TERM.findall(s):
        out[pid] = out.get(pid, 0.0) + (-1.0 if sign == "-" else 1.0) * float(coef or 1.0)
    return out


def _resolve(rules):
    memo = {}

    def go(p):
        if p in memo:
            return memo[p]
        r = rules[p]
        if r is None:
            memo[p] = {p: 1.0}
            return memo[p]
        res = {}
        for q, a in r.items():
            for b, v in go(q).items():
                res[b] = res.get(b, 0.0) + a * v
        memo[p] = res
        return res

    for p in rules:
        go(p)
    return memo


# ====================================================================== APEX
TPI_DEFAULT = 10          # ticks per interval
WIN_TICKS = 40            # signal window: 4 intervals
_SQ2PI = math.sqrt(2.0 * math.pi)
NOISE_IDS = ("OY0D", "UA9J", "FO6W", "UK4Z", "LG9T", "TC6O")


def _erf(x):
    x = np.asarray(x, float)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def _Phi(z):
    return 0.5 * (1.0 + _erf(np.asarray(z, float) / math.sqrt(2.0)))






class _CorePnL:
    def __init__(
        self,
        soft_frac=1.0, cap_mult=2.0, tau=10, stop_breaches=8,
        prior_x_inf=0.546, prior_x_wrong=0.446, prior_n=1500.0, shrink=0.9,
        vol_bonus_bps=2.0, min_margin_bps=0.0, inv_bps=1.5,
        bin_lo=-30.0, bin_hi=70.0, bin_step=2.0, forget=0.9995, prior_w=3.0,
        use_events=True, event_infl=1.0,
        ovl_on=True, ovl_exit=0.5, ovl_buffer=3.0, ovl_nmax=20, ovl_cap_frac=0.8,
        ovl_cool_ticks=10, ovl_stop_iv=8, ovl_shrink=1.0, ovl_max_trades=60,
        vb_m_inf=1.0, vb_m_wrong=2.0, vb_m_noise=1.0, vb_tier=0, vb_t1=4.0, vb_t2=3.0, vb_t3=2.5,
        pw_floor=0.1, pw_slack=2.0, red_mult=2.0, red_gate=False, inv_group=False, capsort=False,
        ex_a=False, rel_on=False, rel_u=0.6, rel_frac=0.5, rel_hold=1.0, rel_shadow=6.0,
        rf_mode=0, rf_buf=2.0, chase_bps=0.0, prem_hi_mult=1.0, prem_hi_thr=8.0, ovl_size=1.0, ov_scope=0,
        diag=False,
        **kwargs
    ):
        self.soft_frac, self.cap_mult, self.tau = float(soft_frac), float(cap_mult), int(tau)
        self.stop_breaches = int(stop_breaches)
        self.prior_x_inf, self.prior_x_wrong = float(prior_x_inf), float(prior_x_wrong)
        self.prior_n, self.shrink = float(prior_n), float(shrink)
        self.vb, self.min_margin, self.inv_bps = float(vol_bonus_bps), float(min_margin_bps), float(inv_bps)
        self.mu = np.arange(float(bin_lo), float(bin_hi) + 1e-9, float(bin_step))
        self.nb = len(self.mu)
        self.forget, self.prior_w = float(forget), float(prior_w)
        self.use_events, self.event_infl = bool(use_events), float(event_infl)
        self.ovl_on, self.ovl_exit, self.ovl_buffer = bool(ovl_on), float(ovl_exit), float(ovl_buffer)
        self.ovl_nmax, self.ovl_cap_frac = float(ovl_nmax), float(ovl_cap_frac)
        self.ovl_cool, self.ovl_stop_iv = int(ovl_cool_ticks), int(ovl_stop_iv)
        self.ovl_shrink, self.ovl_max_trades = float(ovl_shrink), int(ovl_max_trades)
        self.vb_m = np.array([float(vb_m_inf), float(vb_m_wrong), float(vb_m_noise)])
        self.vb_tier, self.vb_t = int(vb_tier), (float(vb_t1), float(vb_t2), float(vb_t3))
        self.pw_floor, self.pw_slack = float(pw_floor), float(pw_slack)
        self.red_mult, self.red_gate = float(red_mult), bool(red_gate)
        self.inv_group, self.capsort = bool(inv_group), bool(capsort)
        self.ex_a, self.rel_on = bool(ex_a), bool(rel_on)
        self.rel_u, self.rel_frac, self.rel_hold, self.rel_shadow = float(rel_u), float(rel_frac), float(rel_hold), float(rel_shadow)
        self.rf_mode, self.rf_buf = int(rf_mode), float(rf_buf)
        self.chase_bps, self.prem_hi_mult, self.prem_hi_thr = float(chase_bps), float(prem_hi_mult), float(prem_hi_thr)
        self.ovl_size, self.ov_scope, self.diag = float(ovl_size), int(ov_scope), bool(diag)
        self.d32_open, self.d32_last = [], {}

        self.ready = False
        self.iid = None
        self.tpi = TPI_DEFAULT
        self._tk_key = None
        self._dr_key = None
        self._dr = None
        self.tick_g = 0
        self.last_hedge_pv = None
        self.closing_done = False
        # RFQ signal state only.
        # customers
        self.cx = {}
        self.c_m0, self.c_n0, self.c_hit, self.c_tr, self.c_x = [], [], [], [], []
        self.orec = {}
        self.unres, self.cur_open = {}, {}
        # live RFQ arrays (all customers, for the hit-rate learner and the drift)
        self.r_A = np.zeros((0, 50)); self.r_j = np.zeros(0, int); self.r_sc = np.zeros(0)
        self.r_c = np.zeros(0, int); self.r_pv0 = np.zeros(0, int); self.r_iv0 = np.zeros(0, int)
        self.r_lf0 = np.zeros(0)
        self.iv_pv0 = {}
        self.fair0 = None
        self.s2sum = np.zeros(50); self.s2n = 0; self.prev_lb = None
        self.last_ovl = {}
        self.last_unw = {}
        self.stats = {"rfq": 0, "quoted": 0, "won": 0, "lost": 0, "expired": 0, "guard_declined": 0, "errors": 0,
                      "ovl_trades": 0, "ovl_lots": 0, "unw_trades": 0, "max_quote_ms": 0.0, "max_hedge_ms": 0.0,
                      "skipped_nosurplus": 0, "hits_done": 0, "rf_trades": 0, "rf_lots": 0, "rel_trades": 0, "rel_lots": 0}

    def _setup(self, market):
        names = sorted(market["prices"])
        self.names = names
        self.ix = {p: i for i, p in enumerate(names)}
        n = len(names)
        rules = {p: _parse(RULES[p]) for p in names}
        res = _resolve(rules)
        bases = [p for p in names if rules[p] is None]
        bi = {b: j for j, b in enumerate(bases)}
        self.bcol = np.array([self.ix[b] for b in bases], int)
        self.nbase = len(bases)
        self.W = np.zeros((n, len(bases)))
        for p in names:
            for b, a in res[p].items():
                self.W[self.ix[p], bi[b]] = a
        self.is_base = np.array([rules[p] is None for p in names], bool)
        self.base_of = {self.ix[b]: j for b, j in bi.items()}
        P = market["products"]
        g = lambda p, key, d: float(P[p].get(key, d) or d)
        self.hard_long = np.array([float(P[p]["max_long"]) for p in names])
        self.hard_short = np.array([float(P[p]["max_short"]) for p in names])
        self.actual_mr = np.array([float(P[p].get("max_risk", 3*max(self.hard_long[i],self.hard_short[i]))) for i,p in enumerate(names)])
        self.int_long = np.array([float(P[p].get("interval_max_long", P[p]["max_long"])) for p in names])
        self.int_short = np.array([float(P[p].get("interval_max_short", P[p]["max_short"])) for p in names])
        self.lot = np.array([g(p, "lot_size", 1) for p in names])
        self.tick = np.array([g(p, "tick_size", 0.01) for p in names])
        self.tradable = np.array([bool(P[p].get("tradable_against_exchange", True)) for p in names])
        self.liq = np.array([g(p, "liquidity", 10000.0) for p in names])
        self.kt = np.where(self.liq <= 3500.0, 0, np.where(self.liq <= 8000.0, 1, 2))
        self.fee_bps = np.array([1e4 * g(p, "fee_rate", 0.0002) for p in names])
        groups = None
        if risk_groups is not None:
            try:
                groups = [(dict(x["weights"]), float(x.get("limit", 50)), float(x.get("interval_limit", 100)),
                           float(x.get("max_risk", 150))) for x in risk_groups(market)]
            except Exception:
                groups = None
        if not groups:
            groups = [(dict(w), float(a), float(b), float(c)) for w, a, b, c in GROUPS_FALLBACK]
        ng = len(groups)
        self.G = np.zeros((ng, n))
        for k, (w, _, _, _) in enumerate(groups):
            for p, v in w.items():
                if p in self.ix:
                    self.G[k, self.ix[p]] = float(v)
        self.Gp, self.Gn = np.clip(self.G, 0, None), np.clip(self.G, None, 0)
        self.g_hard = np.array([float(x[1]) for x in groups])
        self.actual_gmr = np.array([float(x[3]) for x in groups])
        self.g_int_limit = np.array([float(x[2]) for x in groups])
        self.prod_groups = [[(k, self.G[k, i]) for k in range(ng) if self.G[k, i] != 0.0] for i in range(n)]
        self.est = FairEstimator(self.W, self.is_base, SIG_E_BPS)
        self.fm_idx = np.nonzero(~self.is_base)[0]
        isec = float(market.get("interval_seconds", 5.0) or 5.0)
        self.tpi = max(1, int(round(isec / 0.5)))
        # announced events -> (base idx, first, last, E x^2 as a fraction^2)
        self.ev = []
        if self.use_events:
            evs = None
            try:
                evs = market.get("events")
                if evs is None:
                    from rfq.sdk import price_events as _pe
                    evs = _pe(market)
            except Exception:
                evs = None
            for e in (evs or []):
                try:
                    b = self.base_of.get(self.ix.get(e["product_id"]))
                    if b is None:
                        continue
                    m = float(e["mean_abs_pct"]) / 100.0
                    self.ev.append((b, int(e["first_interval"]), int(e["last_interval"]), self.event_infl * 1.2840254 * m * m))
                except Exception:
                    continue
        self._update_caps(market)
        self.ready = True

    def _update_caps(self, market):
        r = intervals_left(market)
        if r is None:
            r = max(0, 400 - (self.iid or 1))
        gf = 1.0 + (self.cap_mult - 1.0) * (float(r) / max(1.0, float(self.tau))) if r <= self.tau else self.cap_mult
        self.cap_long = self.soft_frac * np.minimum(self.int_long, self.hard_long * gf)
        self.cap_short = self.soft_frac * np.minimum(self.int_short, self.hard_short * gf)
        self.g_cap = self.soft_frac * np.minimum(self.g_int_limit, self.g_hard * gf)
        self.r_left = r

    def _tick(self, market):
        if not self.ready:
            self._setup(market)
        iid = market.get("interval_id")
        pv = int(market.get("price_version", 0) or 0)
        key = (iid, pv)
        if self._tk_key == key:
            return
        px = np.array([market["prices"][p] for p in self.names], float)
        try:
            fair, imp = self.est.estimate(px, self.bcol)
        except Exception:
            self.stats["errors"] += 1
            fair = np.where(self.is_base, px, self.W @ px[self.bcol])
            imp = np.zeros_like(px)
        clock = self.clock_tick
        self.px, self.fair, self.imp, self.pv = px, fair, imp, clock
        lb = np.log(np.maximum(fair[self.bcol], 1e-9))
        if clock > getattr(self, "_last_clock", -1):
            if self.prev_lb is not None:
                dt = max(1, clock - self._last_clock)
                self.s2sum += (lb - self.prev_lb) ** 2 / dt
                self.s2n += 1
            self.prev_lb = lb
            self._last_clock = clock
        if iid != self.iid:
            for oid, (i, s) in self.cur_open.items():
                self.unres[oid] = (i, s, self.iid)
            self.cur_open = {}
            keep = (iid or 0) - 3
            self.unres = {k: v for k, v in self.unres.items() if (v[2] or 0) >= keep}
            self.orec = {k: v for k, v in self.orec.items() if v["iid"] >= keep}
            self.iid = iid
            self.iv_pv0[iid] = clock
            self.fair0 = fair.copy()
            if len(self.iv_pv0) > 12:
                for k in sorted(self.iv_pv0)[:-8]:
                    self.iv_pv0.pop(k, None)
        self._tk_key = key

    def _sig2_win(self):
        s0 = 33.8e-4
        n0 = 300.0
        s2 = (n0 * s0 * s0 + self.s2sum) / (n0 + self.s2n)
        return s2 * WIN_TICKS

    def _cust_idx(self, c):
        k = self.cx.get(c)
        if k is None:
            if c in INFORMED:
                m0, n0 = self.prior_x_inf, self.prior_n
            elif c in WRONG_WAY:
                m0, n0 = self.prior_x_wrong, self.prior_n
            elif c in NOISE_IDS:
                m0, n0 = 0.5, self.prior_n
            else:
                m0, n0 = 0.5, 40.0
            k = len(self.c_m0)
            self.cx[c] = k
            self.c_m0.append(m0); self.c_n0.append(n0); self.c_hit.append(0.0); self.c_tr.append(0.0)
            self.c_x.append(m0)
        return k

    def _role(self, k):
        x = self.c_x[k]
        return 0 if x >= 0.52 else (1 if x <= 0.48 else 2)

    def _ingest(self, orders):
        newA, newj, newsc, newc, newpv, newiv, newlf = [], [], [], [], [], [], []
        Pb = self.fair0[self.bcol]
        pv0 = self.iv_pv0.get(self.iid, self.pv)
        for o in orders:
            oid = o["order_id"]
            if oid in self.orec:
                continue
            i = self.ix.get(o["product_id"])
            if i is None:
                continue
            sc = 1.0 if o["side"] == "BUY" else -1.0
            ck = self._cust_idx(o["customer_id"])
            q = float(o["quantity"])
            lb = 0 if q <= 2 else (1 if q <= 4 else 2)
            bucket = (self._role(ck) * 3 + lb) * 3 + int(self.kt[i])
            self.orec[oid] = {"i": i, "sc": sc, "q": q, "ref": float(self.fair[i]), "mu": None, "iid": self.iid or 0,
                              "bucket": bucket}
            self.stats["rfq"] += 1
            a = np.zeros(50)
            if self.is_base[i]:
                a[self.base_of[i]] = 1.0
            else:
                a = self.W[i] * Pb / max(1e-9, float(self.fair0[i]))
            newA.append(a); newj.append(i); newsc.append(sc); newc.append(ck)
            newpv.append(pv0); newiv.append(self.iid or 0); newlf.append(math.log(max(1e-9, float(self.fair0[i]))))
        if newA:
            self.r_A = np.vstack([self.r_A, np.array(newA)])
            self.r_j = np.concatenate([self.r_j, np.array(newj, int)])
            self.r_sc = np.concatenate([self.r_sc, np.array(newsc)])
            self.r_c = np.concatenate([self.r_c, np.array(newc, int)])
            self.r_pv0 = np.concatenate([self.r_pv0, np.array(newpv, int)])
            self.r_iv0 = np.concatenate([self.r_iv0, np.array(newiv, int)])
            self.r_lf0 = np.concatenate([self.r_lf0, np.array(newlf)])
            self._dr_key = None

    def _finish_old(self):
        """RFQs whose 5-interval window is over: score the hit, update the customer posteriors, drop them."""
        if len(self.r_j) == 0:
            return
        age = self.pv - self.r_pv0
        done = age >= WIN_TICKS
        if not done.any():
            return
        lnf = np.log(np.maximum(self.fair, 1e-9))
        M = lnf[self.r_j[done]] - self.r_lf0[done]
        sc = self.r_sc[done]
        cs = self.r_c[done]
        for m, s, c in zip(M, sc, cs):
            if m != 0.0:
                self.c_tr[c] += 1.0
                if (m > 0) == (s > 0):
                    self.c_hit[c] += 1.0
        self.stats["hits_done"] += int(done.sum())
        for k in range(len(self.c_m0)):
            self.c_x[k] = (self.c_n0[k] * self.c_m0[k] + self.c_hit[k]) / (self.c_n0[k] + self.c_tr[k])
        keep = ~done
        self.r_A, self.r_j, self.r_sc, self.r_c = self.r_A[keep], self.r_j[keep], self.r_sc[keep], self.r_c[keep]
        self.r_pv0, self.r_iv0, self.r_lf0 = self.r_pv0[keep], self.r_iv0[keep], self.r_lf0[keep]
        self._dr_key = None

    def _drift(self):
        """Base drift vector D (expected log move of each independent over the remaining windows) and product drift."""
        if self._dr_key == self._tk_key and self._dr is not None:
            return self._dr
        self._finish_old()
        D = np.zeros(self.nbase)
        n = len(self.r_j)
        if n:
            X = np.array(self.c_x)[self.r_c]
            use = np.abs(2.0 * X - 1.0) > 0.02
            if use.any():
                A = self.r_A[use]; j = self.r_j[use]; sc = self.r_sc[use]; x = X[use]
                iv0 = self.r_iv0[use]
                f = np.clip((self.pv - self.r_pv0[use]) / float(WIN_TICKS), 0.0, 0.999)
                V = self._sig2_win()[None, :] * (1.0 - f)[:, None]
                cur = float(self.iid or 0)
                for (b, F, L, e2) in self.ev:
                    hi = np.minimum(float(L), iv0 + 3.0)
                    lo = max(float(F), cur + 1.0)
                    cnt = np.clip(hi - lo + 1.0, 0.0, None) / float(max(1, L - F + 1))
                    V[:, b] += cnt * e2
                AV = A * V
                var = np.maximum((A * AV).sum(axis=1), 1e-12)
                s = np.sqrt(var)
                lnf = np.log(np.maximum(self.fair, 1e-9))
                z = (lnf[j] - self.r_lf0[use]) / s
                z = np.clip(z, -8.0, 8.0)
                Ph = np.clip(_Phi(z), 1e-12, 1.0 - 1e-12)
                ph = np.exp(-0.5 * z * z) / _SQ2PI
                xs = np.where(sc > 0, x, 1.0 - x)
                Pp = xs * Ph / (xs * Ph + (1.0 - xs) * (1.0 - Ph))
                E = Pp * (s * ph / Ph) + (1.0 - Pp) * (-s * ph / (1.0 - Ph))
                D = ((E / var)[:, None] * AV).sum(axis=0) * self.shrink
                smax = np.sqrt((2.0 / np.pi) * self._sig2_win())          # tanh saturation
                D = smax * np.tanh(D / smax)
        Pb = self.fair[self.bcol]
        A_all = self.W * Pb[None, :] / np.maximum(self.fair[:, None], 1e-9)
        A_all[self.bcol, :] = np.eye(self.nbase)
        pd = A_all @ D
        self._dr = (D, pd)
        self._dr_key = self._tk_key
        return self._dr

    def _overlay(self, pos):
        D, pd = self._drift()
        f_bps = pd * 1e4 * self.ovl_shrink - self.risk_skew
        thr = self.ovl_buffer + 2.0
        order = np.argsort(-np.abs(f_bps))
        g_pos = self.G @ pos
        fr = self.ovl_cap_frac
        trades = []
        # pending (standing) quotes, worst case all fill, product and group
        pend_up, pend_dn, gp_pos, gp_neg = {}, {}, {}, {}
        for pi_, ps_ in list(self.cur_open.values()) + [(i,d) for i,d,_ in self.unres.values()]:
            if ps_ > 0: pend_up[pi_] = pend_up.get(pi_, 0.0) + ps_
            else: pend_dn[pi_] = pend_dn.get(pi_, 0.0) + ps_
            for kk_, w_ in self.prod_groups[pi_]:
                if w_ * ps_ > 0: gp_pos[kk_] = gp_pos.get(kk_, 0.0) + w_ * ps_
                else: gp_neg[kk_] = gp_neg.get(kk_, 0.0) + w_ * ps_
        for j in order:
            fj = float(f_bps[j])
            if abs(fj) < thr:
                break
            if not self.tradable[j] or self.tick_g - self.last_ovl.get(int(j), -10 ** 9) < self.ovl_cool:
                continue
            if self.ov_scope == 1 and not self.is_base[j]:     # idea 34: independents only
                continue
            if self.ov_scope == 2 and self.is_base[j]:         # idea 34: formula products only
                continue
            side = 1.0 if fj > 0 else -1.0
            disp = side * self.imp[j] * 1e4                    # screen already moved our way, bps (positive = chase)
            if self.chase_bps > 0.0 and disp >= self.chase_bps:    # idea 30: chase veto
                continue
            prem = float(np.clip(disp, -3.0, 20.0))
            if disp >= self.prem_hi_thr:                       # idea 30: heavier premium on large displacement
                prem *= self.prem_hi_mult
            k = max(100.0, float(self.liq[j]))
            net = abs(fj) - self.ovl_buffer - prem
            n = math.floor(k * (net / (1.0 + self.ovl_exit) - float(self.fee_bps[j])) / 1e4)
            if self.ex_a and side * pos[j] < 0:                # idea 17 A: lots that reduce |pos| need no exit haircut
                n_close = math.floor(k * (net - float(self.fee_bps[j])) / 1e4)
                n = max(n, min(n_close, int(abs(pos[j]))))
            if self.ovl_size != 1.0:                           # idea 33: bigger overlay clips
                n = math.floor(n * self.ovl_size)
            n = min(n, self.ovl_nmax)
            if side > 0:
                n = min(n, math.floor(fr * self.cap_long[j] - pos[j]))
                n = min(n, math.floor(0.9 * self.actual_mr[j] - pos[j] - pend_up.get(int(j), 0.0)))
            else:
                n = min(n, math.floor(fr * self.cap_short[j] + pos[j]))
                n = min(n, math.floor(0.9 * self.actual_mr[j] + pos[j] + pend_dn.get(int(j), 0.0)))
            if n < 1:
                continue
            ok = True
            for kk, w in self.prod_groups[j]:                      # group max-risk incl. pending quotes
                dg = w * side * n
                worst = g_pos[kk] + dg + (gp_pos.get(kk, 0.0) if dg >= 0 else gp_neg.get(kk, 0.0))
                if abs(worst) > 0.9 * self.actual_gmr[kk] and abs(worst) > abs(g_pos[kk]):
                    ok = False
                    break
            if not ok:
                continue
            ok = True
            for kk, w in self.prod_groups[j]:
                g1 = g_pos[kk] + w * side * n
                if abs(g1) > fr * self.g_cap[kk] and abs(g1) > abs(g_pos[kk]):
                    ok = False
                    break
            if not ok:
                continue
            qty = round_lot(float(n), self.lot[j])
            if qty <= 0:
                continue
            trades.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty)))
            pos[j] += side * qty
            for kk, w in self.prod_groups[j]:
                g_pos[kk] += w * side * qty
            self.last_ovl[int(j)] = self.tick_g
            self.stats["ovl_trades"] += 1
            self.stats["ovl_lots"] += int(qty)
            if self.diag:
                self._d32_enter(int(j), side, disp)
            if len(trades) >= self.ovl_max_trades:
                break
        return trades
'''
import types as _types
_jsv112_core = _types.ModuleType("_jsv112_core")
exec(compile(_JSV112_CORE_SRC, "jsv112_core", "exec"), _jsv112_core.__dict__)
_CorePnL = _jsv112_core._CorePnL

_V14 = Dealer
class Dealer(_V14):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.core = _CorePnL()
        self.core_errors = 0
        self.core_batches = 0
        self.core_accepted = 0
        self.core_guarded = 0
        self._core_clock_iv = None
        self._core_clock_start = None
        self._core_last = -1
        self._core_map = None
        # Core normally trades in hedge(); no duplicate early speculative engine.
        self.on_market = None
        self.oit_endgame = False

    def _observe_core(self, orders, market):
        c = self.core
        iv = int(market.get('interval_id') or 1)
        now = time.time()
        if self._core_clock_iv != iv:
            self._core_clock_iv, self._core_clock_start = iv, now
        sec = float(market.get('interval_seconds', 5.) or 5.)
        tpi = max(1, int(round(sec/.5)))
        # Prefer elapsed time from published deadline when sane; local anchor otherwise.
        dt = now-self._core_clock_start
        deadline = market.get('closes_at')
        if deadline is not None and -0.5 <= float(deadline)-now <= sec+0.5:
            dt = sec-(float(deadline)-now)
        clock = (iv-1)*tpi + min(tpi-1,max(0,int(math.floor(dt/.5+1e-6))))
        c.clock_tick = max(self._core_last, clock)
        self._core_last = c.clock_tick
        c._tick(market)
        c._ingest(orders)
        if self._core_map is None and self.ready:
            self._core_map = np.array([self.idx[p] for p in c.names],int)

    def quote(self, orders, market, portfolio):
        # V14 handles every detail of RFQ acquisition and hold-vs-hedge plan.
        out = super().quote(orders,market,portfolio)
        try:
            self._observe_core(orders,market)
            self.core.cur_open = {o['order_id']:(self.core.ix[o['product_id']],float(o['quantity'])*(-1 if o['side']=='BUY' else 1)) for o in orders if out.get(o['order_id']) is not None}
        except Exception:
            self.core_errors += 1
            if self.strict: raise
        return out

    def on_customer_result(self, result):
        self.core.cur_open.pop(result.get('order_id'),None)
        self.core.unres.pop(result.get('order_id'),None)
        return super().on_customer_result(result)

    def _band(self, market, F, screen, tgt, capL, capS, left, add):
        # Retain V14 breach governor, mandatory risk reductions, customer hedges, and routing.
        if left <= self.core.ovl_stop_iv or (self.gov and self._bc >= 4): return
        try:
            self._observe_core(market.get('active_orders') or [],market)
            c=self.core; c._update_caps(market); c.tick_g=c.clock_tick
            ix=self._core_map
            if ix is None: return
            # Retain V14 Riccati only as its original bounded risk skew, using Core alpha.
            _,pd=c._drift(); mu=np.zeros(len(tgt));mu[ix]=pd*1e4
            c.risk_skew=self._hy_inventory(tgt,mu,capL,capS,market)[ix] if self.hy_ric else np.zeros(len(ix))
            # Donor overlay works on a copy; V14 add() owns the actual batch state.
            pending=np.zeros(len(tgt)); down=np.zeros(len(tgt))
            for i,d in list(c.cur_open.values())+[(i,d) for i,d,_ in c.unres.values()]:
                if d>0: pending[ix[i]]+=d
                else: down[ix[i]]+=d
            pos=tgt[ix].copy()
            proposed=c._overlay(pos)
            self.core_batches += bool(proposed)
            # Bound every speculative leg against current published limits and all outstanding RFQs.
            G=self.Gm@tgt
            hi=self.Gm.clip(min=0)@pending+self.Gm.clip(max=0)@down
            lo=self.Gm.clip(min=0)@down+self.Gm.clip(max=0)@pending
            frac=.5 if self.gov and self._bc>=2 else 1.
            for product,side,q in proposed:
                i=self.idx[product]; s=1. if side=='BUY' else -1.
                max_i=min(capL[i] if s>0 else capS[i],self.mr[i])*frac
                worst=tgt[i]+(pending[i] if s>0 else down[i]);room=max(0.,max_i-s*worst)
                q=min(q,room)
                for gi,w in self.p_groups[i]:
                    v=w*s
                    if not v:continue
                    gr=self.groups[gi]; gl=min(gr['int'],gr['mr'])*frac
                    if left<=self.alpha_glide:gl=min(gl,gr['ses'])
                    g=G[gi]+(hi[gi] if v>0 else lo[gi]);sg=1. if v>0 else -1.
                    q=min(q,max(0.,(gl-sg*g)/abs(v)))
                if left<=self.alpha_glide:q=min(q,max(0.,(self.ses_long[i] if s>0 else self.ses_short[i])-s*worst))
                q=round_lot(q,self.lot[i])
                if q<=0:self.core_guarded+=1;continue
                before=float(tgt[i]);add(i,s*q);d=float(tgt[i])-before
                if d:
                    G+=self.Gm[:,i]*d
                    self.band_q[i]=self.band_q.get(i,0.)+d
                    self.core_accepted+=1
            # No donor customer code, no second speculative overlay, no new limit-price rule.
        except Exception:
            self.core_errors+=1
            if self.strict:raise


# ===================================================================== jsv113: skill gate (from r7_v11_beast)
# Order-flow signals are scaled by a lower confidence bound on the session customer-strength factor kappa:
# kappa_lcb = kappa - SG_Z * 0.5/sqrt(kappa_den); below SG_MIN the signal is dropped. Quotes keep the full kappa.
SG_Z, SG_MIN, SG_KP = 1.0, 0.3, 10.0
_J113_SG = Dealer


class Dealer(_J113_SG):
    def __init__(self, **kw):
        kw.setdefault("kappa_prior", SG_KP)
        super().__init__(**kw)
        self.kappa_den = self.kappa_prior * sum((x - 0.5) ** 2 for x in self.cust_x.values())

    def _register_signals(self, orders, F, sig):
        k0 = self.kappa
        try:
            se = 0.5 / math.sqrt(max(self.kappa_den, 1e-9))
            kg = k0 - SG_Z * se
            self.kappa = 0.0 if kg < SG_MIN else min(k0, kg)
            return super()._register_signals(orders, F, sig)
        finally:
            self.kappa = k0
