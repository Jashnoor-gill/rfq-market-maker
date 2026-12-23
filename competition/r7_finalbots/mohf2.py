"""Round 7 dealer bot (parametric; variants are parameter sets). Generated from r7_bot_template.py by
build_bot.py, which injects the constants estimated offline in analysis_r7/.

Value of a fill (bps of fair, per unit):  edge - kappa, with
    kappa = AS(customer, product, holding plan) + marginal inventory cost - basis credit - volume bonus
    AS    = (2x - 1) * sigma_tick * m * sqrt(2 / (40 pi))   (m = ticks of the 40-tick horizon we hold)
Edge: uniform customer-limit rule  e* = max(L_lo, (L_hi + kappa)/2)  (or a learned win curve), declined if
kappa >= L_hi. All quotes of an interval are checked together against product/group interval caps and
max-risk (worst case: every same-side quote fills). Hedging: keep fills by default (warehouse), hold
contrarian fills through their horizon, hedge informed fills when that is cheaper than holding, slice
band excess, glide into session caps at the end.
Allowed imports only (stdlib, numpy, rfq.sdk); never raises; no file access.
"""
import math
import time

import numpy as np

from rfq.sdk import breach_count, impact_fill_price, risk_groups, round_info, round_lot, round_quote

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
                 lam_count=3.0, lam_notional=0.0, oit_endgame=True, endgame_margin_bps=1.0,
                 alpha_mode='band', u_size='rt', u_cap=0.9, early_signal=True,
                 w_inf=0.8, w_neu=0.0, neu_band=0.02, internalize=True, int_w=1.0, lim_tol_bps=None,
                 tick_clock=True, lim_margin_bps=1.0, oit_clock_frac=0.87, gov=True,
                 learn_kappa=True, kappa_prior=100.0, kappa_lo=0.0, kappa_hi=1.6,
                 crowd_aware=False, crowd_alpha=0.02, crowd_cap_bps=30.0,
                 quote_hold_bps=1.0, early_fill_adjust=True, path_cond=True, path_cap=2.0, max_order_lots=None, event_skip=False, event_w=0.3, sig_scale=1.0, band_margin_bps=0.0, band_order=None,
                 lam_adapt=False, lam_min=1.0, lam_max=12.0, lam_margin=0.15, lam_warm=10,
                 fade=False, fade_thr_bps=10.0, fade_mu_max=2.0, fade_rho=0.6, fade_cap=0.5,
                 cap_learn=False, cap_min_obs=3, cap_margin_bps=2.0, cap_fix_imp=False,
                 pc_safe=False, pc_kappa_min=0.7, efa_detect=True, fade_need_oth=False, msg_cap=300,
                 vb_budget=None, vb_warm=10, vb_min_mult=None, inflight_guard=False, inflight_ttl=1.5, lat_thr=0.3, lat_shrink=0.6, kernel_rev=0.0, rev_ticks=100, grid_lo=-10.0, smart_bps=0.0,
                 bfade_cap=50.0, bfade_rho=True, keep_exit=False, keep_max=3.0, unwind_guard=True,
                 adapt_tol=15000.0, adapt_min=0.3, market_once=True, fill_dedupe=True,
                 ric_skew=True, inv_skew=2.0, quote_floor=True, fill_impact=True,
                 bfade_min=0.0, bfade_adapt=False, bfade_w0=20.0, bfade_gmax=1.5,
                 pts_on=True, pts_start=20, pts_margin=0.1, pts_step=1.15, pts_lo=0.5, pts_hi=8.0,
                 pts_nstep=0.25, pts_nhi=3.0, pts_share=0.25):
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
        # moh5 (MOH2_CHANGE_SPEC, built on our own code):
        # tick_clock: time = interval_id x interval_seconds + wall time inside the interval (clipped), so signal expiry
        #   and impact decay stay right even if the runner's clock is faster, slower or frozen relative to the market.
        # lim_margin_bps: signal trades carry a limit at the break-even average price F*exp(+-(|mu| - fee - margin)):
        #   if a rival moved the price first, the trade is rejected instead of paying through the whole move.
        # oit_clock_frac: an update is a clock tick only if >= this share of products moved; everything else (rival
        #   baskets of 200+ products, skipped versions) is rival impact; own trades in the same update are netted out.
        # gov: earlier breach governor (>=2 tighter caps, half signal size; >=4 half size, no signal trades;
        #   >=6 reduce-only quotes and hedge toward 0.6 x the caps).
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
        # max_order_lots: signal trades at most this many lots per product per price update; the band tops up on
        #   later updates as impact decays (R6 leaders: 3-5 lots per order). Risk-cap hedges are not capped.
        # event_skip: no NEW signal trades on products whose log weight on an independent with an open announced
        #   event window exceeds event_w (R6: every team lost money trading in event windows).
        self.max_order_lots = None if max_order_lots is None else float(max_order_lots)
        self.event_skip, self.event_w = bool(event_skip), float(event_w)
        self._ev_iid, self._ev_set = None, set()
        # execution options for band signal trades: sig_scale multiplies the forecast used for SIZING only (the
        #   history calibration of the forecast is 0.88-0.95); band_margin_bps is an extra required edge per lot;
        #   band_order='value' gives group room to the products with the largest expected round-trip profit first.
        self.sig_scale, self.band_margin = float(sig_scale), float(band_margin_bps)
        self.band_order = band_order
        # lam_adapt: every RFQ result names its winner, so rivals' fills and notional are observable. Once per
        #   interval (after lam_warm intervals) the per-fill bonus moves x1.15 up if the best rival is within
        #   lam_margin of us on fills or notional, and /1.10 down if we lead both by more than 2 x lam_margin.
        self.lam_adapt, self.lam_min, self.lam_max = bool(lam_adapt), float(lam_min), float(lam_max)
        self.lam_margin, self.lam_warm = float(lam_margin), int(lam_warm)
        self.vol_own, self.vol_riv, self._la_t = [0.0, 0.0], {}, None
        # fade: on products with NO live signal (|mu| <= fade_mu_max bps), trade against other dealers' push
        #   D = 1e4 ln(screen/F) - own impact when |D| >= fade_thr_bps. Level = round-trip size on an expected
        #   reversion of fade_rho x |D|; top up only (kept like the band; settles at fair); at most fade_cap x the
        #   binding cap; products in risk groups skipped; break-even limit price; off in the closing glide.
        self.fade, self.fade_thr, self.fade_mu_max = bool(fade), float(fade_thr_bps), float(fade_mu_max)
        self.fade_rho, self.fade_cap = float(fade_rho), float(fade_cap)
        # cap_learn: the exchange caps each product's total outstanding log impact at a hidden C (smaller for
        #   more liquid products). A fill whose price moved less than n/k was capped: (1) own impact is booked at
        #   the observed move, not n/k; (2) C_i ~ s ln(price_after / F_i) is recorded; with >= cap_min_obs capped
        #   products, ln C = a + b ln k is fitted for all products; (3) beyond the cap extra lots no longer walk,
        #   so a round trip costs at most 2 fee + 2 C: if |mu| beats that by cap_margin_bps, the band trades up to
        #   the cap-limited room instead of stopping at the uncapped n*.
        self.cap_learn, self.cap_min_obs, self.cap_margin = bool(cap_learn), int(cap_min_obs), float(cap_margin_bps)
        self.cap_obs, self.cap_est, self._cap_dirty = {}, None, False
        self.cap_fix_imp = bool(cap_fix_imp)   # book the observed (capped) move as own impact (tested: hurts)
        # review changes (2026-11-18): pc_safe = unknown path -> linear weight, and no amplification while the learned
        #   customer strength kappa < pc_kappa_min; efa_detect = skip the early-fill adjustment once a fill of last
        #   interval has already arrived (runners that deliver fills before the market); fade_need_oth = fade only
        #   gaps that tracked rival impact explains (same sign, >= 70%), never a product we just traded.
        self.pc_safe, self.pc_kappa_min = bool(pc_safe), float(pc_kappa_min)
        self.efa_detect, self.fade_need_oth, self._cust_fill_iv = bool(efa_detect), bool(fade_need_oth), None
        # msg_cap: the exchange closes the connection above 500 messages per second (PARTICIPANTS 'Message
        #   limits'; the runner does not throttle). Count our outgoing messages over the last second (time.time();
        #   market-paced in the harness). At >= msg_cap: quote() resends nothing new except in the last two ticks
        #   before the match, and hedge() drops limit-priced (signal / fade) trades; cap and closing trades always go.
        self.msg_cap = None if msg_cap is None else int(msg_cap)
        self._msg_t, self._last_q = [], {}
        # vb_budget: spend on customer volume at most this share of the rest of our PnL (Round 6's 7882 and the arena's
        #   top bots spend 17-20%). Spend = -(cumulative edge of our customer fills vs our fair at quote time);
        #   rest = PnL marked at our fair price minus that edge. Once per interval after vb_warm intervals the
        #   volume-bonus multiplier (on lam_count and lam_notional) moves x0.85 if spend > 1.25 x budget, x1.10 if
        #   < 0.75 x budget, x0.7 if the rest is <= 0; clipped to [vb_min_mult, 1] (default min = 1 / lam_count).
        self.vb_budget = None if vb_budget is None else float(vb_budget)
        self.vb_warm = int(vb_warm)
        self.vb_min_mult = (1.0 / max(float(lam_count), 1.0)) if vb_min_mult is None else float(vb_min_mult)
        self.vb_mult, self.cust_edge, self._vb_t = 1.0, 0.0, None
        # inflight_guard: our own ledger of exchange trades sent but not yet filled (per product, FIFO by sign;
        #   cleared by the fill, expired after inflight_ttl seconds if it never fills, e.g. a LIMIT reject). All
        #   sizing uses portfolio position + in-flight, so a runner that calls hedge() while our trades are still in
        #   flight (or delivers them late) can never make us re-send them (team arena tmY: 11-breach halts).
        #   inflight_guard="band": the ledger is added only where duplicates happen (signal band and fade sizing);
        #   limit checks and quotes keep the real position (a phantom from an unseen reject can then only delay a
        #   signal trade, never cause a breach). True / "all": added everywhere.
        self.inflight_mode = "all" if inflight_guard is True else (inflight_guard or None)
        self.inflight_guard, self.inflight_ttl, self._pend = bool(inflight_guard), float(inflight_ttl), {}
        # each sent trade batch gets an id; its ack (fills arrive inside it, then on_ack with item errors) resolves it.
        # on_ack is attached only when the ledger is on (the runner calls only the callbacks a bot defines).
        self._bq, self._bid = [], 0
        # latency-adaptive caps: EWMA of the time from sending a trade batch to its ack. Above lat_thr seconds (a slow
        #   runner: trades land late, after fills we cannot see yet) signal sizes and quote caps shrink to lat_shrink.
        self.lat_thr, self.lat_shrink, self._ack_lat = float(lat_thr), float(lat_shrink), 0.0
        if self.inflight_guard:
            self.on_ack = self._on_ack_impl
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
        self.oit_thresh, self.oit_max_changed = float(oit_thresh_bps) / 1e4, int(oit_max_changed)
        self.alpha_hyst = float(alpha_hyst)
        # oit_endgame: in the closing window, trade against rival impact (e.g. rivals dumping inventory): settlement
        #   is at the impact-free fair price, so a displacement D earns |D| - fee - walk per lot with no exit cost
        self.oit_endgame, self.endgame_margin = bool(oit_endgame), float(endgame_margin_bps)
        # points bonuses (non-informed flow only): lam_count cash per filled RFQ (favours small RFQs, order-count
        #   ranking), lam_notional bps of notional (customer-notional ranking)
        self.lam_count, self.lam_notional = float(lam_count), float(lam_notional)
        self.oth = None
        self.prev_screen, self.prev_pv = None, None
        self.own_pending = set()
        self.strict = bool(strict)               # tests only: re-raise internal errors instead of failing safe
        # moh13 (team bot v11 lessons, own implementation on this engine):
        # bfade_cap: the band edge is the expected move minus the screen's displacement from the impact-free fair,
        #   e = mu - D (D capped at +-bfade_cap bps). bfade_rho: a displacement against the drift (or with no drift)
        #   only counts by the share that reverts over the 40-tick hold, rho = 1 - 0.5^(hold / half-life).
        #   Every product can be faded, not only those without a signal.
        # keep_exit: trim a position (<= keep_max lots per call) above the level the remaining edge still pays for,
        #   k (|e| + fee) / 2e4, never into a push. unwind_guard: hedge-plan and slice trades wait while the
        #   screen is pushed against them. adapt_tol: shrink signal sizes while the session PnL is negative.
        # market_once: at most one on_market signal batch per interval (some runners call on_market twice).
        # fill_dedupe: ignore an exact repeat of a fill already seen (some runners deliver fills twice).
        self.bfade_cap, self.bfade_rho = float(bfade_cap), bool(bfade_rho)
        self.keep_exit, self.keep_max, self.unwind_guard = bool(keep_exit), float(keep_max), bool(unwind_guard)
        self.adapt_tol, self.adapt_min, self.market_once = float(adapt_tol), float(adapt_min), bool(market_once)
        self.fill_dedupe, self._fills_seen, self._om_iv, self._pnl = bool(fill_dedupe), set(), None, 0.0
        # moh14 (HYBRID-BEAST lineage, via the team bot v11; the user lifted the rule for moh14):
        # ric_skew: a 4-step finite-horizon LQ (Riccati) plan of normalised inventory, state (x, own transient
        #   impact z), forecast weights .4/.3/.2/.1 of the remaining move; the band edge loses a skew of up to
        #   0.75 bp per cap of inventory above the planned path (needs bfade_cap > 0).
        # inv_skew: quotes lean toward the desired signal position and away from factor risk (cost of the change
        #   in (Q - desired)^2 and in the factor exposure, x inv_skew, clipped to [-min(hedge cost, 3), 4] bps).
        # quote_floor: a held (unchanged) quote is re-sent only while its edge is still >= its reservation cost.
        self.ric_skew, self.inv_skew, self.quote_floor = bool(ric_skew), float(inv_skew), bool(quote_floor)
        self.ric_iv, self.ric_target, self.q_floor = None, None, {}
        # fill_impact: own impact is booked from each exchange fill (observed screen change price_before ->
        #   price_after when smaller than the model's q/k) instead of at send; if the screen update of this fill
        #   was already seen (and counted as rival impact) it is taken back out of the rival tracker.
        self.fill_impact = bool(fill_impact)
        # moh15: bfade_min / bfade_adapt (see _fade_learn)
        self.bfade_min, self.bfade_adapt = float(bfade_min), bool(bfade_adapt)
        self.bfade_w0, self.bfade_gmax = float(bfade_w0), float(bfade_gmax)
        self._fl_iv, self._fl_g, self._fl_ev = None, 1.0, []
        self._fl_sxy = self._fl_sxx = self._fl_sxxr = 0.0
        # pts_on: ranking-aware volume bonus (see _pts_update)
        self.pts_on, self.pts_start, self.pts_margin = bool(pts_on), int(pts_start), float(pts_margin)
        self.pts_step, self.pts_lo, self.pts_hi = float(pts_step), float(pts_lo), float(pts_hi)
        self.pts_nstep, self.pts_nhi, self.pts_share = float(pts_nstep), float(pts_nhi), float(pts_share)
        self.pts_n, self.pts_x, self.pts_me, self.pts_spend, self.pts_iv = {}, {}, None, 0.0, None
        self.smart_bps = float(smart_bps)        # extra edge (bps) on RFQs from informed customers (R6 2792 lesson)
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
        mult = np.array([float(prods[p].get("multiplier", 1.0) or 1.0) for p in self.P])
        self.Emat = self.X * mult[:, None]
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
            cap = self.path_cap
            if self.pc_safe and self.learn_kappa and self.kappa < self.pc_kappa_min:
                cap = 1.0                                   # customers weaker than the prior: never amplify
            for (V, ii, sd, xx, lf0, sgi) in chunks:
                m = sd * (lF[ii] - lf0)
                tau = sgi * math.sqrt(rr)
                ok = np.isfinite(m) & (tau > 0)
                z = np.where(ok, m / np.where(tau > 0, tau, 1.0), 0.0)
                phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
                D = xx * self._ncdf(z) + (1.0 - xx) * self._ncdf(-z)
                scale = phi / np.maximum(D, 1e-12) * math.sqrt(math.pi * H_TICKS / 2.0) / math.sqrt(rr)
                if self.pc_safe:
                    scale = np.where(ok, np.clip(scale, 0.0, cap), 1.0)     # unknown path -> linear weight
                else:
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
        Q = np.array([float(pos.get(p, 0.0)) for p in self.P])
        if self.inflight_mode == "all":
            Q = Q + self._pend_vec()
        return Q

    def _pend_vec(self):
        """In-flight signed quantity per product (expired entries dropped)."""
        v = np.zeros(len(self.P))
        if self._pend:
            now = time.time()
            for i in list(self._pend):
                lst = [e for e in self._pend[i] if now - e[1] <= self.inflight_ttl]
                if lst:
                    self._pend[i] = lst
                    v[i] = sum(e[0] for e in lst)
                else:
                    del self._pend[i]
        return v

    def _note_sent(self, items):
        """Record exchange trades we are about to send as one batch (inflight_guard)."""
        now = time.time()
        self._bid += 1
        bid, any_ = self._bid, False
        for it in items or []:
            if not isinstance(it, dict):                      # hedge() returns (product, side, qty[, limit]) tuples
                it = dict(zip(("product_id", "side", "quantity", "limit_price"), it))
            i = self.idx.get(it.get("product_id"))
            if i is None:
                continue
            q = float(it.get("quantity") or 0.0)
            if q > 0:
                self._pend.setdefault(i, []).append((q if it.get("side") == "BUY" else -q, now, bid))
                any_ = True
        if any_:
            self._bq.append(bid)

    def _lat_factor(self):
        return self.lat_shrink if (self.inflight_guard and self._ack_lat > self.lat_thr) else 1.0

    def _one_per_product(self, items):
        """Drop trades on products that still have an unresolved order in flight (never stack orders)."""
        if not self._pend:
            return items
        self._pend_vec()                                       # drop expired entries
        keep = []
        for it in items:
            pid = it.get("product_id") if isinstance(it, dict) else it[0]
            if self.idx.get(pid) not in self._pend:
                keep.append(it)
        return keep

    def _on_ack_impl(self, ack):
        """A trade batch's ack: its fills were already delivered (on_fill); anything left of it was rejected."""
        try:
            if "executions" in ack or (ack.get("status") == "rejected" and ack.get("code") != "STALE_QUOTE"
                                       and "order_id" not in ack):
                if self._bq:
                    bid = self._bq.pop(0)
                    t0 = next((e[1] for lst in self._pend.values() for e in lst if e[2] == bid), None)
                    if t0 is not None:
                        self._ack_lat += 0.05 * (max(0.0, time.time() - t0) - self._ack_lat)
                    for i in list(self._pend):
                        lst = [e for e in self._pend[i] if e[2] != bid]
                        if lst:
                            self._pend[i] = lst
                        else:
                            del self._pend[i]
        except Exception:
            pass
        return None

    def _note_filled(self, i, signed):
        lst = self._pend.get(i)
        if not lst:
            return
        left = abs(signed)
        out = []
        for q, t0, bid in lst:
            if left > 0 and q * signed > 0:
                take = min(abs(q), left)
                left -= take
                rest = abs(q) - take
                if rest > 1e-9:
                    out.append((rest if q > 0 else -rest, t0, bid))
            else:
                out.append((q, t0, bid))
        if out:
            self._pend[i] = out
        else:
            self._pend.pop(i, None)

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
            if self.lam_adapt:
                self._adapt_lam(market)
            if self.vb_budget is not None:
                self._budget_vb(market, portfolio)
            out = self._quote(orders, market, portfolio)
            if self.quote_hold is not None and self.tick_clock:
                out = self._hold_quotes(out, market)
            if self.msg_cap is not None:
                out = self._msg_guard_quotes(out, market)
            return out
        except Exception:
            if self.strict:
                raise
            try:
                return {o["order_id"]: None for o in orders}
            except Exception:
                return {}

    def _msg_busy(self):
        now = time.time()
        while self._msg_t and now - self._msg_t[0] > 1.0:
            self._msg_t.pop(0)
        return len(self._msg_t) >= self.msg_cap

    def _msg_guard_quotes(self, out, market):
        """Message-rate guard for quote(): a changed quote set is one message."""
        changed = any(self._last_q.get(oid) != px for oid, px in out.items())
        if not changed:
            return out
        if self._msg_busy():
            iid = int(market.get("interval_id") or 0)
            isec = 10.0 * self.tick_s
            final = (self.sim_now - iid * isec) >= isec - 2.0 * self.tick_s - 1e-9
            if not final:                                   # keep what was last sent; nothing goes out
                return {oid: self._last_q.get(oid) for oid in out}
        self._msg_t.append(time.time())
        self._last_q = dict(out)
        return out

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
            fl = self.q_floor.get(oid, -math.inf) if self.quote_floor else -math.inf
            if prev is not None and not final and f > 0 and prev[1] > 0 \
                    and abs(math.log(f / prev[1])) * 1e4 < self.quote_hold \
                    and (lf is None or (prev[0] / f - 1.0) * 1e4 * lf[1] >= fl):
                out[oid] = prev[0]
            else:
                self.q_sent[oid] = (px, f)
        return out

    def _pts_update(self, market, portfolio):
        """Once per interval: step the order / notional bonuses toward a lead in both rankings, within the budget."""
        if not self.pts_on:
            return
        try:
            t = market.get("interval_id")
            if t is None or self.pts_iv == t or int(t) < self.pts_start or self.pts_me is None:
                return
            self.pts_iv = t
            others = [w for w in self.pts_n if w != self.pts_me]
            if not others:
                return
            pnl = float((portfolio or {}).get("pnl", 0.0) or 0.0)
            ok = self.pts_spend < self.pts_share * max(pnl, 0.0)
            mo, mx = self.pts_n.get(self.pts_me, 0), self.pts_x.get(self.pts_me, 0.0)
            ro = max(self.pts_n[w] for w in others)
            rx = max(self.pts_x.get(w, 0.0) for w in others)
            if ok and mo < (1.0 + self.pts_margin) * ro:
                self.lam_count = min(self.pts_hi, max(self.lam_count, self.pts_lo) * self.pts_step)
            elif not ok or mo > (1.0 + 2.0 * self.pts_margin) * ro:
                self.lam_count = max(self.pts_lo, self.lam_count / self.pts_step)
            if ok and mx < (1.0 + self.pts_margin) * rx:
                self.lam_notional = min(self.pts_nhi, self.lam_notional + self.pts_nstep)
            elif not ok or mx > (1.0 + 2.0 * self.pts_margin) * rx:
                self.lam_notional = max(0.0, self.lam_notional - self.pts_nstep)
        except Exception:
            if self.strict:
                raise

    def _quote(self, orders, market, portfolio):
        if not self.ready:
            self._setup(market)
        F, V, b, sig, screen = self._fair(market)
        self._interval_tick(market, F)
        self._pts_update(market, portfolio)
        Q = self._positions(portfolio)
        if self.inflight_mode == "band" and self._pend:     # quotes: count in-flight trades that add exposure
            pv = self._pend_vec()
            Q = Q + np.where(pv * Q >= 0, pv, 0.0)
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
        shrink *= self._lat_factor()                         # slow runner: quote caps shrink too
        settle_row = 10 * self.N + 13
        deadline = 10 * t - 1
        m_hold = max(1, min(H_TICKS - 9, settle_row - deadline))
        grid = np.arange(self.grid_lo, 40.01, 0.5)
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
        if self.inv_skew:
            mu_rem_q = self._mu_remaining() * 1e4 if self.alpha else np.zeros(len(Q))
            with np.errstate(divide="ignore", invalid="ignore"):
                prem_q = np.nan_to_num(np.clip(np.log(screen / F) * 1e4, -self.bfade_cap, self.bfade_cap))
            rho_q = 1.0 - np.exp(-LN2 * H_TICKS * self.tick_s / np.maximum(self.hl, 0.1))
            edge_q = mu_rem_q - np.where(mu_rem_q * prem_q > 0, prem_q, rho_q * prem_q)
            qcap = np.maximum(1.0, np.minimum(np.minimum(self.int_long, self.int_short), self.mr))
            desired = np.sign(edge_q) * np.minimum(0.75 * qcap, np.maximum(0.0, self.k * (np.abs(edge_q) - 2 * self.fee) / 2e4 - 0.5))
            fac = self.Emat * (F[self.ind_idx] * self.sig_ind)[None, :]
            fac = np.nan_to_num(fac)
            fe = Q @ fac
            fnorm = np.maximum(np.einsum("ij,ij->i", fac, fac), 1e-12)
            risk_slope = (fac @ fe) / fnorm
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
            if self.inv_skew:
                old = Q[i] - desired[i]; new = old + d
                tchg = (new * new - old * old) / (2 * q * qcap[i])
                fchg = (2 * d * risk_slope[i] + d * d) / (2 * q * qcap[i])
                hold_cost += float(np.clip(self.inv_skew * (0.75 * tchg + 0.25 * fchg), -min(hc, 3.0), 4.0))
                hedge_cost += float(np.clip(s * prem_q[i], -3.0, 5.0))
                if a > 0.005 and abs(Q[i] + d) < abs(Q[i]):
                    hold_cost -= min(1.0, hc * 0.25) * min(1.0, abs(Q[i]) / q)
            if self.hedge_mode == "now":
                plan, kappa = "hedge", hedge_cost
            elif a > 0.005 and self.informed_policy == "hedge":
                plan, kappa = "hedge", hedge_cost
            elif a > 0.005:
                plan, kappa = ("hedge", hedge_cost) if hedge_cost < hold_cost else ("hold", hold_cost)
            else:
                plan, kappa = "hold", hold_cost
            if a > 0.005 and self.smart_bps:
                kappa += self.smart_bps
            if a <= 0.005:
                kappa -= self.lam + self.vb_mult * (self.lam_notional + (1e4 * self.lam_count / (F[i] * q) if self.lam_count else 0.0))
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
                self._refit_curves(t, grid)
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
                val = S_L * S_c * (grid - kappa)
                j = int(np.argmax(val))
                if val[j] <= 0:
                    continue
                delta = grid[j]
                if self.explore > 0:
                    delta = delta + self.rng_explore.uniform(-self.explore, self.explore)
                    j = int(np.clip(np.searchsorted(grid, delta), 0, len(grid) - 1))
                    if delta <= kappa:
                        continue
                pf = float((S_L * (S_c if np.ndim(S_c) else np.ones_like(grid)))[j])
            else:
                if kappa >= self.L_hi:
                    continue
                delta = max(self.L_lo, 0.5 * (self.L_hi + kappa))
                pf = min(1.0, (self.L_hi - delta) / max(self.L_hi - self.L_lo, 1e-9))
            delta = min(max(delta, self.d_min), self.d_max)
            value = pf * (delta - kappa) * F[i] * q / 1e4
            if value <= self.min_value:
                continue
            price = F[i] * (1.0 + s * delta / 1e4)
            if not price > 0:
                continue
            px = round_quote(price, self.tick[i], o["side"])
            cands.append((value / q, oid, i, d, plan, px, delta, s))
            self.q_pf[oid] = pf
            if self.quote_floor:
                self.q_floor[oid] = kappa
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
        self.q_floor = {}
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
        self.holds = [h for h in self.holds if h[2] > t]

    # ------------------------------------------------------------------ hedge
    def hedge(self, market, portfolio):
        try:
            out = self._hedge(market, portfolio)
            if self.msg_cap is not None and out:
                if self._msg_busy():                         # keep only trades without a limit price
                    out = [it for it in out if (("limit_price" not in it) if isinstance(it, dict) else len(it) < 4)]
                if out:
                    self._msg_t.append(time.time())
            if self.inflight_guard and out:
                out = self._one_per_product(out)
                if out:
                    self._note_sent(out)
            return out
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

        disp_g = (self.oth + self.imp) if self.oit else self.imp
        cap_g = np.minimum(np.minimum(self.int_long, self.int_short), self.mr)

        def guard_ok(i, amt):                          # unwind_guard: do not trade into a push
            if not self.unwind_guard or closing or abs(tgt[i]) > 0.85 * cap_g[i]:
                return True
            return not (amt * disp_g[i] > 1e-4)

        def slice_ok(i):
            sl = max(1.0, round(self.slice_scale * (1 if self.k[i] <= 5000 else (2 if self.k[i] <= 10000 else 3))))
            return sl, abs(self.imp[i]) * self.k[i] < 0.5 * sl

        if self.hedge_mode == "now":
            for i in np.nonzero(Q)[0]:
                add(i, -Q[i])
            self.hedge_q = {}
        else:
            # 1. hedge-plan fills (informed flow we chose to externalise), on the customer book
            later = {}
            for i, qh in list(self.hedge_q.items()):
                cb = tgt[i] - A[i]
                if qh and cb * qh < 0:
                    amt = -min(abs(qh), abs(cb)) * (1 if cb > 0 else -1)
                    if guard_ok(i, amt):
                        add(i, amt)
                    else:
                        later[i] = qh
            self.hedge_q = later
            # 2. hard caps for the next checkpoint (interval caps; session caps in the closing window)
            capL = np.where(closing, self.ses_long, self.int_long)
            capS = np.where(closing, self.ses_short, self.int_short)
            capL = np.minimum(capL, self.mr)
            capS = np.minimum(capS, self.mr)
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
                self._fade(F, screen, tgt, capL, capS, left, add)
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
        """Expected log move of our own order, recorded when the order is SENT (the live runner may publish the
        resulting price update before our fill callback); the rival tracker nets it out of the next update."""
        if self.fill_impact:
            return
        if self.oit_clock_frac is not None and self.k[i] < 1e8:
            self.own_dimp[i] = self.own_dimp.get(i, 0.0) + float(signed) / self.k[i]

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
            if self.early_fill_adjust and self.exp_fill_all[0] == t - 1 and self.exp_fill_all[1] is not None                     and not (self.efa_detect and self._cust_fill_iv == t - 1):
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
            self._fade(F, screen, tgt, capL, capS, left, add)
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
                if self.inflight_guard:
                    batch = self._one_per_product(batch)
                    if not batch:
                        return None
                    self._note_sent(batch)
                self._om_iv = market.get("interval_id")
                return [{"type": "trades", "trades": batch}]
        except Exception:
            if self.strict:
                raise
        return None

    def _event_products(self, market):
        """Products with |log weight| > event_w on an independent whose announced event window is open now."""
        iid = int(market.get("interval_id") or 0)
        if self._ev_iid == iid:
            return self._ev_set
        out = set()
        try:
            evs = market.get("events") or []
            if evs and self.cache_w is not None:
                pos = {b: k for k, b in enumerate(self.ind)}
                for e in evs:
                    j = pos.get(e.get("product_id"))
                    if j is None:
                        continue
                    if int(e.get("first_interval", 10 ** 9)) <= iid <= int(e.get("last_interval", -1)):
                        out.update(np.nonzero(np.abs(self.cache_w[:, j]) > self.event_w)[0].tolist())
        except Exception:
            out = set()
        self._ev_iid, self._ev_set = iid, out
        return out

    def _fade(self, F, screen, tgt, capL, capS, left, add):
        """Trade against other dealers' screen pushes on products with no live signal (see fade above)."""
        if not self.fade or left <= self.alpha_glide or (self.gov and self._bc >= 2):
            return
        mu_arr = self._mu_remaining() * 1e4
        with np.errstate(all="ignore"):
            D = (np.log(screen / F) - self.imp) * 1e4
        ok = np.isfinite(D) & (np.abs(D) >= self.fade_thr) & (np.abs(mu_arr) <= self.fade_mu_max)
        if self.fade_need_oth and self.oth is not None:
            O = self.oth * 1e4
            ok &= (np.sign(O) == np.sign(D)) & (np.abs(O) >= 0.7 * np.abs(D))
        cand = np.nonzero(ok)[0]
        pend = self._pend_vec() if self.inflight_mode == "band" else None
        for i in cand.tolist():
            if self.fade_need_oth and i in self.own_pending:
                continue
            k = float(self.k[i])
            if k >= 1e8 or self.p_groups[i]:
                continue
            side = -1.0 if D[i] > 0 else 1.0
            e = self.fade_rho * abs(float(D[i]))
            n = math.floor((k * (e - 2 * float(self.fee[i])) / 1e4 - 1.0) / 2.0)
            pi = float(pend[i]) if pend is not None else 0.0
            ti = float(tgt[i]) + pi
            ti_room = float(tgt[i]) + (pi if pi * side > 0 else 0.0)
            need = n - side * ti
            if n < 1 or need < 1:
                continue
            cap_side = float(capL[i] if side > 0 else capS[i])
            room = self.fade_cap * self._lat_factor() * min(cap_side, float(self.mr[i])) - side * ti_room
            q = min(need, math.floor(max(0.0, room)))
            if q >= 1:
                add(i, side * q)
                if self.lim_margin is not None:
                    self._lim_px[i] = float(F[i] * math.exp(side * (e - float(self.fee[i]) - self.lim_margin) / 1e4))

    @staticmethod
    def _riccati_path(x0, forecast, diag, rho, persistence, horizon):
        """Finite-horizon affine LQ recursion, one product at a time (vectorised): state y = (x, z), x normalised
        inventory, z own transient impact; y' = A y + B u, A = diag(1, persistence), B = (1, 1). Stage loss
        0.5 diag x'^2 - forecast x' + 0.5 qz z'^2 + 0.5 R u^2. Returns the planned inventory path."""
        forecast = forecast[:max(1, int(horizon))]
        H, n = forecast.shape
        P = np.zeros((n, 2, 2)); pv = np.zeros((n, 2)); K = np.zeros((H, n, 2)); kk = np.zeros((H, n))
        a = np.column_stack((np.ones(n), persistence))
        Qm = np.zeros_like(P); Qm[:, 0, 0] = diag; Qm[:, 1, 1] = rho * (1.0 - persistence ** 2)
        R = rho + 1.5
        for t in range(H - 1, -1, -1):
            M = P + Qm
            v = pv.copy(); v[:, 0] -= forecast[t]
            g = M.sum(axis=1) * a
            den = np.maximum(R + M.sum(axis=(1, 2)), 1e-9)
            bsum = v.sum(axis=1)
            K[t] = g / den[:, None]; kk[t] = bsum / den
            P = M * a[:, :, None] * a[:, None, :] - g[:, :, None] * g[:, None, :] / den[:, None, None]
            pv = v * a - g * kk[t, :, None]
        state = np.column_stack((x0, np.zeros(n))); path = np.empty((H, n))
        for t in range(H):
            u = -(K[t] * state).sum(axis=1) - kk[t]
            state = state * a + u[:, None]; path[t] = state[:, 0]
        return path

    def _ric_inventory(self, pos, mu, capL, capS, market):
        """Band-edge skew (bps) for inventory above the Riccati-planned path, refreshed once per interval."""
        cap = np.maximum(np.minimum(capL, capS), 1.0)
        if self.ric_iv != market.get("interval_id") or self.ric_target is None:
            persistence = np.clip(np.exp(-LN2 * 5.0 / np.maximum(self.hl, 0.1)), 0.01, 0.999)
            forecast = np.array([0.4, 0.3, 0.2, 0.1])[:, None] * mu[None, :]
            risk = 8.0 * np.clip(self.cache[3] / 30.0, 0.7, 2.0)
            rho = 2.0 + np.clip(cap / np.maximum(self.k, 1.0) * 1e4 * 0.15, 0.0, 12.0)
            path = self._riccati_path(np.clip(pos / cap, -1.5, 1.5), forecast, risk, rho, persistence, 4)
            self.ric_target = np.clip(path[0], -1.0, 1.0) * cap
            self.ric_iv = market.get("interval_id")
        excess = np.maximum(0.0, np.abs(pos) - np.maximum(0.0, np.sign(pos) * self.ric_target))
        return np.sign(pos) * np.minimum(0.75, excess / cap)

    def _fade_learn(self, market, F, screen, dl, rho):
        """Online fade scale g from this session's realised reversion of non-own displacement (once per interval)."""
        iv = market.get("interval_id")
        if iv == self._fl_iv:
            return self._fl_g
        self._fl_iv = iv
        try:
            ivn = int(iv or 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                lse = np.log(screen) - self.imp
            muh = self._mu_over(H_TICKS) if self.alpha else np.zeros(len(self.P))
            keep = []
            for (iv0, idx, ls0, D0, mh0, r0) in self._fl_ev:
                if ivn - iv0 >= 4:
                    y = -(lse[idx] - ls0 - mh0)
                    ok = np.isfinite(y)
                    if ok.any():
                        d, yy, rr = D0[ok], y[ok], r0[ok]
                        self._fl_sxy += float(d @ yy)
                        self._fl_sxx += float(d @ d)
                        self._fl_sxxr += float((d * d) @ rr)
                else:
                    keep.append((iv0, idx, ls0, D0, mh0, r0))
            Dex = dl / 1e4 - self.imp
            idx = np.nonzero(np.isfinite(Dex) & np.isfinite(lse) & (np.abs(Dex) >= 5e-4) & (self.k < 1e8))[0]
            if len(idx):
                keep.append((ivn, idx, lse[idx].copy(), Dex[idx].copy(), muh[idx].copy(), np.asarray(rho)[idx].copy()))
            self._fl_ev = keep[-12:]
            W0 = self.bfade_w0 * 1e-6                      # bfade_w0 pseudo-events of a 10 bp push
            rref = self._fl_sxxr / self._fl_sxx if self._fl_sxx > 0 else float(np.mean(rho))
            beta = (self._fl_sxy + W0 * rref) / (self._fl_sxx + W0)
            self._fl_g = float(min(max(beta / max(rref, 1e-6), 0.0), self.bfade_gmax))
        except Exception:
            if self.strict:
                raise
        return self._fl_g

    def _keep_exit(self, mu_arr, dl, rho, tgt, add):
        """Trim positions above the level the remaining edge still pays for (never into a push)."""
        e_keep = mu_arr - rho * np.clip(dl, -self.bfade_cap, 50.0)
        keep = (np.abs(e_keep) + self.fee) * self.k / 1e4 / 2.0
        pos = np.asarray(tgt, float)
        if self.inflight_mode == "band" and self._pend:
            pos = pos + self._pend_vec()
        hyst = max(1.0, self.alpha_hyst)
        over = np.nonzero((pos * e_keep > 0) & (np.abs(pos) > keep + hyst) & (self.k < 1e8))[0]
        disp_now = (self.oth + self.imp) if self.oit else self.imp
        for i in over.tolist():
            tr = -math.copysign(min(self.keep_max, math.floor(abs(pos[i]) - keep[i])), pos[i])
            if tr and not (tr * disp_now[i] > 1e-4):
                add(i, tr)

    def _band(self, market, F, screen, tgt, capL, capS, left, add):
        """Unified/band signal trades on the total position (alpha_mode "unified" or "band")."""
        ucap = self.u_cap * self._lat_factor()
        if self.gov:                                       # breach governor: halve, then stop, signal trading
            if self._bc >= 4:
                return
            if self._bc >= 2:
                ucap *= 0.5
        mu_arr = self._mu_remaining() * 1e4
        pvk = market.get("price_version")
        endgame = left <= self.alpha_glide
        bf = self.bfade_cap > 0.0
        ascale = 1.0
        if self.adapt_tol > 0.0 and self._pnl < 0.0:
            ascale = max(self.adapt_min, 1.0 + self._pnl / self.adapt_tol)
        el = None
        if bf:
            with np.errstate(divide="ignore", invalid="ignore"):
                dl = np.log(screen / F) * 1e4
            dl = np.where(np.isfinite(dl), dl, 0.0)
            rho = 1.0 - 0.5 ** (H_TICKS * self.tick_s / np.maximum(self.hl, 0.1))
            disp = np.clip(dl, -self.bfade_cap, self.bfade_cap)
            if self.bfade_rho:
                fr = rho
                if self.bfade_adapt:
                    fr = rho * self._fade_learn(market, F, screen, dl, rho)
                against = np.where(np.abs(disp) >= self.bfade_min, fr * disp, 0.0)
                disp = np.where(mu_arr * disp > 0, disp, against)
            e_arr = mu_arr - disp
            if self.ric_skew:
                e_arr = e_arr - self._ric_inventory(np.asarray(tgt, float), mu_arr, capL, capS, market)
            if self.keep_exit:
                self._keep_exit(mu_arr, dl, rho, tgt, add)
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
        evs = self._event_products(market) if self.event_skip else None
        pend = self._pend_vec().tolist() if self.inflight_mode == "band" else None
        capv = self._cap_estimates() if self.cap_learn else None
        if capv is not None:
            capv = capv.tolist()
        if self.band_order == "value":
            cand.sort(key=lambda j: -kk[j] * max(abs(mu[j]) - 2 * fee[j], 0.0) ** 2)
        for i in cand:
            if kk[i] >= 1e8 or kk[i] < self.alpha_min_k or self.u_last.get(i) == pvk:
                continue
            if evs and i in evs:
                continue
            m = (el[i] if bf else mu[i]) * ascale
            side = 1.0 if m > 0 else -1.0
            prem = 0.0
            si, fi = scr[i], Fl[i]
            if not bf and si == si and fi > 0:                        # screen finite (not NaN) and fair positive
                prem = min(max(side * math.log(si / fi) * 1e4, -5.0), 50.0)
            if rt:
                nlot = math.floor((kk[i] * (abs(m) * self.sig_scale - 2 * fee[i] - prem - slip - self.band_margin) / 1e4 - 1.0) / 2.0)
                if capv is not None and capv[i] < 1.0 and abs(m) - 2 * fee[i] - 2e4 * capv[i] - self.cap_margin > 0:
                    nlot = 10 ** 6                         # capped book: extra lots no longer walk -> go to the room
            else:
                nlot = math.floor(kk[i] * (abs(m) - fee[i] - prem - slip) / 1e4)
            if nlot < 1:
                continue
            pi = pend[i] if pend is not None else 0.0
            ti = float(tgt[i]) + pi                       # level: all in-flight counts (no duplicates)
            ti_room = float(tgt[i]) + (pi if pi * side > 0 else 0.0)   # room: only toward the limit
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
            room = lim - side * ti_room
            q = min(nlot, math.floor(max(0.0, room)))
            if self.max_order_lots is not None:
                q = min(q, self.max_order_lots)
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
                    if bf:                                 # break-even vs F with the drift: buy <= F e^(mu - fee - margin)
                        self._lim_px[i] = float(F[i] * math.exp((mu[i] - side * (self.fee[i] + self.lim_margin)) / 1e4))
                    else:
                        self._lim_px[i] = float(F[i] * math.exp(side * (abs(mu[i]) - self.fee[i] - self.lim_margin) / 1e4))
                self.u_last[i] = pvk

    # ------------------------------------------------------------------ callbacks
    def on_fill(self, fill, portfolio=None, exchange=None):
        try:
            if not self.ready:
                return
            i = self.idx.get(fill.get("product_id"))
            if i is None:
                return
            q = float(fill.get("quantity", 0.0))
            signed = q if fill.get("side") == "BUY" else -q
            if self.fill_dedupe:
                fk = (fill.get("source"), fill.get("action_id") or fill.get("order_id"), fill.get("product_id"),
                      fill.get("side"), q, fill.get("price"), fill.get("price_version"))
                if fk in self._fills_seen:
                    return
                if len(self._fills_seen) > 100000:
                    self._fills_seen = set()
                self._fills_seen.add(fk)
            if fill.get("source") == "exchange":
                if self.inflight_guard:
                    self._note_filled(i, signed)
                if self.crowd_aware:
                    ex = self.band_expect.pop(fill.get("product_id"), None)
                    px = fill.get("price")
                    if ex is not None and px and ex[0] == fill.get("side") and ex[1] > 0:
                        sgn = 1.0 if ex[0] == "BUY" else -1.0
                        s_bps = float(np.clip(sgn * (float(px) / ex[1] - 1.0) * 1e4, -50.0, 50.0))
                        self.slip += self.crowd_alpha * (s_bps - self.slip)
                if self.k[i] < 1e8:
                    dimp = signed / self.k[i]
                    if self.cap_learn:
                        dimp = self._cap_observe(i, fill, signed, dimp)
                    if self.fill_impact:
                        b0, a0 = fill.get("price_before"), fill.get("price_after")
                        if b0 and a0 and b0 > 0 and a0 > 0:
                            obs = math.log(float(a0) / float(b0))
                            err = self.tick[i] / min(float(a0), float(b0))
                            if abs(obs) + err < abs(dimp):
                                dimp = math.copysign(abs(obs), dimp)
                        pv = fill.get("price_version")
                        if self.prev_pv is None or pv is None or self.prev_pv <= pv:
                            self.own_dimp[i] = self.own_dimp.get(i, 0.0) + dimp
                        elif self.prev_pv == pv + 1 and fill.get("interval_id") == self.cur_interval:
                            self.oth[i] -= dimp
                    self.imp[i] += dimp
                return
            if self.vb_budget is not None:
                lf = self.last_fair.get(fill.get("order_id"))
                px = fill.get("price")
                if lf is not None and px is not None and lf[0] > 0:
                    self.cust_edge += signed * (float(lf[0]) - float(px))
            plan = self.plans.get(fill.get("order_id"))
            if plan is None:
                return
            self._cust_fill_iv = plan[3]           # publication interval of the latest customer fill received
            kind, _, d, t0 = plan
            if kind == "hedge":
                self.hedge_q[i] = self.hedge_q.get(i, 0.0) - signed
            else:
                self.holds.append([i, signed, t0 + 4])
        except Exception:
            pass

    def _cap_observe(self, i, fill, signed, dimp):
        """Detect a capped exchange fill; return the own impact to book."""
        try:
            pb, pa = float(fill.get("price_before") or 0), float(fill.get("price_after") or 0)
            if pb <= 0 or pa <= 0:
                return dimp
            s = 1.0 if signed > 0 else -1.0
            obs = s * math.log(pa / pb)
            exp_ = abs(signed) / float(self.k[i])
            tol = max(1.5e-4, 0.011 / pb)                       # 1.5 bp or about one price tick
            if exp_ > 2 * tol and obs < exp_ - tol:
                cache = getattr(self, "cache", None)
                if cache is not None and cache[0][i] > 0:
                    c = s * math.log(pa / float(cache[0][i]))
                    if 0.0 < c < 0.05:
                        old = self.cap_obs.get(i)
                        self.cap_obs[i] = c if old is None else 0.5 * (old + c)
                        self._cap_dirty = True
                return s * max(obs, 0.0) if self.cap_fix_imp else dimp
        except Exception:
            pass
        return dimp

    def _cap_estimates(self):
        """Per-product cap (log) from direct observations, else the fitted ln C = a + b ln k; None until enough data."""
        if not self._cap_dirty:
            return self.cap_est
        self._cap_dirty = False
        if len(self.cap_obs) < self.cap_min_obs:
            self.cap_est = None
            return None
        idx = np.array(list(self.cap_obs.keys()))
        lc = np.log(np.array(list(self.cap_obs.values())))
        lk = np.log(np.maximum(self.k[idx], 1.0))
        if np.ptp(lk) > 0.2:
            b, a = np.polyfit(lk, lc, 1)
            b = min(b, 0.0)
        else:
            b, a = 0.0, float(lc.mean())
        est = np.exp(a + b * np.log(np.maximum(self.k, 1.0)))
        lo, hi = max(3e-4, float(np.exp(lc.min())) * 0.5), float(np.exp(lc.max())) * 2.0
        est = np.clip(est, lo, hi)
        est[idx] = np.maximum(np.exp(lc), 3e-4)            # one noisy reading can never claim a cap below 3 bps
        est[self.k >= 1e8] = np.inf
        self.cap_est = est
        return est

    def _budget_vb(self, market, portfolio):
        t = int(market.get("interval_id") or 0)
        if self._vb_t == t:
            return
        self._vb_t = t
        if t < self.vb_warm or not portfolio or getattr(self, "cache", None) is None:
            return
        try:
            pnl = float(portfolio.get("pnl"))
        except Exception:
            return
        F, screen = self.cache[0], self.cache[4]
        pos = portfolio.get("positions") or {}
        adj = 0.0
        for pid, q in pos.items():
            i = self.idx.get(pid)
            if i is not None and q and np.isfinite(F[i]) and np.isfinite(screen[i]):
                adj += float(q) * (float(F[i]) - float(screen[i]))
        rest = pnl + adj - self.cust_edge
        spend = -self.cust_edge
        if rest <= 0:
            self.vb_mult *= 0.7
        elif spend > 1.25 * self.vb_budget * rest:
            self.vb_mult *= 0.85
        elif spend < 0.75 * self.vb_budget * rest:
            self.vb_mult *= 1.10
        self.vb_mult = min(1.0, max(self.vb_min_mult, self.vb_mult))

    def _adapt_lam(self, market):
        t = int(market.get("interval_id") or 0)
        if self._la_t == t:
            return
        self._la_t = t
        if t < self.lam_warm or self.vol_own[0] <= 0 or not self.vol_riv:
            return
        bf = max(v[0] for v in self.vol_riv.values())
        bn = max(v[1] for v in self.vol_riv.values())
        r = max(bf / self.vol_own[0], bn / max(self.vol_own[1], 1e-9))
        if r > 1.0 / (1.0 + self.lam_margin):
            self.lam_count = min(self.lam_max, self.lam_count * 1.15)
        elif r < 1.0 / (1.0 + 2.0 * self.lam_margin):
            self.lam_count = max(self.lam_min, self.lam_count / 1.10)

    def on_customer_result(self, result):
        """Censored observations for the win curves (edges in bps vs our fair at the last quote):
        filled by us at w      -> competitors' best edge C > w (censored), customer limit L >= w
        filled by another at w -> C = w (exact), L >= w
        expired, we quoted d   -> L < d   (other quotes are not revealed)"""
        if self.pts_on:
            try:
                w = result.get("winner")
                if w and result.get("status") == "filled":
                    q = float(result.get("quantity") or 0.0)
                    px = float(result.get("price") or 0.0)
                    self.pts_n[w] = self.pts_n.get(w, 0) + 1
                    self.pts_x[w] = self.pts_x.get(w, 0.0) + q * px
                    if result.get("traded"):
                        self.pts_me = w
                        self.pts_spend += self.lam_count + self.lam_notional * q * px / 1e4
            except Exception:
                if self.strict:
                    raise
        try:
            if self.lam_adapt and result.get("status") == "filled" and result.get("price") is not None:
                nv = float(result["price"]) * float(result.get("quantity") or 0)
                if result.get("traded"):
                    self.vol_own[0] += 1.0
                    self.vol_own[1] += nv
                elif result.get("winner"):
                    v = self.vol_riv.setdefault(result["winner"], [0.0, 0.0])
                    v[0] += 1.0
                    v[1] += nv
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
