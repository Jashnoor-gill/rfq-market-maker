"""jsv_final: hybrid with gentler customer spend (r8 customer engine at order_share 0.20, lead 1.2, as r8_core_v6).
  170-interval test, H8 field, F1: PnL 87.4k (rank 2, best rival 90.8k), orders 3,466 (rank 3), notional $12.1M (rank 1),
  0 breaches, 4,579 points, against 3,788 for jsv_r8_final (PnL rank 1, orders rank 7, notional rank 8).
jsv_r8_hybrid: hybrid. exchange = jsv_r8_final (jsv103_final + breach fix), customer quotes = r8_core_v4 (r8tk/mkhyb2.py)
Why: on the DS lab jsv103_final is PnL rank 1 in 26 of 32 sessions (H7, H8, pranay_final23_8) but buys only 644-2,200
orders; r8_core_v4 buys 5,200-9,400 orders and $16-20M notional with 0.2 breaches but trails on PnL.
Roles:  on_market / hedge -> jsv103 engine only (it trades; the r8 engine never sends exchange orders)
        quote             -> r8_core_v4 engine only (the jsv103 engine never quotes)
        fills / acks / customer results -> both, so each keeps its own state current.
Risk:   every live r8 quote is written into the jsv103 engine's worst-case book (_wc_q), exactly as its own quote()
        wrapper does, so its clamp counts them as fills it cannot see yet; the r8 quotes are also capped at
        0.95 x max_risk per product (team markets have max_risk as low as 15-30).
"""

import math
import time

import numpy as np

from rfq.sdk import breach_count, impact_fill_price, risk_groups, round_info, round_lot, round_quote

IND = ['M001', 'M002', 'M003', 'M004', 'M005', 'M006', 'M007', 'M008', 'M009', 'M010', 'M011', 'M012', 'M013', 'M014', 'M015', 'M016', 'M017', 'M018', 'M019', 'M020', 'M021', 'M022', 'M023', 'M024', 'M025', 'M026', 'M027', 'M028', 'M029', 'M030', 'M031', 'M032', 'M033', 'M034', 'M035', 'M036', 'M037', 'M038', 'M039', 'M040', 'M041', 'M042', 'M043', 'M044', 'M045', 'M046', 'M047', 'M048', 'M049', 'M050']
XF = {"M051":{"M033":1.0,"M032":0.25,"M042":2.0},"M052":{"M033":1.5,"M032":0.375,"M042":3.0,"M015":0.5},"M053":{"M012":1.5,"M038":2.0,"M003":1.0,"M027":0.25},"M054":{"M033":3.75,"M032":0.9375,"M042":7.5,"M015":0.75},"M055":{"M034":1.5},"M056":{"M033":10.5,"M032":2.625,"M042":21.0,"M015":2.5,"M001":1.0,"M034":0.75,"M018":2.0},"M057":{"M022":2.0,"M006":1.0,"M024":0.5,"M042":0.5},"M058":{"M033":1.5,"M032":0.375,"M042":3.0,"M048":0.5},"M059":{"M042":1.5,"M032":1.5,"M045":1.5,"M014":0.5},"M060":{"M012":3.0,"M038":4.0,"M003":2.0,"M027":0.5},"M061":{"M034":3.0},"M062":{"M027":3.0},"M063":{"M010":0.25,"M037":0.25,"M021":0.25},"M064":{"M016":0.5,"M033":3.0,"M032":0.75,"M042":6.0,"M015":1.0,"M049":0.25},"M065":{"M040":0.5},"M066":{"M021":0.25,"M012":1.0,"M001":0.25},"M067":{"M041":1.5,"M016":1.5,"M025":1.0,"M034":2.0,"M038":1.5},"M068":{"M003":1.0,"M032":0.25},"M069":{"M032":2.0,"M037":1.5,"M025":0.25,"M012":1.5,"M038":2.0,"M003":1.0,"M027":0.25},"M070":{"M041":1.0,"M022":1.5},"M071":{"M010":0.75,"M037":0.75,"M021":0.75},"M072":{"M046":1.0,"M019":0.25,"M011":1.0,"M018":0.5},"M073":{"M022":1.5},"M074":{"M044":1.0,"M012":6.5,"M038":8.0,"M003":4.0,"M027":1.0,"M033":1.875,"M032":0.46875,"M042":3.75,"M015":0.375,"M021":0.125,"M001":0.125},"M075":{"M029":0.25,"M003":1.0,"M025":1.5},"M076":{"M041":0.75,"M016":0.75,"M025":0.5,"M034":1.0,"M038":0.75,"M026":0.25,"M042":2.0},"M077":{"M036":0.5},"M078":{"M008":2.0,"M012":3.0,"M038":4.0,"M003":2.0,"M027":0.5},"M079":{"M041":0.375,"M016":0.375,"M025":0.25,"M034":0.5,"M038":0.375,"M026":0.125,"M042":1.0},"M080":{"M003":0.5,"M032":0.125,"M006":0.5,"M050":1.5,"M023":0.5,"M035":1.0},"M081":{"M003":0.5},"M082":{"M008":1.5,"M014":1.5,"M033":2.625,"M032":0.90625,"M042":5.25,"M015":0.625,"M001":0.25,"M034":0.1875,"M018":0.5,"M003":1.0},"M083":{"M008":2.0,"M033":0.375,"M032":0.09375,"M042":0.75,"M048":0.125,"M029":2.0,"M015":0.25,"M028":2.0},"M084":{"M035":1.5},"M085":{"M011":1.0,"M046":0.25,"M045":0.5,"M034":5.0,"M041":1.5,"M016":1.5,"M025":1.0,"M038":1.5,"M026":0.5,"M042":4.0},"M086":{"M014":0.25,"M003":1.0,"M032":0.25,"M038":0.25},"M087":{"M023":1.125,"M003":0.125,"M032":0.03125,"M006":0.125,"M050":0.375,"M035":0.25,"M018":1.0,"M027":4.5},"M088":{"M039":1.0,"M034":0.375,"M006":1.0,"M003":1.5,"M032":0.375},"M089":{"M012":0.5},"M090":{"M040":1.5},"M091":{"M033":2.625,"M032":0.65625,"M042":5.25,"M015":2.625,"M001":0.25,"M034":0.1875,"M018":0.5,"M010":0.5,"M036":1.0},"M092":{"M010":1.0,"M022":0.25,"M029":0.25,"M003":1.0,"M025":1.5,"M015":0.25},"M093":{"M012":0.25,"M015":0.5},"M094":{"M041":2.0},"M095":{"M001":1.0,"M031":0.5,"M023":0.5625,"M003":0.0625,"M032":0.015625,"M006":0.0625,"M050":0.1875,"M035":0.125,"M018":0.5,"M027":2.25},"M096":{"M012":4.5,"M038":6.0,"M003":3.0,"M027":0.75},"M097":{"M030":1.5},"M098":{"M046":1.0,"M019":0.25,"M011":1.0,"M018":0.5,"M006":0.25},"M099":{"M034":1.5,"M048":1.0,"M041":1.0,"M022":1.5,"M047":0.25,"M033":3.0,"M032":0.75,"M042":6.0,"M015":1.0},"M100":{"M047":2.0},"M101":{"M007":1.5},"M102":{"M031":3.0},"M103":{"M021":0.5},"M104":{"M011":0.5},"M105":{"M008":1.0,"M012":1.5,"M038":2.0,"M003":1.0,"M027":0.25,"M010":2.5,"M033":5.25,"M032":1.3125,"M042":10.5,"M015":5.25,"M001":0.5,"M034":0.375,"M018":1.0,"M036":2.0,"M031":0.25},"M106":{"M011":0.5},"M107":{"M029":2.0,"M028":1.5,"M044":1.0,"M012":6.5,"M038":8.0,"M003":4.0,"M027":1.5,"M033":1.875,"M032":0.46875,"M042":3.75,"M015":0.375,"M021":0.125,"M001":0.125,"M022":0.5},"M108":{"M007":0.5,"M006":0.5,"M004":0.5},"M109":{"M033":0.5},"M110":{"M041":0.375,"M016":1.375,"M025":0.25,"M034":0.5,"M038":0.375,"M026":0.125,"M042":1.0,"M030":0.375},"M111":{"M026":1.0,"M042":7.0,"M009":0.25,"M011":1.5,"M046":0.375,"M045":0.75,"M034":7.5,"M041":2.25,"M016":2.25,"M025":1.5,"M038":2.25,"M024":0.25},"M112":{"M041":3.0},"M113":{"M036":2.5,"M043":1.0,"M033":5.25,"M032":1.3125,"M042":10.5,"M015":5.25,"M001":0.5,"M034":0.375,"M018":1.0,"M010":1.0},"M114":{"M016":1.0,"M048":0.25,"M026":2.0},"M115":{"M044":3.0},"M116":{"M041":2.0},"M117":{"M016":1.0,"M033":6.0,"M032":1.5,"M042":12.0,"M015":2.0,"M049":0.5},"M118":{"M046":1.5,"M005":0.5,"M020":1.0},"M119":{"M041":4.5,"M004":1.5,"M009":1.5,"M010":2.0,"M022":0.5,"M029":0.5,"M003":2.0,"M025":3.0,"M015":0.5},"M120":{"M031":1.5,"M009":0.25,"M047":0.5,"M033":5.625,"M032":1.40625,"M042":11.25,"M015":1.125,"M036":2.0},"M121":{"M033":1.0,"M032":0.25,"M042":2.0,"M008":2.0},"M122":{"M046":2.0},"M123":{"M049":0.5,"M042":2.25,"M032":2.25,"M045":2.25,"M014":0.75,"M021":0.5,"M012":2.0,"M001":0.5},"M124":{"M003":1.0,"M048":1.0,"M034":0.25,"M040":1.0},"M125":{"M048":2.0,"M012":0.375,"M015":0.75,"M002":1.5,"M040":1.5},"M126":{"M020":0.25,"M012":0.5,"M015":1.0},"M127":{"M004":1.5,"M007":2.0,"M022":0.25,"M037":0.5},"M128":{"M021":1.0,"M027":2.0,"M023":1.5},"M129":{"M012":0.5,"M017":2.0,"M001":0.5},"M130":{"M004":2.0},"M131":{"M021":1.0,"M050":1.0,"M022":0.25},"M132":{"M024":2.0,"M007":0.5,"M012":4.5,"M038":6.0,"M003":3.0,"M027":0.75},"M133":{"M044":1.0,"M030":0.5},"M134":{"M010":0.5,"M048":2.0,"M007":3.0,"M045":1.5},"M135":{"M003":0.5,"M024":2.0,"M046":2.25,"M005":0.75,"M020":1.5},"M136":{"M001":0.5,"M031":0.25,"M023":0.28125,"M003":0.03125,"M032":0.007812,"M006":0.03125,"M050":0.09375,"M035":0.0625,"M018":0.25,"M027":1.125},"M137":{"M010":0.0625,"M037":0.0625,"M021":0.0625,"M041":3.0,"M005":0.25,"M042":1.5,"M039":0.5},"M138":{"M001":0.5},"M139":{"M043":0.5,"M036":0.25},"M140":{"M018":1.5,"M013":0.25,"M029":1.0},"M141":{"M025":1.5},"M142":{"M030":3.0},"M143":{"M031":2.25,"M009":0.375,"M047":0.75,"M033":8.4375,"M032":2.109375,"M042":16.875,"M015":1.6875,"M036":3.0},"M144":{"M029":0.5,"M004":0.5,"M050":0.5,"M046":0.25,"M019":0.0625,"M011":0.25,"M018":0.125},"M145":{"M020":0.5},"M146":{"M041":6.75,"M004":2.25,"M009":2.25,"M010":3.0,"M022":0.75,"M029":0.75,"M003":3.25,"M025":4.5,"M015":0.75,"M023":2.25,"M032":0.0625,"M006":0.25,"M050":0.75,"M035":0.5,"M018":2.0,"M027":9.0,"M042":0.5,"M028":0.5,"M046":4.0},"M147":{"M013":0.5,"M024":1.0,"M031":2.0,"M003":0.5,"M036":0.5},"M148":{"M021":0.5,"M012":2.0,"M001":0.5,"M029":1.5,"M016":1.0,"M043":1.0},"M149":{"M022":1.0,"M050":1.0,"M033":0.5,"M032":0.125,"M042":1.0},"M150":{"M047":1.5,"M033":0.65625,"M032":3.539062,"M042":4.6875,"M015":0.65625,"M001":0.8125,"M034":0.046875,"M018":0.125,"M010":0.125,"M036":0.25,"M031":1.0,"M049":0.75,"M045":3.375,"M014":1.125,"M021":0.75,"M012":3.0},"M151":{"M033":21.0,"M032":5.25,"M042":43.0,"M015":5.0,"M001":2.0,"M034":2.0,"M018":4.0,"M041":0.375,"M016":0.375,"M025":0.25,"M038":0.375,"M026":0.125,"M036":0.5},"M152":{"M004":2.0,"M038":2.0},"M153":{"M001":2.0,"M025":0.25},"M154":{"M033":2.0},"M155":{"M013":1.5,"M024":0.25,"M026":0.5,"M044":1.0},"M156":{"M018":2.0,"M029":2.0},"M157":{"M004":3.0,"M038":3.0,"M016":1.5,"M033":9.0,"M032":2.25,"M042":18.0,"M015":3.0,"M049":0.75,"M031":0.5,"M005":1.0,"M012":0.25},"M158":{"M038":1.0,"M030":1.5,"M022":1.0,"M031":0.5},"M159":{"M045":0.25,"M024":0.25,"M009":0.5},"M160":{"M041":13.5,"M004":4.5,"M009":4.5,"M010":6.5,"M022":1.5,"M029":1.5,"M003":6.5,"M025":9.0,"M015":1.5,"M023":4.5,"M032":1.625,"M006":0.5,"M050":1.5,"M035":1.0,"M018":4.0,"M027":18.0,"M042":1.0,"M028":1.0,"M046":8.0,"M048":2.0,"M007":3.0,"M045":1.5,"M002":0.25,"M033":1.0},"M161":{"M013":3.0},"M162":{"M041":3.0},"M163":{"M005":1.5},"M164":{"M043":1.5},"M165":{"M002":1.0,"M005":0.25},"M166":{"M044":1.5},"M167":{"M047":0.25,"M021":1.0},"M168":{"M002":0.625,"M016":0.25,"M006":1.5,"M048":0.5,"M012":6.09375,"M015":0.1875,"M040":0.375,"M038":8.0,"M003":4.0,"M027":1.0},"M169":{"M004":3.0,"M038":3.0,"M016":1.5,"M033":9.0,"M032":2.25,"M042":18.0,"M015":3.0,"M049":0.75,"M031":0.5,"M005":1.0,"M012":0.25,"M041":2.0,"M025":0.5},"M170":{"M041":6.0},"M171":{"M044":0.5},"M172":{"M041":3.0,"M016":3.0,"M025":2.0,"M034":4.0,"M038":3.0},"M173":{"M043":3.0},"M174":{"M007":0.25,"M021":1.0,"M027":2.0,"M023":1.5},"M175":{"M038":2.0},"M176":{"M027":1.5,"M044":2.0,"M031":1.5},"M177":{"M050":0.5},"M178":{"M044":2.0,"M023":2.25,"M003":0.25,"M032":0.0625,"M006":0.25,"M050":0.75,"M035":0.5,"M018":2.0,"M027":9.0,"M004":0.25,"M001":2.0,"M046":0.25},"M179":{"M014":1.5,"M012":0.5,"M015":1.0,"M003":0.25},"M180":{"M025":0.5,"M040":1.0,"M045":1.0,"M026":1.5},"M181":{"M031":0.75,"M047":0.25},"M182":{"M009":0.5},"M183":{"M005":1.5,"M048":0.5,"M012":0.09375,"M015":0.1875,"M002":0.375,"M040":0.375},"M184":{"M022":2.0},"M185":{"M023":1.5},"M186":{"M018":1.5,"M007":1.0,"M006":1.0,"M004":1.0},"M187":{"M038":2.0,"M049":0.25},"M188":{"M029":1.5,"M041":6.0,"M031":2.0},"M189":{"M001":0.5,"M033":1.0,"M029":2.0},"M190":{"M019":2.0,"M004":0.25,"M046":0.5},"M191":{"M041":0.5,"M033":1.5,"M032":0.375,"M042":3.0},"M192":{"M034":1.0,"M048":1.0,"M029":1.0},"M193":{"M041":2.0},"M194":{"M003":1.5},"M195":{"M030":2.0,"M017":2.0,"M042":1.0,"M002":0.25,"M005":0.0625},"M196":{"M043":1.5,"M045":0.5,"M024":0.5,"M009":1.0},"M197":{"M017":0.5},"M198":{"M030":1.5},"M199":{"M025":1.5},"M200":{"M012":0.75,"M017":3.0,"M001":0.75,"M035":0.75},"M201":{"M046":0.5,"M045":1.0},"M202":{"M046":0.25,"M019":0.0625,"M011":0.25,"M018":0.375,"M006":0.0625,"M020":1.5},"M203":{"M044":1.5},"M204":{"M009":3.0},"M205":{"M011":1.75,"M046":0.25,"M019":0.0625,"M018":0.375,"M006":0.0625,"M020":1.5},"M206":{"M044":3.0,"M012":2.0},"M207":{"M007":2.0,"M004":1.5,"M027":0.75,"M047":0.5,"M016":0.25,"M048":0.0625,"M026":0.5},"M208":{"M034":6.0},"M209":{"M008":0.75,"M014":0.75,"M033":1.3125,"M032":0.453125,"M042":2.625,"M015":0.3125,"M001":0.125,"M034":0.09375,"M018":0.25,"M003":0.5,"M049":1.5,"M044":0.5},"M210":{"M018":2.0,"M006":0.5,"M026":0.5,"M015":1.0,"M045":0.125,"M024":0.125,"M009":0.25},"M211":{"M002":2.0,"M019":1.5},"M212":{"M022":4.0,"M006":2.0,"M024":1.0,"M042":1.0,"M023":1.5,"M050":0.25,"M013":1.0,"M012":0.375,"M017":1.5,"M001":0.375,"M035":0.375},"M213":{"M018":0.5,"M010":0.25,"M027":0.5,"M043":1.0,"M030":1.0},"M214":{"M008":1.5,"M012":2.25,"M038":3.0,"M003":1.5,"M027":0.375,"M010":3.75,"M033":7.875,"M032":1.96875,"M042":15.75,"M015":7.875,"M001":0.75,"M034":0.5625,"M018":1.5,"M036":3.0,"M031":0.375},"M215":{"M012":2.0,"M010":0.125,"M037":0.125,"M021":0.125,"M041":6.0,"M005":0.5,"M042":3.0,"M039":1.0},"M216":{"M020":0.5},"M217":{"M003":0.25,"M034":12.0,"M016":2.0,"M048":0.5,"M026":4.0,"M018":1.5},"M218":{"M007":1.0,"M006":1.0,"M004":1.0},"M219":{"M015":0.5},"M220":{"M003":1.53125,"M001":0.5,"M031":0.25,"M023":0.28125,"M032":0.007812,"M006":0.03125,"M050":0.09375,"M035":0.0625,"M018":0.25,"M027":1.125},"M221":{"M046":3.0},"M222":{"M002":1.5},"M223":{"M032":2.0,"M034":0.25},"M224":{"M007":3.0,"M004":2.25,"M027":1.125,"M047":0.75,"M016":3.375,"M048":0.09375,"M026":0.75,"M041":3.0,"M025":2.0,"M034":4.0,"M038":3.0,"M019":0.5},"M225":{"M018":1.5,"M022":1.5,"M050":1.5,"M033":0.75,"M032":0.1875,"M042":1.5},"M226":{"M016":2.0},"M227":{"M030":1.5,"M033":0.75,"M032":2.1875,"M042":1.5,"M015":0.25,"M049":0.25},"M228":{"M005":0.5},"M229":{"M035":0.5},"M230":{"M009":0.25,"M046":2.0,"M013":1.5,"M012":2.0,"M002":1.5},"M231":{"M003":3.0},"M232":{"M009":1.0,"M029":0.125,"M003":0.5,"M025":0.75,"M037":0.25},"M233":{"M043":2.0,"M013":2.0,"M003":0.5,"M035":1.0,"M022":1.0},"M234":{"M010":0.5,"M048":2.0,"M007":3.0,"M045":1.5,"M043":1.5,"M029":0.25,"M015":0.5},"M235":{"M022":1.5},"M236":{"M001":0.5,"M024":1.5,"M020":1.0},"M237":{"M029":0.375,"M003":1.5,"M025":3.875,"M035":1.5,"M040":0.25,"M045":0.25,"M026":0.375,"M013":1.5},"M238":{"M044":1.0,"M012":6.5,"M038":8.0,"M003":4.0,"M027":1.0,"M033":1.875,"M032":0.46875,"M042":3.75,"M015":0.375,"M021":0.125,"M001":0.125,"M050":1.5},"M239":{"M035":0.5,"M031":4.5,"M009":0.75,"M047":1.5,"M033":16.875,"M032":4.21875,"M042":33.75,"M015":3.375,"M036":6.0,"M014":0.25,"M004":0.5},"M240":{"M026":3.0},"M241":{"M003":2.0,"M018":2.0,"M028":1.0},"M242":{"M006":0.5,"M033":1.0,"M020":1.5},"M243":{"M001":0.5},"M244":{"M016":1.5,"M040":0.5},"M245":{"M039":1.0,"M001":0.5,"M021":2.0,"M031":0.25},"M246":{"M015":0.25,"M041":0.25},"M247":{"M037":1.5},"M248":{"M018":1.5,"M039":0.25},"M249":{"M026":1.0,"M034":1.0,"M029":0.0625,"M003":0.25,"M025":0.375,"M027":2.0},"M250":{"M035":2.0,"M043":0.75,"M027":1.5,"M044":2.0,"M031":1.5},"M251":{"M012":3.0},"M252":{"M026":0.5,"M002":1.5,"M001":0.5,"M033":1.0,"M029":2.0},"M253":{"M044":0.25,"M010":0.25,"M012":1.0},"M254":{"M009":1.0,"M033":0.25,"M002":1.0,"M005":1.0},"M255":{"M033":3.0,"M032":0.75,"M042":6.0,"M048":1.0,"M039":0.5},"M256":{"M038":0.5,"M036":0.25,"M030":0.75},"M257":{"M032":2.0,"M037":1.5,"M025":0.25,"M012":1.5,"M038":2.0,"M003":1.0,"M027":0.25,"M009":0.5,"M047":2.0},"M258":{"M001":2.0,"M023":1.5,"M034":1.5},"M259":{"M021":0.25,"M010":0.5,"M022":0.125,"M029":0.125,"M003":0.5,"M025":0.75,"M015":0.125,"M041":1.0,"M048":1.0,"M027":1.0},"M260":{"M042":0.5},"M261":{"M007":3.0,"M004":2.25,"M027":1.125,"M047":0.75,"M016":0.375,"M048":0.09375,"M026":0.75,"M037":1.0,"M041":6.0,"M010":0.5},"M262":{"M020":1.5},"M263":{"M019":6.0,"M004":0.75,"M046":1.5},"M264":{"M019":0.5},"M265":{"M046":1.5},"M266":{"M029":1.5,"M016":2.0},"M267":{"M041":0.5,"M007":1.0,"M015":0.25},"M268":{"M020":0.5,"M015":2.0,"M010":0.25},"M269":{"M019":1.0,"M005":0.375,"M048":0.125,"M012":0.023438,"M015":0.046875,"M002":0.09375,"M040":0.09375,"M025":0.375},"M270":{"M012":0.5},"M271":{"M026":0.5,"M015":1.625,"M010":0.125,"M048":0.5,"M007":0.75,"M045":0.375,"M043":0.375,"M029":0.0625,"M003":2.0},"M272":{"M041":0.25,"M033":0.75,"M032":0.1875,"M042":1.5,"M028":1.0},"M273":{"M049":0.75,"M042":3.375,"M032":3.375,"M045":3.375,"M014":1.125,"M021":0.75,"M012":3.0,"M001":0.75,"M018":2.0},"M274":{"M049":1.5,"M043":1.5,"M008":3.0,"M033":0.5625,"M032":0.140625,"M042":1.125,"M048":0.1875,"M029":3.0,"M015":0.375,"M028":3.0,"M016":2.0,"M023":2.0},"M275":{"M007":0.5,"M015":1.0,"M005":1.0,"M026":2.0,"M011":1.0},"M276":{"M041":1.5,"M026":1.0,"M034":1.0,"M029":0.0625,"M003":0.25,"M025":0.375,"M027":2.0},"M277":{"M048":1.5,"M023":2.0,"M011":2.0,"M018":1.0},"M278":{"M008":1.5},"M279":{"M044":0.75,"M038":0.25,"M008":0.5,"M002":1.5,"M005":0.375,"M012":0.5},"M280":{"M030":2.75,"M016":2.0,"M033":12.0,"M032":3.0,"M042":24.0,"M015":4.0,"M049":1.0,"M003":2.0,"M028":0.25},"M281":{"M027":0.5},"M282":{"M023":2.0,"M046":2.0,"M008":1.5,"M032":4.0,"M034":0.5},"M283":{"M008":1.0,"M028":0.5,"M013":1.5},"M284":{"M018":1.0,"M015":2.0},"M285":{"M008":1.0,"M027":1.0,"M040":2.0,"M017":2.0,"M009":2.0},"M286":{"M044":1.0},"M287":{"M037":0.5,"M002":1.5,"M014":0.25},"M288":{"M013":2.0},"M289":{"M032":0.25,"M046":0.5,"M045":0.25},"M290":{"M048":1.5,"M015":0.25},"M291":{"M007":1.0,"M028":1.5,"M027":2.0,"M010":0.375,"M037":0.375,"M021":0.375},"M292":{"M014":0.25,"M003":1.0,"M032":0.25,"M038":0.25,"M006":0.5,"M033":1.0,"M020":1.5,"M040":1.5,"M031":0.25},"M293":{"M011":0.25,"M014":0.375,"M012":0.125,"M015":0.25,"M003":0.0625},"M294":{"M031":1.5,"M036":1.5,"M029":1.5,"M009":1.5},"M295":{"M045":0.5},"M296":{"M020":1.5},"M297":{"M042":1.0,"M017":0.5,"M041":2.0,"M020":2.0,"M029":0.375,"M031":0.5},"M298":{"M018":1.5,"M047":2.0,"M044":0.125},"M299":{"M021":2.0,"M009":1.5,"M005":0.25,"M023":0.5625,"M003":0.0625,"M032":0.015625,"M006":0.0625,"M050":0.1875,"M035":0.125,"M018":0.5,"M027":2.25},"M300":{"M007":0.25,"M014":0.25,"M003":0.5,"M032":0.125,"M006":1.5,"M050":1.5,"M023":0.5,"M035":1.0}}
SIG_IND_BPS = {'M001': 37.244, 'M002': 31.036, 'M003': 25.799, 'M004': 32.387, 'M005': 35.094, 'M006': 19.615, 'M007': 40.118, 'M008': 22.058, 'M009': 25.3, 'M010': 34.873, 'M011': 35.792, 'M012': 20.044, 'M013': 43.389, 'M014': 35.149, 'M015': 45.561, 'M016': 40.745, 'M017': 19.127, 'M018': 45.355, 'M019': 37.269, 'M020': 45.589, 'M021': 45.827, 'M022': 33.58, 'M023': 35.592, 'M024': 33.937, 'M025': 24.265, 'M026': 36.676, 'M027': 19.145, 'M028': 45.124, 'M029': 31.776, 'M030': 22.083, 'M031': 41.951, 'M032': 35.959, 'M033': 47.198, 'M034': 29.634, 'M035': 34.35, 'M036': 28.667, 'M037': 47.963, 'M038': 29.088, 'M039': 24.087, 'M040': 22.371, 'M041': 39.577, 'M042': 20.912, 'M043': 35.0, 'M044': 22.571, 'M045': 48.289, 'M046': 35.419, 'M047': 21.82, 'M048': 33.324, 'M049': 24.026, 'M050': 39.293}
CUST_X = {'EL5P': 0.5692, 'FI8G': 0.4415, 'HL4I': 0.5551, 'KY0S': 0.5095, 'MF4H': 0.4982, 'MH8G': 0.4418, 'MM8M': 0.491, 'QN1N': 0.4964, 'VC9Y': 0.5064, 'WC5L': 0.4535, 'WL2X': 0.5671, 'XA9V': 0.5089}
GOV_Q85 = 5
GOV_Q50 = 7
GOV_RO = 9
GOV_CAP = 8
GOV_HALF = 6
GOV_STOP = 9
H_TICKS = 60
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
                 quote_hold_bps=1.0, early_fill_adjust=True, path_cond=True, path_cap=2.0, max_order_lots=None, event_skip=False, event_w=0.3, sig_scale=1.0, band_margin_bps=0.0, band_order=None,
                 lam_adapt=False, lam_min=1.0, lam_max=12.0, lam_margin=0.15, lam_warm=10,
                 fade=False, fade_thr_bps=10.0, fade_mu_max=2.0, fade_rho=0.6, fade_cap=0.5,
                 cap_learn=False, cap_min_obs=3, cap_margin_bps=2.0, cap_fix_imp=False,
                 pc_safe=False, pc_kappa_min=0.7, efa_detect=True, fade_need_oth=False, msg_cap=300,
                 vb_budget=None, vb_warm=10, vb_min_mult=None, inflight_guard=False, inflight_ttl=1.5, lat_thr=0.3, lat_shrink=0.6, kernel_rev=0.0, rev_ticks=100, grid_lo=-10.0, smart_bps=0.0,
                 bfade_cap=50.0, bfade_rho=True, keep_exit=False, keep_max=3.0, unwind_guard=True,
                 adapt_tol=15000.0, adapt_min=0.3, market_once=True, fill_dedupe=True,
                 ric_skew=True, inv_skew=2.0, quote_floor=True, fill_impact=True,
                 lam_vol=0.0, bfade_min=0.0, bfade_adapt=False, bfade_w0=20.0, bfade_gmax=1.5, band_v2=False, smart_gtrim=False, fast_path=False, inv_quote=False, clamp_v2=False, pnl_ramp=False, ev_shield=False, fade_guard=False, grp_sync=False, adapt_kappa=False, tail_shield=False, rfq_concave=False, late_hedge_guard=False):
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
        self.lam_vol = float(lam_vol)
        self.band_v2 = bool(band_v2)
        self.smart_gtrim = bool(smart_gtrim)
        self.fast_path = bool(fast_path)
        self.inv_quote = bool(inv_quote)
        self.clamp_v2 = bool(clamp_v2)
        self.pnl_ramp = bool(pnl_ramp)
        self.ev_shield = bool(ev_shield)
        self.fade_guard = bool(fade_guard)
        self.grp_sync = bool(grp_sync)
        self.adapt_kappa = bool(adapt_kappa)
        self.tail_shield = bool(tail_shield)
        self.rfq_concave = bool(rfq_concave)
        self.late_hedge_guard = bool(late_hedge_guard)
        self._ts_prev_f = None
        self._ts_kurt = 3.0
        self._ts_skew = 0.0
        self._ts_vol_ratio = 1.0
        self._v3_ex_pend = {}
        self._v3_ex_iv = None
        self._wc_prev_iv = None
        self._wc_prev_q = {}
        self._xs_u_prev = None
        self._gw_norm = None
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
        self._gw_norm = [1.0] * n
        for _i in range(n):
            _mx = 1.0
            for _gi, _w in self.p_groups[_i]:
                _gl = max(float(self.groups[_gi]["int"]), 1.0)
                _nw = abs(float(_w)) * 100.0 / _gl
                if _nw > _mx:
                    _mx = _nw
            self._gw_norm[_i] = _mx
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
        inv_sb2 = 1.0 / (sb * sb)
        ridge = np.eye(W.shape[1]) / (self.xs_tau * self.xs_tau)
        if self.fast_path and self._xs_u_prev is not None and len(self._xs_u_prev) == W.shape[1]:
            u = self._xs_u_prev.copy()
            r0 = np.abs(e - W @ u) / sb
            omega = np.minimum(1.0, self.xs_c / np.maximum(r0, 1e-12))
            for _ in range(2):
                Wo = W * (omega[:, None] * inv_sb2)
                u_new = np.linalg.solve(Wo.T @ W + ridge, Wo.T @ e)
                if np.max(np.abs(u_new - u)) < 1.5e-5:
                    u = u_new
                    break
                u = u_new
                r = np.abs(e - W @ u) / sb
                omega = np.minimum(1.0, self.xs_c / np.maximum(r, 1e-12))
            self._xs_u_prev = u
        else:
            omega = np.ones(len(e))
            u = np.zeros(W.shape[1])
            for _ in range(3):
                Wo = W * (omega[:, None] * inv_sb2)
                u = np.linalg.solve(Wo.T @ W + ridge, Wo.T @ e)
                r = np.abs(e - W @ u) / sb
                omega = np.minimum(1.0, self.xs_c / np.maximum(r, 1e-12))
            if self.fast_path:
                self._xs_u_prev = u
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
                if self.tail_shield:
                    z = np.clip(z, -3.0, 3.0)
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
                if self.band_v2 and lf is not None:
                    self.our_delta[oid] = (prev[0] / f - 1.0) * 1e4 * lf[1]
            else:
                self.q_sent[oid] = (px, f)
        return out

    def _quote(self, orders, market, portfolio):
        if not self.ready:
            self._setup(market)
        F, V, b, sig, screen = self._fair(market)
        self._interval_tick(market, F)
        Q = self._positions(portfolio)
        if self.inflight_mode == "band" and self._pend:     # quotes: count in-flight trades that add exposure
            pv = self._pend_vec()
            Q = Q + np.where(pv * Q >= 0, pv, 0.0)
        t, left = self._phase(market)
        qfree = self._qfree(left, False)
        _ok = np.isfinite(sig) & (np.asarray(sig) > 0)
        sig_med = float(np.median(np.asarray(sig)[_ok])) if _ok.any() else 0.0
        bc = breach_count(portfolio or {})
        self._bc = int(bc)
        if self.gov:
            shrink = 0.5 if bc >= GOV_Q50 else (0.85 if bc >= GOV_Q85 else 1.0)
            only_reduce = bc >= GOV_RO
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
        # Precompute per-tick Python lists and hoisted curves for fast_path / inv_quote
        if self.fast_path:
            if self.price_mode in ("km", "auction"):
                self._refit_curves(t, grid)
            Fl = F.tolist()
            Ql = Q.tolist()
            qfreel = qfree.tolist()
            sigl = sig.tolist()
            bl = b.tolist()
            kl = self.k.tolist()
            feel = self.fee.tolist()
            tickl = self.tick.tolist()
            mu_hl = mu_hold.tolist() if (self.alpha and self.alpha_quote and mu_hold is not None) else None
            mu_ol = mu_one.tolist() if (self.alpha and self.alpha_quote and mu_one is not None) else None
            desl = desired.tolist() if self.inv_skew else None
            qcapl = qcap.tolist() if self.inv_skew else None
            rsl = risk_slope.tolist() if self.inv_skew else None
            prql = prem_q.tolist() if self.inv_skew else None
            # Precompute S_eff = S_L * S_c and S_eff * grid per product class
            _SL_base = self.curves.get("L") if self.price_mode == "auction" else None
            _SL_unif = np.clip((self.L_hi - grid) / max(self.L_hi - self.L_lo, 1e-9), 0.0, 1.0)
            _curve_cache = {}
            if self.price_mode in ("km", "auction"):
                for _cl in set(self.cls):
                    _sc = self.curves.get(_cl)
                    if _sc is not None or _SL_base is not None:
                        _sl = _SL_base if _SL_base is not None else _SL_unif
                        _seff = _sl * _sc if _sc is not None else _sl
                        _curve_cache[_cl] = (_seff, _seff * grid)
            _x_cache = {}
            _slice_m2 = 2.0 * self.slice_m
            _inv_L = 1.0 / max(self.L_hi - self.L_lo, 1e-9)
        if portfolio is not None and "pnl" in portfolio:
            try:
                self._pnl = float(portfolio.get("pnl", 0.0) or 0.0)
            except Exception:
                pass
        _vb_eff = self.vb_mult
        if self.pnl_ramp:
            if self._pnl < 0.0:
                if self.adapt_kappa and self.learn_kappa and self.kappa < 0.72:
                    _vb_eff *= max(0.0, 1.0 + self._pnl / 10000.0)
                else:
                    _vb_eff *= max(0.50, 1.0 + self._pnl / 35000.0)
            elif self._pnl > 10000.0:
                _vb_eff *= min(1.30 if self.adapt_kappa else 1.25, 1.0 + (self._pnl - 10000.0) / 100000.0)
        if self.adapt_kappa and self.learn_kappa and self.kappa < 0.65:
            _vb_eff *= max(0.25, self.kappa / 0.65)
        evs_q = self._event_products(market) if self.ev_shield else None
        G_now = [sum(w * float(Q[ii]) for ii, w in gr["m"]) for gr in self.groups] if self.inv_quote else None
        for o in orders:
            oid = o["order_id"]
            out[oid] = None
            if self.time_budget is not None and time.perf_counter() - t_call > self.time_budget:
                continue
            p = o["product_id"]
            i = self.idx.get(p)
            if i is None:
                continue
            fi = Fl[i] if self.fast_path else float(F[i])
            if not math.isfinite(fi):
                continue
            s = 1.0 if o["side"] == "BUY" else -1.0
            q = float(o["quantity"])
            c = o.get("customer_id", "")
            cl_i = self.cls[i]
            self.last_fair[oid] = (fi, s, cl_i)
            self.our_delta.pop(oid, None)
            if oid not in self.seen_orders:
                self.seen_orders.add(oid)
                if self.learn_x or self.guard:
                    self.pending_x.append((c, i, s, t, fi))
            if self.fast_path:
                if self.use_customers:
                    xc = _x_cache.get(c)
                    if xc is None:
                        xc = self._x(c)
                        _x_cache[c] = xc
                    a = self.as_scale * (2.0 * xc - 1.0)
                else:
                    a = 0.0
                sg = sigl[i]
                qi = Ql[i]
                qfi = qfreel[i]
                ki = kl[i]
                feei = feel[i]
                bi = bl[i]
                if mu_hl is not None:
                    as_hold, as_now = s * mu_hl[i], s * mu_ol[i]
                else:
                    as_hold = a * sg * m_hold * AS_C
                    as_now = a * sg * AS_C
                hc = 1e6 if ki >= 1e8 else feei + 0.5 * 1e4 * q / ki
                d = -s * q
                basis_gain = s * bi
                if self.risk_mode == "factor" and self.cache_w is not None:
                    g = fi * self.cache_w[i]
                    dr = 0.5 * self.gamma * (2.0 * d * float(g @ SE) + d * d * float(g @ (Sig_h * g)))
                    dphi = 1e4 * dr / (q * fi)
                else:
                    n1 = abs(qi + d) - qfi
                    p1 = (n1 * (n1 + 1.0) / (_slice_m2 * ki)) if n1 > 0.0 else 0.0
                    n0 = abs(qi) - qfi
                    p0 = (n0 * (n0 + 1.0) / (_slice_m2 * ki)) if n0 > 0.0 else 0.0
                    dphi = 1e4 * (p1 - p0) / q
                hold_cost = as_hold + dphi - self.beta_hold * basis_gain
                hedge_cost = as_now + hc - self.beta_hedge * basis_gain
                if self.inv_skew:
                    old = qi - desl[i]; new = old + d
                    denom_q = 2.0 * q * qcapl[i]
                    tchg = (new * new - old * old) / denom_q
                    fchg = (2.0 * d * rsl[i] + d * d) / denom_q
                    _v1 = self.inv_skew * (0.75 * tchg + 0.25 * fchg)
                    _lo1 = -(hc if hc < 3.0 else 3.0)
                    hold_cost += _lo1 if _v1 < _lo1 else (4.0 if _v1 > 4.0 else _v1)
                    _v2 = s * prql[i]
                    hedge_cost += -3.0 if _v2 < -3.0 else (5.0 if _v2 > 5.0 else _v2)
                    if a > 0.005 and abs(qi + d) < abs(qi):
                        _hc25 = hc * 0.25
                        _f1 = 1.0 if _hc25 > 1.0 else _hc25
                        _f2 = 1.0 if abs(qi) > q else abs(qi) / q
                        hold_cost -= _f1 * _f2
            else:
                a = self.as_scale * (2.0 * self._x(c) - 1.0) if self.use_customers else 0.0
                sg = sig[i]
                qi = Q[i]
                ki = self.k[i]
                feei = self.fee[i]
                if self.alpha and self.alpha_quote:
                    as_hold, as_now = s * mu_hold[i], s * mu_one[i]
                else:
                    as_hold = a * sg * m_hold * AS_C
                    as_now = a * sg * 1.0 * AS_C
                hc = self._hedge_bps(i, q)
                d = -s * q
                basis_gain = s * b[i]
                if self.risk_mode == "factor" and self.cache_w is not None:
                    g = fi * self.cache_w[i]
                    dr = 0.5 * self.gamma * (2.0 * d * float(g @ SE) + d * d * float(g @ (Sig_h * g)))
                    dphi = 1e4 * dr / (q * fi)
                else:
                    dphi = 1e4 * (self._phi(i, qi + d, qfree[i]) - self._phi(i, qi, qfree[i])) / q
                hold_cost = as_hold + dphi - self.beta_hold * basis_gain
                hedge_cost = as_now + hc - self.beta_hedge * basis_gain
                if self.inv_skew:
                    old = qi - desired[i]; new = old + d
                    tchg = (new * new - old * old) / (2 * q * qcap[i])
                    fchg = (2 * d * risk_slope[i] + d * d) / (2 * q * qcap[i])
                    hold_cost += float(np.clip(self.inv_skew * (0.75 * tchg + 0.25 * fchg), -min(hc, 3.0), 4.0))
                    hedge_cost += float(np.clip(s * prem_q[i], -3.0, 5.0))
                    if a > 0.005 and abs(qi + d) < abs(qi):
                        hold_cost -= min(1.0, hc * 0.25) * min(1.0, abs(qi) / q)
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
                if self.lam_vol and sig_med > 0:
                    _vr = (sig_med / max(float(sg), 1e-12)) ** self.lam_vol
                    _vm = 2.0 if _vr > 2.0 else (0.25 if _vr < 0.25 else _vr)
                else:
                    _vm = 1.0
                kappa -= self.lam + _vb_eff * (self.lam_notional * _vm + (1e4 * self.lam_count / (fi * q) if self.lam_count else 0.0))
                if self.inv_quote:
                    # Explicit internalization credit when non-informed RFQ reduces product or near-cap group inventory
                    _red_prod = (d * qi < 0.0) and (abs(qi + d) < abs(qi))
                    _red_grp = False
                    if not _red_prod and G_now is not None:
                        for _gi, _w in self.p_groups[i]:
                            _gv = G_now[_gi]
                            if _w * d * _gv < 0.0 and abs(_gv) > 0.5 * self.groups[_gi]["int"]:
                                _red_grp = True
                                break
                    if _red_prod or _red_grp:
                        _save = feei + (0.5 * 1e4 * q / ki if ki < 1e8 else 0.0)
                        _frac = min(1.0, abs(qi) / q) if _red_prod else 0.6
                        kappa -= min(_save, 3.0) * _frac
            if evs_q and i in evs_q and abs(qi + d) > abs(qi):
                kappa += 2.0
            if self.tail_shield and abs(qi + d) > abs(qi):
                if self._ts_kurt > 7.0:
                    kappa += min(1.2, 0.10 * (self._ts_kurt - 7.0))
                if abs(self._ts_skew) > 0.7:
                    if d * self._ts_skew < 0.0:
                        kappa += min(1.8, 0.70 * (abs(self._ts_skew) - 0.7))
            if only_reduce and abs(qi + d) >= abs(qi):
                continue
            # edge
            if self.price_mode == "thompson":
                meta = self._ts_feat(i, c, q, s)
                self.ts_meta[oid] = meta
                delta, pf = self._ts_edge(meta, kappa)
                if delta <= kappa:
                    continue
            elif self.fast_path and self.price_mode in ("km", "auction"):
                _cc = _curve_cache.get(cl_i)
                if _cc is not None:
                    _seff, _seff_g = _cc
                    val = _seff_g - kappa * _seff
                    j = int(np.argmax(val))
                    if val[j] <= 0.0:
                        continue
                    delta = float(grid[j])
                    if self.explore > 0:
                        delta = delta + self.rng_explore.uniform(-self.explore, self.explore)
                        j = int(np.clip(np.searchsorted(grid, delta), 0, len(grid) - 1))
                        if delta <= kappa:
                            continue
                    pf = float(_seff[j])
                else:
                    if kappa >= self.L_hi:
                        continue
                    delta = max(self.L_lo, 0.5 * (self.L_hi + kappa))
                    pf = min(1.0, (self.L_hi - delta) * _inv_L)
            else:
                S_c, S_L = None, None
                if self.price_mode in ("km", "auction"):
                    self._refit_curves(t, grid)
                    S_c = self.curves.get(cl_i)
                    if self.price_mode == "auction":
                        S_L = self.curves.get("L")
                if S_c is not None or S_L is not None:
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
            value = pf * (delta - kappa) * fi * q / 1e4
            if value <= self.min_value:
                continue
            price = fi * (1.0 + s * delta / 1e4)
            if not price > 0:
                continue
            px = round_quote(price, tickl[i] if self.fast_path else self.tick[i], o["side"])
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
            _ev_f = 0.75 if (evs_q and i in evs_q and d * Q[i] >= 0.0) else 1.0
            capL = shrink * _ev_f * min(self.int_frac * self.int_long[i], self.mr_frac * self.mr[i])
            capS = shrink * _ev_f * min(self.int_frac * self.int_short[i], self.mr_frac * self.mr[i])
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
                if t >= t0 + 6:
                    mv = s * (F[i] - f0)
                    if mv != 0 and np.isfinite(mv):
                        h, n = self.x_obs.get(c, (0, 0))
                        self.x_obs[c] = (h + (1 if mv > 0 else 0), n + 1)
                else:
                    keep.append((c, i, s, t0, f0))
            self.pending_x = keep
            if self.learn_kappa:
                num = den = w0_base = 0.0
                n_non_noise = 0
                for c, x0 in self.cust_x.items():
                    d = x0 - 0.5
                    w0_base += d * d
                    h, n = self.x_obs.get(c, (0, 0))
                    if abs(d) > 0.02:
                        n_non_noise += n
                    num += (h - 0.5 * n) * d
                    den += n * d * d
                eff_prior = self.kappa_prior
                if self.adapt_kappa and n_non_noise >= 60 and den > 0.0:
                    k_raw = num / den
                    se_k = math.sqrt(0.25 / max(den, 1e-9))
                    z_weak = (1.0 - k_raw) / max(se_k, 1e-6)
                    if z_weak > 1.5:
                        eff_prior = max(60.0, self.kappa_prior / (1.0 + 1.5 * (z_weak - 1.5)))
                w0 = w0_base * eff_prior
                if den + w0 > 0:
                    self.kappa = float(min(max((num + w0) / (den + w0), self.kappa_lo), self.kappa_hi))
        if self.tail_shield and self.ind_idx is not None and len(self.ind_idx) > 0:
            f_ind = F[self.ind_idx]
            if self._ts_prev_f is not None and np.all(np.isfinite(f_ind)) and np.all(f_ind > 0) and np.all(self._ts_prev_f > 0):
                lr = np.log(f_ind / self._ts_prev_f) * 1e4
                sig_iv = np.maximum(self.sig_ind * math.sqrt(10.0), 1.0)
                z_iv = np.clip(lr / sig_iv, -10.0, 10.0)
                m2 = float(np.mean(z_iv * z_iv))
                m3 = float(np.mean(z_iv * z_iv * z_iv))
                m4 = float(np.mean(z_iv * z_iv * z_iv * z_iv))
                vr = math.sqrt(max(m2, 0.25))
                alpha_ts = 0.12
                self._ts_vol_ratio = (1.0 - alpha_ts) * self._ts_vol_ratio + alpha_ts * min(vr, 3.0)
                kurt_inst = m4 / max(m2 * m2, 0.25)
                skew_inst = m3 / max(m2 ** 1.5, 0.25)
                self._ts_kurt = (1.0 - alpha_ts) * self._ts_kurt + alpha_ts * min(kurt_inst, 30.0)
                self._ts_skew = (1.0 - alpha_ts) * self._ts_skew + alpha_ts * max(-4.0, min(4.0, skew_inst))
            if np.all(np.isfinite(f_ind)) and np.all(f_ind > 0):
                self._ts_prev_f = f_ind.copy()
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
            if self.gov and self._bc >= GOV_CAP and not closing:       # governor: hedge toward 0.6 x the caps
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
        _mu_gt = (self._mu_remaining() * 1e4).tolist() if (self.smart_gtrim and self.alpha) else None
        if self.smart_gtrim and self.fade_guard:
            with np.errstate(divide="ignore", invalid="ignore"):
                _dl_gt = np.where(np.isfinite(screen) & (screen > 0) & np.isfinite(F) & (F > 0), np.log(screen / F) * 1e4, 0.0).tolist()
        else:
            _dl_gt = None
        for gr in self.groups:
            lim = gr["ses"] if closing else gr["int"]
            lim = min(lim, gr["mr"])
            for _ in range(6 if self.smart_gtrim else 4):
                Gv = sum(w * tgt[i] for i, w in gr["m"])
                _g_thr = (0.985 if self.grp_sync else 0.95) * lim
                if abs(Gv) <= _g_thr:
                    break
                if self.smart_gtrim:
                    excess_g = abs(Gv) - (0.975 if self.grp_sync else 0.95) * lim
                    best = None
                    for i, w in gr["m"]:
                        if w * tgt[i] * Gv <= 0 or abs(tgt[i]) < self.lot[i]:
                            continue
                        aw = abs(w)
                        need_i = min(math.ceil(excess_g / aw), abs(tgt[i]))
                        if need_i < 1:
                            continue
                        ki = float(self.k[i])
                        walk_bps = 1e6 if ki >= 1e8 else (0.5 * 1e4 * need_i / ki)
                        alpha_loss = max(0.0, (1.0 if tgt[i] > 0 else -1.0) * (_mu_gt[i] if _mu_gt is not None else 0.0))
                        _adv_push = 0.0
                        if _dl_gt is not None:
                            _t_side = -1.0 if tgt[i] > 0 else 1.0
                            _adv_push = max(0.0, min(25.0, _t_side * _dl_gt[i]))
                        cost_per_g = (float(self.fee[i]) + walk_bps + alpha_loss + _adv_push) / max(aw, 1e-9)
                        if best is None or cost_per_g < best[0]:
                            best = (cost_per_g, i, w, need_i)
                    if best is None:
                        break
                    _, i, w, q = best
                    add(i, -q if tgt[i] > 0 else q)
                else:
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
        if self.rfq_concave and len(ii) > 1:
            _cnt = {}
            for _idx in ii.tolist():
                _cnt[_idx] = _cnt.get(_idx, 0) + 1
            if any(v > 1 for v in _cnt.values()):
                _scale = np.array([1.0 / (1.0 + 0.30 * (_cnt[_idx] - 1)) for _idx in ii.tolist()], dtype=float)
                mm = mm * _scale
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
            if self.gov and self._bc >= GOV_STOP:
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
        if not self.fade or left <= self.alpha_glide or (self.gov and self._bc >= GOV_HALF):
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
            if self._bc >= GOV_STOP:
                return
            if self._bc >= GOV_HALF:
                ucap *= 0.5
        mu_arr = self._mu_remaining() * 1e4
        pvk = market.get("price_version")
        endgame = left <= self.alpha_glide
        bf = self.bfade_cap > 0.0
        ascale = 1.0
        if self.adapt_tol > 0.0 and self._pnl < 0.0:
            ascale = max(self.adapt_min, 1.0 + self._pnl / self.adapt_tol)
        if self.tail_shield and self._ts_kurt > 10.0 and self.kappa < 0.75:
            ascale *= max(0.65, 1.0 - 0.02 * (self._ts_kurt - 10.0))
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
        evs = self._event_products(market) if (self.event_skip or self.ev_shield) else None
        pend = self._pend_vec().tolist() if self.inflight_mode == "band" else None
        capv = self._cap_estimates() if self.cap_learn else None
        if capv is not None:
            capv = capv.tolist()
        if self.band_order == "value":
            if self.band_v2 and self._gw_norm is not None:
                e_use = el if bf else mu
                ss_ = self.sig_scale
                gwn = self._gw_norm
                cand.sort(key=lambda j: -(kk[j] * max(abs(e_use[j]) * ss_ - 2.0 * fee[j], 0.0) ** 2) / gwn[j])
            else:
                cand.sort(key=lambda j: -kk[j] * max(abs(mu[j]) - 2 * fee[j], 0.0) ** 2)
        for i in cand:
            if kk[i] >= 1e8 or kk[i] < self.alpha_min_k or self.u_last.get(i) == pvk:
                continue
            if self.event_skip and evs and i in evs:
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
            _ev_b = 0.75 if (self.ev_shield and evs and i in evs and side * float(tgt[i]) >= 0.0) else 1.0
            _int_buf = 0.97 if self.grp_sync else 1.0
            lim = ucap * _ev_b * _int_buf * min(cap_side, mr[i])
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
                    glim = ucap * (0.965 if self.grp_sync else 1.0) * min(gr["ses"] if endgame else gr["int"], gr["mr"])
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
                    if bf:
                        if self.band_v2 and mu[i] * side <= 0.0 and scr[i] == scr[i] and scr[i] > 0.0:
                            # Pure fade trade (side opposite to mu): price limit off screen + net edge el[i]
                            self._lim_px[i] = float(scr[i] * math.exp(side * max(0.0, abs(el[i]) - self.fee[i] - self.lim_margin) / 1e4))
                        else:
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
                self.holds.append([i, signed, t0 + (6 if self.band_v2 else 4)])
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


# ===================================================================== v3 risk clamp (make_r8v3.py)
# R8 sim trace (jsv201, s0 M162, max_risk 45): the interval-cap hedge buys 38-53 lots at an interval start, the band
# sells it back in slices and overshoots (-33 -> +20 -> -33 -> -59 -> -30 -> -57): walk paid twice and max_risk breaches,
# which then trip the breach governor. The clamp cuts every outgoing exchange trade so that the position (portfolio +
# in-flight) stays within CLAMP x max_risk for the product and for every risk group it belongs to. Trades that reduce
# exposure always pass.
CLAMP = 0.98
KW_DEFAULTS = {'kappa_prior': 400.0, 'kappa_lo': 0.0, 'kappa_hi': 1.2, 'sig_scale': 0.8, 'u_cap': 1.0, 'lam_count': 10.0, 'lam_notional': 12.0, 'band_order': 'value', 'qfree_frac': 1.0, 'glide': 15, 'lam_vol': 1.0, 'pc_safe': True, 'band_v2': True, 'smart_gtrim': True, 'fast_path': True, 'inv_quote': True, 'clamp_v2': False, 'pnl_ramp': True, 'ev_shield': True, 'fade_guard': True, 'grp_sync': True, 'adapt_kappa': True, 'tail_shield': True, 'rfq_concave': False, 'late_hedge_guard': True, 'vb_budget': 0.3}
_V3 = Dealer


class Dealer(_V3):
    def __init__(self, **kw):
        for _k, _v in KW_DEFAULTS.items():
            kw.setdefault(_k, _v)
        super().__init__(**kw)

    def _v3_limits(self, market):
        if getattr(self, "_v3_lim", None) is None:
            pr = market.get("products") or {}
            self._v3_lim = {p: float((pr.get(p) or {}).get("max_risk") or 1e9) for p in pr}
            gs = []
            for gr in risk_groups(market):
                if gr.get("max_risk") is not None:
                    gs.append((dict(gr["weights"]), float(gr["max_risk"]), gr.get("measure") == "gross"))
            self._v3_groups = gs
            self._v3_pg = {}
            for gi, (w, _, _) in enumerate(gs):
                for p in w:
                    self._v3_pg.setdefault(p, []).append(gi)
            self.v3_cut = 0
        return self._v3_lim

    def _v3_clamp(self, out, market, portfolio, unseen=None):
        """worst case: `unseen` = {product: (max extra long, max extra short)} fills we cannot see yet; a leg may be rejected"""
        if not out:
            return out
        try:
            lim = self._v3_limits(market)
            pos_act = {p: float(v) for p, v in dict((portfolio or {}).get("positions") or {}).items()}
            hi = dict(pos_act)
            lo = dict(pos_act)
            for p, (u, dn) in (unseen or {}).items():
                hi[p] = hi.get(p, 0.0) + u; lo[p] = lo.get(p, 0.0) - dn
            for p, v in (getattr(self, "_own_pos", None) or {}).items():   # fills the portfolio may not hold yet
                u, dn = (unseen or {}).get(p, (0.0, 0.0))
                hi[p] = max(hi.get(p, 0.0), v + u); lo[p] = min(lo.get(p, 0.0), v - dn)
            G = self._v3_groups
            ghi, glo = [], []
            for g, _, gross in G:
                h = l = 0.0
                for p, w in g.items():
                    a_, b_ = w * hi.get(p, 0.0), w * lo.get(p, 0.0)
                    if gross:
                        h += max(abs(a_), abs(b_))
                    else:
                        h += max(a_, b_); l += min(a_, b_)
                ghi.append(h); glo.append(l)

            def apply(p, side, qty):
                sg = 1 if side == "BUY" else -1
                q = float(qty); lot = 1.0
                try:
                    lot = float(self.lot[self.idx[p]])
                except Exception:
                    pass
                L = CLAMP * lim.get(p, 1e9)
                room = (L - hi.get(p, 0.0)) if sg > 0 else (L + lo.get(p, 0.0))

                q = min(q, room)
                for gi in self._v3_pg.get(p, ()):
                    w, gl, gross = G[gi]; gl *= CLAMP; ww = w[p] * sg
                    if gross:
                        if sg * hi.get(p, 0.0) >= 0 or sg * lo.get(p, 0.0) >= 0:
                            q = min(q, (gl - ghi[gi]) / max(abs(ww), 1e-9))
                    elif ww > 0:
                        q = min(q, (gl - ghi[gi]) / ww)
                    elif ww < 0:
                        q = min(q, (gl + glo[gi]) / -ww)
                q = math.floor(q / lot + 1e-9) * lot
                if q < float(qty):
                    self.v3_cut += 1
                if q <= 0:
                    return 0.0
                for gi in self._v3_pg.get(p, ()):
                    w, _, gross = G[gi]; e = w[p] * sg * q
                    if gross:
                        ghi[gi] += abs(e)
                    elif e > 0:
                        ghi[gi] += e
                    else:
                        glo[gi] += e
                if sg > 0:
                    hi[p] = hi.get(p, 0.0) + q
                else:
                    lo[p] = lo.get(p, 0.0) - q
                return q

            def do_list(items):
                res = []
                for it in items:
                    if isinstance(it, dict) and it.get("type") == "trades":
                        sub = do_list(it.get("trades") or [])
                        if sub:
                            it = dict(it); it["trades"] = sub; res.append(it)
                    elif isinstance(it, dict) and "product_id" in it:
                        q = apply(it["product_id"], it["side"], it["quantity"])
                        if q > 0:
                            it = dict(it); it["quantity"] = q; res.append(it)
                    elif isinstance(it, (tuple, list)) and len(it) >= 3:
                        q = apply(it[0], it[1], it[2])
                        if q > 0:
                            res.append(type(it)([it[0], it[1], q] + list(it[3:])))
                    else:
                        res.append(it)
                return res
            return do_list(list(out))
        except Exception:
            return out

    def _v3_record_ex(self, out, market):
        """Record surviving exchange trades from on_market/hedge as in-flight until filled or next interval."""
        if not self.late_hedge_guard or not out:
            return
        try:
            iv = market.get("interval_id")
            if self._v3_ex_iv != iv:
                self._v3_ex_iv, self._v3_ex_pend = iv, {}
            def _walk(items):
                for it in items:
                    if isinstance(it, dict) and it.get("type") == "trades":
                        _walk(it.get("trades") or [])
                    elif isinstance(it, dict) and "product_id" in it:
                        p, sd, q = it["product_id"], it["side"], float(it["quantity"])
                        up, dn = self._v3_ex_pend.get(p, (0.0, 0.0))
                        self._v3_ex_pend[p] = (up + q, dn) if sd == "BUY" else (up, dn + q)
                    elif isinstance(it, (tuple, list)) and len(it) >= 3:
                        p, sd, q = it[0], it[1], float(it[2])
                        up, dn = self._v3_ex_pend.get(p, (0.0, 0.0))
                        self._v3_ex_pend[p] = (up + q, dn) if sd == "BUY" else (up, dn + q)
            _walk(out)
        except Exception:
            pass

    def on_fill(self, fill, portfolio=None, exchange=None):
        try:                                                    # own position from fills, deduplicated (breach fix)
            if fill and fill.get("product_id") is not None:
                q0 = float(fill.get("quantity", 0.0))
                fk = (fill.get("source"), fill.get("action_id") or fill.get("order_id"), fill.get("product_id"),
                      fill.get("side"), q0, fill.get("price"), fill.get("price_version"))    # same key as the bot's fill_dedupe
                seen = self.__dict__.setdefault("_own_seen", set())
                if len(seen) > 200000:
                    seen.clear()
                if fk not in seen:
                    seen.add(fk)
                    own = self.__dict__.setdefault("_own_pos", {})
                    p0 = fill["product_id"]
                    own[p0] = own.get(p0, 0.0) + (q0 if fill.get("side") == "BUY" else -q0)
        except Exception:
            pass
        try:
            if self.late_hedge_guard and fill:
                src = fill.get("source")
                p = fill.get("product_id")
                q = float(fill.get("quantity", 0.0))
                if src == "exchange" and p in self._v3_ex_pend and q > 0:
                    up, dn = self._v3_ex_pend[p]
                    if fill.get("side") == "BUY":
                        up = max(0.0, up - q)
                    else:
                        dn = max(0.0, dn - q)
                    if up <= 1e-9 and dn <= 1e-9:
                        self._v3_ex_pend.pop(p, None)
                    else:
                        self._v3_ex_pend[p] = (up, dn)
        except Exception:
            pass
        return super().on_fill(fill, portfolio, exchange)

    def quote(self, orders, market, portfolio):
        out = super().quote(orders, market, portfolio)
        try:
            iv = market.get("interval_id")
            if getattr(self, "_wc_iv", None) != iv:
                # Preserve previous interval's quotes until fills arrive (guards late hedge() across boundary)
                self._wc_prev_iv = getattr(self, "_wc_iv", None)
                self._wc_prev_q = dict(getattr(self, "_wc_q", None) or {})
                self._wc_iv, self._wc_q = iv, {}
            by = {o["order_id"]: o for o in orders}
            for oid, px in (out or {}).items():
                o = by.get(oid)
                if o is None:
                    continue
                # once quoted, always counted: a withdrawal may reach the exchange too late
                if px is not None:
                    self._wc_q[oid] = (o["product_id"], o["side"], float(o["quantity"]))
        except Exception:
            pass
        return out

    def _wc_unseen(self, market, include_ex=False):
        u = {}
        iv = market.get("interval_id")
        # 1. Unseen customer quotes from the previous interval
        qsrc = None
        if getattr(self, "_wc_iv", None) not in (None, iv):
            qsrc = getattr(self, "_wc_q", None)
        elif self.late_hedge_guard and self._wc_prev_iv is not None and self._wc_prev_iv != iv:
            # Even after quote(iv) ran, previous interval fills may still be arriving if not yet seen in on_fill
            if getattr(self, "_cust_fill_iv", None) != self._wc_prev_iv:
                qsrc = self._wc_prev_q
        if qsrc:
            for p, side, q in qsrc.values():
                x = u.get(p, (0.0, 0.0))
                u[p] = (x[0] + q, x[1]) if side == "SELL" else (x[0], x[1] + q)
        # 2. In-flight exchange trades from on_market / prior hedge in the same interval
        if include_ex and self.late_hedge_guard and self._v3_ex_iv == iv and self._v3_ex_pend:
            for p, (eu, ed) in self._v3_ex_pend.items():
                x = u.get(p, (0.0, 0.0))
                u[p] = (x[0] + eu, x[1] + ed)
        return u if u else None

    def hedge(self, market, portfolio):
        unseen = self._wc_unseen(market, include_ex=True) if self.late_hedge_guard else None
        res = self._v3_clamp(super().hedge(market, portfolio), market, portfolio, unseen)
        self._v3_record_ex(res, market)
        return res


if hasattr(_V3, "on_market"):
    def _v3_on_market(self, market, portfolio=None, exchange=None):
        res = self._v3_clamp(_V3.on_market(self, market, portfolio, exchange), market, portfolio, self._wc_unseen(market, include_ex=False))
        self._v3_record_ex(res, market)
        return res
    Dealer.on_market = _v3_on_market
_JSV = Dealer

# ======================================================================= r8_core_v4 (names prefixed R8)

import gc
import math
import time
import numpy as np
try:
    from rfq.sdk import r8_trades_action
except ImportError:                                  # offline tests only
    def r8_trades_action(x):
        return x

R8XF = {'M051': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0}, 'M052': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M015': 0.5}, 'M053': {'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M054': {'M033': 3.75, 'M032': 0.9375, 'M042': 7.5, 'M015': 0.75}, 'M055': {'M034': 1.5}, 'M056': {'M033': 10.5, 'M032': 2.625, 'M042': 21.0, 'M015': 2.5, 'M001': 1.0, 'M034': 0.75, 'M018': 2.0}, 'M057': {'M022': 2.0, 'M006': 1.0, 'M024': 0.5, 'M042': 0.5}, 'M058': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M048': 0.5}, 'M059': {'M042': 1.5, 'M032': 1.5, 'M045': 1.5, 'M014': 0.5}, 'M060': {'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M061': {'M034': 3.0}, 'M062': {'M027': 3.0}, 'M063': {'M010': 0.25, 'M037': 0.25, 'M021': 0.25}, 'M064': {'M016': 0.5, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0, 'M049': 0.25}, 'M065': {'M040': 0.5}, 'M066': {'M021': 0.25, 'M012': 1.0, 'M001': 0.25}, 'M067': {'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M034': 2.0, 'M038': 1.5}, 'M068': {'M003': 1.0, 'M032': 0.25}, 'M069': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M070': {'M041': 1.0, 'M022': 1.5}, 'M071': {'M010': 0.75, 'M037': 0.75, 'M021': 0.75}, 'M072': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5}, 'M073': {'M022': 1.5}, 'M074': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125}, 'M075': {'M029': 0.25, 'M003': 1.0, 'M025': 1.5}, 'M076': {'M041': 0.75, 'M016': 0.75, 'M025': 0.5, 'M034': 1.0, 'M038': 0.75, 'M026': 0.25, 'M042': 2.0}, 'M077': {'M036': 0.5}, 'M078': {'M008': 2.0, 'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M079': {'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0}, 'M080': {'M003': 0.5, 'M032': 0.125, 'M006': 0.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}, 'M081': {'M003': 0.5}, 'M082': {'M008': 1.5, 'M014': 1.5, 'M033': 2.625, 'M032': 0.90625, 'M042': 5.25, 'M015': 0.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M003': 1.0}, 'M083': {'M008': 2.0, 'M033': 0.375, 'M032': 0.09375, 'M042': 0.75, 'M048': 0.125, 'M029': 2.0, 'M015': 0.25, 'M028': 2.0}, 'M084': {'M035': 1.5}, 'M085': {'M011': 1.0, 'M046': 0.25, 'M045': 0.5, 'M034': 5.0, 'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M038': 1.5, 'M026': 0.5, 'M042': 4.0}, 'M086': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25}, 'M087': {'M023': 1.125, 'M003': 0.125, 'M032': 0.03125, 'M006': 0.125, 'M050': 0.375, 'M035': 0.25, 'M018': 1.0, 'M027': 4.5}, 'M088': {'M039': 1.0, 'M034': 0.375, 'M006': 1.0, 'M003': 1.5, 'M032': 0.375}, 'M089': {'M012': 0.5}, 'M090': {'M040': 1.5}, 'M091': {'M033': 2.625, 'M032': 0.65625, 'M042': 5.25, 'M015': 2.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M010': 0.5, 'M036': 1.0}, 'M092': {'M010': 1.0, 'M022': 0.25, 'M029': 0.25, 'M003': 1.0, 'M025': 1.5, 'M015': 0.25}, 'M093': {'M012': 0.25, 'M015': 0.5}, 'M094': {'M041': 2.0}, 'M095': {'M001': 1.0, 'M031': 0.5, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M096': {'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M097': {'M030': 1.5}, 'M098': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5, 'M006': 0.25}, 'M099': {'M034': 1.5, 'M048': 1.0, 'M041': 1.0, 'M022': 1.5, 'M047': 0.25, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0}, 'M100': {'M047': 2.0}, 'M101': {'M007': 1.5}, 'M102': {'M031': 3.0}, 'M103': {'M021': 0.5}, 'M104': {'M011': 0.5}, 'M105': {'M008': 1.0, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M010': 2.5, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M036': 2.0, 'M031': 0.25}, 'M106': {'M011': 0.5}, 'M107': {'M029': 2.0, 'M028': 1.5, 'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.5, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M022': 0.5}, 'M108': {'M007': 0.5, 'M006': 0.5, 'M004': 0.5}, 'M109': {'M033': 0.5}, 'M110': {'M041': 0.375, 'M016': 1.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0, 'M030': 0.375}, 'M111': {'M026': 1.0, 'M042': 7.0, 'M009': 0.25, 'M011': 1.5, 'M046': 0.375, 'M045': 0.75, 'M034': 7.5, 'M041': 2.25, 'M016': 2.25, 'M025': 1.5, 'M038': 2.25, 'M024': 0.25}, 'M112': {'M041': 3.0}, 'M113': {'M036': 2.5, 'M043': 1.0, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M010': 1.0}, 'M114': {'M016': 1.0, 'M048': 0.25, 'M026': 2.0}, 'M115': {'M044': 3.0}, 'M116': {'M041': 2.0}, 'M117': {'M016': 1.0, 'M033': 6.0, 'M032': 1.5, 'M042': 12.0, 'M015': 2.0, 'M049': 0.5}, 'M118': {'M046': 1.5, 'M005': 0.5, 'M020': 1.0}, 'M119': {'M041': 4.5, 'M004': 1.5, 'M009': 1.5, 'M010': 2.0, 'M022': 0.5, 'M029': 0.5, 'M003': 2.0, 'M025': 3.0, 'M015': 0.5}, 'M120': {'M031': 1.5, 'M009': 0.25, 'M047': 0.5, 'M033': 5.625, 'M032': 1.40625, 'M042': 11.25, 'M015': 1.125, 'M036': 2.0}, 'M121': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0, 'M008': 2.0}, 'M122': {'M046': 2.0}, 'M123': {'M049': 0.5, 'M042': 2.25, 'M032': 2.25, 'M045': 2.25, 'M014': 0.75, 'M021': 0.5, 'M012': 2.0, 'M001': 0.5}, 'M124': {'M003': 1.0, 'M048': 1.0, 'M034': 0.25, 'M040': 1.0}, 'M125': {'M048': 2.0, 'M012': 0.375, 'M015': 0.75, 'M002': 1.5, 'M040': 1.5}, 'M126': {'M020': 0.25, 'M012': 0.5, 'M015': 1.0}, 'M127': {'M004': 1.5, 'M007': 2.0, 'M022': 0.25, 'M037': 0.5}, 'M128': {'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M129': {'M012': 0.5, 'M017': 2.0, 'M001': 0.5}, 'M130': {'M004': 2.0}, 'M131': {'M021': 1.0, 'M050': 1.0, 'M022': 0.25}, 'M132': {'M024': 2.0, 'M007': 0.5, 'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M133': {'M044': 1.0, 'M030': 0.5}, 'M134': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5}, 'M135': {'M003': 0.5, 'M024': 2.0, 'M046': 2.25, 'M005': 0.75, 'M020': 1.5}, 'M136': {'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M003': 0.03125, 'M032': 0.0078125, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M137': {'M010': 0.0625, 'M037': 0.0625, 'M021': 0.0625, 'M041': 3.0, 'M005': 0.25, 'M042': 1.5, 'M039': 0.5}, 'M138': {'M001': 0.5}, 'M139': {'M043': 0.5, 'M036': 0.25}, 'M140': {'M018': 1.5, 'M013': 0.25, 'M029': 1.0}, 'M141': {'M025': 1.5}, 'M142': {'M030': 3.0}, 'M143': {'M031': 2.25, 'M009': 0.375, 'M047': 0.75, 'M033': 8.4375, 'M032': 2.109375, 'M042': 16.875, 'M015': 1.6875, 'M036': 3.0}, 'M144': {'M029': 0.5, 'M004': 0.5, 'M050': 0.5, 'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.125}, 'M145': {'M020': 0.5}, 'M146': {'M041': 6.75, 'M004': 2.25, 'M009': 2.25, 'M010': 3.0, 'M022': 0.75, 'M029': 0.75, 'M003': 3.25, 'M025': 4.5, 'M015': 0.75, 'M023': 2.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M042': 0.5, 'M028': 0.5, 'M046': 4.0}, 'M147': {'M013': 0.5, 'M024': 1.0, 'M031': 2.0, 'M003': 0.5, 'M036': 0.5}, 'M148': {'M021': 0.5, 'M012': 2.0, 'M001': 0.5, 'M029': 1.5, 'M016': 1.0, 'M043': 1.0}, 'M149': {'M022': 1.0, 'M050': 1.0, 'M033': 0.5, 'M032': 0.125, 'M042': 1.0}, 'M150': {'M047': 1.5, 'M033': 0.65625, 'M032': 3.5390625, 'M042': 4.6875, 'M015': 0.65625, 'M001': 0.8125, 'M034': 0.046875, 'M018': 0.125, 'M010': 0.125, 'M036': 0.25, 'M031': 1.0, 'M049': 0.75, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0}, 'M151': {'M033': 21.0, 'M032': 5.25, 'M042': 43.0, 'M015': 5.0, 'M001': 2.0, 'M034': 2.0, 'M018': 4.0, 'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M038': 0.375, 'M026': 0.125, 'M036': 0.5}, 'M152': {'M004': 2.0, 'M038': 2.0}, 'M153': {'M001': 2.0, 'M025': 0.25}, 'M154': {'M033': 2.0}, 'M155': {'M013': 1.5, 'M024': 0.25, 'M026': 0.5, 'M044': 1.0}, 'M156': {'M018': 2.0, 'M029': 2.0}, 'M157': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25}, 'M158': {'M038': 1.0, 'M030': 1.5, 'M022': 1.0, 'M031': 0.5}, 'M159': {'M045': 0.25, 'M024': 0.25, 'M009': 0.5}, 'M160': {'M041': 13.5, 'M004': 4.5, 'M009': 4.5, 'M010': 6.5, 'M022': 1.5, 'M029': 1.5, 'M003': 6.5, 'M025': 9.0, 'M015': 1.5, 'M023': 4.5, 'M032': 1.625, 'M006': 0.5, 'M050': 1.5, 'M035': 1.0, 'M018': 4.0, 'M027': 18.0, 'M042': 1.0, 'M028': 1.0, 'M046': 8.0, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M002': 0.25, 'M033': 1.0}, 'M161': {'M013': 3.0}, 'M162': {'M041': 3.0}, 'M163': {'M005': 1.5}, 'M164': {'M043': 1.5}, 'M165': {'M002': 1.0, 'M005': 0.25}, 'M166': {'M044': 1.5}, 'M167': {'M047': 0.25, 'M021': 1.0}, 'M168': {'M002': 0.625, 'M016': 0.25, 'M006': 1.5, 'M048': 0.5, 'M012': 6.09375, 'M015': 0.1875, 'M040': 0.375, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0}, 'M169': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25, 'M041': 2.0, 'M025': 0.5}, 'M170': {'M041': 6.0}, 'M171': {'M044': 0.5}, 'M172': {'M041': 3.0, 'M016': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0}, 'M173': {'M043': 3.0}, 'M174': {'M007': 0.25, 'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M175': {'M038': 2.0}, 'M176': {'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M177': {'M050': 0.5}, 'M178': {'M044': 2.0, 'M023': 2.25, 'M003': 0.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M004': 0.25, 'M001': 2.0, 'M046': 0.25}, 'M179': {'M014': 1.5, 'M012': 0.5, 'M015': 1.0, 'M003': 0.25}, 'M180': {'M025': 0.5, 'M040': 1.0, 'M045': 1.0, 'M026': 1.5}, 'M181': {'M031': 0.75, 'M047': 0.25}, 'M182': {'M009': 0.5}, 'M183': {'M005': 1.5, 'M048': 0.5, 'M012': 0.09375, 'M015': 0.1875, 'M002': 0.375, 'M040': 0.375}, 'M184': {'M022': 2.0}, 'M185': {'M023': 1.5}, 'M186': {'M018': 1.5, 'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M187': {'M038': 2.0, 'M049': 0.25}, 'M188': {'M029': 1.5, 'M041': 6.0, 'M031': 2.0}, 'M189': {'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M190': {'M019': 2.0, 'M004': 0.25, 'M046': 0.5}, 'M191': {'M041': 0.5, 'M033': 1.5, 'M032': 0.375, 'M042': 3.0}, 'M192': {'M034': 1.0, 'M048': 1.0, 'M029': 1.0}, 'M193': {'M041': 2.0}, 'M194': {'M003': 1.5}, 'M195': {'M030': 2.0, 'M017': 2.0, 'M042': 1.0, 'M002': 0.25, 'M005': 0.0625}, 'M196': {'M043': 1.5, 'M045': 0.5, 'M024': 0.5, 'M009': 1.0}, 'M197': {'M017': 0.5}, 'M198': {'M030': 1.5}, 'M199': {'M025': 1.5}, 'M200': {'M012': 0.75, 'M017': 3.0, 'M001': 0.75, 'M035': 0.75}, 'M201': {'M046': 0.5, 'M045': 1.0}, 'M202': {'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M203': {'M044': 1.5}, 'M204': {'M009': 3.0}, 'M205': {'M011': 1.75, 'M046': 0.25, 'M019': 0.0625, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M206': {'M044': 3.0, 'M012': 2.0}, 'M207': {'M007': 2.0, 'M004': 1.5, 'M027': 0.75, 'M047': 0.5, 'M016': 0.25, 'M048': 0.0625, 'M026': 0.5}, 'M208': {'M034': 6.0}, 'M209': {'M008': 0.75, 'M014': 0.75, 'M033': 1.3125, 'M032': 0.453125, 'M042': 2.625, 'M015': 0.3125, 'M001': 0.125, 'M034': 0.09375, 'M018': 0.25, 'M003': 0.5, 'M049': 1.5, 'M044': 0.5}, 'M210': {'M018': 2.0, 'M006': 0.5, 'M026': 0.5, 'M015': 1.0, 'M045': 0.125, 'M024': 0.125, 'M009': 0.25}, 'M211': {'M002': 2.0, 'M019': 1.5}, 'M212': {'M022': 4.0, 'M006': 2.0, 'M024': 1.0, 'M042': 1.0, 'M023': 1.5, 'M050': 0.25, 'M013': 1.0, 'M012': 0.375, 'M017': 1.5, 'M001': 0.375, 'M035': 0.375}, 'M213': {'M018': 0.5, 'M010': 0.25, 'M027': 0.5, 'M043': 1.0, 'M030': 1.0}, 'M214': {'M008': 1.5, 'M012': 2.25, 'M038': 3.0, 'M003': 1.5, 'M027': 0.375, 'M010': 3.75, 'M033': 7.875, 'M032': 1.96875, 'M042': 15.75, 'M015': 7.875, 'M001': 0.75, 'M034': 0.5625, 'M018': 1.5, 'M036': 3.0, 'M031': 0.375}, 'M215': {'M012': 2.0, 'M010': 0.125, 'M037': 0.125, 'M021': 0.125, 'M041': 6.0, 'M005': 0.5, 'M042': 3.0, 'M039': 1.0}, 'M216': {'M020': 0.5}, 'M217': {'M003': 0.25, 'M034': 12.0, 'M016': 2.0, 'M048': 0.5, 'M026': 4.0, 'M018': 1.5}, 'M218': {'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M219': {'M015': 0.5}, 'M220': {'M003': 1.53125, 'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M032': 0.0078125, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M221': {'M046': 3.0}, 'M222': {'M002': 1.5}, 'M223': {'M032': 2.0, 'M034': 0.25}, 'M224': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 3.375, 'M048': 0.09375, 'M026': 0.75, 'M041': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0, 'M019': 0.5}, 'M225': {'M018': 1.5, 'M022': 1.5, 'M050': 1.5, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5}, 'M226': {'M016': 2.0}, 'M227': {'M030': 1.5, 'M033': 0.75, 'M032': 2.1875, 'M042': 1.5, 'M015': 0.25, 'M049': 0.25}, 'M228': {'M005': 0.5}, 'M229': {'M035': 0.5}, 'M230': {'M009': 0.25, 'M046': 2.0, 'M013': 1.5, 'M012': 2.0, 'M002': 1.5}, 'M231': {'M003': 3.0}, 'M232': {'M009': 1.0, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M037': 0.25}, 'M233': {'M043': 2.0, 'M013': 2.0, 'M003': 0.5, 'M035': 1.0, 'M022': 1.0}, 'M234': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M043': 1.5, 'M029': 0.25, 'M015': 0.5}, 'M235': {'M022': 1.5}, 'M236': {'M001': 0.5, 'M024': 1.5, 'M020': 1.0}, 'M237': {'M029': 0.375, 'M003': 1.5, 'M025': 3.875, 'M035': 1.5, 'M040': 0.25, 'M045': 0.25, 'M026': 0.375, 'M013': 1.5}, 'M238': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M050': 1.5}, 'M239': {'M035': 0.5, 'M031': 4.5, 'M009': 0.75, 'M047': 1.5, 'M033': 16.875, 'M032': 4.21875, 'M042': 33.75, 'M015': 3.375, 'M036': 6.0, 'M014': 0.25, 'M004': 0.5}, 'M240': {'M026': 3.0}, 'M241': {'M003': 2.0, 'M018': 2.0, 'M028': 1.0}, 'M242': {'M006': 0.5, 'M033': 1.0, 'M020': 1.5}, 'M243': {'M001': 0.5}, 'M244': {'M016': 1.5, 'M040': 0.5}, 'M245': {'M039': 1.0, 'M001': 0.5, 'M021': 2.0, 'M031': 0.25}, 'M246': {'M015': 0.25, 'M041': 0.25}, 'M247': {'M037': 1.5}, 'M248': {'M018': 1.5, 'M039': 0.25}, 'M249': {'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M250': {'M035': 2.0, 'M043': 0.75, 'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M251': {'M012': 3.0}, 'M252': {'M026': 0.5, 'M002': 1.5, 'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M253': {'M044': 0.25, 'M010': 0.25, 'M012': 1.0}, 'M254': {'M009': 1.0, 'M033': 0.25, 'M002': 1.0, 'M005': 1.0}, 'M255': {'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M048': 1.0, 'M039': 0.5}, 'M256': {'M038': 0.5, 'M036': 0.25, 'M030': 0.75}, 'M257': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M009': 0.5, 'M047': 2.0}, 'M258': {'M001': 2.0, 'M023': 1.5, 'M034': 1.5}, 'M259': {'M021': 0.25, 'M010': 0.5, 'M022': 0.125, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M015': 0.125, 'M041': 1.0, 'M048': 1.0, 'M027': 1.0}, 'M260': {'M042': 0.5}, 'M261': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 0.375, 'M048': 0.09375, 'M026': 0.75, 'M037': 1.0, 'M041': 6.0, 'M010': 0.5}, 'M262': {'M020': 1.5}, 'M263': {'M019': 6.0, 'M004': 0.75, 'M046': 1.5}, 'M264': {'M019': 0.5}, 'M265': {'M046': 1.5}, 'M266': {'M029': 1.5, 'M016': 2.0}, 'M267': {'M041': 0.5, 'M007': 1.0, 'M015': 0.25}, 'M268': {'M020': 0.5, 'M015': 2.0, 'M010': 0.25}, 'M269': {'M019': 1.0, 'M005': 0.375, 'M048': 0.125, 'M012': 0.0234375, 'M015': 0.046875, 'M002': 0.09375, 'M040': 0.09375, 'M025': 0.375}, 'M270': {'M012': 0.5}, 'M271': {'M026': 0.5, 'M015': 1.625, 'M010': 0.125, 'M048': 0.5, 'M007': 0.75, 'M045': 0.375, 'M043': 0.375, 'M029': 0.0625, 'M003': 2.0}, 'M272': {'M041': 0.25, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5, 'M028': 1.0}, 'M273': {'M049': 0.75, 'M042': 3.375, 'M032': 3.375, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0, 'M001': 0.75, 'M018': 2.0}, 'M274': {'M049': 1.5, 'M043': 1.5, 'M008': 3.0, 'M033': 0.5625, 'M032': 0.140625, 'M042': 1.125, 'M048': 0.1875, 'M029': 3.0, 'M015': 0.375, 'M028': 3.0, 'M016': 2.0, 'M023': 2.0}, 'M275': {'M007': 0.5, 'M015': 1.0, 'M005': 1.0, 'M026': 2.0, 'M011': 1.0}, 'M276': {'M041': 1.5, 'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M277': {'M048': 1.5, 'M023': 2.0, 'M011': 2.0, 'M018': 1.0}, 'M278': {'M008': 1.5}, 'M279': {'M044': 0.75, 'M038': 0.25, 'M008': 0.5, 'M002': 1.5, 'M005': 0.375, 'M012': 0.5}, 'M280': {'M030': 2.75, 'M016': 2.0, 'M033': 12.0, 'M032': 3.0, 'M042': 24.0, 'M015': 4.0, 'M049': 1.0, 'M003': 2.0, 'M028': 0.25}, 'M281': {'M027': 0.5}, 'M282': {'M023': 2.0, 'M046': 2.0, 'M008': 1.5, 'M032': 4.0, 'M034': 0.5}, 'M283': {'M008': 1.0, 'M028': 0.5, 'M013': 1.5}, 'M284': {'M018': 1.0, 'M015': 2.0}, 'M285': {'M008': 1.0, 'M027': 1.0, 'M040': 2.0, 'M017': 2.0, 'M009': 2.0}, 'M286': {'M044': 1.0}, 'M287': {'M037': 0.5, 'M002': 1.5, 'M014': 0.25}, 'M288': {'M013': 2.0}, 'M289': {'M032': 0.25, 'M046': 0.5, 'M045': 0.25}, 'M290': {'M048': 1.5, 'M015': 0.25}, 'M291': {'M007': 1.0, 'M028': 1.5, 'M027': 2.0, 'M010': 0.375, 'M037': 0.375, 'M021': 0.375}, 'M292': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25, 'M006': 0.5, 'M033': 1.0, 'M020': 1.5, 'M040': 1.5, 'M031': 0.25}, 'M293': {'M011': 0.25, 'M014': 0.375, 'M012': 0.125, 'M015': 0.25, 'M003': 0.0625}, 'M294': {'M031': 1.5, 'M036': 1.5, 'M029': 1.5, 'M009': 1.5}, 'M295': {'M045': 0.5}, 'M296': {'M020': 1.5}, 'M297': {'M042': 1.0, 'M017': 0.5, 'M041': 2.0, 'M020': 2.0, 'M029': 0.375, 'M031': 0.5}, 'M298': {'M018': 1.5, 'M047': 2.0, 'M044': 0.125}, 'M299': {'M021': 2.0, 'M009': 1.5, 'M005': 0.25, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M300': {'M007': 0.25, 'M014': 0.25, 'M003': 0.5, 'M032': 0.125, 'M006': 1.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}}            # formula product -> {independent: weight}
R8CUST = {'EL5P': 0.566, 'WL2X': 0.566, 'HL4I': 0.557, 'FI8G': 0.442, 'MH8G': 0.442, 'WC5L': 0.451}        # customer -> accuracy (others 0.5)
R8SB = {'M001': 0.0037656, 'M002': 0.0031332, 'M003': 0.0025334, 'M004': 0.0032917, 'M005': 0.0034984, 'M006': 0.0019077, 'M007': 0.0039856, 'M008': 0.0021954, 'M009': 0.0025093, 'M010': 0.0034552, 'M011': 0.0035839, 'M012': 0.0019983, 'M013': 0.0044269, 'M014': 0.0034578, 'M015': 0.0046369, 'M016': 0.0040724, 'M017': 0.0019191, 'M018': 0.0046501, 'M019': 0.0037157, 'M020': 0.0046633, 'M021': 0.0045436, 'M022': 0.0033971, 'M023': 0.0035605, 'M024': 0.003465, 'M025': 0.0024128, 'M026': 0.0036611, 'M027': 0.0018946, 'M028': 0.0043751, 'M029': 0.0032141, 'M030': 0.0022079, 'M031': 0.004172, 'M032': 0.003698, 'M033': 0.0047969, 'M034': 0.0031035, 'M035': 0.0034259, 'M036': 0.0028644, 'M037': 0.0047758, 'M038': 0.0029459, 'M039': 0.0023919, 'M040': 0.0022917, 'M041': 0.0039428, 'M042': 0.0021006, 'M043': 0.0034136, 'M044': 0.0022565, 'M045': 0.0050169, 'M046': 0.0034746, 'M047': 0.0021738, 'M048': 0.0033448, 'M049': 0.0023354, 'M050': 0.0039158}            # tick vol per independent
R8HT = 60            # horizon in ticks (0.5 s)
R8NOTB = (1e3, 3e3, 1e4, 3e4)


class R8Dealer:
    def __init__(self, kappa=0.55, beta_f=0.6, beta_b=0.9, rho_mult=1.0, hurdle=5.0, skew=12.0, size_c=0.5, nmax_frac=0.5, cap_child=1, pos_frac=0.88,
                 grp_frac=0.92, gap=1.0, caps=(0.009, 0.002), order_share=0.28, order_base=1500.0, vo=2.7, vn=0.001, own_w=0.0, cust_on=True, glide=8,
                 fast=True, quiet=4.6, lead=1.35, lead_n=1.35, learn_n=6000.0, ev_bp=10.0, ev_cap=60e3, asel=0.5, guard_n=150, guard_z=2.5, kn=400.0, lim_frac=0.90, grp_q=0.90):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.ready, self.iv, self.prev, self.pv = False, None, None, None
        self.t0 = self.tD = self.last_act = self.last_q = 0.0
        self.mu, self.spent, self.open_q, self.results = [], 0.0, {}, {}
        self.wins = [[] for _ in range(5)]                  # winning price over our reference / (vo + vn x notional), per ticket-size bin
        self.rv, self.own, self.wo, self.wn, self.nb = {}, [0.0, 0.0], 1.0, 1.0, [500.0, 1700.0, 5500.0, 16000.0, 45000.0]
        self.bid, self.best, self.lam, self.stop, self.acc, self.hist = {}, [None] * 5, 1.0, False, {}, []
        self.offer, self.goffer, self.inflight = {}, {}, {}
        self.strict = False
        self.kap = 1.0

    # ---------------------------------------------------------------- setup
    def _setup(self, m):
        pr = m["products"]
        self.P = list(pr)
        self.ix = {p: i for i, p in enumerate(self.P)}
        n = self.n = len(self.P)

        def g(f):
            return np.array([float(pr[p].get(f) or 0.0) for p in self.P])
        self.L, self.IL, self.k = g("max_long"), g("interval_max_long"), np.maximum(g("liquidity"), 1.0)
        self.fee, self.tick, self.hl = g("fee_rate") * 1e4, g("tick_size"), np.maximum(g("impact_half_life"), .5)
        self.mrk = g("max_risk")
        self.bi = np.array([i for i, p in enumerate(self.P) if p not in R8XF])
        self.fi = np.array([i for i, p in enumerate(self.P) if p in R8XF])
        ib = {self.P[i]: j for j, i in enumerate(self.bi)}
        self.W = np.zeros((len(self.fi), len(self.bi)))
        for r, i in enumerate(self.fi):
            for q, w in R8XF[self.P[i]].items():
                self.W[r, ib[q]] = w
        self.sb = np.array([R8SB[self.P[i]] for i in self.bi])
        lo, hi = math.log(self.k.min()), math.log(self.k.max())
        self.capbp = self.caps[0] * (self.caps[1] / self.caps[0]) ** ((np.log(self.k) - lo) / max(hi - lo, 1e-9)) * 1e4
        self.groups = [([(self.ix[p], float(w)) for p, w in gr["weights"].items()], float(gr["max_risk"]), float(gr.get("interval_limit") or gr["max_risk"]),
                        float(gr.get("limit") or gr["max_risk"])) for gr in (m.get("groups") or [])]
        self.pg = [[] for _ in range(n)]
        for gi, (mem, _, _, _) in enumerate(self.groups):
            for i, w in mem:
                self.pg[i].append((gi, w))
        self.N = int((m.get("round") or {}).get("NUM_INTERVALS", 400))
        self.HI = R8HT // 10
        self.rho = self.rho_mult * (1.0 - .5 ** (R8HT * .5 / self.hl))
        self.beta = np.where(np.isin(np.arange(n), self.bi), self.beta_b, self.beta_f)
        self.D, self.tD = np.zeros(n), time.monotonic()
        self.A = np.zeros(n)
        self.EX = np.zeros((n, len(self.bi)))
        self.ready = True
        gc.freeze()

    # ---------------------------------------------------------------- state
    def _refit(self, px):
        val = self.W @ px[self.bi]
        S = self.S = self.W * px[self.bi] / val[:, None]
        self.Mi = np.linalg.inv(S.T @ S + np.eye(len(self.bi)))
        self.M = self.Mi @ S.T
        PO = np.zeros((self.n, len(self.bi)))
        PO[self.bi, np.arange(len(self.bi))] = 1.0
        PO[self.fi] = S
        self.EX = PO
        Sg = PO * self.sb[None, :] * math.sqrt(R8HT)
        self.C = Sg @ Sg.T
        self.sd = np.sqrt(np.diag(self.C))

    def _update(self, m):
        if not self.ready:
            self._setup(m)
        px = np.array([m["prices"][p] for p in self.P], float)
        if m["price_version"] != self.pv:
            self.pv = m["price_version"]
            lp, t = np.log(px), time.monotonic()
            self.D *= .5 ** (min(t - self.tD, 6.0) / self.hl)
            self.tD = t
            if self.prev is not None:
                d = lp - self.prev
                if int((np.abs(d) > 1e-9).sum()) > 200:              # a clock move (with trades mixed in when we skipped updates)
                    dd = d
                    r = d
                    for _ in range(2):
                        dx = self.Mi @ (self.S.T @ dd[self.fi] + dd[self.bi])
                        fit = np.empty(self.n)
                        fit[self.bi], fit[self.fi] = dx, self.S @ dx
                        r = d - fit
                        dd = fit + np.clip(r, -4e-4, 4e-4)
                    d = np.where(np.abs(r) > 8e-4, r, 0.0)
                self.D = np.clip(self.D + d * 1e4, -self.capbp, self.capbp)
            self.prev = lp
        if m["interval_id"] != self.iv:
            self.iv, self.t0 = m["interval_id"], time.monotonic()
            self._refit(px)
            if self.kn > 0:
                self.kap = self._kap()
            lf = np.log(px) - self.D / 1e4
            if len(self.hist) >= self.HI:                            # RFQs of HI intervals ago: was the customer right on the impact-free price?
                l0, rq = self.hist.pop(0)
                mv = lf - l0
                for c, i, sd in rq:
                    z = self.acc.setdefault(c, [0.0, 0.0])
                    z[0] += 1.0
                    z[1] += mv[i] * sd > 0
            e, rq = np.zeros(self.n), []
            for o in m["active_orders"]:
                c, i, sd = o["customer_id"], self.ix[o["product_id"]], 1.0 if o["side"] == "BUY" else -1.0
                rq.append((c, i, sd))
                x = self._x(c)
                if abs(x - .5) > .015:
                    e[i] += (2 * x - 1) * .79788 * sd
            self.hist.append((lf, rq))
            self.mu.insert(0, (self.C @ (e / self.sd)) * 1e4)
            del self.mu[self.HI:]
            self.bid, self.last_act = {}, 0.0
        tau = min((time.monotonic() - self.t0) / 5.0, 1.0)
        drift = np.zeros(self.n)
        for lag, mu in enumerate(self.mu):
            drift += mu * max(self.HI - lag - tau, 0.0) / self.HI
        pf = px * np.exp(-self.D / 1e4)
        g = np.log(pf[self.fi]) - np.log(self.W @ pf[self.bi])
        x = self.M @ g
        w = np.empty(self.n)
        w[self.bi], w[self.fi] = -x * 1e4, (g - self.S @ x) * 1e4
        self.A = self.kappa * drift - self.rho * self.D - self.beta * np.clip(w, -60, 60)
        self.px = px
        return px

    def _kap(self):
        """shared customer-strength factor learnt from all scored RFQs, shrunk to 1 (kn pseudo-RFQs per customer)"""
        num = den = w0 = 0.0
        for c, x0 in R8CUST.items():
            d = x0 - .5
            w0 += d * d
            z = self.acc.get(c)
            if z:
                num += (z[1] - .5 * z[0]) * d
                den += z[0] * d * d
        w0 *= self.kn
        return min(max((num + w0) / (den + w0), 0.0), 1.2) if den + w0 > 0 else 1.0

    def _x(self, c):
        x0, z = R8CUST.get(c, .5), self.acc.get(c)
        if self.kn > 0:
            x0 = .5 + self.kap * (x0 - .5)
        if z is None or self.learn_n <= 0:
            return x0
        x = (x0 * self.learn_n + z[1]) / (self.learn_n + z[0])
        n = z[0]
        if self.guard_n and n >= self.guard_n:
            h = z[1] / n
            if abs(h - x0) > self.guard_z * math.sqrt(max(x0 * (1 - x0), 1e-6) / n):
                x = h if abs(h - .5) > 2.0 * math.sqrt(.25 / n) else .5
        return x

    # ---------------------------------------------------------------- exchange
    def on_market(self, m, pf, exchange):
        """a new interval's market: trade on its RFQs before the match's fills and results are delivered"""
        try:
            if not self.fast or m.get("closing") or m["interval_id"] == self.iv:
                return None
            off, goff = self.offer, self.goffer
            self.offer, self.goffer = {}, {}
            tr = self._hedge(m, pf, (off, goff, self.inflight))
            return r8_trades_action(tr) if tr else None
        except Exception:
            if self.strict:
                raise
            return None

    def on_ack(self, a):
        try:
            if "executions" in a or (a.get("status") == "rejected" and a.get("code") != "STALE_QUOTE" and "order_id" not in a):
                self.inflight = {}
        except Exception:
            pass

    def hedge(self, m, pf):
        try:
            self.inflight = {}                                       # never called while a trade is un-acked
            return self._hedge(m, pf)
        except Exception:
            if self.strict:
                raise
            return []

    def _hedge(self, m, pf, pend=None):
        px = self._update(m)
        pos = np.array([float(pf["positions"].get(p, 0.0)) for p in self.P])
        left = self.N - m["interval_id"]
        if m.get("closing") or left <= 0:
            return self._close(pos)
        now = time.monotonic()
        if pend is None and (now - self.last_act < self.gap or now - self.t0 > self.quiet):    # quiet: no trade in flight at the next market
            return []
        f = min(1.0, max(0.0, left - 1) / self.glide)
        cap = np.floor(np.maximum(self.L + f * (self.pos_frac * self.IL - self.L), 0.0) if f < 1 else self.pos_frac * self.IL)
        bc = int(pf.get("breach_count", 0) or 0)
        gfrac = self.grp_frac * (1.0 if bc < 5 else .75 if bc < 8 else .5)
        up, dn = pos, pos                                              # highest / lowest position the pending fills can leave
        if pend is not None:
            up, dn = pos.copy(), pos.copy()
            for (i, sd), q in pend[0].items():
                (up if sd > 0 else dn)[i] += sd * q
            for i, q in pend[2].items():
                (up if q > 0 else dn)[i] += q
        al = self.A - self.skew * (pos if pend is None else .5 * (up + dn)) / self.L
        for v in m.get("events") or ():                                # an announced jump ahead: do not add exposure to it
            i0 = self.ix.get(v.get("product_id"))
            if i0 is not None and v["first_interval"] - 1 <= m["interval_id"] <= v["last_interval"] and i0 in self.bi:
                b = int(np.searchsorted(self.bi, i0))
                x = float((pos * px) @ self.EX[:, b])
                al = al - self.EX[:, b] * max(-1.0, min(1.0, x / self.ev_cap)) * self.ev_bp * float(v.get("mean_abs_pct") or 1.0)
        e = np.abs(al) - self.fee - self.hurdle
        s = np.sign(al)
        room = cap - np.where(s > 0, up, -dn)
        goff = {}
        if pend is None:                                               # every open quote may still fill: stay inside max risk with all of them
            ou, od = np.zeros(self.n), np.zeros(self.n)
            for (i, sd), qq in self.offer.items():
                (ou if sd > 0 else od)[i] = qq
            room = np.minimum(room, .97 * self.mrk - np.where(s > 0, pos + ou, od - pos))
            goff = self.goffer
        q = np.floor(np.minimum(self.size_c * self.k * e / 1e4, np.maximum(1.0, self.nmax_frac * self.IL)))
        q = np.minimum(q, np.floor(room))
        over = (np.abs(pos) - cap) * (pend is None)                                       # outside the cap (customer fills, glide): come back whatever alpha says
        cand = np.flatnonzero(q >= 1)
        cand = cand[np.argsort(-e[cand])]
        gv = [sum(w * pos[i] for i, w in mem) for mem, _, _, _ in self.groups]
        gx = [[0.0, 0.0] for _ in gv]                                  # extra [down, up] from pending fills
        if pend is not None:
            for (gi, u), qq in pend[1].items():
                gx[gi][int(u)] += qq
            for i, qq in pend[2].items():
                for gi, w in self.pg[i]:
                    gx[gi][int(w * qq > 0)] += w * qq
        glim = [gfrac * min(mr, sl + f * (il - sl)) for _, mr, il, sl in self.groups]
        out = []

        def add(i, sd, qty, lim):
            for gi, w in self.pg[i]:
                d = w * sd
                r = glim[gi] - (1.0 if d > 0 else -1.0) * (gv[gi] + gx[gi][int(d > 0)])
                if goff:
                    r = min(r, .97 * self.groups[gi][1] - abs(goff.get((gi, d > 0), 0.0)) - (1.0 if d > 0 else -1.0) * gv[gi])
                if abs(w) * qty > r:
                    qty = math.floor(max(0.0, r) / abs(w))
            if qty < 1:
                return 0
            for gi, w in self.pg[i]:
                gv[gi] += w * sd * qty
            out.append((self.P[i], "BUY" if sd > 0 else "SELL", float(qty), lim))
            return qty
        for i in np.flatnonzero(over >= 1):
            sd = -1.0 if pos[i] > 0 else 1.0
            add(int(i), sd, float(math.floor(over[i])), float(px[i] * math.exp(sd * 30e-4)))
        for gi, (mem, mr, il, sl) in enumerate(self.groups if pend is None else ()):           # a group over its limit: the cheapest member back first
            if abs(gv[gi]) > glim[gi] + 1e-9:
                for i, w in sorted(mem, key=lambda z: -abs(z[1] * pos[z[0]])):
                    if w * pos[i] * gv[gi] > 0 and abs(gv[gi]) > glim[gi]:
                        qty = min(abs(pos[i]), math.ceil((abs(gv[gi]) - glim[gi]) / abs(w)))
                        sd = -1.0 if pos[i] > 0 else 1.0
                        for g2, w2 in self.pg[i]:
                            gv[g2] += w2 * sd * qty
                        out.append((self.P[i], "BUY" if sd > 0 else "SELL", float(qty), float(px[i] * math.exp(sd * 30e-4))))
        for i in cand:
            i = int(i)
            if over[i] >= 1:
                continue
            sd, qty = float(s[i]), float(q[i])
            lim = float(px[i] * math.exp(sd * (abs(al[i]) - self.fee[i] - .5 * self.hurdle) / 1e4))
            got = add(i, sd, qty, lim)
            for _ in range(self.cap_child):                            # fills only when the price is pinned at its cap
                if got and room[i] - got >= 1:
                    extra = add(i, sd, float(min(qty, math.floor(room[i] - got))), lim)
                    got += extra
            if len(out) > 420:
                break
        out = out[:480]
        if out:
            self.last_act = now
            self.inflight = {}
            for p, sd, q, _ in out:
                self.inflight[self.ix[p]] = self.inflight.get(self.ix[p], 0.0) + (q if sd == "BUY" else -q)
        return out

    def _close(self, pos):
        """closing window: every product, then every group, back inside the session limits"""
        pos, out = pos.copy(), []

        def cut(i, q):
            q = float(min(math.ceil(q - 1e-9), abs(pos[i])))
            if q >= 1:
                out.append((self.P[i], "SELL" if pos[i] > 0 else "BUY", q))
                pos[i] -= math.copysign(q, pos[i])
        for i in np.flatnonzero(np.abs(pos) > self.L + 1e-9):
            cut(int(i), abs(pos[i]) - self.L[i])
        for mem, _, _, sl in self.groups:
            v = sum(w * pos[i] for i, w in mem)
            for i, w in sorted(mem, key=lambda z: -abs(z[1])):
                if abs(v) > sl + 1e-9 and w * pos[i] * v > 0:
                    q0 = pos[i]
                    cut(i, (abs(v) - sl) / abs(w))
                    v += w * (pos[i] - q0)
        return out

    # ---------------------------------------------------------------- customers
    def quote(self, orders, m, pf):
        try:
            return self._quote(orders, m, pf)
        except Exception:
            if self.strict:
                raise
            return {o["order_id"]: None for o in orders}

    def _plan_bids(self):
        """price ratio r per ticket size that maximises P(win at r) x (lam - r), from the winning ratios seen so far"""
        for b in range(5):
            w = self.wins[b]
            if len(w) < 25:
                self.best[b] = .95
                continue
            x = np.sort(np.array(w[-500:]))
            g = np.quantile(x, np.arange(.05, .96, .05)) + .02
            V = self.vo + self.vn * self.nb[b]
            lam = self.lam * (self.wo * self.vo + self.wn * self.vn * self.nb[b]) / V          # worth of an order / of notional, less where we already lead
            v = np.searchsorted(x, g) / len(x) * (lam - g)
            j = int(np.argmax(v))
            self.best[b] = float(g[j]) if v[j] > 0 else None

    def _quote(self, orders, m, pf):
        px = self._update(m)
        none = {o["order_id"]: None for o in orders}
        bc = int(pf.get("breach_count", 0) or 0)
        if not self.cust_on or m.get("closing") or bc >= 8:
            self.offer, self.goffer = {}, {}
            return none
        now = time.monotonic()
        if self.bid and now - self.last_q < .35:
            return {}
        self.last_q = now
        posd, pnl = pf["positions"], float(pf.get("pnl", 0.0) or 0.0)
        if not self.bid:                                               # a new interval: the price level follows the budget
            allowed = self.order_base + self.order_share * max(pnl + self.spent, 0.0)
            self.lam = max(.25, min(2.2, self.lam * (.94 if self.spent > allowed else 1.04)))
            self.stop = self.spent > 1.2 * allowed + 1500
            if m["interval_id"] > 20 and self.rv:                      # rank control: no more than `lead` x the best rival
                lo, ln = max(z[0] for z in self.rv.values()), max(z[1] for z in self.rv.values())
                self.wo = max(.05, min(1.0, self.wo * (.9 if self.own[0] > self.lead * lo else 1.15)))
                self.wn = max(.05, min(1.0, self.wn * (.9 if self.own[1] > self.lead_n * ln else 1.15)))
            self._plan_bids()
        out, offer, goff = dict(none), {}, {}
        left = self.N - m["interval_id"]
        lim = np.minimum(self.L if left <= 2 else .98 * self.IL, self.lim_frac * self.mrk)     # hybrid: never quote past max_risk
        gv = [sum(w * float(posd.get(self.P[i], 0.0)) for i, w in mem) for mem, _, _, _ in self.groups]
        for o in orders:
            oid, i, q = o["order_id"], self.ix[o["product_id"]], float(o["quantity"])
            s = -1.0 if o["side"] == "BUY" else 1.0                    # our side
            N = q * px[i]
            b = 0 if N < R8NOTB[0] else 1 if N < R8NOTB[1] else 2 if N < R8NOTB[2] else 3 if N < R8NOTB[3] else 4
            V = self.vo + self.vn * N
            ref = px[i] * math.exp(-self.D[i] / 1e4)            # customers' reference: impact-free fair
            self.open_q[oid] = [i, s, q, b, ref, V, 0.0]                   # every RFQ's result teaches the price, quoted or not
            if self.best[b] is None or self.stop:
                continue
            p0 = float(posd.get(o["product_id"], 0.0))
            key = (i, s)
            used = offer.get(key, 0.0)
            ok = abs(p0 + s * (used + q)) <= lim[i] or (s * p0 < 0 and abs(p0 + s * (used + q)) < abs(p0))
            for gi, w in self.pg[i]:
                d = w * s * q
                g = goff.get((gi, d > 0), 0.0)
                _, mr, il, sl = self.groups[gi]
                if abs(gv[gi] + g + d) > self.grp_q * mr or abs(gv[gi] + .5 * g + d) > (self.grp_q * il if left > 2 else sl):
                    ok = False
            if not ok:
                continue
            own = s * (self.A[i] - self.skew * p0 / self.L[i])          # bp: positive = the fill is what we want anyway
            val = max(-.6 * V, min(.6 * V, self.own_w * own / 1e4 * N))
            sub = self.best[b] * V + val
            if self.asel:                                               # price the customer: expected move against us after the fill
                x = self._x(o.get("customer_id"))
                if abs(x - .5) > .015:
                    aa = self.asel * (2 * x - 1) * .79788 * self.sd[i] * N
                    sub -= aa
                    self.open_q[oid][6] = aa
            self.bid[oid] = sub
            offer[key] = used + q
            for gi, w in self.pg[i]:
                k2 = (gi, w * s > 0)
                goff[k2] = goff.get(k2, 0.0) + w * s * q
            p, t = ref + s * sub / q, self.tick[i]
            p = math.ceil(p / t - 1e-9) * t if s < 0 else math.floor(p / t + 1e-9) * t
            if p > 0:
                out[oid] = round(p, 4)
        self.bid.setdefault("", 0.0)
        self.offer, self.goffer = offer, goff
        return out

    def on_customer_result(self, r):
        try:
            o = self.open_q.pop(r.get("order_id"), None)
            if r.get("status") != "filled" or r.get("price") is None or o is None:
                return
            i, s, q, b, ref, V, aa = o
            sub = s * (float(r["price"]) - ref) * q
            if r.get("traded"):
                sub += aa
            N = q * ref
            z = self.own if r.get("traded") else self.rv.setdefault(r.get("winner"), [0.0, 0.0])
            z[0] += 1.0
            z[1] += N
            self.nb[b] += .01 * (N - self.nb[b])
            if r.get("traded"):
                self.spent += sub
            self.wins[b].append((.9 if r.get("traded") else 1.0) * sub / V)       # ours won: the best rival was below it
            if len(self.wins[b]) > 1500:
                del self.wins[b][:700]
        except Exception:
            if self.strict:
                raise


# ======================================================================= hybrid
class Dealer:
    """exchange = jsv_r8_final (jsv103) engine, customer quotes = r8_core_v4 engine"""

    def __init__(self, **kw):
        self.J = _JSV(**kw)
        self.R = R8Dealer(order_share=0.28, lead=1.35, lead_n=1.35)

    def on_market(self, market, portfolio=None, exchange=None):
        try:                                             # keep the r8 fair / customer state current (only when something new arrived)
            R = self.R
            if market.get("price_version") != R.pv or market.get("interval_id") != R.iv:
                R._update(market)
        except Exception:
            pass
        try:
            return self.J.on_market(market, portfolio, exchange)
        except Exception:
            return None

    def hedge(self, market, portfolio):
        try:
            return self.J.hedge(market, portfolio)
        except Exception:
            return []

    def quote(self, orders, market, portfolio):
        try:
            out = self.R.quote(orders, market, portfolio)
        except Exception:
            out = {o["order_id"]: None for o in orders}
        try:                                             # the jsv103 clamp counts these quotes as unseen fills
            J = self.J
            iv = market.get("interval_id")
            if getattr(J, "_wc_iv", None) != iv:
                J._wc_prev_iv = getattr(J, "_wc_iv", None)
                J._wc_prev_q = dict(getattr(J, "_wc_q", None) or {})
                J._wc_iv, J._wc_q = iv, {}
            by = {o["order_id"]: o for o in orders}
            for oid, px in (out or {}).items():
                o = by.get(oid)
                if o is not None and px is not None:
                    J._wc_q[oid] = (o["product_id"], o["side"], float(o["quantity"]))
        except Exception:
            pass
        return out

    def on_fill(self, fill, portfolio=None, exchange=None):
        try:
            return self.J.on_fill(fill, portfolio, exchange)
        except Exception:
            return None

    def on_ack(self, ack):
        f = getattr(self.J, "on_ack", None)
        if f is not None:
            try:
                f(ack)
            except Exception:
                pass
        return None

    def on_customer_result(self, result):
        for e in (self.J, self.R):
            try:
                e.on_customer_result(result)
            except Exception:
                pass
