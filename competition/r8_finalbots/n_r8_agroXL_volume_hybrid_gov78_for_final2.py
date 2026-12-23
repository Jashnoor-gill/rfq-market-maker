"""r8_agroXL_volume_hybrid_gov78 (v6: v3 + frozen settings, see R8_V6.md) (final bot + switches for the hedge / points / events tests): R7_M8P_pend_caps ported to R8 (M products, 60-tick horizon) with the R7 post-mortem fixes. See 1960_round8_final.md."""

import math
import gc
gc.set_threshold(50000, 20, 50)          # fewer collector pauses (in-process only)
import time

import numpy as np

from rfq.sdk import round_lot, round_quote
try:
    from rfq.sdk import breach_count, impact_fill_price, risk_groups, round_info
except ImportError:                                  # the kit's sdk may offer only round_lot / round_quote
    def breach_count(portfolio):
        return int((portfolio or {}).get("breaches", 0))

    def impact_fill_price(price, side, quantity, liquidity, lot_size=1.0):
        n = int(round(float(quantity) / float(lot_size or 1.0)))
        if n <= 0 or not liquidity:
            return float(price)
        sg = 1.0 if side == "BUY" else -1.0
        k = float(liquidity)
        r = math.exp(sg / k)
        mean = r * (r ** n - 1.0) / (r - 1.0) / n if abs(r - 1.0) > 1e-15 else 1.0
        return float(price) * mean

    def risk_groups(market):
        return market.get("risk_groups", [])

    def round_info(market):
        return market.get("round", {})

IND = ["M001", "M002", "M003", "M004", "M005", "M006", "M007", "M008", "M009", "M010", "M011", "M012", "M013", "M014", "M015", "M016", "M017", "M018", "M019", "M020", "M021", "M022", "M023", "M024", "M025", "M026", "M027", "M028", "M029", "M030", "M031", "M032", "M033", "M034", "M035", "M036", "M037", "M038", "M039", "M040", "M041", "M042", "M043", "M044", "M045", "M046", "M047", "M048", "M049", "M050"]
XF = {"M051":{"M032":0.25,"M033":1.0,"M042":2.0},"M052":{"M015":0.5,"M032":0.375,"M033":1.5,"M042":3.0},"M053":{"M003":1.0,"M012":1.5,"M027":0.25,"M038":2.0},"M054":{"M015":0.75,"M032":0.9375,"M033":3.75,"M042":7.5},"M055":{"M034":1.5},"M056":{"M001":1.0,"M015":2.5,"M018":2.0,"M032":2.625,"M033":10.5,"M034":0.75,"M042":21.0},"M057":{"M006":1.0,"M022":2.0,"M024":0.5,"M042":0.5},"M058":{"M032":0.375,"M033":1.5,"M042":3.0,"M048":0.5},"M059":{"M014":0.5,"M032":1.5,"M042":1.5,"M045":1.5},"M060":{"M003":2.0,"M012":3.0,"M027":0.5,"M038":4.0},"M061":{"M034":3.0},"M062":{"M027":3.0},"M063":{"M010":0.25,"M021":0.25,"M037":0.25},"M064":{"M015":1.0,"M016":0.5,"M032":0.75,"M033":3.0,"M042":6.0,"M049":0.25},"M065":{"M040":0.5},"M066":{"M001":0.25,"M012":1.0,"M021":0.25},"M067":{"M016":1.5,"M025":1.0,"M034":2.0,"M038":1.5,"M041":1.5},"M068":{"M003":1.0,"M032":0.25},"M069":{"M003":1.0,"M012":1.5,"M025":0.25,"M027":0.25,"M032":2.0,"M037":1.5,"M038":2.0},"M070":{"M022":1.5,"M041":1.0},"M071":{"M010":0.75,"M021":0.75,"M037":0.75},"M072":{"M011":1.0,"M018":0.5,"M019":0.25,"M046":1.0},"M073":{"M022":1.5},"M074":{"M001":0.125,"M003":4.0,"M012":6.5,"M015":0.375,"M021":0.125,"M027":1.0,"M032":0.46875,"M033":1.875,"M038":8.0,"M042":3.75,"M044":1.0},"M075":{"M003":1.0,"M025":1.5,"M029":0.25},"M076":{"M016":0.75,"M025":0.5,"M026":0.25,"M034":1.0,"M038":0.75,"M041":0.75,"M042":2.0},"M077":{"M036":0.5},"M078":{"M003":2.0,"M008":2.0,"M012":3.0,"M027":0.5,"M038":4.0},"M079":{"M016":0.375,"M025":0.25,"M026":0.125,"M034":0.5,"M038":0.375,"M041":0.375,"M042":1.0},"M080":{"M003":0.5,"M006":0.5,"M023":0.5,"M032":0.125,"M035":1.0,"M050":1.5},"M081":{"M003":0.5},"M082":{"M001":0.25,"M003":1.0,"M008":1.5,"M014":1.5,"M015":0.625,"M018":0.5,"M032":0.90625,"M033":2.625,"M034":0.1875,"M042":5.25},"M083":{"M008":2.0,"M015":0.25,"M028":2.0,"M029":2.0,"M032":0.09375,"M033":0.375,"M042":0.75,"M048":0.125},"M084":{"M035":1.5},"M085":{"M011":1.0,"M016":1.5,"M025":1.0,"M026":0.5,"M034":5.0,"M038":1.5,"M041":1.5,"M042":4.0,"M045":0.5,"M046":0.25},"M086":{"M003":1.0,"M014":0.25,"M032":0.25,"M038":0.25},"M087":{"M003":0.125,"M006":0.125,"M018":1.0,"M023":1.125,"M027":4.5,"M032":0.03125,"M035":0.25,"M050":0.375},"M088":{"M003":1.5,"M006":1.0,"M032":0.375,"M034":0.375,"M039":1.0},"M089":{"M012":0.5},"M090":{"M040":1.5},"M091":{"M001":0.25,"M010":0.5,"M015":2.625,"M018":0.5,"M032":0.65625,"M033":2.625,"M034":0.1875,"M036":1.0,"M042":5.25},"M092":{"M003":1.0,"M010":1.0,"M015":0.25,"M022":0.25,"M025":1.5,"M029":0.25},"M093":{"M012":0.25,"M015":0.5},"M094":{"M041":2.0},"M095":{"M001":1.0,"M003":0.0625,"M006":0.0625,"M018":0.5,"M023":0.5625,"M027":2.25,"M031":0.5,"M032":0.015625,"M035":0.125,"M050":0.1875},"M096":{"M003":3.0,"M012":4.5,"M027":0.75,"M038":6.0},"M097":{"M030":1.5},"M098":{"M006":0.25,"M011":1.0,"M018":0.5,"M019":0.25,"M046":1.0},"M099":{"M015":1.0,"M022":1.5,"M032":0.75,"M033":3.0,"M034":1.5,"M041":1.0,"M042":6.0,"M047":0.25,"M048":1.0},"M100":{"M047":2.0},"M101":{"M007":1.5},"M102":{"M031":3.0},"M103":{"M021":0.5},"M104":{"M011":0.5},"M105":{"M001":0.5,"M003":1.0,"M008":1.0,"M010":2.5,"M012":1.5,"M015":5.25,"M018":1.0,"M027":0.25,"M031":0.25,"M032":1.3125,"M033":5.25,"M034":0.375,"M036":2.0,"M038":2.0,"M042":10.5},"M106":{"M011":0.5},"M107":{"M001":0.125,"M003":4.0,"M012":6.5,"M015":0.375,"M021":0.125,"M022":0.5,"M027":1.5,"M028":1.5,"M029":2.0,"M032":0.46875,"M033":1.875,"M038":8.0,"M042":3.75,"M044":1.0},"M108":{"M004":0.5,"M006":0.5,"M007":0.5},"M109":{"M033":0.5},"M110":{"M016":1.375,"M025":0.25,"M026":0.125,"M030":0.375,"M034":0.5,"M038":0.375,"M041":0.375,"M042":1.0},"M111":{"M009":0.25,"M011":1.5,"M016":2.25,"M024":0.25,"M025":1.5,"M026":1.0,"M034":7.5,"M038":2.25,"M041":2.25,"M042":7.0,"M045":0.75,"M046":0.375},"M112":{"M041":3.0},"M113":{"M001":0.5,"M010":1.0,"M015":5.25,"M018":1.0,"M032":1.3125,"M033":5.25,"M034":0.375,"M036":2.5,"M042":10.5,"M043":1.0},"M114":{"M016":1.0,"M026":2.0,"M048":0.25},"M115":{"M044":3.0},"M116":{"M041":2.0},"M117":{"M015":2.0,"M016":1.0,"M032":1.5,"M033":6.0,"M042":12.0,"M049":0.5},"M118":{"M005":0.5,"M020":1.0,"M046":1.5},"M119":{"M003":2.0,"M004":1.5,"M009":1.5,"M010":2.0,"M015":0.5,"M022":0.5,"M025":3.0,"M029":0.5,"M041":4.5},"M120":{"M009":0.25,"M015":1.125,"M031":1.5,"M032":1.40625,"M033":5.625,"M036":2.0,"M042":11.25,"M047":0.5},"M121":{"M008":2.0,"M032":0.25,"M033":1.0,"M042":2.0},"M122":{"M046":2.0},"M123":{"M001":0.5,"M012":2.0,"M014":0.75,"M021":0.5,"M032":2.25,"M042":2.25,"M045":2.25,"M049":0.5},"M124":{"M003":1.0,"M034":0.25,"M040":1.0,"M048":1.0},"M125":{"M002":1.5,"M012":0.375,"M015":0.75,"M040":1.5,"M048":2.0},"M126":{"M012":0.5,"M015":1.0,"M020":0.25},"M127":{"M004":1.5,"M007":2.0,"M022":0.25,"M037":0.5},"M128":{"M021":1.0,"M023":1.5,"M027":2.0},"M129":{"M001":0.5,"M012":0.5,"M017":2.0},"M130":{"M004":2.0},"M131":{"M021":1.0,"M022":0.25,"M050":1.0},"M132":{"M003":3.0,"M007":0.5,"M012":4.5,"M024":2.0,"M027":0.75,"M038":6.0},"M133":{"M030":0.5,"M044":1.0},"M134":{"M007":3.0,"M010":0.5,"M045":1.5,"M048":2.0},"M135":{"M003":0.5,"M005":0.75,"M020":1.5,"M024":2.0,"M046":2.25},"M136":{"M001":0.5,"M003":0.03125,"M006":0.03125,"M018":0.25,"M023":0.28125,"M027":1.125,"M031":0.25,"M032":0.0078125,"M035":0.0625,"M050":0.09375},"M137":{"M005":0.25,"M010":0.0625,"M021":0.0625,"M037":0.0625,"M039":0.5,"M041":3.0,"M042":1.5},"M138":{"M001":0.5},"M139":{"M036":0.25,"M043":0.5},"M140":{"M013":0.25,"M018":1.5,"M029":1.0},"M141":{"M025":1.5},"M142":{"M030":3.0},"M143":{"M009":0.375,"M015":1.6875,"M031":2.25,"M032":2.109375,"M033":8.4375,"M036":3.0,"M042":16.875,"M047":0.75},"M144":{"M004":0.5,"M011":0.25,"M018":0.125,"M019":0.0625,"M029":0.5,"M046":0.25,"M050":0.5},"M145":{"M020":0.5},"M146":{"M003":3.25,"M004":2.25,"M006":0.25,"M009":2.25,"M010":3.0,"M015":0.75,"M018":2.0,"M022":0.75,"M023":2.25,"M025":4.5,"M027":9.0,"M028":0.5,"M029":0.75,"M032":0.0625,"M035":0.5,"M041":6.75,"M042":0.5,"M046":4.0,"M050":0.75},"M147":{"M003":0.5,"M013":0.5,"M024":1.0,"M031":2.0,"M036":0.5},"M148":{"M001":0.5,"M012":2.0,"M016":1.0,"M021":0.5,"M029":1.5,"M043":1.0},"M149":{"M022":1.0,"M032":0.125,"M033":0.5,"M042":1.0,"M050":1.0},"M150":{"M001":0.8125,"M010":0.125,"M012":3.0,"M014":1.125,"M015":0.65625,"M018":0.125,"M021":0.75,"M031":1.0,"M032":3.5390625,"M033":0.65625,"M034":0.046875,"M036":0.25,"M042":4.6875,"M045":3.375,"M047":1.5,"M049":0.75},"M151":{"M001":2.0,"M015":5.0,"M016":0.375,"M018":4.0,"M025":0.25,"M026":0.125,"M032":5.25,"M033":21.0,"M034":2.0,"M036":0.5,"M038":0.375,"M041":0.375,"M042":43.0},"M152":{"M004":2.0,"M038":2.0},"M153":{"M001":2.0,"M025":0.25},"M154":{"M033":2.0},"M155":{"M013":1.5,"M024":0.25,"M026":0.5,"M044":1.0},"M156":{"M018":2.0,"M029":2.0},"M157":{"M004":3.0,"M005":1.0,"M012":0.25,"M015":3.0,"M016":1.5,"M031":0.5,"M032":2.25,"M033":9.0,"M038":3.0,"M042":18.0,"M049":0.75},"M158":{"M022":1.0,"M030":1.5,"M031":0.5,"M038":1.0},"M159":{"M009":0.5,"M024":0.25,"M045":0.25},"M160":{"M002":0.25,"M003":6.5,"M004":4.5,"M006":0.5,"M007":3.0,"M009":4.5,"M010":6.5,"M015":1.5,"M018":4.0,"M022":1.5,"M023":4.5,"M025":9.0,"M027":18.0,"M028":1.0,"M029":1.5,"M032":1.625,"M033":1.0,"M035":1.0,"M041":13.5,"M042":1.0,"M045":1.5,"M046":8.0,"M048":2.0,"M050":1.5},"M161":{"M013":3.0},"M162":{"M041":3.0},"M163":{"M005":1.5},"M164":{"M043":1.5},"M165":{"M002":1.0,"M005":0.25},"M166":{"M044":1.5},"M167":{"M021":1.0,"M047":0.25},"M168":{"M002":0.625,"M003":4.0,"M006":1.5,"M012":6.09375,"M015":0.1875,"M016":0.25,"M027":1.0,"M038":8.0,"M040":0.375,"M048":0.5},"M169":{"M004":3.0,"M005":1.0,"M012":0.25,"M015":3.0,"M016":1.5,"M025":0.5,"M031":0.5,"M032":2.25,"M033":9.0,"M038":3.0,"M041":2.0,"M042":18.0,"M049":0.75},"M170":{"M041":6.0},"M171":{"M044":0.5},"M172":{"M016":3.0,"M025":2.0,"M034":4.0,"M038":3.0,"M041":3.0},"M173":{"M043":3.0},"M174":{"M007":0.25,"M021":1.0,"M023":1.5,"M027":2.0},"M175":{"M038":2.0},"M176":{"M027":1.5,"M031":1.5,"M044":2.0},"M177":{"M050":0.5},"M178":{"M001":2.0,"M003":0.25,"M004":0.25,"M006":0.25,"M018":2.0,"M023":2.25,"M027":9.0,"M032":0.0625,"M035":0.5,"M044":2.0,"M046":0.25,"M050":0.75},"M179":{"M003":0.25,"M012":0.5,"M014":1.5,"M015":1.0},"M180":{"M025":0.5,"M026":1.5,"M040":1.0,"M045":1.0},"M181":{"M031":0.75,"M047":0.25},"M182":{"M009":0.5},"M183":{"M002":0.375,"M005":1.5,"M012":0.09375,"M015":0.1875,"M040":0.375,"M048":0.5},"M184":{"M022":2.0},"M185":{"M023":1.5},"M186":{"M004":1.0,"M006":1.0,"M007":1.0,"M018":1.5},"M187":{"M038":2.0,"M049":0.25},"M188":{"M029":1.5,"M031":2.0,"M041":6.0},"M189":{"M001":0.5,"M029":2.0,"M033":1.0},"M190":{"M004":0.25,"M019":2.0,"M046":0.5},"M191":{"M032":0.375,"M033":1.5,"M041":0.5,"M042":3.0},"M192":{"M029":1.0,"M034":1.0,"M048":1.0},"M193":{"M041":2.0},"M194":{"M003":1.5},"M195":{"M002":0.25,"M005":0.0625,"M017":2.0,"M030":2.0,"M042":1.0},"M196":{"M009":1.0,"M024":0.5,"M043":1.5,"M045":0.5},"M197":{"M017":0.5},"M198":{"M030":1.5},"M199":{"M025":1.5},"M200":{"M001":0.75,"M012":0.75,"M017":3.0,"M035":0.75},"M201":{"M045":1.0,"M046":0.5},"M202":{"M006":0.0625,"M011":0.25,"M018":0.375,"M019":0.0625,"M020":1.5,"M046":0.25},"M203":{"M044":1.5},"M204":{"M009":3.0},"M205":{"M006":0.0625,"M011":1.75,"M018":0.375,"M019":0.0625,"M020":1.5,"M046":0.25},"M206":{"M012":2.0,"M044":3.0},"M207":{"M004":1.5,"M007":2.0,"M016":0.25,"M026":0.5,"M027":0.75,"M047":0.5,"M048":0.0625},"M208":{"M034":6.0},"M209":{"M001":0.125,"M003":0.5,"M008":0.75,"M014":0.75,"M015":0.3125,"M018":0.25,"M032":0.453125,"M033":1.3125,"M034":0.09375,"M042":2.625,"M044":0.5,"M049":1.5},"M210":{"M006":0.5,"M009":0.25,"M015":1.0,"M018":2.0,"M024":0.125,"M026":0.5,"M045":0.125},"M211":{"M002":2.0,"M019":1.5},"M212":{"M001":0.375,"M006":2.0,"M012":0.375,"M013":1.0,"M017":1.5,"M022":4.0,"M023":1.5,"M024":1.0,"M035":0.375,"M042":1.0,"M050":0.25},"M213":{"M010":0.25,"M018":0.5,"M027":0.5,"M030":1.0,"M043":1.0},"M214":{"M001":0.75,"M003":1.5,"M008":1.5,"M010":3.75,"M012":2.25,"M015":7.875,"M018":1.5,"M027":0.375,"M031":0.375,"M032":1.96875,"M033":7.875,"M034":0.5625,"M036":3.0,"M038":3.0,"M042":15.75},"M215":{"M005":0.5,"M010":0.125,"M012":2.0,"M021":0.125,"M037":0.125,"M039":1.0,"M041":6.0,"M042":3.0},"M216":{"M020":0.5},"M217":{"M003":0.25,"M016":2.0,"M018":1.5,"M026":4.0,"M034":12.0,"M048":0.5},"M218":{"M004":1.0,"M006":1.0,"M007":1.0},"M219":{"M015":0.5},"M220":{"M001":0.5,"M003":1.53125,"M006":0.03125,"M018":0.25,"M023":0.28125,"M027":1.125,"M031":0.25,"M032":0.0078125,"M035":0.0625,"M050":0.09375},"M221":{"M046":3.0},"M222":{"M002":1.5},"M223":{"M032":2.0,"M034":0.25},"M224":{"M004":2.25,"M007":3.0,"M016":3.375,"M019":0.5,"M025":2.0,"M026":0.75,"M027":1.125,"M034":4.0,"M038":3.0,"M041":3.0,"M047":0.75,"M048":0.09375},"M225":{"M018":1.5,"M022":1.5,"M032":0.1875,"M033":0.75,"M042":1.5,"M050":1.5},"M226":{"M016":2.0},"M227":{"M015":0.25,"M030":1.5,"M032":2.1875,"M033":0.75,"M042":1.5,"M049":0.25},"M228":{"M005":0.5},"M229":{"M035":0.5},"M230":{"M002":1.5,"M009":0.25,"M012":2.0,"M013":1.5,"M046":2.0},"M231":{"M003":3.0},"M232":{"M003":0.5,"M009":1.0,"M025":0.75,"M029":0.125,"M037":0.25},"M233":{"M003":0.5,"M013":2.0,"M022":1.0,"M035":1.0,"M043":2.0},"M234":{"M007":3.0,"M010":0.5,"M015":0.5,"M029":0.25,"M043":1.5,"M045":1.5,"M048":2.0},"M235":{"M022":1.5},"M236":{"M001":0.5,"M020":1.0,"M024":1.5},"M237":{"M003":1.5,"M013":1.5,"M025":3.875,"M026":0.375,"M029":0.375,"M035":1.5,"M040":0.25,"M045":0.25},"M238":{"M001":0.125,"M003":4.0,"M012":6.5,"M015":0.375,"M021":0.125,"M027":1.0,"M032":0.46875,"M033":1.875,"M038":8.0,"M042":3.75,"M044":1.0,"M050":1.5},"M239":{"M004":0.5,"M009":0.75,"M014":0.25,"M015":3.375,"M031":4.5,"M032":4.21875,"M033":16.875,"M035":0.5,"M036":6.0,"M042":33.75,"M047":1.5},"M240":{"M026":3.0},"M241":{"M003":2.0,"M018":2.0,"M028":1.0},"M242":{"M006":0.5,"M020":1.5,"M033":1.0},"M243":{"M001":0.5},"M244":{"M016":1.5,"M040":0.5},"M245":{"M001":0.5,"M021":2.0,"M031":0.25,"M039":1.0},"M246":{"M015":0.25,"M041":0.25},"M247":{"M037":1.5},"M248":{"M018":1.5,"M039":0.25},"M249":{"M003":0.25,"M025":0.375,"M026":1.0,"M027":2.0,"M029":0.0625,"M034":1.0},"M250":{"M027":1.5,"M031":1.5,"M035":2.0,"M043":0.75,"M044":2.0},"M251":{"M012":3.0},"M252":{"M001":0.5,"M002":1.5,"M026":0.5,"M029":2.0,"M033":1.0},"M253":{"M010":0.25,"M012":1.0,"M044":0.25},"M254":{"M002":1.0,"M005":1.0,"M009":1.0,"M033":0.25},"M255":{"M032":0.75,"M033":3.0,"M039":0.5,"M042":6.0,"M048":1.0},"M256":{"M030":0.75,"M036":0.25,"M038":0.5},"M257":{"M003":1.0,"M009":0.5,"M012":1.5,"M025":0.25,"M027":0.25,"M032":2.0,"M037":1.5,"M038":2.0,"M047":2.0},"M258":{"M001":2.0,"M023":1.5,"M034":1.5},"M259":{"M003":0.5,"M010":0.5,"M015":0.125,"M021":0.25,"M022":0.125,"M025":0.75,"M027":1.0,"M029":0.125,"M041":1.0,"M048":1.0},"M260":{"M042":0.5},"M261":{"M004":2.25,"M007":3.0,"M010":0.5,"M016":0.375,"M026":0.75,"M027":1.125,"M037":1.0,"M041":6.0,"M047":0.75,"M048":0.09375},"M262":{"M020":1.5},"M263":{"M004":0.75,"M019":6.0,"M046":1.5},"M264":{"M019":0.5},"M265":{"M046":1.5},"M266":{"M016":2.0,"M029":1.5},"M267":{"M007":1.0,"M015":0.25,"M041":0.5},"M268":{"M010":0.25,"M015":2.0,"M020":0.5},"M269":{"M002":0.09375,"M005":0.375,"M012":0.0234375,"M015":0.046875,"M019":1.0,"M025":0.375,"M040":0.09375,"M048":0.125},"M270":{"M012":0.5},"M271":{"M003":2.0,"M007":0.75,"M010":0.125,"M015":1.625,"M026":0.5,"M029":0.0625,"M043":0.375,"M045":0.375,"M048":0.5},"M272":{"M028":1.0,"M032":0.1875,"M033":0.75,"M041":0.25,"M042":1.5},"M273":{"M001":0.75,"M012":3.0,"M014":1.125,"M018":2.0,"M021":0.75,"M032":3.375,"M042":3.375,"M045":3.375,"M049":0.75},"M274":{"M008":3.0,"M015":0.375,"M016":2.0,"M023":2.0,"M028":3.0,"M029":3.0,"M032":0.140625,"M033":0.5625,"M042":1.125,"M043":1.5,"M048":0.1875,"M049":1.5},"M275":{"M005":1.0,"M007":0.5,"M011":1.0,"M015":1.0,"M026":2.0},"M276":{"M003":0.25,"M025":0.375,"M026":1.0,"M027":2.0,"M029":0.0625,"M034":1.0,"M041":1.5},"M277":{"M011":2.0,"M018":1.0,"M023":2.0,"M048":1.5},"M278":{"M008":1.5},"M279":{"M002":1.5,"M005":0.375,"M008":0.5,"M012":0.5,"M038":0.25,"M044":0.75},"M280":{"M003":2.0,"M015":4.0,"M016":2.0,"M028":0.25,"M030":2.75,"M032":3.0,"M033":12.0,"M042":24.0,"M049":1.0},"M281":{"M027":0.5},"M282":{"M008":1.5,"M023":2.0,"M032":4.0,"M034":0.5,"M046":2.0},"M283":{"M008":1.0,"M013":1.5,"M028":0.5},"M284":{"M015":2.0,"M018":1.0},"M285":{"M008":1.0,"M009":2.0,"M017":2.0,"M027":1.0,"M040":2.0},"M286":{"M044":1.0},"M287":{"M002":1.5,"M014":0.25,"M037":0.5},"M288":{"M013":2.0},"M289":{"M032":0.25,"M045":0.25,"M046":0.5},"M290":{"M015":0.25,"M048":1.5},"M291":{"M007":1.0,"M010":0.375,"M021":0.375,"M027":2.0,"M028":1.5,"M037":0.375},"M292":{"M003":1.0,"M006":0.5,"M014":0.25,"M020":1.5,"M031":0.25,"M032":0.25,"M033":1.0,"M038":0.25,"M040":1.5},"M293":{"M003":0.0625,"M011":0.25,"M012":0.125,"M014":0.375,"M015":0.25},"M294":{"M009":1.5,"M029":1.5,"M031":1.5,"M036":1.5},"M295":{"M045":0.5},"M296":{"M020":1.5},"M297":{"M017":0.5,"M020":2.0,"M029":0.375,"M031":0.5,"M041":2.0,"M042":1.0},"M298":{"M018":1.5,"M044":0.125,"M047":2.0},"M299":{"M003":0.0625,"M005":0.25,"M006":0.0625,"M009":1.5,"M018":0.5,"M021":2.0,"M023":0.5625,"M027":2.25,"M032":0.015625,"M035":0.125,"M050":0.1875},"M300":{"M003":0.5,"M006":1.5,"M007":0.25,"M014":0.25,"M023":0.5,"M032":0.125,"M035":1.0,"M050":1.5}}
SIG_IND_BPS = {"M001": 37.244, "M002": 31.036, "M003": 25.799, "M004": 32.387, "M005": 35.094, "M006": 19.615, "M007": 40.118, "M008": 22.058, "M009": 25.3, "M010": 34.873, "M011": 35.792, "M012": 20.044, "M013": 43.389, "M014": 35.149, "M015": 45.561, "M016": 40.745, "M017": 19.127, "M018": 45.355, "M019": 37.269, "M020": 45.589, "M021": 45.827, "M022": 33.58, "M023": 35.592, "M024": 33.937, "M025": 24.265, "M026": 36.676, "M027": 19.145, "M028": 45.124, "M029": 31.776, "M030": 22.083, "M031": 41.951, "M032": 35.959, "M033": 47.198, "M034": 29.634, "M035": 34.35, "M036": 28.667, "M037": 47.963, "M038": 29.088, "M039": 24.087, "M040": 22.371, "M041": 39.577, "M042": 20.912, "M043": 35.0, "M044": 22.571, "M045": 48.289, "M046": 35.419, "M047": 21.82, "M048": 33.324, "M049": 24.026, "M050": 39.293}
CUST_X = {"EL5P": 0.5684, "FI8G": 0.4413, "HL4I": 0.5555, "KY0S": 0.5095, "MF4H": 0.4982, "MH8G": 0.4414, "MM8M": 0.4902, "QN1N": 0.4958, "VC9Y": 0.5066, "WC5L": 0.4535, "WL2X": 0.5666, "XA9V": 0.5096}
H_TICKS = 60                      # R8: customers' horizon is 60 ticks (6 intervals)
H_IV = H_TICKS // 10
AS_C = math.sqrt(2.0 / (math.pi * H_TICKS))
LN2 = math.log(2.0)


class Dealer:
    def __init__(self, use_customers=True, hedge_mode="warehouse", informed_policy="cheapest",
                 L_lo=2.0, L_hi=15.0, d_min=-15.0, d_max=40.0, lam_bps=0.0,
                 qfree_frac=0.95, int_frac=1.0, int_wc=0.0, mr_frac=0.85, glide=30, slice_m=2.5, slice_scale=1.0,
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
                 pend_track=False, mr_guard=None, cap_mode='worst', pw_floor=1.0, mr_hard=0.95, pen_price=False,
                 gov_half=2, gov_shrink_at=4, gov_stop=4, gov_cap_at=6, gov_only_reduce=6,
                 kappa_init=1.0, no_flip=False, sig_trade=True, x_prior=None):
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
        self.kappa_lo, self.kappa_hi = float(kappa_lo), float(kappa_hi)
        # P5: kappa starts at kappa_init AND the shrinkage prior is centred on it (the R7 code shrank to 1.0,
        #   so a low start was overwritten at the first scored interval).
        self.kappa_init = float(kappa_init)
        self.kappa = self.kappa_init
        # P7 / stacking: pend_track counts our own sent-but-not-yet-visible exchange orders in every position we
        #   size from (the R7 replay: BUY 56 then BUY 72 on K255 in one interval). mr_guard: last-step clip of every
        #   exchange order so no product or group ends beyond mr_guard x max_risk (reductions always pass).
        self.pend_track, self.mr_guard = bool(pend_track), mr_guard
        self._pt, self._pt_iv = {}, None
        # P1: cap_mode 'split': interval caps use EXPECTED fills (pw = max(pw_floor, P(win))), max-risk uses the
        #   worst case (every quote fills) at mr_hard x max_risk. pen_price: the interval-limit penalty a fill would
        #   pay at the checkpoint right after the match is added to the reserve.
        self.cap_mode, self.pw_floor, self.mr_hard, self.pen_price = cap_mode, float(pw_floor), float(mr_hard), bool(pen_price)
        # P2: governor thresholds (old: 2 / 4 / 4 / 6 / 6)
        self.gov_half, self.gov_shrink_at, self.gov_stop = int(gov_half), int(gov_shrink_at), int(gov_stop)
        self.gov_cap_at, self.gov_only_reduce = int(gov_cap_at), int(gov_only_reduce)
        # no_flip: a band (signal) trade never reverses a band trade sent earlier in the same interval.
        # sig_trade=False: no signal trading on the exchange at all (the drift still prices quotes).
        self.no_flip, self.sig_trade, self._band_dir = bool(no_flip), bool(sig_trade), {}
        # x_prior: per-customer prior accuracy used instead of CUST_X (e.g. 0.5 for all: learn every role live).
        self.x_prior = x_prior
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
        self.int_wc = min(1.0, max(0.0, float(int_wc)))
        self.glide, self.slice_m, self.slice_scale = int(glide), float(slice_m), float(slice_scale)
        self.beta_hold, self.beta_hedge = float(beta_hold), float(beta_hedge)
        self.basis_clip, self.robust_fair = float(basis_clip), bool(robust_fair)
        self.learn_comp, self.learn_x, self.prior_n = bool(learn_comp), bool(learn_x), float(prior_n)
        self.cust_x = dict(CUST_X if cust_x is None else cust_x)
        if x_prior is not None:
            self.cust_x = {c: float(x_prior) for c in self.cust_x}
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
        self.pen = g("breach_penalty_per_unit", 0.0)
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
                                "gross": gr.get("measure") == "gross",
                                "pen": float(gr.get("breach_penalty_per_unit") or 0.0)})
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
                D = xx * self._ncdf(z) + (1.0 - xx) * self._ncdf(-z)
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
                    and abs(math.log(f / prev[1])) * 1e4 < self.quote_hold \
                    and (not self.quote_floor or (prev[0] / f - 1.0) * 1e4 * lf[1] >= self.q_floor.get(oid, -math.inf)):
                out[oid] = prev[0]
            else:
                self.q_sent[oid] = (px, f)
        return out

    def _quote(self, orders, market, portfolio):
        if not self.ready:
            self._setup(market)
        F, V, b, sig, screen = self._fair(market)
        self._interval_tick(market, F)
        Q = self._positions(portfolio)
        self._q_rng = None
        if self.pend_track:
            self._pt_roll(market)
            u = self._pt_unconf(Q)
            self._q_rng = (np.minimum(u, 0.0), np.maximum(u, 0.0),
                           self.Gm @ np.where(u * 1.0 != 0, u, 0.0) if len(self.groups) else None, u)
            Q = Q + u
        t, left = self._phase(market)
        qfree = self._qfree(left, False)
        if self.pts_on:
            self._pts_update(market, portfolio)      # v2 A: rank-aware points bonus (once per interval)
        if self.ev_on:
            self._ev_prep(market, F, Q)              # v2 B: event exposure per active announced event
        self._bc = self._gov_bc(portfolio, market)
        bc = self._bc
        if self.gov:
            shrink = 0.5 if bc >= self.gov_shrink_at else (0.85 if bc >= self.gov_half else 1.0)
            only_reduce = bc >= self.gov_only_reduce
        else:
            shrink = 0.5 if bc >= 5 else 1.0
            only_reduce = bc >= 8
        self._safe_q = bool(self.gov and self.gov_safe_at is not None and bc >= self.gov_safe_at)
        self._safe_ses = bool(self._safe_q and left <= 2)
        if self._safe_q:
            shrink, only_reduce = self.gov_safe_shrink, False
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
        Fl, sigl, bl, Ql, qfl = F.tolist(), sig.tolist(), b.tolist(), Q.tolist(), qfree.tolist()   # python floats for the per-RFQ loop
        mhl = mu_hold.tolist() if (self.alpha and self.alpha_quote) else None
        mol = mu_one.tolist() if (self.alpha and self.alpha_quote) else None
        ones_g = np.ones_like(grid)
        Gq = [sum(w * Q[i] for i, w in gr["m"]) for gr in self.groups] if self.pen_price else None
        xmemo = {}                                  # customer accuracy cannot change inside one quote() call
        t_call = time.perf_counter()
        for o in orders:
            oid = o["order_id"]
            out[oid] = None
            if self.time_budget is not None and time.perf_counter() - t_call > self.time_budget:
                continue
            p = o["product_id"]
            i = self.idx.get(p)
            if i is None or not math.isfinite(Fl[i]):
                continue
            s = 1.0 if o["side"] == "BUY" else -1.0
            q = float(o["quantity"])
            c = o.get("customer_id", "")
            self.last_fair[oid] = (Fl[i], s, self.cls[i])
            if self.seg_on or self.pen_prob:
                self._seg_meta[oid] = (c, int(q), i)
            self.our_delta.pop(oid, None)
            if oid not in self.seen_orders:
                self.seen_orders.add(oid)
                if self.learn_x or self.guard:
                    self.pending_x.append((c, i, s, t, Fl[i]))
            a = self.as_scale * (2.0 * (xmemo[c] if c in xmemo else xmemo.setdefault(c, self._x(c))) - 1.0) if self.use_customers else 0.0
            sg = sigl[i]
            if self.alpha and self.alpha_quote:
                as_hold, as_now = s * mhl[i], s * mol[i]   # all live signals, this RFQ's included
            else:
                as_hold = a * sg * m_hold * AS_C
                as_now = a * sg * 1.0 * AS_C
            hc = self._hedge_bps(i, q)
            d = -s * q                                     # dealer position change
            basis_gain = s * bl[i]
            if self.risk_mode == "factor" and self.cache_w is not None:
                g = F[i] * self.cache_w[i]
                dr = 0.5 * self.gamma * (2.0 * d * float(g @ SE) + d * d * float(g @ (Sig_h * g)))
                dphi = 1e4 * dr / (q * F[i])
                if self.hyb_factor:
                    dphi += 1e4 * (self._phi(i, Ql[i] + d, qfl[i]) - self._phi(i, Ql[i], qfl[i])) / q
            else:
                dphi = 1e4 * (self._phi(i, Ql[i] + d, qfl[i]) - self._phi(i, Ql[i], qfl[i])) / q
            dpen_bps = 0.0
            if self.pen_price:                             # interval-limit penalty paid at the checkpoint after the match
                # (charged right after the match, before any hedge can trade: it applies to the hold AND hedge plans)
                lim_i = self.int_long[i] if Ql[i] + d > 0 else self.int_short[i]
                lim_o = self.int_long[i] if Ql[i] > 0 else self.int_short[i]
                if self.pen_prob and self._pp_si is not None:   # v6b: expected marginal penalty given other fills this interval
                    si = self._pp_si[i]
                    dpen = self.pen[i] * (self._eh(Ql[i] + d, lim_i, si) - self._eh(Ql[i], lim_o, si))
                    for gi, w in self.p_groups[i]:
                        gr = self.groups[gi]
                        Gv = Gq[gi]
                        sg_ = self._pp_sg[gi]
                        dpen += gr["pen"] * (self._eh(Gv + w * d, gr["int"], sg_) - self._eh(Gv, gr["int"], sg_))
                else:
                    dpen = self.pen[i] * (max(0.0, abs(Ql[i] + d) - lim_i) - max(0.0, abs(Ql[i]) - lim_o))
                    for gi, w in self.p_groups[i]:
                        gr = self.groups[gi]
                        Gv = Gq[gi]
                        dpen += gr["pen"] * (max(0.0, abs(Gv + w * d) - gr["int"]) - max(0.0, abs(Gv) - gr["int"]))
                dpen_bps = 1e4 * dpen / (q * Fl[i])
            hold_cost = as_hold + dphi + dpen_bps - self.beta_hold * basis_gain
            hedge_cost = as_now + hc - self.beta_hedge * basis_gain + (dpen_bps if self.pen_price else 0.0)
            if self.ev_on and self._evq:                    # v2 B: price the event exposure this RFQ adds / removes
                ev_c = self._ev_cost(i, d, q, Fl[i])
                if ev_c is None:
                    continue
                hold_cost += ev_c
                hedge_cost += ev_c
            if self.hedge_mode == "now":
                plan, kappa = "hedge", hedge_cost
            elif a > 0.005 and self.informed_policy == "hedge":
                plan, kappa = "hedge", hedge_cost
            elif a > 0.005:
                plan, kappa = ("hedge", hedge_cost) if hedge_cost < hold_cost else ("hold", hold_cost)
            else:
                plan, kappa = "hold", hold_cost
            if a <= 0.005:
                kappa -= self.lam + self.lam_notional + (1e4 * self.lam_count / (Fl[i] * q) if self.lam_count else 0.0)
                if self.pts_on:                             # v2 A: cash actually given away if this quote wins
                    self.q_bonus[oid] = (self.lam + self.lam_notional) * Fl[i] * q / 1e4 + (self.lam_count if self.lam_count else 0.0)
                if self.dumb_bps and self.aggr_eff > 0.0:   # v6: non-informed customers are worth more than the base prices
                    cr = self.dumb_bps * self.aggr_eff * (1.0 + self.dumb_ww * min(1.0, max(0.0, -a / max(self.as_scale, 1e-9))))
                    if self.dumb_big:                       # bigger RFQs carry more notional: credit grows with lot size (2 -> x1, 10 -> x(1+dumb_big))
                        cr *= 1.0 + self.dumb_big * min(1.0, max(0.0, (q - 2.0) / 8.0))
                    if self.aggr_cap is not None:
                        cr = min(cr, self.aggr_cap * max(1.0, self._ag_g / self.aggr_tgt_max) if self.aggr_tgt_ext else self.aggr_cap)   # the cap only grows with an evidence-earned target
                    kappa -= cr
                    if self.pts_on:                         # the credit is cash given away if this quote wins: the spend cap sees it
                        self.q_bonus[oid] = self.q_bonus.get(oid, 0.0) + cr * Fl[i] * q / 1e4
            elif self.inf_bps:                              # v6: informed customers: widen (their fills lose after the fact)
                kappa += self.inf_bps * min(1.0, a / max(self.as_scale, 1e-9))
            if only_reduce and abs(Ql[i] + d) >= abs(Ql[i]):
                continue
            # edge
            S_c, S_L = None, None
            vol_forced = False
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
                if self.seg_on:                             # v6b: competitor curve by class x size, customer-limit curve by customer
                    self._seg_refresh(t, grid)
                    S_c = self._sg_comp.get((self.cls[i], int(q)), S_c)
                    S_L = self._sg_lim.get(c, S_L)
            if self.price_mode == "thompson":
                pass
            elif S_c is not None or S_L is not None:
                if S_L is None:
                    S_L = np.clip((self.L_hi - grid) / max(self.L_hi - self.L_lo, 1e-9), 0.0, 1.0)
                if S_c is None:
                    S_c = 1.0
                pfg = S_L * S_c
                val = pfg * (grid - kappa)
                j = int(val.argmax())
                if self.pwin_min is not None and a <= 0.005 and self.aggr_eff > 0.0 and not isinstance(pfg, float):
                    pf_j = float(pfg[j]) if val[j] > 0 else 0.0
                    if pf_j < self.pwin_min:
                        ok_idx = np.nonzero((pfg >= self.pwin_min) & (grid - kappa >= -self.pwin_allow * min(1.0, self.aggr_eff)))[0]
                        if len(ok_idx):
                            j = int(ok_idx[-1])
                            vol_forced = True
                if val[j] <= 0 and not vol_forced:
                    continue
                delta = grid[j]
                if self.explore > 0:
                    delta = delta + self.rng_explore.uniform(-self.explore, self.explore)
                    j = int(min(max(int(grid.searchsorted(delta)), 0), len(grid) - 1))
                    if delta <= kappa and not vol_forced:
                        continue
                pf = float((S_L * (S_c if isinstance(S_c, np.ndarray) else ones_g))[j])
            else:
                if kappa >= self.L_hi:
                    continue
                delta = max(self.L_lo, 0.5 * (self.L_hi + kappa))
                pf = min(1.0, (self.L_hi - delta) / max(self.L_hi - self.L_lo, 1e-9))
            delta = min(max(delta, self.d_min), self.d_max)
            value = pf * (delta - kappa) * Fl[i] * q / 1e4
            if value <= self.min_value and not vol_forced:
                continue
            if vol_forced and self.pts_on and delta < kappa:
                self.q_bonus[oid] = self.q_bonus.get(oid, 0.0) + (kappa - delta) * Fl[i] * q / 1e4
            price = Fl[i] * (1.0 + s * delta / 1e4)
            if not price > 0:
                continue
            px = round_quote(price, self.tick[i], o["side"])
            cands.append((value / q, oid, i, d, plan, px, delta, s))
            self.q_pf[oid] = pf
            if self.quote_floor:
                self.q_floor[oid] = kappa                   # v2 C: our cost for this quote (see _hold_quotes)
        # worst-case capacity check: every accepted same-side quote fills at once
        cands.sort(key=lambda z: -z[0])
        up = {}
        dn = {}
        gup, gdn = {}, {}
        G = [sum(w * Q[i] for i, w in gr["m"]) for gr in self.groups]
        cs = self.cap_stats                          # diagnostics only (no effect on behaviour)
        G = [float(g) for g in G]
        self._g_unc = None
        if getattr(self, "_q_rng", None) is not None and len(self.groups):
            gu = self.Gm @ self._q_rng[3]
            self._g_unc = [(min(-x, 0.0), max(-x, 0.0)) for x in gu.tolist()]
        mu_c = self._mu_over(None) * 1e4 if self.alpha else np.zeros(len(self.P))
        upe, dne, upw, dnw, gupe, gdne, gupw, gdnw = {}, {}, {}, {}, {}, {}, {}, {}
        for _, oid, i, d, plan, px, delta, s in cands:
            al = bool(mu_c[i] * d > 2.0 * abs(d))
            cs["cand"] += 1
            cs["cand_aligned"] += al
            cs["rej"] += 1
            cs["rej_aligned"] += al
            if self.cap_mode == "split":
                if not self._cap_split(oid, i, d, Q, G, shrink, upe, dne, upw, dnw, gupe, gdne, gupw, gdnw):
                    continue
                cs["rej"] -= 1
                cs["rej_aligned"] -= al
                out[oid] = px
                self.plans[oid] = (plan, i, d, t)
                self.our_delta[oid] = delta
                self.legacy[oid] = (F[i], s, self.cls[i], delta)
                continue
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
        if self.mr_guard is not None:                  # worst case of this call's accepted quotes (clip / band)
            self._wc_q = (t, [(oid, self.plans[oid][1], self.plans[oid][2]) for oid, px in out.items()
                              if px is not None and oid in self.plans and self.plans[oid][3] == t])
        if len(self.q_pf) > 20000:
            self.q_pf = {}
        return out

    def _cap_split(self, oid, i, d, Q, G, shrink, upe, dne, upw, dnw, gupe, gdne, gupw, gdnw):
        """P1 capacity: interval caps on EXPECTED fills (soft: the checkpoint charges a penalty, priced in the
        reserve when pen_price), max-risk on the WORST case of all this call's quotes filling (hard: breaches)."""
        pw = 1.0 if self._safe_q else min(1.0, max(self.pw_floor, float(self.q_pf.get(oid, 1.0))))
        de = pw * d
        hard = self.mr_hard * self.mr[i]
        # hard (max-risk) checks on the extreme of the position: Q counts our unconfirmed orders in full; the true
        # position lies between Q - u and Q (an order may still be rejected), so check the side the quote adds to
        rng = getattr(self, "_q_rng", None)
        uq = rng[3][i] if rng is not None else 0.0
        Qhi = Q[i] - min(uq, 0.0)
        Qlo = Q[i] - max(uq, 0.0)
        dei = (1.0 - self.int_wc) * de + self.int_wc * d
        if d > 0:
            if Q[i] + upe.get(i, 0.0) + dei > shrink * self.int_frac * self.int_long[i] + 1e-9:
                return False
            if Qhi + upw.get(i, 0.0) + d > hard + 1e-9:
                return False
            if self._safe_ses and Qhi + upw.get(i, 0.0) + d > self.ses_long[i] + 1e-9:
                return False
        else:
            if Q[i] - dne.get(i, 0.0) + dei < -shrink * self.int_frac * self.int_short[i] - 1e-9:
                return False
            if Qlo - dnw.get(i, 0.0) + d < -hard - 1e-9:
                return False
            if self._safe_ses and Qlo - dnw.get(i, 0.0) + d < -self.ses_short[i] - 1e-9:
                return False
        for gi, w in self.p_groups[i]:
            gr = self.groups[gi]
            soft, ghard = shrink * self.int_frac * gr["int"], self.mr_hard * gr["mr"]
            gu = self._g_unc[gi] if getattr(self, "_g_unc", None) is not None else (0.0, 0.0)
            if self._safe_ses and ((w * d > 0 and G[gi] + gu[1] + gupw.get(gi, 0.0) + w * d > gr["ses"] + 1e-9)
                                   or (w * d <= 0 and G[gi] + gu[0] - gdnw.get(gi, 0.0) + w * d < -gr["ses"] - 1e-9)):
                return False
            if w * d > 0:
                if G[gi] + gupe.get(gi, 0.0) + w * de > soft + 1e-9 or G[gi] + gu[1] + gupw.get(gi, 0.0) + w * d > ghard + 1e-9:
                    return False
            else:
                if G[gi] - gdne.get(gi, 0.0) + w * de < -soft - 1e-9 or G[gi] + gu[0] - gdnw.get(gi, 0.0) + w * d < -ghard - 1e-9:
                    return False
        if d > 0:
            upe[i] = upe.get(i, 0.0) + de
            upw[i] = upw.get(i, 0.0) + d
        else:
            dne[i] = dne.get(i, 0.0) - de
            dnw[i] = dnw.get(i, 0.0) - d
        for gi, w in self.p_groups[i]:
            if w * d > 0:
                gupe[gi] = gupe.get(gi, 0.0) + w * de
                gupw[gi] = gupw.get(gi, 0.0) + w * d
            else:
                gdne[gi] = gdne.get(gi, 0.0) - w * de
                gdnw[gi] = gdnw.get(gi, 0.0) - w * d
        return True

    # ------------------------------------------------------------------ interval bookkeeping
    def _interval_tick(self, market, F):
        t = market.get("interval_id")
        if t == self.cur_interval:
            return
        self.cur_interval = t
        if self.quote_floor:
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
                if t >= t0 + H_IV:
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
                    self.kappa = float(min(max((num + w0 * self.kappa_init) / (den + w0), self.kappa_lo), self.kappa_hi))
        self.holds = [h for h in self.holds if h[2] > t]

    # ------------------------------------------------------------------ hedge
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            if self.strict:
                raise
            return []

    def _apply_pend(self, market, Qnow, tgt):
        """PEND_ADJ: on_market() already sent this interval's signal batch. The portfolio seen here may not contain those
        fills yet, so count the part of the batch that is not visible in the positions as already held. The band is level
        based, so with the pending part in tgt the second pass only tops up or trims instead of doubling the position."""
        p = getattr(self, "_om_pend", None)
        if not p or p[0] != market.get("interval_id"):
            return
        _, Q0, tr = p
        for i, q in tr.items():
            if not q:
                continue
            done = min(max((float(Qnow[i]) - float(Q0[i])) / float(q), 0.0), 1.0)
            tgt[i] += q * (1.0 - done)

    def _hedge(self, market, portfolio):
        if not self.ready:
            self._setup(market)
        F, V, b, sig, screen = self._fair(market)
        self._interval_tick(market, F)
        if self.ev_on:
            self._ev_refresh(market)
        Q = self._positions(portfolio)
        Qraw = Q.copy()
        if self.pend_track:
            self._pt_roll(market)
            Q = Q + self._pt_unconf(Qraw)
        t, left = self._phase(market)
        closing = bool(market.get("closing"))
        qfree = self._qfree(left, closing)
        trades = {}
        self.band_q, self._lim_px, self.band_expect = {}, {}, {}
        self._routine = {}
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
        self._bc = self._gov_bc(portfolio, market)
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
            if self.gov and self._bc >= self.gov_cap_at and not closing:       # governor: hedge toward 0.6 x the caps
                capL, capS = 0.6 * capL, 0.6 * capS
            for i in np.nonzero((tgt > capL) | (tgt < -capS))[0]:
                amt = (capL[i] - tgt[i]) if tgt[i] > 0 else (-capS[i] - tgt[i])
                if A[i] * amt < 0:                         # the alpha book gives way first
                    A[i] -= np.sign(A[i]) * min(abs(A[i]), abs(amt))
                add(i, amt)
            # 3. band on the customer book: slice the excess over Q_free, keeping held lots until their horizon ends
            prot = np.zeros(n)
            if not closing:
                _pl = [0.0] * n
                for i, qty, exp in self.holds:
                    _pl[i] += qty
                prot = np.array(_pl)
            band_on = self.risk_mode != "factor" or self.hyb_factor or closing or left <= self.glide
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
                    if self.hedge_lim_bps is not None and not closing and left > 1:
                        self._routine[i] = self._routine.get(i, 0.0) + (-q if cbook[i] > 0 else q)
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
            if not self.sig_trade:
                pass
            elif self.alpha_mode in ("unified", "band") and self.alpha and not closing:
                if not self.pend_track:                     # pend_track already counts the early batch
                    self._apply_pend(market, Q, tgt)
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
        if self.ev_on and not closing and self.hedge_mode != "now":       # v2 B: cut event exposure above the loss budget
            self._ev_trim(market, F, tgt, capL, capS, add, slice_ok)
        # 4. groups: bring every group inside its next-checkpoint limit
        if self.grp_route and self.hedge_mode != "now":
            self._grp_route(F, tgt, capL, capS, closing, add)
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
        seq = None
        if self.mr_guard is not None:
            self._clip_max_risk(trades, tgt, self._wc_range(t, (t,)))
            seq = self._clip_seq
        out = []
        for i in (seq if seq is not None else list(trades)):
            signed = trades[i]
            qty = round_lot(abs(signed), self.lot[i])
            if qty > 0:
                side = "BUY" if signed > 0 else "SELL"
                if self.pend_track:
                    self._pt_record(i, qty if signed > 0 else -qty, Qraw[i])
                lim = self._limit(i, side, qty, screen, signed)
                if lim is None and self.hedge_lim_bps is not None and not closing \
                        and abs(self._routine.get(i, 0.0) - signed) < 1e-9 and self.k[i] < 1e8 and np.isfinite(screen[i]):
                    avg = impact_fill_price(float(screen[i]), side, float(qty), float(self.k[i]), float(self.lot[i]))
                    lim = float(avg * (1.0 + (1 if side == "BUY" else -1) * self.hedge_lim_bps / 1e4))   # routine slice: cap the walk
                out.append((self.P[i], side, float(qty)) if lim is None else (self.P[i], side, float(qty), lim))
                self.own_pending.add(i)
                self._own_move(i, signed)
                self._expect(i, side, qty, screen, signed)
        return out

    # ------------------------------------------------------------------ own-order bookkeeping (P7)
    def _pt_roll(self, market):
        iv = market.get("interval_id")
        if iv != self._pt_iv:                       # a new interval: earlier sends are filled or rejected by now
            self._pt_iv, self._pt = iv, {}

    def _pt_unconf(self, Qraw):
        """Signed lots we sent this interval that the portfolio does not show yet: net sent minus the visible change,
        bounded by what could still be unconfirmed (between -all sells sent and +all buys sent)."""
        u = np.zeros(len(self.P))
        for i, (q0, S, Sb, Ss) in list(self._pt.items()):
            rem = S - (float(Qraw[i]) - q0)
            rem = min(max(rem, -Ss), Sb)
            if abs(rem) < 1e-9:
                continue
            u[i] = rem
        return u

    def _pt_record(self, i, signed, Qraw_i):
        e = self._pt.get(i)
        if e is None:
            e = self._pt[i] = [float(Qraw_i), 0.0, 0.0, 0.0]
        e[1] += float(signed)
        if signed > 0:
            e[2] += float(signed)
        else:
            e[3] -= float(signed)

    def _wc_range(self, t, include_quotes_of, known_added=False):
        """Worst-case offsets (up, dn per product; gup, gdn per group) around the position we size from:
        - our accepted quotes of the intervals in `include_quotes_of` that have no result yet (each may fill);
        - customer fills we know of from results (last two intervals): if known_added, the base already adds them
          and the portfolio may ALSO contain them (offset -d); otherwise the portfolio may not show them yet (+d)."""
        n, ng = len(self.P), len(self.groups)
        up, dn, gup, gdn = np.zeros(n), np.zeros(n), np.zeros(ng), np.zeros(ng)
        wc = getattr(self, "_wc_q", None)
        res = getattr(self, "_resolved", set())
        items = []
        if wc is not None and wc[0] in include_quotes_of:
            items.extend((i, d) for oid, i, d in wc[1] if oid not in res)
        self._cust_unseen = [c for c in getattr(self, "_cust_unseen", []) if c[2] >= t - 1]
        items.extend((i, (-d if known_added else d)) for i, d, _ in self._cust_unseen)
        for i, d in items:
            if d > 0:
                up[i] += d
            else:
                dn[i] += d
            for gi, w in self.p_groups[i]:
                if w * d > 0:
                    gup[gi] += w * d
                else:
                    gdn[gi] += w * d
        return up, dn, gup, gdn

    def _clip_max_risk(self, trades, tgt, rng=None):
        """Clip this call's exchange orders so no product or group can end beyond mr_guard x max_risk, whichever of
        the positions in `rng` (worst-case quote fills / unseen customer fills) is the true one. A trade may always
        move a product or group back inside. Trades that reduce come first."""
        self._clip_seq = list(trades)
        if self.mr_guard is None or not trades:
            return
        pos = np.asarray(tgt, dtype=float).copy()
        for i, sgn_q in trades.items():
            pos[i] -= sgn_q
        n, ng = len(self.P), len(self.groups)
        up, dn, gup, gdn = rng if rng is not None else (np.zeros(n), np.zeros(n), np.zeros(ng), np.zeros(ng))
        G = self.Gm @ pos if ng else np.zeros(0)
        rob = self.clip_robust
        p_hi, p_lo = pos.copy(), pos.copy()
        G_hi, G_lo = G.copy(), G.copy()

        def qmax_of(i, sg):
            if rob:
                y = p_hi[i] + up[i] if sg > 0 else -(p_lo[i] + dn[i])
            else:
                y = pos[i] + up[i] if sg > 0 else -(pos[i] + dn[i])           # extreme in the trade's direction
            qm = self.mr_guard * self.mr[i] - y
            for gi, w in self.p_groups[i]:
                if rob:
                    yg = G_hi[gi] + gup[gi] if sg * w > 0 else -(G_lo[gi] + gdn[gi])
                else:
                    yg = G[gi] + gup[gi] if sg * w > 0 else -(G[gi] + gdn[gi])
                qm = min(qm, (self.mr_guard * self.groups[gi]["mr"] - yg) / abs(w))
            return qm

        def apply(i, sg, q):
            nonlocal G, G_hi, G_lo
            pos[i] += sg * q
            if sg > 0:
                p_hi[i] += q
            else:
                p_lo[i] -= q
            if ng:
                dG = self.Gm[:, i] * sg * q
                G = G + dG
                G_hi = G_hi + np.maximum(dG, 0.0)
                G_lo = G_lo + np.minimum(dG, 0.0)

        # The exchange checks max risk after EVERY trade, so the orders are sent in the sequence checked here:
        # first every trade that fits in full (repeatedly: one trade can make room for another), then the rest clipped.
        seq, remaining, progress = [], list(trades), True
        while remaining and progress:
            progress = False
            for i in list(remaining):
                s = trades[i]
                sg = 1.0 if s > 0 else -1.0
                if qmax_of(i, sg) >= abs(s) - 1e-9:
                    apply(i, sg, abs(s))
                    seq.append(i)
                    remaining.remove(i)
                    progress = True
        for i in sorted(remaining, key=lambda j: -abs(trades[j])):
            s = trades[i]
            sg = 1.0 if s > 0 else -1.0
            lot = self.lot[i]
            q = min(abs(s), math.floor(max(qmax_of(i, sg), 0.0) / lot + 1e-9) * lot)
            self.cap_stats["clipped"] = self.cap_stats.get("clipped", 0) + 1
            apply(i, sg, q)
            if q > 0:
                trades[i] = sg * q
                seq.append(i)
                if i in self.band_q:
                    self.band_q[i] = sg * q              # keep the band order's limit price on the clipped size
            else:
                del trades[i]
                self.band_q.pop(i, None)
        self._clip_seq = seq
        tgt[:] = pos

    def _own_move(self, i, signed):
        """Expected log move of our own order, recorded when the order is SENT (the live runner may publish the
        resulting price update before our fill callback); the rival tracker nets it out of the next update."""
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
            if not (self.early_signal and self.sig_trade and exchange is not None and self.alpha and self.alpha_mode == "band"):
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
            if self.ev_on:
                self._ev_refresh(market)
            self._register_signals(orders, F, sig)
            Q = self._positions(portfolio)
            Q_raw = Q.copy()
            if self.pend_track:
                self._pt_roll(market)
                Q = Q + self._pt_unconf(Q_raw)
            t, left = self._phase(market)
            if self.mr_guard is not None:              # last match's KNOWN fills (results arrive before on_market)
                self._wc_range(t, ())                   # refresh the known-fill list
                for i, d, tq in getattr(self, "_cust_unseen", []):
                    if tq == t - 1:
                        Q[i] += d
            elif self.early_fill_adjust and self.exp_fill_all[0] == t - 1 and self.exp_fill_all[1] is not None:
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
            self._bc = self._gov_bc(portfolio, market)
            if self.gov and self._bc >= self.gov_stop:
                return None
            self._band(market, F, screen, tgt, capL, capS, left, add)
            seq = None
            if self.mr_guard is not None:
                self._clip_max_risk(trades, tgt, self._wc_range(t, (t - 1,), known_added=True))
                seq = self._clip_seq
            batch = []
            for i in (seq if seq is not None else list(trades)):
                q = trades[i]
                qty = float(round_lot(abs(q), self.lot[i]))
                if qty > 0:
                    side = "BUY" if q > 0 else "SELL"
                    item = {"product_id": self.P[i], "side": side, "quantity": qty}
                    lim = self._limit(i, side, qty, screen, q)
                    if lim is not None:
                        item["limit_price"] = lim
                    batch.append(item)
                    if self.pend_track:
                        self._pt_record(i, qty if q > 0 else -qty, Q_raw[i])
                    self.own_pending.add(i)
                    self._own_move(i, q)
                    self._expect(i, side, qty, screen, q)
            if batch:
                # ONE batched action (one exchange message, one impact update). Separate exchange.buy() calls would
                # publish an impact update per trade, each a fresh cue for every rival, and risk the 200-action cap.
                self._om_iv = market.get("interval_id")
                self._om_pend = (market.get("interval_id"), Q_raw, dict(trades))
                return [{"type": "trades", "trades": batch}]
        except Exception:
            if self.strict:
                raise
        return None

    def _band(self, market, F, screen, tgt, capL, capS, left, add):
        """Unified/band signal trades on the total position (alpha_mode "unified" or "band")."""
        ucap = self.u_cap
        if self.gov:                                       # breach governor: halve, then stop, signal trading
            if self._bc >= self.gov_stop:
                return
            if self._bc >= self.gov_half:
                ucap *= 0.5
        mu_arr = self._mu_remaining() * 1e4
        pvk = market.get("price_version")
        endgame = left <= self.alpha_glide
        bf = self.band_fade_cap > 0.0
        ascale = 1.0
        if self.adapt_tol > 0.0 and self._pnl < 0.0:            # v5 adapt: shrink while losing
            ascale = max(self.adapt_min, 1.0 + self._pnl / self.adapt_tol)
        if bf:                                             # total edge vs the impact-free fair, displacement capped
            with np.errstate(divide="ignore", invalid="ignore"):
                disp = np.log(screen / F) * 1e4
            disp = np.clip(np.where(np.isfinite(disp), disp, 0.0), -self.band_fade_cap, 50.0)
            if self.band_fade_rho:
                rho = 1.0 - 0.5 ** (H_TICKS * self.tick_s / np.maximum(self.hl, 0.1))
                disp = np.where(mu_arr * disp > 0, disp, rho * disp)
            e_arr = mu_arr - disp
            if self.keep_exit:                             # v5 keep level: only the decaying share of any displacement
                rho_k = 1.0 - 0.5 ** (H_TICKS * self.tick_s / np.maximum(self.hl, 0.1))
                with np.errstate(divide="ignore", invalid="ignore"):
                    dk = np.log(screen / F) * 1e4
                dk = np.where(np.isfinite(dk), dk, 0.0)
                e_keep = mu_arr - rho_k * np.clip(dk, -self.band_fade_cap, 50.0)
                if self.band_skew_bps:
                    e_keep = e_keep - self.band_skew_bps * np.asarray(tgt, float) / np.maximum(self.ses_long, 1.0)
                keep = (np.abs(e_keep) + self.fee) * self.k / 1e4 / 2.0
                pos_now = np.asarray(tgt, float)
                over = np.nonzero((pos_now * e_keep > 0) & (np.abs(pos_now) > keep + max(1.0, self.alpha_hyst)) & (self.k < 1e8))[0]
                for i in over.tolist():
                    tr = -np.sign(pos_now[i]) * min(3.0, math.floor(abs(pos_now[i]) - keep[i]))
                    if tr and not (tr * ((self.oth[i] + self.imp[i]) if self.oit else self.imp[i]) > 1e-4):
                        add(i, tr)
            if self.band_skew_bps:
                e_arr = e_arr - self.band_skew_bps * np.asarray(tgt, float) / np.maximum(self.ses_long, 1.0)
            cand = np.nonzero(np.abs(e_arr) > self.fee + 0.5)[0].tolist()
            el = e_arr.tolist()
        else:
            cand = np.nonzero(np.abs(mu_arr) > self.fee + 0.5)[0].tolist()
        if not cand:
            return
        # per-product scalars as Python floats (numpy scalar ops cost ~10x more in this loop)
        sc = self.__dict__.get('_band_sc')
        if sc is None:                                     # static per-product lists, built once
            sc = self._band_sc = (self.k.tolist(), self.fee.tolist(), self.mr.tolist(), self.ses_long.tolist(), self.ses_short.tolist(),
                                  np.asarray(self.k, float), np.asarray(self.fee, float))
        mu, kk, fee, mr = mu_arr.tolist(), sc[0], sc[1], sc[2]
        scr, Fl = screen.tolist(), F.tolist()
        capLl, capSl = capL.tolist(), capS.tolist()
        sesL, sesS = sc[3], sc[4]
        slip = self._slip_cost()
        rt = self.u_size == "rt"
        ef = None
        if self.alpha_mode == "band" and self.internalize and self.exp_fill[0] == market.get("interval_id") \
                and self.exp_fill[1] is not None:
            ef = self.exp_fill[1]
        gv = None                                          # group exposures G.tgt, kept current as trades are added
        wcb = self._wc_range(int(market.get("interval_id") or 0), (int(market.get("interval_id") or 0),)) if self.mr_guard is not None else None
        if bf and len(cand) > 16:                          # skip, in one vector step, the products that cannot pass the size test below (same arithmetic)
            ca = np.asarray(cand)
            am = np.abs(np.asarray(el)[ca] * ascale)
            if rt:
                xv = np.floor((sc[5][ca] * (am - 2 * sc[6][ca] - 0.0 - slip) / 1e4 - 1.0) / 2.0)
            else:
                xv = np.floor(sc[5][ca] * (am - sc[6][ca] - 0.0 - slip) / 1e4)
            okv = ~(xv < 1)
            if self.alpha_mode == 'band':                  # the second test of the loop, same arithmetic (tgt of other products does not change inside the loop)
                mv_ = np.asarray(el)[ca] * ascale
                pe_ = np.asarray(tgt, float)[ca]
                if ef is not None:
                    pe_ = pe_ + self.int_w * np.asarray(ef, float)[ca]
                okv &= ~(np.floor(xv - np.where(mv_ > 0, 1.0, -1.0) * pe_) < max(1.0, self.alpha_hyst))
            cand = [c for c, keep_ in zip(cand, okv.tolist()) if keep_]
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
            if wcb is not None:                            # our live quotes may all fill on top of this trade
                room -= wcb[0][i] if side > 0 else -wcb[1][i]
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
                    if wcb is not None:
                        Gv = Gv + (wcb[2][gi] if sg > 0 else wcb[3][gi])
                    if (Gv + w * side * q) * sg > glim:
                        q = math.floor(max(0.0, (glim - Gv * sg) / abs(w)))
            if q >= 1 and self.ev_on and self._ev_blocks(i, side * q, tgt, F):
                continue                                   # v2 B: no signal trade that adds over-budget event exposure
            if q >= 1 and self.no_flip:
                bd = self._band_dir.get(i)
                if bd is not None and bd[0] == market.get("interval_id") and bd[1] * side < 0:
                    continue
                self._band_dir[i] = (market.get("interval_id"), side)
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
            if self.fill_book:                              # v2 C: the same fill is never booked twice
                fid = fill.get("action_id") if fill.get("source") == "exchange" else fill.get("order_id")
                if fid is not None:
                    fid = (fill.get("source"), fid)
                    if fid in self.fill_seen:
                        return
                    self.fill_seen.add(fid)
                    if len(self.fill_seen) > 100000:
                        self.fill_seen = {fid}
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
                    if self.fill_book:
                        self._book_impact(i, signed, fill)
                    else:
                        self.imp[i] += signed / self.k[i]
                return
            plan = self.plans.get(fill.get("order_id"))
            if plan is None:
                return
            kind, _, d, t0 = plan
            if kind == "hedge":
                self.hedge_q[i] = self.hedge_q.get(i, 0.0) - signed
            else:
                self.holds.append([i, signed, t0 + H_IV])
        except Exception:
            pass

    def on_customer_result(self, result):
        """Censored observations for the win curves (edges in bps vs our fair at the last quote):
        filled by us at w      -> competitors' best edge C > w (censored), customer limit L >= w
        filled by another at w -> C = w (exact), L >= w
        expired, we quoted d   -> L < d   (other quotes are not revealed)"""
        try:
            if self.mr_guard is not None:
                rs = getattr(self, "_resolved", None)
                if rs is None or len(rs) > 20000:
                    rs = self._resolved = set()
                rs.add(result.get("order_id"))
                if result.get("traded"):
                    pl = self.plans.get(result.get("order_id"))
                    if pl is not None:
                        self._cust_unseen = getattr(self, "_cust_unseen", []) + [(pl[1], pl[2], pl[3])]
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
_DEFAULTS = {'band_fade_cap': 50.0, 'band_fade_rho': True, 'unwind_guard': True, 'keep_exit': False, 'adapt_tol': 15000.0, 'adapt_min': 0.3, 'market_once': True, 'lam_notional': 0.5, 'int_frac': 1.0, 'mr_frac': 0.75, 'pend_track': True, 'mr_guard': 0.95, 'cap_mode': 'split', 'pw_floor': 0.1, 'mr_hard': 0.95, 'pen_price': True, 'gov_half': 5, 'gov_shrink_at': 6, 'gov_stop': 8, 'gov_cap_at': 8, 'gov_only_reduce': 9, 'kappa_init': 0.2, 'kappa_hi': 1.0, 'kappa_prior': 40.0, 'no_flip': True, 'learn_x': True, 'prior_n': 300.0}
_Base = Dealer


class Dealer(_Base):
    def __init__(self, **kw):
        super().__init__(**{**_DEFAULTS, **kw})


# ======================================================================================================================
# v3 hedge switches (all off == final bot)
#  grp_route   group over its limit: reduce it through the member with the lowest walk+fee per unit of group exposure
#              (any member, also one we do not hold, within its own caps and without pushing another group over),
#              instead of always cutting the largest contributor. Runs before the original rule, which stays as backstop.
#  hyb_factor  with risk_mode="factor": keep the band on and add the excess-band cost to the factor quote cost.
# ======================================================================================================================
_V3_prev = Dealer


class Dealer(_V3_prev):
    def __init__(self, **kw):
        self.grp_route = bool(kw.pop("grp_route", False))
        self.clip_robust = bool(kw.pop("clip_robust", False))
        gg = kw.pop("grp_gain", None)                               # None: always route; else route only if cost < gg x the original rule's
        self.grp_gain = None if gg is None else float(gg)
        self.grp_open_frac = float(kw.pop("grp_open_frac", 0.5))   # a new or growing position may use this share of its cap
        self.hyb_factor = bool(kw.pop("hyb_factor", False))
        # gov_mode "count" (old: thresholds on the raw breach count, never relaxes) or "aimd" (levels with recovery)
        self.gov_mode = kw.pop("gov_mode", "count")
        self.gov_lv_at = kw.pop("gov_lv_at", None)                      # None: (B-3, B-2, B-1, B) for budget B
        self.gov_quiet = int(kw.pop("gov_quiet", 20))                   # breach-free intervals per level of recovery
        self.gov_budget = int(kw.pop("gov_budget", 10))
        self.gov_min_bc = int(kw.pop("gov_min_bc", 2))                   # pace modes: no action below this many breaches
        self.gov_prior_total = float(kw.pop("gov_prior_total", 3.0))     # prior breaches per session (field: 1.4-3.0)
        self.gov_prior_frac = float(kw.pop("gov_prior_frac", 0.2))       # prior worth this share of the session
        self.gov_pace_at = tuple(kw.pop("gov_pace_at", (0.6, 0.8, 1.0, 1.3)))   # projected / budget for level 1..4
        self._gl_lv, self._gl_t, self._gl_bc = 0, 0, 0
        self.gov_log = []
        self.grp_route_n = 0
        self.dumb_bps = float(kw.pop("dumb_bps", 0.0))              # v6: extra credit (bps) on non-informed customers
        self.dumb_ww = float(kw.pop("dumb_ww", 0.0))                # ... times (1 + dumb_ww x wrong-way strength)
        self.dumb_big = float(kw.pop("dumb_big", 0.0))
        pm = kw.pop("pwin_min", None)                               # v6c: win-probability floor for non-informed flow
        self.pwin_min = None if pm is None else float(pm)
        self.pwin_allow = float(kw.pop("pwin_allow", 3.0))          # bp below cost we accept to reach it
        self.inf_bps = float(kw.pop("inf_bps", 0.0))                # v6: extra margin (bps) on informed customers
        hl = kw.pop("hedge_lim_bps", None)                          # v6: limit price on routine hedge slices (bps)
        self.hedge_lim_bps = None if hl is None else float(hl)
        self._routine = {}
        # v6 adaptive aggression: multiplier m on dumb_bps. Steered by our won share of the RFQ flow against a target,
        # braked by breach count, a negative PnL and the bonus spend cap (pts_share x PnL).
        self.aggr_on = bool(kw.pop("aggr_on", False))
        self.aggr_target = float(kw.pop("aggr_target", 0.06))      # won share of all RFQs we try to reach
        self.aggr_step = float(kw.pop("aggr_step", 1.08))          # multiplicative step per interval
        self.aggr_lo, self.aggr_hi = float(kw.pop("aggr_lo", 0.5)), float(kw.pop("aggr_hi", 2.5))
        self.aggr_win, self.aggr_start = int(kw.pop("aggr_win", 20)), int(kw.pop("aggr_start", 15))
        self.aggr_min_n = int(kw.pop("aggr_min_n", 60))
        ac = kw.pop("aggr_cap", None)                              # max credit (bp) on one quote
        self.aggr_cap = None if ac is None else float(ac)
        dd = kw.pop("aggr_dd", None)                               # drawdown brake: PnL fell by more than this over aggr_dd_win intervals
        self.aggr_dd = None if dd is None else float(dd)
        self.aggr_dd_win = int(kw.pop("aggr_dd_win", 30))
        self._ag_pnl = deque(maxlen=self.aggr_dd_win + 1)
        self.seg_on = bool(kw.pop("seg_on", False))                 # v6b: segmented curves
        self.seg_prior = float(kw.pop("seg_prior", 80.0))            # a segment curve is worth this many observations of the pooled one
        self.seg_min = int(kw.pop("seg_min", 25))                    # below this many observations a segment uses the pooled curve
        self.seg_every = int(kw.pop("seg_every", 5))                 # refit period in intervals
        self.pen_prob = bool(kw.pop("pen_prob", False))              # v6b: expected marginal penalty
        self.pen_z = float(kw.pop("pen_z", 4.0))                     # typical lots of one other fill
        self._seg_meta, self._seg_comp_obs, self._seg_lim_obs = {}, {}, {}
        self._sg_comp, self._sg_lim, self._sg_t = {}, {}, None
        self._pp_cnt, self._pp_tot, self._pp_si, self._pp_sg, self._pp_t = {}, 0, None, None, None
        self.aggr_gov = bool(kw.pop("aggr_gov", False))            # PnL governor on the credit and the win-probability floor
        self.aggr_gov_min = float(kw.pop("aggr_gov_min", 5000.0))   # drawdowns are measured against at least this much PnL
        self._ag_hwm = 0.0
        # v7 dynamic target: the won-share target ratchets up (x aggr_tgt_step per interval, to aggr_tgt_max x the base)
        # while the target is being met AND the session is healthy (PnL above aggr_tgt_pnl, not falling, bonus spend within
        # its cap, breaches <= 2); it relaxes back to the base when the session stops being healthy.
        self.aggr_tgt_dyn = bool(kw.pop("aggr_tgt_dyn", False))
        self.gov_safe_at = kw.pop("gov_safe_at", None)                     # v16: from this many breaches on, quote only worst-case-safe RFQs
        self.gov_safe_at = None if self.gov_safe_at is None else int(self.gov_safe_at)
        self.gov_safe_shrink = float(kw.pop("gov_safe_shrink", 0.9))      # margin kept under the interval limits in that mode
        self._safe_q, self._safe_ses = False, False
        self.aggr_bc = tuple(int(x) for x in kw.pop("aggr_bc", (2, 4, 6)))   # breach counts up to which the aggression multiplier is x1 / x0.6 / x0.25 (more: off)
        self.aggr_tgt_step = float(kw.pop("aggr_tgt_step", 1.04))
        self.aggr_tgt_max = float(kw.pop("aggr_tgt_max", 2.0))
        self.aggr_tgt_pnl = float(kw.pop("aggr_tgt_pnl", 3000.0))
        # v8 evidence-gated extension: above aggr_tgt_max the target may rise to aggr_tgt_ext (and the per-quote cap with it)
        # only while the last aggr_dd_win intervals earned at least aggr_tgt_pace x the session's average pace AND the extra
        # aggression is being converted into wins (share >= 0.85 x target). Without that evidence it falls back to aggr_tgt_max.
        te = kw.pop("aggr_tgt_ext", None)
        self.aggr_tgt_ext = None if te is None else float(te)
        self.aggr_tgt_pace = float(kw.pop("aggr_tgt_pace", 0.6))
        self._ag_g = 1.0
        self.aggr_m, self.aggr_eff, self.aggr_log = 1.0, 1.0, []
        self._ag_iv, self._ag_seen, self._ag_n, self._ag_w = None, set(), 0, 0
        self._ag_hist = deque(maxlen=self.aggr_win)
        super().__init__(**kw)

    def _aggr_update(self, market, portfolio, orders):
        t = market.get("interval_id")
        if t != self._ag_iv:
            if self._ag_iv is not None:
                self._ag_hist.append((self._ag_n, self._ag_w))
            self._ag_iv, self._ag_n, self._ag_w = t, 0, 0
            if len(self._ag_seen) > 50000:
                self._ag_seen = set()
            n = sum(h[0] for h in self._ag_hist)
            w = sum(h[1] for h in self._ag_hist)
            pnl = float(getattr(self, "pnl_q", 0.0) or 0.0)
            ok = (not self.pts_on) or self.pts_spend <= self.pts_share * max(pnl, 0.0) + 500.0
            self._ag_pnl.append(pnl)
            if self.aggr_dd is not None and len(self._ag_pnl) > self.aggr_dd_win and pnl - self._ag_pnl[0] < -self.aggr_dd:
                ok = False                                          # losing money fast: back off, whatever the share says
            if t is not None and t >= self.aggr_start and n >= self.aggr_min_n:
                share = w / n
                tgt = self.aggr_target
                if self.aggr_tgt_dyn:
                    bc0 = int(getattr(self, "_bc", 0) or 0)
                    slope_ok = len(self._ag_pnl) <= self.aggr_dd_win or pnl - self._ag_pnl[0] >= 0.0
                    healthy = ok and bc0 <= 2 and pnl >= self.aggr_tgt_pnl and slope_ok
                    evid = False
                    if self.aggr_tgt_ext and healthy and t > 60 and len(self._ag_pnl) > self.aggr_dd_win:
                        pace = pnl / max(t, 1)
                        evid = (pnl - self._ag_pnl[0]) >= self.aggr_tgt_pace * pace * self.aggr_dd_win
                    if healthy and share >= 0.85 * tgt * self._ag_g:
                        if self._ag_g < self.aggr_tgt_max:
                            self._ag_g = min(self.aggr_tgt_max, self._ag_g * self.aggr_tgt_step)
                        elif evid and self._ag_g < self.aggr_tgt_ext:
                            self._ag_g = min(self.aggr_tgt_ext, self._ag_g * self.aggr_tgt_step)
                    if not healthy:
                        self._ag_g = max(1.0, self._ag_g / self.aggr_tgt_step)
                    elif self._ag_g > self.aggr_tgt_max and not evid:
                        self._ag_g = max(self.aggr_tgt_max, self._ag_g / self.aggr_tgt_step)
                    tgt = self.aggr_target * self._ag_g
                if share < 0.85 * tgt and ok:
                    self.aggr_m = min(self.aggr_hi, self.aggr_m * self.aggr_step)
                elif share > 1.15 * tgt or not ok:
                    self.aggr_m = max(self.aggr_lo, self.aggr_m / self.aggr_step)
            bc = int(getattr(self, "_bc", 0) or 0)
            brk = 1.0 if bc <= self.aggr_bc[0] else (0.6 if bc <= self.aggr_bc[1] else (0.25 if bc <= self.aggr_bc[2] else 0.0))
            if t is not None and t > 60 and pnl < 0.0 and not self.aggr_gov:
                brk *= 0.5
            if self.aggr_gov and t is not None and t > 30:                 # PnL governor: scales with the drawdown from the session's high, recovers by itself
                self._ag_hwm = max(self._ag_hwm, pnl)
                dd_now = self._ag_hwm - pnl
                base = max(self._ag_hwm, self.aggr_gov_min)
                if (t > 80 and pnl < 0.0) or dd_now > 1.0 * base:       # real trouble: the session is negative or has given back all its high
                    brk *= 0.3
                elif dd_now > 0.6 * base:                               # a large drawdown: a light brake only
                    brk *= 0.6
            self.aggr_eff = self.aggr_m * brk
            if len(self.aggr_log) < 600:
                self.aggr_log.append((t, round(self.aggr_m, 3), round(self.aggr_eff, 3), round(self._ag_g, 3)))
        for o in orders:
            oid = o["order_id"]
            if oid not in self._ag_seen:
                self._ag_seen.add(oid)
                self._ag_n += 1

    # ---- v6b helpers
    @staticmethod
    def _eh(m, L, sg):
        """E[max(0, |Y| - L)] for Y ~ N(m, sg): the expected hinge penalty."""
        if sg < 1e-6:
            return max(0.0, abs(m) - L)
        out = 0.0
        for mm in (m, -m):
            a = (mm - L) / sg
            out += sg * (math.exp(-0.5 * a * a) / 2.5066282746310002 + a * 0.5 * (1.0 + math.erf(a / 1.4142135623730951)))
        return out

    def _km_obs(self, obs, grid):
        v = np.array([o[0] for o in obs])
        e = np.array([o[1] for o in obs], dtype=bool)
        if int(e.sum()) < self.seg_min:
            return None, int(e.sum())
        order = np.argsort(v)
        v, e = v[order], e[order]
        n = len(v)
        at_risk = n - np.arange(n)
        surv = np.cumprod(np.where(e, 1.0 - 1.0 / at_risk, 1.0))
        pos = np.searchsorted(v, grid, side="right") - 1
        return np.where(pos >= 0, surv[np.clip(pos, 0, n - 1)], 1.0), int(e.sum())

    def _turnbull_obs(self, obs, grid):
        g = grid[grid >= 0]
        lo = np.array([o[0] for o in obs])
        hi = np.array([o[1] for o in obs])
        k_lo = np.searchsorted(g, lo, side="left")
        k_hi = np.searchsorted(g, hi, side="left")
        ok = k_hi > k_lo
        if not ok.any():
            return None
        pairs, counts = np.unique(np.stack([k_lo[ok], k_hi[ok]], axis=1), axis=0, return_counts=True)
        A = ((np.arange(len(g))[None, :] >= pairs[:, :1]) & (np.arange(len(g))[None, :] < pairs[:, 1:])).astype(float)
        wts = counts.astype(float)
        p0 = ((g >= self.L_lo) & (g <= self.L_hi)).astype(float)
        p0 /= p0.sum()
        p = p0.copy()
        n = wts.sum()
        for _ in range(30):
            denom = A @ p
            num = (A * p[None, :]) * (wts / np.maximum(denom, 1e-300))[:, None]
            p = (self.prior_obs * p0 + num.sum(axis=0)) / (self.prior_obs + n)
        surv_g = p[::-1].cumsum()[::-1]
        pos = np.searchsorted(g, grid, side="left")
        return np.where(grid <= 0, 1.0, np.where(pos < len(g), surv_g[np.clip(pos, 0, len(g) - 1)], 0.0))

    def _seg_refresh(self, t, grid):
        if self._sg_t is not None and t - self._sg_t < self.seg_every:
            return
        self._sg_t = t
        m0 = self.seg_prior
        comp, lim = {}, {}
        for key, obs in self._seg_comp_obs.items():
            km, n = self._km_obs(obs, grid)
            if km is None:
                continue
            pool = self.curves.get(key[0])
            pool = np.ones_like(grid) if pool is None else pool
            comp[key] = (m0 * pool + n * km) / (m0 + n)
        pooled_L = self.curves.get("L")
        if pooled_L is not None:
            for cust, obs in self._seg_lim_obs.items():
                if len(obs) < self.seg_min:
                    continue
                em = self._turnbull_obs(obs, grid)
                if em is None:
                    continue
                n = len(obs)
                lim[cust] = (m0 * pooled_L + n * em) / (m0 + n)
        self._sg_comp, self._sg_lim = comp, lim

    def _pp_update(self, market):
        t = market.get("interval_id")
        if t == self._pp_t or not len(self.groups):
            return
        self._pp_t = t
        n = len(self.P)
        den = max(float(t or 0), 20.0)
        lam0 = 0.5 * self._pp_tot / den / max(n, 1)
        lam = np.array([self._pp_cnt.get(i, 0) / den + lam0 for i in range(n)])
        z2 = self.pen_z ** 2
        self._pp_si = np.sqrt(lam * z2).tolist()
        self._pp_sg = np.sqrt((self.Gm ** 2) @ (lam * z2)).tolist()

    def _quote(self, orders, market, portfolio):
        if self.aggr_on:
            try:
                self._aggr_update(market, portfolio, orders)
            except Exception:
                self.aggr_eff = 1.0
        if self.pen_prob:
            try:
                self._pp_update(market)
            except Exception:
                self._pp_si = None
        if len(self._seg_meta) > 30000:
            self._seg_meta.clear()
        return super()._quote(orders, market, portfolio)

    def on_customer_result(self, result):
        try:
            if self.aggr_on and result.get("traded") and result.get("status") == "filled":
                self._ag_w += 1
        except Exception:
            pass
        if self.seg_on or self.pen_prob:
            try:
                oid = result.get("order_id")
                meta = self._seg_meta.get(oid)
                info = self.last_fair.get(oid)
                if meta is not None and info is not None:
                    c, qi, pi = meta
                    f, s, cls = info
                    if result.get("traded") and result.get("status") == "filled":
                        self._pp_cnt[pi] = self._pp_cnt.get(pi, 0) + 1
                        self._pp_tot += 1
                    if self.seg_on:
                        if result.get("status") == "filled" and result.get("price") is not None and f > 0:
                            w = s * (float(result["price"]) - f) / f * 1e4
                            lst = self._seg_comp_obs.setdefault((cls, qi), [])
                            lst.append((w, not result.get("traded")))
                            if len(lst) > 3000:
                                del lst[:1000]
                            ll = self._seg_lim_obs.setdefault(c, [])
                            ll.append((w, np.inf))
                            if len(ll) > 2500:
                                del ll[:800]
                        elif result.get("status") == "expired" and oid in self.our_delta:
                            ll = self._seg_lim_obs.setdefault(c, [])
                            ll.append((-np.inf, self.our_delta[oid]))
                            if len(ll) > 2500:
                                del ll[:800]
            except Exception:
                pass
        return super().on_customer_result(result)

    def _gov_budget(self):
        return int(getattr(self, "max_breaches", self.gov_budget) or self.gov_budget)

    def _gov_floor(self, raw):
        """Lowest level recovery may reach. Nothing is locked in while the budget is mostly intact; with one breach
        left before the last one allowed, stay careful (level 2); at the budget, stay at the strictest level."""
        B = self._gov_budget()
        return 4 if raw >= B else (2 if raw >= B - 1 else 0)

    def _gov_pace_level(self, raw, t):
        """Budget pacing: project the session's breaches from the rate so far (blended with a prior of
        gov_prior_total breaches per session worth gov_prior_frac of the session, so one early breach does not swing it),
        and tighten when the projection approaches the budget. The projection falls by itself as breach-free time passes,
        so there is no separate recovery timer. Same floor as the aimd mode near the end of the budget."""
        B = self._gov_budget()
        N = max(int(getattr(self, "N", 400)), 1)
        lv = 0
        if raw >= self.gov_min_bc:
            prior_t = self.gov_prior_frac * N
            rate = (raw + self.gov_prior_total * self.gov_prior_frac) / (t + prior_t)
            proj = raw + rate * max(0, N - t)
            r = proj / B
            lv = min(sum(1 for th in self.gov_pace_at if r >= th), 1 + raw // 2)   # few breaches never mean "only reduce"
        return max(lv, self._gov_floor(raw))

    def _gov_level(self, raw, t):
        """Level set at the last breach, minus one per gov_quiet breach-free intervals since, never below the floor."""
        dec = max(0, (t - self._gl_t) // max(self.gov_quiet, 1))
        return max(self._gl_lv - dec, self._gov_floor(raw))

    def _gov_bc(self, portfolio, market):
        raw = int(breach_count(portfolio or {}))
        if self.gov_mode in ("pace", "pace_max"):
            t = int(market.get("interval_id") or 0)
            lv = self._gov_pace_level(raw, t)
            if lv != self._gl_lv:
                self._gl_lv = lv
                self.gov_log.append((t, raw, lv))
            eff = (0, self.gov_half, self.gov_shrink_at, self.gov_stop, self.gov_only_reduce)[lv]
            return max(eff, raw) if self.gov_mode == "pace_max" else eff
        if self.gov_mode != "aimd":
            return raw
        t = int(market.get("interval_id") or 0)
        B = self._gov_budget()
        at = self.gov_lv_at or (B - 3, B - 2, B - 1, B)            # raw breach count that sets level 1, 2, 3, 4
        if raw > self._gl_bc:                                       # new breach(es): jump to the level of the raw count
            base = sum(1 for th in at if raw >= th)
            self._gl_lv, self._gl_t, self._gl_bc = min(4, max(base, self._gov_level(raw, t))), t, raw
            self.gov_log.append((t, raw, self._gl_lv))
        lv = self._gov_level(raw, t)
        return (0, self.gov_half, self.gov_shrink_at, self.gov_stop, self.gov_only_reduce)[lv]

    def _grp_route(self, F, tgt, capL, capS, closing, add):
        for gi, gr in enumerate(self.groups):
            if gr.get("gross"):
                continue
            lim = min(gr["ses"] if closing else gr["int"], gr["mr"])
            Gv = float(sum(w * tgt[i] for i, w in gr["m"]))
            need = abs(Gv) - 0.95 * lim
            if need <= 0:
                continue
            best = None
            for i, w in gr["m"]:
                if w == 0 or self.k[i] >= 1e8 or not (F[i] > 0):
                    continue
                dirn = -1.0 if Gv * w > 0 else 1.0          # trade direction in product i that lowers |G|
                q = math.ceil(need / abs(w) - 1e-9)
                if q < 1:
                    continue
                cur = float(tgt[i])
                cap = capL[i] if dirn > 0 else capS[i]
                if cur * dirn >= 0:                         # opening / growing: only up to grp_open_frac of the cap
                    room = self.grp_open_frac * cap - abs(cur)
                else:                                       # reducing (may cross zero up to the open allowance)
                    room = abs(cur) + self.grp_open_frac * cap
                q = min(q, math.floor(max(0.0, room)))
                if q < 1:
                    continue
                ok = True
                for gj, w2 in self.p_groups[i]:             # do not push another group over its limit
                    if gj == gi:
                        continue
                    g2 = self.groups[gj]
                    l2 = 0.95 * min(g2["ses"] if closing else g2["int"], g2["mr"])
                    G2 = float(sum(ww * tgt[jj] for jj, ww in g2["m"]))
                    n2 = G2 + w2 * dirn * q
                    if abs(n2) > l2 and abs(n2) > abs(G2):
                        ok = False
                        break
                if not ok:
                    continue
                cost = F[i] * q * q / (2.0 * self.k[i]) + self.fee[i] / 1e4 * F[i] * q
                red = abs(w) * q                            # group units removed
                score = cost / red
                if best is None or score < best[0]:
                    best = (score, i, dirn * q)
            if best is not None and self.grp_gain is not None:
                # easy cases only: compare with what the original rule would do (the largest contributor) and route
                # elsewhere only if the cheaper member costs less than grp_gain x the original per group unit removed
                cand = [(abs(w * tgt[i]), i, w) for i, w in gr["m"] if w * tgt[i] * Gv > 0 and self.k[i] < 1e8 and F[i] > 0]
                if cand:
                    _, i0, w0 = max(cand)
                    q0 = min(math.ceil(need / abs(w0) - 1e-9), abs(tgt[i0]))
                    if q0 >= 1:
                        score0 = (F[i0] * q0 * q0 / (2.0 * self.k[i0]) + self.fee[i0] / 1e4 * F[i0] * q0) / (abs(w0) * q0)
                        if best[1] == i0 or best[0] >= self.grp_gain * score0:
                            continue                         # not clearly cheaper: let the original rule handle it
            if best is not None:
                add(best[1], best[2])
                self.grp_route_n += 1

# ======================================================================================================================
# v2 on top of R7_M8P_pend_caps.  Every addition has its own switch; all switches off == R7_M8P_pend_caps.
#  A  pts_on       rank-aware points bonus (replaces the fixed lam_count / lam_notional with a controller)
#  B  ev_on        announced price events: inventory-aware loss budget (quotes, signal trades, hedge-time trim)
#  C  fill_book    impact booked from fills with the exchange's observed price move + fill de-duplication (from r7_m9f2)
#     quote_floor  a held quote is re-sent once it falls below our current cost (from r7_m9f2)
# ======================================================================================================================
from collections import deque

_M8P_prev = Dealer


class Dealer(_M8P_prev):
    def __init__(self, **kw):
        g = kw.pop
        # ---- A. points. Bonus applies to non-informed / wrong-way flow only (a <= 0.005), as in the base quote.
        self.pts_on = bool(g("pts_on", True))
        self.pts_start, self.pts_win = int(g("pts_start", 20)), int(g("pts_win", 15))      # first interval; rate window
        self.pts_share = float(g("pts_share", 0.15))      # bonus cash spent may not exceed this share of positive PnL
        self.pts_step, self.pts_lo, self.pts_hi = float(g("pts_step", 1.15)), float(g("pts_lo", 0.5)), float(g("pts_hi", 8.0))
        self.pts_nstep, self.pts_nlo, self.pts_nhi = float(g("pts_nstep", 0.25)), float(g("pts_nlo", 0.0)), float(g("pts_nhi", 3.0))
        self.pts_reach = float(g("pts_reach", 0.35))      # a bonus can buy at most this share of extra flow on top of our rate
        self.pts_lead = float(g("pts_lead", 0.10))        # defend while the rival below could come within this share of us
        self.pts_threat = int(g("pts_threat", 30))        # look-ahead (intervals) for that check
        self.pts_n, self.pts_x, self.pts_me, self.pts_spend, self.pts_iv = {}, {}, None, 0.0, None
        self.pts_hist = deque(maxlen=self.pts_win + 1)
        self.pts_log = deque(maxlen=60)
        self.q_bonus, self.o_size, self.pnl_q = {}, {}, 0.0
        # ---- B. events (direction is a coin flip: the guard caps the worst case, it does not try to predict)
        self.ev_on = bool(g("ev_on", True))
        self.ev_lead = int(g("ev_lead", 1))               # start this many intervals before the window
        self.ev_z = float(g("ev_z", 2.0))                 # worst case = ev_z x announced mean |move|
        self.ev_budget = float(g("ev_budget", 2000.0))    # tolerated worst-case loss per event (cash) ...
        self.ev_budget_pnl = float(g("ev_budget_pnl", 0.10))   # ... or this share of PnL, whichever is larger
        self.ev_pen = float(g("ev_pen", 0.05))            # price of worst-case loss above the budget, as a share of it
        self.ev_hard = float(g("ev_hard", 2.0))           # no quote that adds exposure beyond ev_hard x budget
        self.ev_credit = float(g("ev_credit", 5.0))       # most we pay (bps) to take exposure-reducing flow
        self.ev_slice, self.ev_int_frac = float(g("ev_slice", 4.0)), float(g("ev_int_frac", 0.5))
        self._evq, self.ev_act, self.ev_iv, self.ev_trim_n = [], [], None, {}
        # ---- C. m9 ports
        self.quote_floor, self.fill_book = bool(g("quote_floor", True)), bool(g("fill_book", True))
        self.q_floor, self.fill_seen = {}, set()
        super().__init__(**kw)

    # ------------------------------------------------------------------ setup
    def _setup(self, market):
        super()._setup(market)
        pr = market["products"]
        self.ev_mult = [float(pr[p].get("multiplier") or 1.0) for p in self.P]
        self.ev_XM = self.X * np.array(self.ev_mult)[:, None]       # value change of product i per log move of independent b
        self.ev_XMl = self.ev_XM.tolist()
        self.ev_bi = {b: j for j, b in enumerate(self.ind)}

    def _quote(self, orders, market, portfolio):
        try:
            self.pnl_q = float((portfolio or {}).get("pnl", 0.0) or 0.0)
        except Exception:
            pass
        if self.pts_on:
            osz = self.o_size
            if len(osz) > 20000:
                osz.clear()
            for o in orders:
                osz[o["order_id"]] = float(o["quantity"])
        return super()._quote(orders, market, portfolio)

    # ------------------------------------------------------------------ A. rank-aware points
    def on_customer_result(self, result):
        if self.pts_on:
            try:
                w = result.get("winner")
                if w and result.get("status") == "filled":
                    oid = result.get("order_id")
                    q = result.get("quantity")
                    q = float(q) if q is not None else self.o_size.get(oid, 0.0)
                    px = float(result.get("price") or 0.0)
                    self.pts_n[w] = self.pts_n.get(w, 0) + 1
                    self.pts_x[w] = self.pts_x.get(w, 0.0) + q * px
                    if result.get("traded"):
                        self.pts_me = w
                        self.pts_spend += self.q_bonus.pop(oid, 0.0)
            except Exception:
                pass
        return super().on_customer_result(result)

    def _pts_mode(self, mv, mrate, vals, rates, R):
        """'up' (chase), 'hold' or 'down' for one ranking (orders or notional).
        Chase only the rival right above us, and only if closing the gap by the end needs no more than pts_reach extra
        flow on top of our own rate. Otherwise defend against the rival below, or wind the bonus down."""
        above = [(v, w) for w, v in vals.items() if v > mv]
        if above:
            v_t, w_t = min(above)
            need = (v_t - mv) / R + rates.get(w_t, 0.0) - mrate        # extra flow per interval to draw level by the end
            if need <= 0.0:
                return "hold"                                          # the current trend already catches him
            if mrate > 0.0 and need <= self.pts_reach * mrate:
                return "up"
        below = [(v, w) for w, v in vals.items() if v <= mv]
        if below:
            v_b, w_b = max(below)
            H = min(R, self.pts_threat)
            gap = (mv - v_b) + (mrate - rates.get(w_b, 0.0)) * H
            if gap < self.pts_lead * (mv + mrate * H):
                return "hold"                                          # the rival below is closing in: keep what we have
        return "down"

    def _pts_update(self, market, portfolio):
        t = market.get("interval_id")
        if t is None or self.pts_iv == t:
            return
        self.pts_iv = t
        if len(self.q_bonus) > 20000:
            self.q_bonus = {}
        self.pts_hist.append((t, dict(self.pts_n), dict(self.pts_x)))
        me = self.pts_me
        if me is None or t < self.pts_start or len(self.pts_hist) < 4:
            return
        t0, n0, x0 = self.pts_hist[0]
        dt = max(t - t0, 1)
        ok = self.pts_spend < self.pts_share * max(self.pnl_q, 0.0)
        R = max(1, self.N - t)
        modes = []
        for kind, cur, old in (("n", self.pts_n, n0), ("x", self.pts_x, x0)):
            mv = float(cur.get(me, 0.0))
            mrate = (mv - float(old.get(me, 0.0))) / dt
            vals = {w: float(v) for w, v in cur.items() if w != me}
            rates = {w: (v - float(old.get(w, 0.0))) / dt for w, v in vals.items()}
            mode = "down" if not ok else self._pts_mode(mv, mrate, vals, rates, R)
            modes.append(mode)
            if kind == "n":
                if mode == "up":
                    self.lam_count = min(self.pts_hi, self.lam_count * self.pts_step)
                elif mode == "down":
                    self.lam_count = max(self.pts_lo, self.lam_count / self.pts_step)
            else:
                if mode == "up":
                    self.lam_notional = min(self.pts_nhi, self.lam_notional + self.pts_nstep)
                elif mode == "down":
                    self.lam_notional = max(self.pts_nlo, self.lam_notional - self.pts_nstep)
        self.pts_log.append((t, modes[0], modes[1], round(self.lam_count, 3), round(self.lam_notional, 3), round(self.pts_spend, 1)))

    # ------------------------------------------------------------------ B. events
    def _ev_refresh(self, market):
        """Once per interval: announced events whose window [first - ev_lead, last] contains this interval."""
        t = market.get("interval_id")
        if t == self.ev_iv:
            return
        self.ev_iv = t
        self.ev_trim_n = {}
        act = []
        for e in market.get("events") or []:
            try:
                jb = self.ev_bi.get(e["product_id"])
                if jb is None:
                    continue
                lo, hi = int(e["first_interval"]) - self.ev_lead, int(e["last_interval"])
                m = float(e["mean_abs_pct"])
            except (KeyError, ValueError, TypeError):
                continue
            if t is not None and lo <= t <= hi and m > 0.0:
                act.append((jb, self.ev_z * m / 100.0))              # (independent, worst-case fractional move)
        self.ev_act = act

    def _ev_budget(self):
        return max(self.ev_budget, self.ev_budget_pnl * max(self._pnl, self.pnl_q, 0.0))

    def _ev_prep(self, market, F, Q):
        """Net cash exposure of the book to each active event's independent (formula products count through their legs,
        so offsetting longs and shorts net out): E_b = F_b x sum_i Q_i x weight(i, b)."""
        self._ev_refresh(market)
        self._evq = []
        if not self.ev_act:
            return
        B = self._ev_budget()
        for jb, rate in self.ev_act:
            Fb = float(F[self.ind_idx[jb]])
            if not (Fb > 0.0 and math.isfinite(Fb)):
                continue
            self._evq.append((jb, rate, float(self.ev_XM[:, jb] @ Q) * Fb, Fb, B))

    def _ev_cost(self, i, d, q, Fi):
        """bps to add to this RFQ's cost: ev_pen x the change in worst-case loss ABOVE the budget, per cash of notional.
        Flow that adds exposure is dearer, flow that reduces it is cheaper (capped at ev_credit). None = do not quote."""
        c = 0.0
        row = self.ev_XMl[i]
        for jb, rate, E, Fb, B in self._evq:
            x = row[jb]
            if x == 0.0:
                continue
            En = E + d * x * Fb
            Lo, Ln = rate * abs(E), rate * abs(En)
            if self.ev_hard > 0.0 and Ln > Lo and Ln > self.ev_hard * B:
                return None
            c += 1e4 * self.ev_pen * ((Ln - B if Ln > B else 0.0) - (Lo - B if Lo > B else 0.0)) / (Fi * q * self.ev_mult[i])
        return c if c > -self.ev_credit else -self.ev_credit

    def _ev_blocks(self, i, signed, tgt, F):
        """True if this signal trade would add exposure to an event whose worst-case loss is already above the budget."""
        if not self.ev_act:
            return False
        B = self._ev_budget()
        row = self.ev_XMl[i]
        for jb, rate in self.ev_act:
            x = row[jb]
            if x == 0.0:
                continue
            Fb = float(F[self.ind_idx[jb]])
            if not (Fb > 0.0 and math.isfinite(Fb)):
                continue
            E = float(self.ev_XM[:, jb] @ tgt) * Fb
            En = E + signed * x * Fb
            if abs(En) > abs(E) and rate * abs(En) > B:
                return True
        return False

    def _ev_trim(self, market, F, tgt, capL, capS, add, slice_ok):
        """Worst-case event loss above the budget: sell down the excess through the independent itself (deep, cheap, and its
        own weight is exactly 1), a few lots per call so the walk stays small and the move is spread over the lead-in."""
        self._ev_refresh(market)
        if not self.ev_act:
            return
        B = self._ev_budget()
        for jb, rate in self.ev_act:
            Fb = float(F[self.ind_idx[jb]])
            b = int(self.ind_idx[jb])
            if not (Fb > 0.0 and math.isfinite(Fb)) or self.k[b] >= 1e8:
                continue
            E = float(self.ev_XM[:, jb] @ tgt) * Fb
            if rate * abs(E) <= B:
                continue
            need = math.floor((abs(E) - B / rate) / (self.ev_mult[b] * Fb))
            sl, ok = slice_ok(b)
            if need < 1 or not ok:
                continue
            side = -1.0 if E > 0 else 1.0
            done = self.ev_trim_n.get(jb, 0.0)
            q = min(need, self.ev_slice * sl, self.ev_int_frac * min(self.int_long[b], self.int_short[b]) - done)
            room = (capL[b] - tgt[b]) if side > 0 else (capS[b] + tgt[b])
            q = min(q, math.floor(max(0.0, room)))
            if q >= 1:
                before = float(tgt[b])
                add(b, side * q)
                self.ev_trim_n[jb] = done + abs(float(tgt[b]) - before)

    # ------------------------------------------------------------------ C. impact from fills
    def _own_move(self, i, signed):
        if self.fill_book:
            return                      # booked in _book_impact when the fill arrives
        return super()._own_move(i, signed)

    def _book_impact(self, i, signed, fill):
        expected = signed / self.k[i]
        move = expected
        before, after = fill.get("price_before"), fill.get("price_after")
        if before and after and before > 0 and after > 0:       # impact can be damped / capped: trust the observed move
            observed = math.log(after / before)
            err = self.tick[i] / min(before, after)
            if abs(observed) + err < abs(expected):
                move = math.copysign(max(0.0, abs(observed)), expected)
        self.imp[i] += move
        pv = fill.get("price_version")
        if self.prev_pv is None or pv is None or self.prev_pv <= pv:
            self.own_dimp[i] = self.own_dimp.get(i, 0.0) + move
        elif self.prev_pv == pv + 1 and fill.get("interval_id") == self.cur_interval:
            self.oth[i] -= move         # the price update beat our fill callback: it was counted as rival impact, undo that

# v3 defaults: every v2 switch OFF (the final bot's behaviour); variants switch them on.
_V3_DEFAULTS = {"pts_on": False, "ev_on": False, "quote_floor": False, "fill_book": False}
_V3_cls = Dealer


class Dealer(_V3_cls):
    def __init__(self, **kw):
        super().__init__(**{**_V3_DEFAULTS, **kw})


# frozen v6 settings for r8_agroXL_volume_hybrid_gov78
_V6 = {'kappa_init': 1.0, 'kappa_hi': 1.3, 'kappa_prior': 40.0, 'pts_on': True, 'lam_notional': 4.5, 'pts_nlo': 4.5, 'pts_nhi': 11.0, 'pts_nstep': 0.5, 'lam_count': 2.2, 'pts_lo': 2.2, 'pts_hi': 11.0, 'pts_share': 0.7, 'mr_hard': 0.9, 'mr_guard': 0.9, 'clip_robust': True, 'fill_book': True, 'learn_x': False, 'pts_reach': 3.5, 'hedge_lim_bps': 8.0, 'dumb_bps': 11.0, 'dumb_ww': 2.2, 'dumb_big': 0.5, 'inf_bps': 4.0, 'aggr_on': True, 'aggr_target': 0.15, 'aggr_step': 1.12, 'aggr_lo': 0.5, 'aggr_hi': 6.0, 'aggr_cap': 34.0, 'aggr_dd': 4000.0, 'aggr_tgt_dyn': True, 'aggr_tgt_step': 1.04, 'aggr_tgt_max': 2.0, 'aggr_tgt_pnl': 3000.0, 'aggr_tgt_ext': 3.0, 'aggr_tgt_pace': 0.6, 'seg_on': True, 'gov_half': 7, 'gov_shrink_at': 8, 'gov_stop': 8, 'gov_cap_at': 8, 'gov_only_reduce': 99, 'aggr_bc': (6, 7, 8), 'gov_safe_at': 8, 'gov_safe_shrink': 0.9}
_V6_cls = Dealer


class Dealer(_V6_cls):
    def __init__(self, **kw):
        super().__init__(**{**_V6, **kw})
