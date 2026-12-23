"""RIVAL 7 - UNDERCUTTER (adaptive price-war bot).  File: undercutter_round6.py

State: one target edge e[(customer, size bucket)] in bps over our own fair estimate.
 * WE LOSE, someone else won at price wp  -> rival edge w = edge(wp) -> e moves toward (w - undercut_bps)
   with step lr_loss (jumps to just below the winner, smoothed because our fair estimate is noisy).
 * WE WIN                                  -> e += probe_bps (test whether we were paying too much).
 * EXPIRED (nobody inside the customer's hidden limit) -> e -= expire_bps (the limit is tighter than e).
 * Quote edge = max(floor, e) + inventory skew, floor = fee + cost_share*hedge impact + floor_margin_bps, so
   it will not chase a rival below break-even.  Initial e = start_edge_bps.
Identity-blind by default (use_identity=True: +informed_extra_bps on informed, -wrong_give_bps on wrong-way).
Reads the winning price from the result under any of: winning_price, price, fill_price, winner_price,
clearing_price, avg_price, and 'traded' for "we won".  Inventory: cap_frac of the interval limit, hedged
back inside hold_frac in slices <= max_slice_bps.  Knobs: --params '{"undercut_bps": 0.3}'.
"""
import math

try:
    from rfq.sdk import breach_count, risk_groups, round_lot, round_quote
except Exception:  # local smoke tests only
    def breach_count(portfolio): return portfolio.get("breaches", 0)
    def risk_groups(market): return market.get("groups", [])
    def round_lot(q, lot=1): return int(q // lot) * lot
    def round_quote(p, tick, side):
        n = p / tick
        return (math.ceil(n - 1e-9) if side == "BUY" else math.floor(n + 1e-9)) * tick

W = {"A051":{"A047":1.5,"A035":0.25},"A052":{"A041":1.5,"A028":0.5,"A050":2.0,"A049":2.0},"A053":{"A049":1.0,"A047":3.25,"A035":0.5},"A054":{"A047":1.5,"A035":0.25,"A050":2.0,"A019":1.5,"A037":2.0,"A023":0.5},"A055":{"A043":1.5,"A045":0.25,"A047":0.75,"A035":0.125,"A050":1.0,"A019":0.75,"A037":1.0,"A023":0.25,"A044":0.25},"A056":{"A034":3.0},"A057":{"A013":0.5,"A043":0.75,"A045":0.125,"A047":0.375,"A035":0.0625,"A050":0.5,"A019":0.375,"A037":0.5,"A023":0.125,"A044":0.125,"A038":1.0},"A058":{"A036":1.0,"A029":2.0,"A027":1.5},"A059":{"A049":1.5,"A031":0.25},"A060":{"A040":2.0,"A036":1.5,"A047":1.5,"A012":1.5,"A033":2.0},"A061":{"A013":1.0,"A025":0.5,"A041":1.0,"A001":2.0,"A036":2.0},"A062":{"A049":3.0,"A031":0.5,"A011":1.5,"A044":2.0},"A063":{"A014":0.5,"A025":0.5,"A021":1.5,"A041":2.25,"A028":0.75,"A050":3.0,"A049":3.0},"A064":{"A005":1.5},"A065":{"A014":1.5,"A025":1.5,"A021":4.5,"A041":6.75,"A028":2.25,"A050":9.0,"A049":9.0},"A066":{"A049":2.0,"A031":0.25,"A011":1.75,"A044":1.0,"A019":0.25,"A042":1.5,"A047":1.625,"A035":0.25},"A067":{"A011":0.5},"A068":{"A048":1.5,"A039":1.0},"A069":{"A004":1.5,"A019":0.5,"A011":0.75,"A040":0.5},"A070":{"A042":0.25,"A012":0.875,"A025":0.25,"A040":0.5,"A036":0.375,"A047":0.375,"A033":0.5,"A027":1.5},"A071":{"A003":2.0,"A041":0.5,"A042":1.5,"A047":2.25,"A035":0.375,"A050":3.0,"A019":2.25,"A037":3.0,"A023":0.75},"A072":{"A017":2.0,"A015":0.25},"A073":{"A045":1.0,"A018":0.25,"A038":0.25,"A015":1.5,"A030":0.5},"A074":{"A004":2.0},"A075":{"A037":3.0},"A076":{"A050":0.5,"A039":1.5,"A033":0.5},"A077":{"A023":2.0,"A032":1.5,"A005":0.5,"A036":0.25},"A078":{"A039":1.5},"A079":{"A039":2.25,"A013":2.0},"A080":{"A048":2.0,"A029":0.25,"A024":2.0,"A026":0.25},"A081":{"A046":1.5,"A048":1.5,"A007":1.5,"A003":2.0},"A082":{"A023":1.5},"A083":{"A008":1.0,"A005":3.0,"A039":2.0,"A050":1.0,"A012":0.25},"A084":{"A042":0.0625,"A012":0.21875,"A025":0.0625,"A040":0.125,"A036":0.09375,"A047":0.09375,"A033":0.125,"A027":0.375,"A001":0.25,"A010":0.5,"A038":1.5},"A085":{"A039":4.5,"A013":4.25,"A023":2.0625,"A043":0.375,"A045":0.0625,"A047":0.1875,"A035":0.03125,"A050":0.25,"A019":0.1875,"A037":0.25,"A044":0.0625,"A038":0.5},"A086":{"A041":2.0,"A011":2.1875,"A005":0.25,"A004":0.375,"A019":0.125,"A040":0.125},"A087":{"A045":0.5},"A088":{"A038":0.5},"A089":{"A005":0.75},"A090":{"A024":2.0},"A091":{"A001":2.0,"A049":1.0,"A018":2.0,"A044":0.25,"A031":0.5},"A092":{"A006":1.5},"A093":{"A004":4.0,"A005":1.5,"A033":1.5,"A013":1.0,"A043":1.5,"A045":0.25,"A047":0.75,"A035":0.125,"A050":1.0,"A019":0.75,"A037":1.0,"A023":0.25,"A044":0.25,"A038":2.0},"A094":{"A027":1.5,"A037":0.25},"A095":{"A024":0.5,"A035":0.5,"A011":0.5,"A028":2.0,"A031":2.0},"A096":{"A040":1.5},"A097":{"A038":0.25,"A002":1.0,"A016":1.0},"A098":{"A046":2.0,"A044":1.0},"A099":{"A023":0.5},"A100":{"A002":0.5},"A101":{"A046":1.5},"A102":{"A007":1.5},"A103":{"A014":0.5,"A019":0.5},"A104":{"A028":1.5,"A011":0.25,"A048":1.0,"A002":2.0},"A105":{"A001":1.5},"A106":{"A006":2.0},"A107":{"A049":6.0,"A031":1.0,"A011":3.0,"A044":4.0,"A008":0.5},"A108":{"A003":1.0,"A041":0.25,"A042":0.75,"A047":1.125,"A035":0.1875,"A050":1.5,"A019":1.125,"A037":1.5,"A023":0.375},"A109":{"A037":0.5},"A110":{"A011":0.5,"A045":1.0,"A035":0.25,"A038":2.0,"A034":0.25},"A111":{"A024":3.0},"A112":{"A013":0.5,"A025":0.25,"A041":0.5,"A001":1.0,"A036":1.0},"A113":{"A038":0.625,"A043":0.5,"A002":0.5,"A016":0.5,"A039":2.0},"A114":{"A028":2.0},"A115":{"A032":2.0,"A002":1.5},"A116":{"A039":2.0,"A026":1.5,"A040":0.375,"A033":1.5,"A028":2.0},"A117":{"A021":2.0,"A025":1.0,"A022":1.5,"A004":0.75,"A019":0.25,"A011":0.375,"A040":0.25,"A029":0.25},"A118":{"A028":0.5,"A025":1.5},"A119":{"A039":0.5,"A043":0.25,"A009":0.5,"A026":2.0},"A120":{"A014":0.25,"A013":1.5,"A022":2.0,"A007":1.0,"A018":0.25},"A121":{"A027":3.0},"A122":{"A022":1.5,"A032":4.0,"A002":3.0,"A013":1.0},"A123":{"A040":4.0,"A036":3.0,"A047":3.0,"A012":3.25,"A033":4.0,"A034":0.25,"A046":4.0,"A044":2.0},"A124":{"A008":0.5,"A042":0.5},"A125":{"A038":1.5},"A126":{"A030":1.0,"A031":1.5,"A044":2.0},"A127":{"A035":1.0,"A029":0.5},"A128":{"A020":0.25,"A042":0.5},"A129":{"A028":0.5,"A003":1.0,"A026":2.0},"A130":{"A039":2.25,"A027":1.5},"A131":{"A041":0.5,"A013":0.25,"A004":1.0,"A037":1.0,"A005":0.375},"A132":{"A034":2.0},"A133":{"A013":0.25,"A002":1.5},"A134":{"A026":3.0},"A135":{"A036":0.5,"A027":1.0,"A049":1.0,"A046":2.0},"A136":{"A020":0.375,"A042":0.75},"A137":{"A011":1.0,"A045":2.0,"A035":0.5,"A038":4.0,"A034":0.5},"A138":{"A006":0.25,"A018":1.5,"A027":1.5,"A037":0.25},"A139":{"A036":2.0},"A140":{"A047":2.0,"A017":0.25,"A005":2.0,"A030":1.5,"A033":1.5},"A141":{"A007":2.0},"A142":{"A028":0.25,"A003":0.5,"A026":1.0},"A143":{"A032":1.5,"A037":0.125,"A050":2.0,"A027":1.0},"A144":{"A024":0.125,"A035":0.125,"A011":0.125,"A028":0.5,"A031":0.5,"A029":1.0},"A145":{"A014":1.0,"A037":0.5,"A026":0.75,"A029":0.5,"A044":0.25},"A146":{"A024":1.5,"A035":1.5,"A011":1.5,"A028":6.0,"A031":6.0},"A147":{"A011":1.5,"A038":0.5,"A009":0.25},"A148":{"A022":0.25,"A007":2.25,"A004":0.5},"A149":{"A025":1.5},"A150":{"A002":0.25,"A013":0.5,"A048":0.375,"A039":0.25,"A032":2.0},"A151":{"A046":0.75,"A048":0.75,"A007":0.75,"A003":1.0,"A022":3.0,"A032":8.0,"A002":6.0,"A013":2.0,"A017":1.5,"A006":1.5,"A015":0.25},"A152":{"A012":1.0,"A028":0.75,"A003":1.5,"A026":3.0,"A046":0.25,"A014":2.0},"A153":{"A005":2.0},"A154":{"A038":0.625,"A043":0.5,"A002":0.5,"A016":0.5,"A039":2.0,"A023":1.5,"A033":0.5,"A001":0.5},"A155":{"A037":0.125,"A029":1.0},"A156":{"A022":0.25,"A039":0.5,"A043":0.25,"A009":0.5,"A026":2.0,"A032":0.75,"A037":0.0625,"A050":1.0,"A027":0.5,"A019":1.5},"A157":{"A019":1.5,"A032":1.5,"A012":0.25,"A040":0.25},"A158":{"A016":1.5},"A159":{"A043":2.0},"A160":{"A005":2.25},"A161":{"A028":0.5,"A009":1.0,"A032":3.0,"A037":0.25,"A050":4.0,"A027":2.0,"A039":1.5,"A044":1.0},"A162":{"A044":1.5},"A163":{"A023":1.5,"A002":1.5},"A164":{"A045":2.0},"A165":{"A034":2.0,"A007":1.5,"A046":1.0},"A166":{"A049":0.5,"A027":2.0,"A019":1.0,"A034":1.5},"A167":{"A022":0.375,"A007":6.375,"A004":0.75,"A045":2.0,"A019":0.5},"A168":{"A047":0.5,"A034":0.25,"A012":0.25,"A028":0.1875,"A003":0.875,"A026":0.75,"A046":0.0625,"A014":0.5,"A041":1.0},"A169":{"A050":1.5,"A043":2.0,"A041":0.5,"A011":0.546875,"A005":0.0625,"A004":0.09375,"A019":0.03125,"A040":0.03125,"A031":1.5},"A170":{"A040":3.0},"A171":{"A007":0.25,"A020":1.0,"A016":1.5,"A008":1.0,"A012":0.25},"A172":{"A018":0.25,"A042":0.25,"A040":0.25,"A011":0.125,"A029":2.0},"A173":{"A002":0.25,"A032":2.0,"A018":2.0,"A027":2.0,"A043":2.0},"A174":{"A011":3.0},"A175":{"A007":3.0},"A176":{"A049":1.5,"A031":0.25,"A011":0.75,"A044":1.0,"A008":0.625,"A014":0.75,"A019":0.75,"A037":1.0,"A045":1.0},"A177":{"A026":2.0,"A037":0.0625,"A029":0.5,"A004":0.375,"A019":0.125,"A011":0.1875,"A040":0.125,"A006":0.25},"A178":{"A019":1.0,"A048":0.5},"A179":{"A046":1.5,"A041":1.5,"A009":1.0},"A180":{"A009":1.0,"A041":0.125,"A013":0.0625,"A004":0.25,"A037":0.25,"A005":0.09375,"A003":1.0,"A027":0.5,"A042":0.5},"A181":{"A036":0.25,"A015":0.5,"A040":2.0},"A182":{"A041":2.0,"A002":0.25,"A044":1.0},"A183":{"A032":4.0,"A002":3.0},"A184":{"A041":0.375,"A028":0.125,"A050":0.5,"A049":0.5,"A038":0.25,"A020":0.5,"A016":0.25,"A029":0.25},"A185":{"A034":2.0},"A186":{"A002":0.5},"A187":{"A049":1.5,"A047":4.875,"A035":0.75,"A029":1.5},"A188":{"A002":1.5,"A017":1.5},"A189":{"A018":1.5},"A190":{"A002":0.25,"A045":0.5},"A191":{"A046":0.25,"A014":1.0,"A025":1.0,"A021":3.0,"A041":4.5,"A028":1.5,"A050":6.0,"A049":6.0},"A192":{"A004":1.0,"A039":0.5,"A017":2.0,"A028":0.5},"A193":{"A022":0.5,"A028":1.5},"A194":{"A018":0.5,"A044":1.0},"A195":{"A039":0.5,"A021":2.0,"A041":1.0,"A022":1.0,"A014":0.5},"A196":{"A046":3.0,"A044":1.5,"A036":0.5,"A023":0.25,"A012":0.25},"A197":{"A045":1.5,"A002":0.25,"A016":1.5,"A039":2.0},"A198":{"A024":3.0},"A199":{"A038":2.0,"A018":2.0,"A045":2.0},"A200":{"A040":2.0,"A013":0.25,"A025":0.125,"A041":0.25,"A001":0.5,"A036":0.5,"A007":0.5,"A048":3.0,"A029":0.375,"A024":3.0,"A026":0.375,"A043":0.25},"A201":{"A038":1.0,"A045":1.0,"A029":0.5},"A202":{"A046":1.0,"A045":0.25,"A031":1.5},"A203":{"A023":0.25,"A006":1.0},"A204":{"A030":1.5,"A021":1.0},"A205":{"A022":0.5,"A020":2.0},"A206":{"A016":0.25,"A018":2.0,"A023":1.0},"A207":{"A047":1.0,"A034":3.0,"A007":2.25,"A046":1.5,"A015":0.25,"A009":1.0,"A041":0.125,"A013":0.0625,"A004":0.25,"A037":0.25,"A005":0.09375,"A003":1.0,"A027":0.5,"A042":0.5,"A030":2.0},"A208":{"A050":3.0,"A043":4.0,"A041":1.0,"A011":1.09375,"A005":0.125,"A004":0.1875,"A019":0.0625,"A040":0.0625,"A031":3.0},"A209":{"A023":0.375,"A002":0.375,"A012":1.0,"A006":0.25,"A022":1.5},"A210":{"A036":0.25,"A020":0.25},"A211":{"A028":1.0,"A031":1.0,"A046":0.25,"A030":0.25,"A032":3.0,"A002":2.25},"A212":{"A037":0.5,"A030":2.0,"A005":2.25},"A213":{"A040":2.0},"A214":{"A045":1.0,"A025":0.5,"A033":0.25,"A011":0.5},"A215":{"A034":0.25,"A041":1.5},"A216":{"A003":1.5,"A037":0.25,"A036":2.0,"A035":0.5,"A015":2.0},"A217":{"A004":1.0},"A218":{"A040":0.5},"A219":{"A027":0.5},"A220":{"A035":1.5},"A221":{"A028":0.125,"A003":0.25,"A026":0.5,"A033":1.0,"A004":1.5},"A222":{"A018":0.75,"A001":0.5,"A005":1.5},"A223":{"A026":1.0,"A037":0.03125,"A029":1.25,"A004":0.1875,"A019":0.0625,"A011":0.09375,"A040":0.0625,"A006":0.125},"A224":{"A036":0.5,"A017":0.5,"A025":1.5,"A002":2.0},"A225":{"A048":2.0,"A017":1.5,"A003":0.5,"A002":2.0},"A226":{"A041":0.5,"A031":0.5,"A045":1.0,"A004":0.5},"A227":{"A040":1.0,"A022":1.5,"A031":1.0},"A228":{"A005":0.375,"A009":2.0,"A047":1.0,"A049":0.25},"A229":{"A008":1.0,"A016":0.25},"A230":{"A038":1.0,"A008":1.0,"A016":0.25,"A010":1.5,"A013":0.5,"A046":3.0,"A041":3.0,"A009":2.0},"A231":{"A004":0.25,"A009":0.25,"A036":0.25,"A028":4.0,"A039":1.5},"A232":{"A046":2.0,"A049":1.0,"A035":1.0,"A037":0.25,"A030":1.0,"A005":1.125,"A008":1.0},"A233":{"A024":4.5,"A035":4.5,"A011":4.5,"A028":18.0,"A031":18.0},"A234":{"A015":1.5},"A235":{"A017":0.5,"A008":1.5,"A031":0.5,"A034":2.0},"A236":{"A009":2.0,"A040":0.5},"A237":{"A039":0.5625,"A013":0.5,"A034":3.0,"A037":1.5,"A024":0.5,"A018":0.25},"A238":{"A020":0.25,"A032":1.0,"A011":2.0,"A041":0.25,"A026":0.25},"A239":{"A047":3.0,"A035":0.5,"A022":0.5},"A240":{"A039":1.5},"A241":{"A041":1.0,"A012":2.0,"A028":1.5},"A242":{"A039":9.0,"A013":8.5,"A023":4.125,"A043":0.75,"A045":0.125,"A047":0.375,"A035":0.0625,"A050":0.5,"A019":0.375,"A037":0.5,"A044":0.125,"A038":1.0},"A243":{"A039":0.28125,"A013":0.25,"A034":1.5,"A037":0.75,"A024":0.25,"A018":0.125,"A038":0.25,"A049":0.25,"A044":0.25},"A244":{"A022":0.75,"A028":2.25},"A245":{"A050":1.0,"A045":2.0},"A246":{"A007":3.0},"A247":{"A041":0.5},"A248":{"A031":2.0},"A249":{"A001":1.5},"A250":{"A040":2.0,"A034":0.25,"A041":0.25,"A016":1.0},"A251":{"A035":0.25,"A007":0.5},"A252":{"A049":3.0,"A031":0.5,"A011":1.5,"A044":2.0,"A048":2.0},"A253":{"A019":2.0,"A048":1.0},"A254":{"A038":1.0,"A050":5.0,"A014":1.125,"A025":0.75,"A021":2.25,"A041":3.375,"A028":1.125,"A049":4.5,"A013":2.25,"A022":3.0,"A007":1.5,"A018":0.375,"A023":0.75},"A255":{"A009":1.0,"A016":2.0,"A013":0.5,"A043":0.75,"A045":0.125,"A047":0.375,"A035":0.0625,"A050":0.5,"A019":0.375,"A037":0.5,"A023":0.125,"A044":0.125,"A038":1.0},"A256":{"A030":1.5,"A032":0.375,"A037":0.03125,"A050":0.5,"A027":1.25,"A033":1.5},"A257":{"A035":2.0,"A029":1.0,"A048":4.0,"A017":3.0,"A003":1.0,"A002":4.0,"A011":1.0},"A258":{"A040":0.5},"A259":{"A045":0.5,"A018":0.0625,"A038":0.0625,"A015":0.375,"A030":0.125},"A260":{"A002":0.125,"A050":0.5,"A039":1.5,"A033":0.5,"A037":0.25,"A001":1.0,"A012":1.5},"A261":{"A046":6.0,"A038":1.5,"A008":1.5,"A016":0.375,"A010":2.25,"A013":0.75,"A041":4.5,"A009":3.0,"A020":0.25},"A262":{"A013":1.5,"A039":0.5,"A010":0.5,"A038":0.25,"A043":0.25},"A263":{"A016":0.5,"A034":1.0},"A264":{"A004":2.0,"A024":0.0625,"A035":0.0625,"A011":0.3125,"A028":0.25,"A031":0.25,"A029":0.5,"A040":1.5,"A032":1.5},"A265":{"A031":1.5,"A022":2.0},"A266":{"A038":1.5,"A045":1.5,"A029":0.75,"A014":1.5},"A267":{"A033":1.5},"A268":{"A046":0.25,"A043":0.5},"A269":{"A024":0.25,"A035":0.25,"A011":0.25,"A028":1.0,"A031":1.0,"A037":0.25,"A020":1.5,"A001":1.5},"A270":{"A017":2.0},"A271":{"A014":0.5,"A019":1.25,"A009":2.0,"A016":4.0,"A013":1.0,"A043":1.5,"A045":0.25,"A047":0.75,"A035":0.125,"A050":1.0,"A037":1.0,"A023":0.25,"A044":0.25,"A038":2.0},"A272":{"A047":2.0},"A273":{"A048":0.25,"A027":0.25,"A042":0.5,"A022":2.0,"A034":2.0},"A274":{"A005":0.25,"A048":1.5,"A004":1.5,"A030":5.0,"A021":2.0},"A275":{"A019":0.5},"A276":{"A043":2.0,"A022":1.25,"A007":12.75,"A004":1.5,"A045":4.0,"A019":1.0,"A030":1.0,"A039":0.25,"A021":1.0,"A041":0.5,"A014":0.25,"A036":0.5},"A277":{"A002":0.375,"A013":0.75,"A048":0.5625,"A039":0.375,"A032":3.0,"A006":1.0},"A278":{"A028":1.5,"A039":1.0,"A016":0.25,"A027":1.5},"A279":{"A047":0.5,"A017":0.0625,"A005":0.5,"A030":0.375,"A033":0.375,"A036":1.5,"A020":0.375,"A032":1.5,"A011":3.0,"A041":0.375,"A026":0.375},"A280":{"A026":1.5,"A018":0.25,"A044":0.5},"A281":{"A031":0.5,"A011":1.0},"A282":{"A009":2.0},"A283":{"A042":0.53125,"A012":0.109375,"A025":0.03125,"A040":0.0625,"A036":0.046875,"A047":0.046875,"A033":0.0625,"A027":0.1875,"A001":0.125,"A010":0.25,"A038":0.75,"A039":0.125,"A043":0.0625,"A009":0.125,"A026":0.5},"A284":{"A014":1.0,"A047":0.25,"A043":1.5,"A016":0.25,"A018":2.0,"A023":1.0,"A024":0.25},"A285":{"A025":3.0},"A286":{"A018":2.25,"A001":1.5,"A005":4.5},"A287":{"A043":0.375,"A045":0.0625,"A047":0.1875,"A035":0.03125,"A050":0.25,"A019":0.1875,"A037":0.25,"A023":0.0625,"A044":0.0625,"A008":1.5,"A020":0.375,"A042":0.75,"A030":1.5,"A001":0.5},"A288":{"A027":0.25,"A040":2.0,"A002":1.0,"A030":2.0},"A289":{"A014":0.25,"A030":1.0},"A290":{"A034":1.0,"A036":1.5},"A291":{"A038":0.5},"A292":{"A023":0.5,"A039":1.5,"A012":1.5,"A036":0.5,"A042":2.0},"A293":{"A031":0.25,"A036":2.0,"A046":1.0,"A044":0.5},"A294":{"A007":0.25,"A037":6.0,"A043":1.0,"A017":1.5},"A295":{"A041":1.0,"A014":0.5,"A038":1.0},"A296":{"A019":0.25,"A032":1.0,"A015":2.0},"A297":{"A041":2.0,"A002":0.25,"A044":1.0,"A017":1.0},"A298":{"A003":1.0,"A049":1.5},"A299":{"A018":0.25,"A005":0.5,"A010":0.25,"A014":0.25,"A050":1.5},"A300":{"A008":1.0,"A015":1.0,"A037":0.5,"A017":0.25,"A010":1.0}}
INFORMED = ("UU9Y", "FR3J", "CJ2K")
WRONG = ("TN8B", "TJ3G", "CE3M")
PRICE_KEYS = ("winning_price", "price", "fill_price", "winner_price", "clearing_price", "avg_price")


class Dealer:
    def __init__(self, start_edge_bps=8.0, undercut_bps=0.2, probe_bps=0.15, expire_bps=1.0, lr_loss=0.5,
                 fee_bps=2.0, cost_share=0.5, floor_margin_bps=0.3, max_edge_bps=25.0, min_edge_bps=-6.0,
                 skew_bps=3.0, use_identity=False, informed_extra_bps=6.0, wrong_give_bps=3.0, cap_frac=0.8,
                 hold_frac=0.25, close_frac=0.3, max_slice_bps=10.0, formula_weight=0.7, risk_frac=0.9,
                 impact_cap=0.01, max_breach_soft=8):
        self.start_edge_bps = start_edge_bps
        self.undercut_bps = undercut_bps
        self.probe_bps = probe_bps
        self.expire_bps = expire_bps
        self.lr_loss = lr_loss
        self.fee_bps = fee_bps
        self.cost_share = cost_share
        self.floor_margin_bps = floor_margin_bps
        self.max_edge_bps = max_edge_bps
        self.min_edge_bps = min_edge_bps
        self.skew_bps = skew_bps
        self.use_identity = use_identity
        self.informed_extra_bps = informed_extra_bps
        self.wrong_give_bps = wrong_give_bps
        self.cap_frac = cap_frac
        self.hold_frac = hold_frac
        self.close_frac = close_frac
        self.max_slice_bps = max_slice_bps
        self.formula_weight = formula_weight
        self.risk_frac = risk_frac
        self.impact_cap = impact_cap
        self.max_breach_soft = max_breach_soft
        self.own = {}
        self.e = {}                           # (cid, bucket) -> target edge bps
        self.sent = {}                        # order_id -> (interval, key, side, fair0)
        self.interval = 0
        self.gmap = None
        self.glist = []
        self.wins = self.losses = self.expired = self.unparsed = 0

    # ---- helpers -------------------------------------------------------------------------
    @staticmethod
    def _now(market):
        for key in ("time_s", "time"):
            if market.get(key) is not None:
                return float(market[key])
        return float(market.get("interval_id", 0)) * 5.0

    @staticmethod
    def _bucket(q):
        return 0 if q <= 2 else (1 if q <= 4 else 2)

    def _own_imp(self, pid, now, market):
        hist = self.own.get(pid)
        if not hist:
            return 0.0
        p = market["products"][pid]
        k = float(p.get("liquidity") or 5000.0)
        h = float(p.get("impact_half_life") or 12.0)
        x, keep = 0.0, []
        for t, s in hist:
            age = now - t
            if age < 8 * h:
                keep.append((t, s))
                x += s / k * 0.5 ** (age / h)
        self.own[pid] = keep
        return max(-self.impact_cap, min(self.impact_cap, x))

    def _fair(self, pid, market, now, memo):
        if pid in memo:
            return memo[pid]
        prices = market["prices"]
        own = prices[pid] / math.exp(self._own_imp(pid, now, market))
        w = W.get(pid)
        if w and self.formula_weight > 0:
            imp = sum(c * prices[b] / math.exp(self._own_imp(b, now, market)) for b, c in w.items())
            own = (1 - self.formula_weight) * own + self.formula_weight * imp
        memo[pid] = own
        return own

    def _groups(self, market):
        if self.gmap is None:
            self.gmap, self.glist = {}, []
            for gi, g in enumerate(risk_groups(market) or []):
                self.glist.append(g)
                for p, w in g["weights"].items():
                    self.gmap.setdefault(p, []).append((gi, float(w)))
        return self.gmap

    @staticmethod
    def _intv(p):
        return float(min(p.get("interval_max_long") or 1e9, p.get("interval_max_short") or 1e9))

    @staticmethod
    def _sess(p):
        return float(min(p.get("max_long") or 1e9, p.get("max_short") or 1e9))

    # ---- quoting -------------------------------------------------------------------------
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def _quote(self, orders, market, portfolio):
        now = self._now(market)
        self.interval = int(market.get("interval_id", self.interval))
        pos = portfolio["positions"]
        gmap = self._groups(market)
        prods = market["products"]
        memo = {}
        safe = breach_count(portfolio) >= self.max_breach_soft
        hi, lo = dict(pos), dict(pos)
        ghi, glo = {}, {}
        for gi, g in enumerate(self.glist):
            ghi[gi] = glo[gi] = sum(w * pos.get(p, 0.0) for p, w in g["weights"].items())
        out = {}
        for o in orders:
            oid, pid, cid, q = o["order_id"], o["product_id"], o["customer_id"], o["quantity"]
            out[oid] = None
            if pid not in prods:
                continue
            p = prods[pid]
            signed = -q if o["side"] == "BUY" else q
            cur = pos.get(pid, 0.0)
            reduces = abs(cur + signed) < abs(cur)
            lim = self._intv(p)
            net_after = (hi if signed > 0 else lo).get(pid, 0.0) + signed
            if abs(net_after) > self.cap_frac * lim and not reduces:
                continue
            if safe and not reduces:
                continue
            cap = p.get("max_risk")
            if cap is not None:
                c = self.risk_frac * cap
                if (signed > 0 and hi.get(pid, 0.0) + signed > c) or (signed < 0 and lo.get(pid, 0.0) + signed < -c):
                    continue
            bad = False
            for gi, w in gmap.get(pid, ()):
                mr = self.glist[gi].get("max_risk")
                d = w * signed
                if mr is not None and ((d > 0 and ghi[gi] + d > self.risk_frac * mr)
                                       or (d < 0 and glo[gi] + d < -self.risk_frac * mr)):
                    bad = True
                    break
            if bad:
                continue
            k = float(p.get("liquidity") or 5000.0)
            fair = self._fair(pid, market, now, memo)
            key = (cid, self._bucket(q))
            floor = self.fee_bps + self.cost_share * (q + 1) / (2.0 * k) * 1e4 + self.floor_margin_bps
            edge_bps = max(floor, self.e.get(key, self.start_edge_bps))
            if self.use_identity:
                if cid in INFORMED:
                    edge_bps += self.informed_extra_bps
                elif cid in WRONG:
                    edge_bps = max(-self.wrong_give_bps, edge_bps - self.wrong_give_bps - floor)
            edge_bps += self.skew_bps * (abs(cur + signed) - abs(cur)) / max(lim, 1.0)
            edge_bps = min(edge_bps, self.max_edge_bps)
            edge = fair * edge_bps / 1e4
            price = fair + edge if o["side"] == "BUY" else fair - edge
            if price <= 0:
                continue
            out[oid] = round_quote(price, p["tick_size"], o["side"])
            self.sent[oid] = (self.interval, key, o["side"], fair)
            if signed > 0:
                hi[pid] = hi.get(pid, 0.0) + signed
            else:
                lo[pid] = lo.get(pid, 0.0) + signed
            for gi, w in gmap.get(pid, ()):
                d = w * signed
                if d > 0:
                    ghi[gi] += d
                else:
                    glo[gi] += d
        return out

    # ---- hedging -------------------------------------------------------------------------
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _hedge(self, market, portfolio):
        now = self._now(market)
        closing = bool(market.get("closing"))
        pos = portfolio["positions"]
        prods = market["products"]
        trades, used = [], set()

        def add(pid, side, n):
            if n >= 1 and pid not in used and len(trades) < 100:
                trades.append((pid, side, int(n)))
                used.add(pid)
                self.own.setdefault(pid, []).append((now, n if side == "BUY" else -n))

        for pid, position in pos.items():
            p = prods.get(pid)
            if not p or not p.get("tradable_against_exchange") or position == 0:
                continue
            k = float(p.get("liquidity") or 5000.0)
            band = self.close_frac * self._sess(p) if closing else self.hold_frac * self._intv(p)
            excess = abs(position) - band
            if excess < 0.999:
                continue
            sl = max(1, int(self.max_slice_bps / 1e4 * k))
            urgent = closing or abs(position) > 0.9 * self._intv(p)
            if not urgent and abs(self._own_imp(pid, now, market)) > 2 * sl / k:
                continue
            n = excess if urgent else min(math.ceil(excess), sl)
            add(pid, "SELL" if position > 0 else "BUY", round_lot(n, p.get("lot_size", 1)))
        self._groups(market)
        for g in self.glist:
            lim = g.get("interval_limit")
            if not lim:
                continue
            gp = sum(w * pos.get(pp, 0.0) for pp, w in g["weights"].items())
            if abs(gp) <= 0.7 * lim:
                continue
            best, bc = None, 0.0
            for pp, w in g["weights"].items():
                c = w * pos.get(pp, 0.0) * (1 if gp > 0 else -1)
                if c > bc and pp not in used and prods.get(pp, {}).get("tradable_against_exchange"):
                    best, bc = pp, c
            if best:
                k = float(prods[best].get("liquidity") or 5000.0)
                sl = max(1, int(self.max_slice_bps / 1e4 * k))
                add(best, "SELL" if pos[best] > 0 else "BUY", min(sl, abs(int(pos[best]))))
        return trades

    # ---- learning ------------------------------------------------------------------------
    def on_customer_result(self, result):
        try:
            info = self.sent.pop(result.get("order_id"), None)
            if len(self.sent) > 3000:
                self.sent = {k: v for k, v in self.sent.items() if self.interval - v[0] <= 1}
            if result.get("status") == "expired":
                self.expired += 1
                if info:
                    key = info[1]
                    self.e[key] = max(self.min_edge_bps, self.e.get(key, self.start_edge_bps) - self.expire_bps)
                return
            won = bool(result.get("traded"))
            self.wins += won
            self.losses += (not won)
            if not info:
                return
            _, key, side, f0 = info
            cur = self.e.get(key, self.start_edge_bps)
            if won:
                self.e[key] = min(self.max_edge_bps, cur + self.probe_bps)
                return
            wp = next((result[k] for k in PRICE_KEYS if result.get(k) is not None), None)
            if wp is None or f0 <= 0:
                self.unparsed += 1
                return
            w = ((wp / f0 - 1.0) if side == "BUY" else (1.0 - wp / f0)) * 1e4
            target = w - self.undercut_bps
            self.e[key] = max(self.min_edge_bps, min(self.max_edge_bps, cur + self.lr_loss * (target - cur)))
        except Exception:
            pass
