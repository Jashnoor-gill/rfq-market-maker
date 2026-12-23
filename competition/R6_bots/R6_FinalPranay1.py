"""Round 6 dealer, team 1960. One file: stdlib + numpy + rfq.sdk, no file reads. VOL5 is baked from r6_data.csv.

Fair = screen minus every dealer's outstanding impact. Customers judge quotes against fair, and settlement is on fair.
    Impact is read off the price stream. A clock tick moves ~all 300 prices; an exchange trade by anyone publishes an
    update that moves only the traded products. So on a "few changed" update, log(after / before) is added to that
    product's impact estimate, and every clock tick decays it with the product's mean half-life.
Engine: exchange lean on informed RFQs, priced against the impact already on the screen (ROUND6_FINDINGS 3, 3b, 6).
    An RFQ from customer c with accuracy x_c predicts the product's fair move over the next 5 intervals:
    e = edge_k x (2 x_c - 1) x E|move|, E|move| = sqrt(2/pi) x VOL5_p, signed by the customer's side; it arrives evenly
    over the RFQ's interval and the next 4, so after j intervals (5 - j) / 5 of it is left. E_rem = sum over live RFQs.
    Holding until the signal is used up gains G = E_rem - rho x I per unit against selling now: I = outstanding impact
    on the screen (anyone's), rho = the part of it that decays over the hold (1 - 0.5^(hold_s / half-life)).
    So crowded signals (rivals already pushed the price) shrink the lean, and a price pushed by rivals with no signal is
    faded (G = -rho I). Target: enter up to (|G| - round-trip fees) x k / 2 lots, keep up to (|G| + fee) x k / 2: a band
    with no trading in between, so our own impact never makes it oscillate.
Pooling: 83% of informed RFQs are on formula products. Each also predicts the product's resolved independent legs:
    leg b gets pool x beta x e_p, beta = s_b sigma_b^2 / sigma_p^2 (s_b = w_b P_b / P_p). History: 9 bp per leg, 20 bp on
    legs worth >= 30% of the product (ROUND6_FINDINGS 7).
Speed and safety (ROUND6_FINDINGS 6b): fast=1 sends the lean from on_market as ONE batched trades action (a lean sent from
    hedge() waits behind every fill and customer result). Each lean entry carries a limit price (our view + the walk + half
    the edge), so a racer's push that landed first is refused at no cost. The on_market lean leaves room for the match's
    fills, which the runner delivers after the market. At most one exchange trade per clock move. adapt=1 marks the lean
    book to the screen after real fill costs and shrinks the lean while it loses.
Netting and quote skew (v5, ROUND6_FINDINGS 9): customer inventory already pointing the lean's way is absorbed into the
    lean book, so the exchange only trades what the net position lacks. Customer quotes are priced by how a fill moves us
    against the next interval's lean target: edge -= skew_bp x (|x - D| - |x + fill - D|) / qty.
Inventory (customer fills): held (variance, no expected cost), unwound in chunks only past a soft cap, and inside the
    session limit for the end. Interval limits are checked right after matching, so quotes are sized jointly: every open
    quote on a product (and its groups) is assumed to fill.
Customers (PnL-first): smart declined; dumb quoted tight, down to through-fair (worth ~12 bp to us); noise only with
    edge. Edges are learned from customer_results: rivals' winning edges against our fair, per customer group, never
    past the group's floor.
"""
import math
from collections import deque

import numpy as np
from rfq.sdk import trades_action

ACC = {"UU9Y": .561, "FR3J": .556, "CJ2K": .536, "CE3M": .434, "TJ3G": .435, "TN8B": .452}   # findings 3b; others .5
HORIZON = 5
# RES-BEGIN (formula products resolved onto independents, from r6_settlement_rules.csv)
RES = {'A051': {'A047': 1.5, 'A035': 0.25}, 'A052': {'A041': 1.5, 'A028': 0.5, 'A050': 2.0, 'A049': 2.0}, 'A053': {'A049': 1.0, 'A047': 3.25, 'A035': 0.5}, 'A054': {'A047': 1.5, 'A035': 0.25, 'A050': 2.0, 'A019': 1.5, 'A037': 2.0, 'A023': 0.5}, 'A055': {'A043': 1.5, 'A045': 0.25, 'A047': 0.75, 'A035': 0.125, 'A050': 1.0, 'A019': 0.75, 'A037': 1.0, 'A023': 0.25, 'A044': 0.25}, 'A056': {'A034': 3.0}, 'A057': {'A013': 0.5, 'A043': 0.75, 'A045': 0.125, 'A047': 0.375, 'A035': 0.0625, 'A050': 0.5, 'A019': 0.375, 'A037': 0.5, 'A023': 0.125, 'A044': 0.125, 'A038': 1.0}, 'A058': {'A036': 1.0, 'A029': 2.0, 'A027': 1.5}, 'A059': {'A049': 1.5, 'A031': 0.25}, 'A060': {'A040': 2.0, 'A036': 1.5, 'A047': 1.5, 'A012': 1.5, 'A033': 2.0}, 'A061': {'A013': 1.0, 'A025': 0.5, 'A041': 1.0, 'A001': 2.0, 'A036': 2.0}, 'A062': {'A049': 3.0, 'A031': 0.5, 'A011': 1.5, 'A044': 2.0}, 'A063': {'A014': 0.5, 'A025': 0.5, 'A021': 1.5, 'A041': 2.25, 'A028': 0.75, 'A050': 3.0, 'A049': 3.0}, 'A064': {'A005': 1.5}, 'A065': {'A014': 1.5, 'A025': 1.5, 'A021': 4.5, 'A041': 6.75, 'A028': 2.25, 'A050': 9.0, 'A049': 9.0}, 'A066': {'A049': 2.0, 'A031': 0.25, 'A011': 1.75, 'A044': 1.0, 'A019': 0.25, 'A042': 1.5, 'A047': 1.625, 'A035': 0.25}, 'A067': {'A011': 0.5}, 'A068': {'A048': 1.5, 'A039': 1.0}, 'A069': {'A004': 1.5, 'A019': 0.5, 'A011': 0.75, 'A040': 0.5}, 'A070': {'A042': 0.25, 'A012': 0.875, 'A025': 0.25, 'A040': 0.5, 'A036': 0.375, 'A047': 0.375, 'A033': 0.5, 'A027': 1.5}, 'A071': {'A003': 2.0, 'A041': 0.5, 'A042': 1.5, 'A047': 2.25, 'A035': 0.375, 'A050': 3.0, 'A019': 2.25, 'A037': 3.0, 'A023': 0.75}, 'A072': {'A017': 2.0, 'A015': 0.25}, 'A073': {'A045': 1.0, 'A018': 0.25, 'A038': 0.25, 'A015': 1.5, 'A030': 0.5}, 'A074': {'A004': 2.0}, 'A075': {'A037': 3.0}, 'A076': {'A050': 0.5, 'A039': 1.5, 'A033': 0.5}, 'A077': {'A023': 2.0, 'A032': 1.5, 'A005': 0.5, 'A036': 0.25}, 'A078': {'A039': 1.5}, 'A079': {'A039': 2.25, 'A013': 2.0}, 'A080': {'A048': 2.0, 'A029': 0.25, 'A024': 2.0, 'A026': 0.25}, 'A081': {'A046': 1.5, 'A048': 1.5, 'A007': 1.5, 'A003': 2.0}, 'A082': {'A023': 1.5}, 'A083': {'A008': 1.0, 'A005': 3.0, 'A039': 2.0, 'A050': 1.0, 'A012': 0.25}, 'A084': {'A042': 0.0625, 'A012': 0.21875, 'A025': 0.0625, 'A040': 0.125, 'A036': 0.09375, 'A047': 0.09375, 'A033': 0.125, 'A027': 0.375, 'A001': 0.25, 'A010': 0.5, 'A038': 1.5}, 'A085': {'A039': 4.5, 'A013': 4.25, 'A023': 2.0625, 'A043': 0.375, 'A045': 0.0625, 'A047': 0.1875, 'A035': 0.03125, 'A050': 0.25, 'A019': 0.1875, 'A037': 0.25, 'A044': 0.0625, 'A038': 0.5}, 'A086': {'A041': 2.0, 'A011': 2.1875, 'A005': 0.25, 'A004': 0.375, 'A019': 0.125, 'A040': 0.125}, 'A087': {'A045': 0.5}, 'A088': {'A038': 0.5}, 'A089': {'A005': 0.75}, 'A090': {'A024': 2.0}, 'A091': {'A001': 2.0, 'A049': 1.0, 'A018': 2.0, 'A044': 0.25, 'A031': 0.5}, 'A092': {'A006': 1.5}, 'A093': {'A004': 4.0, 'A005': 1.5, 'A033': 1.5, 'A013': 1.0, 'A043': 1.5, 'A045': 0.25, 'A047': 0.75, 'A035': 0.125, 'A050': 1.0, 'A019': 0.75, 'A037': 1.0, 'A023': 0.25, 'A044': 0.25, 'A038': 2.0}, 'A094': {'A027': 1.5, 'A037': 0.25}, 'A095': {'A024': 0.5, 'A035': 0.5, 'A011': 0.5, 'A028': 2.0, 'A031': 2.0}, 'A096': {'A040': 1.5}, 'A097': {'A038': 0.25, 'A002': 1.0, 'A016': 1.0}, 'A098': {'A046': 2.0, 'A044': 1.0}, 'A099': {'A023': 0.5}, 'A100': {'A002': 0.5}, 'A101': {'A046': 1.5}, 'A102': {'A007': 1.5}, 'A103': {'A014': 0.5, 'A019': 0.5}, 'A104': {'A028': 1.5, 'A011': 0.25, 'A048': 1.0, 'A002': 2.0}, 'A105': {'A001': 1.5}, 'A106': {'A006': 2.0}, 'A107': {'A049': 6.0, 'A031': 1.0, 'A011': 3.0, 'A044': 4.0, 'A008': 0.5}, 'A108': {'A003': 1.0, 'A041': 0.25, 'A042': 0.75, 'A047': 1.125, 'A035': 0.1875, 'A050': 1.5, 'A019': 1.125, 'A037': 1.5, 'A023': 0.375}, 'A109': {'A037': 0.5}, 'A110': {'A011': 0.5, 'A045': 1.0, 'A035': 0.25, 'A038': 2.0, 'A034': 0.25}, 'A111': {'A024': 3.0}, 'A112': {'A013': 0.5, 'A025': 0.25, 'A041': 0.5, 'A001': 1.0, 'A036': 1.0}, 'A113': {'A038': 0.625, 'A043': 0.5, 'A002': 0.5, 'A016': 0.5, 'A039': 2.0}, 'A114': {'A028': 2.0}, 'A115': {'A032': 2.0, 'A002': 1.5}, 'A116': {'A039': 2.0, 'A026': 1.5, 'A040': 0.375, 'A033': 1.5, 'A028': 2.0}, 'A117': {'A021': 2.0, 'A025': 1.0, 'A022': 1.5, 'A004': 0.75, 'A019': 0.25, 'A011': 0.375, 'A040': 0.25, 'A029': 0.25}, 'A118': {'A028': 0.5, 'A025': 1.5}, 'A119': {'A039': 0.5, 'A043': 0.25, 'A009': 0.5, 'A026': 2.0}, 'A120': {'A014': 0.25, 'A013': 1.5, 'A022': 2.0, 'A007': 1.0, 'A018': 0.25}, 'A121': {'A027': 3.0}, 'A122': {'A022': 1.5, 'A032': 4.0, 'A002': 3.0, 'A013': 1.0}, 'A123': {'A040': 4.0, 'A036': 3.0, 'A047': 3.0, 'A012': 3.25, 'A033': 4.0, 'A034': 0.25, 'A046': 4.0, 'A044': 2.0}, 'A124': {'A008': 0.5, 'A042': 0.5}, 'A125': {'A038': 1.5}, 'A126': {'A030': 1.0, 'A031': 1.5, 'A044': 2.0}, 'A127': {'A035': 1.0, 'A029': 0.5}, 'A128': {'A020': 0.25, 'A042': 0.5}, 'A129': {'A028': 0.5, 'A003': 1.0, 'A026': 2.0}, 'A130': {'A039': 2.25, 'A027': 1.5}, 'A131': {'A041': 0.5, 'A013': 0.25, 'A004': 1.0, 'A037': 1.0, 'A005': 0.375}, 'A132': {'A034': 2.0}, 'A133': {'A013': 0.25, 'A002': 1.5}, 'A134': {'A026': 3.0}, 'A135': {'A036': 0.5, 'A027': 1.0, 'A049': 1.0, 'A046': 2.0}, 'A136': {'A020': 0.375, 'A042': 0.75}, 'A137': {'A011': 1.0, 'A045': 2.0, 'A035': 0.5, 'A038': 4.0, 'A034': 0.5}, 'A138': {'A006': 0.25, 'A018': 1.5, 'A027': 1.5, 'A037': 0.25}, 'A139': {'A036': 2.0}, 'A140': {'A047': 2.0, 'A017': 0.25, 'A005': 2.0, 'A030': 1.5, 'A033': 1.5}, 'A141': {'A007': 2.0}, 'A142': {'A028': 0.25, 'A003': 0.5, 'A026': 1.0}, 'A143': {'A032': 1.5, 'A037': 0.125, 'A050': 2.0, 'A027': 1.0}, 'A144': {'A024': 0.125, 'A035': 0.125, 'A011': 0.125, 'A028': 0.5, 'A031': 0.5, 'A029': 1.0}, 'A145': {'A014': 1.0, 'A037': 0.5, 'A026': 0.75, 'A029': 0.5, 'A044': 0.25}, 'A146': {'A024': 1.5, 'A035': 1.5, 'A011': 1.5, 'A028': 6.0, 'A031': 6.0}, 'A147': {'A011': 1.5, 'A038': 0.5, 'A009': 0.25}, 'A148': {'A022': 0.25, 'A007': 2.25, 'A004': 0.5}, 'A149': {'A025': 1.5}, 'A150': {'A002': 0.25, 'A013': 0.5, 'A048': 0.375, 'A039': 0.25, 'A032': 2.0}, 'A151': {'A046': 0.75, 'A048': 0.75, 'A007': 0.75, 'A003': 1.0, 'A022': 3.0, 'A032': 8.0, 'A002': 6.0, 'A013': 2.0, 'A017': 1.5, 'A006': 1.5, 'A015': 0.25}, 'A152': {'A012': 1.0, 'A028': 0.75, 'A003': 1.5, 'A026': 3.0, 'A046': 0.25, 'A014': 2.0}, 'A153': {'A005': 2.0}, 'A154': {'A038': 0.625, 'A043': 0.5, 'A002': 0.5, 'A016': 0.5, 'A039': 2.0, 'A023': 1.5, 'A033': 0.5, 'A001': 0.5}, 'A155': {'A037': 0.125, 'A029': 1.0}, 'A156': {'A022': 0.25, 'A039': 0.5, 'A043': 0.25, 'A009': 0.5, 'A026': 2.0, 'A032': 0.75, 'A037': 0.0625, 'A050': 1.0, 'A027': 0.5, 'A019': 1.5}, 'A157': {'A019': 1.5, 'A032': 1.5, 'A012': 0.25, 'A040': 0.25}, 'A158': {'A016': 1.5}, 'A159': {'A043': 2.0}, 'A160': {'A005': 2.25}, 'A161': {'A028': 0.5, 'A009': 1.0, 'A032': 3.0, 'A037': 0.25, 'A050': 4.0, 'A027': 2.0, 'A039': 1.5, 'A044': 1.0}, 'A162': {'A044': 1.5}, 'A163': {'A023': 1.5, 'A002': 1.5}, 'A164': {'A045': 2.0}, 'A165': {'A034': 2.0, 'A007': 1.5, 'A046': 1.0}, 'A166': {'A049': 0.5, 'A027': 2.0, 'A019': 1.0, 'A034': 1.5}, 'A167': {'A022': 0.375, 'A007': 6.375, 'A004': 0.75, 'A045': 2.0, 'A019': 0.5}, 'A168': {'A047': 0.5, 'A034': 0.25, 'A012': 0.25, 'A028': 0.1875, 'A003': 0.875, 'A026': 0.75, 'A046': 0.0625, 'A014': 0.5, 'A041': 1.0}, 'A169': {'A050': 1.5, 'A043': 2.0, 'A041': 0.5, 'A011': 0.546875, 'A005': 0.0625, 'A004': 0.09375, 'A019': 0.03125, 'A040': 0.03125, 'A031': 1.5}, 'A170': {'A040': 3.0}, 'A171': {'A007': 0.25, 'A020': 1.0, 'A016': 1.5, 'A008': 1.0, 'A012': 0.25}, 'A172': {'A018': 0.25, 'A042': 0.25, 'A040': 0.25, 'A011': 0.125, 'A029': 2.0}, 'A173': {'A002': 0.25, 'A032': 2.0, 'A018': 2.0, 'A027': 2.0, 'A043': 2.0}, 'A174': {'A011': 3.0}, 'A175': {'A007': 3.0}, 'A176': {'A049': 1.5, 'A031': 0.25, 'A011': 0.75, 'A044': 1.0, 'A008': 0.625, 'A014': 0.75, 'A019': 0.75, 'A037': 1.0, 'A045': 1.0}, 'A177': {'A026': 2.0, 'A037': 0.0625, 'A029': 0.5, 'A004': 0.375, 'A019': 0.125, 'A011': 0.1875, 'A040': 0.125, 'A006': 0.25}, 'A178': {'A019': 1.0, 'A048': 0.5}, 'A179': {'A046': 1.5, 'A041': 1.5, 'A009': 1.0}, 'A180': {'A009': 1.0, 'A041': 0.125, 'A013': 0.0625, 'A004': 0.25, 'A037': 0.25, 'A005': 0.09375, 'A003': 1.0, 'A027': 0.5, 'A042': 0.5}, 'A181': {'A036': 0.25, 'A015': 0.5, 'A040': 2.0}, 'A182': {'A041': 2.0, 'A002': 0.25, 'A044': 1.0}, 'A183': {'A032': 4.0, 'A002': 3.0}, 'A184': {'A041': 0.375, 'A028': 0.125, 'A050': 0.5, 'A049': 0.5, 'A038': 0.25, 'A020': 0.5, 'A016': 0.25, 'A029': 0.25}, 'A185': {'A034': 2.0}, 'A186': {'A002': 0.5}, 'A187': {'A049': 1.5, 'A047': 4.875, 'A035': 0.75, 'A029': 1.5}, 'A188': {'A002': 1.5, 'A017': 1.5}, 'A189': {'A018': 1.5}, 'A190': {'A002': 0.25, 'A045': 0.5}, 'A191': {'A046': 0.25, 'A014': 1.0, 'A025': 1.0, 'A021': 3.0, 'A041': 4.5, 'A028': 1.5, 'A050': 6.0, 'A049': 6.0}, 'A192': {'A004': 1.0, 'A039': 0.5, 'A017': 2.0, 'A028': 0.5}, 'A193': {'A022': 0.5, 'A028': 1.5}, 'A194': {'A018': 0.5, 'A044': 1.0}, 'A195': {'A039': 0.5, 'A021': 2.0, 'A041': 1.0, 'A022': 1.0, 'A014': 0.5}, 'A196': {'A046': 3.0, 'A044': 1.5, 'A036': 0.5, 'A023': 0.25, 'A012': 0.25}, 'A197': {'A045': 1.5, 'A002': 0.25, 'A016': 1.5, 'A039': 2.0}, 'A198': {'A024': 3.0}, 'A199': {'A038': 2.0, 'A018': 2.0, 'A045': 2.0}, 'A200': {'A040': 2.0, 'A013': 0.25, 'A025': 0.125, 'A041': 0.25, 'A001': 0.5, 'A036': 0.5, 'A007': 0.5, 'A048': 3.0, 'A029': 0.375, 'A024': 3.0, 'A026': 0.375, 'A043': 0.25}, 'A201': {'A038': 1.0, 'A045': 1.0, 'A029': 0.5}, 'A202': {'A046': 1.0, 'A045': 0.25, 'A031': 1.5}, 'A203': {'A023': 0.25, 'A006': 1.0}, 'A204': {'A030': 1.5, 'A021': 1.0}, 'A205': {'A022': 0.5, 'A020': 2.0}, 'A206': {'A016': 0.25, 'A018': 2.0, 'A023': 1.0}, 'A207': {'A047': 1.0, 'A034': 3.0, 'A007': 2.25, 'A046': 1.5, 'A015': 0.25, 'A009': 1.0, 'A041': 0.125, 'A013': 0.0625, 'A004': 0.25, 'A037': 0.25, 'A005': 0.09375, 'A003': 1.0, 'A027': 0.5, 'A042': 0.5, 'A030': 2.0}, 'A208': {'A050': 3.0, 'A043': 4.0, 'A041': 1.0, 'A011': 1.09375, 'A005': 0.125, 'A004': 0.1875, 'A019': 0.0625, 'A040': 0.0625, 'A031': 3.0}, 'A209': {'A023': 0.375, 'A002': 0.375, 'A012': 1.0, 'A006': 0.25, 'A022': 1.5}, 'A210': {'A036': 0.25, 'A020': 0.25}, 'A211': {'A028': 1.0, 'A031': 1.0, 'A046': 0.25, 'A030': 0.25, 'A032': 3.0, 'A002': 2.25}, 'A212': {'A037': 0.5, 'A030': 2.0, 'A005': 2.25}, 'A213': {'A040': 2.0}, 'A214': {'A045': 1.0, 'A025': 0.5, 'A033': 0.25, 'A011': 0.5}, 'A215': {'A034': 0.25, 'A041': 1.5}, 'A216': {'A003': 1.5, 'A037': 0.25, 'A036': 2.0, 'A035': 0.5, 'A015': 2.0}, 'A217': {'A004': 1.0}, 'A218': {'A040': 0.5}, 'A219': {'A027': 0.5}, 'A220': {'A035': 1.5}, 'A221': {'A028': 0.125, 'A003': 0.25, 'A026': 0.5, 'A033': 1.0, 'A004': 1.5}, 'A222': {'A018': 0.75, 'A001': 0.5, 'A005': 1.5}, 'A223': {'A026': 1.0, 'A037': 0.03125, 'A029': 1.25, 'A004': 0.1875, 'A019': 0.0625, 'A011': 0.09375, 'A040': 0.0625, 'A006': 0.125}, 'A224': {'A036': 0.5, 'A017': 0.5, 'A025': 1.5, 'A002': 2.0}, 'A225': {'A048': 2.0, 'A017': 1.5, 'A003': 0.5, 'A002': 2.0}, 'A226': {'A041': 0.5, 'A031': 0.5, 'A045': 1.0, 'A004': 0.5}, 'A227': {'A040': 1.0, 'A022': 1.5, 'A031': 1.0}, 'A228': {'A005': 0.375, 'A009': 2.0, 'A047': 1.0, 'A049': 0.25}, 'A229': {'A008': 1.0, 'A016': 0.25}, 'A230': {'A038': 1.0, 'A008': 1.0, 'A016': 0.25, 'A010': 1.5, 'A013': 0.5, 'A046': 3.0, 'A041': 3.0, 'A009': 2.0}, 'A231': {'A004': 0.25, 'A009': 0.25, 'A036': 0.25, 'A028': 4.0, 'A039': 1.5}, 'A232': {'A046': 2.0, 'A049': 1.0, 'A035': 1.0, 'A037': 0.25, 'A030': 1.0, 'A005': 1.125, 'A008': 1.0}, 'A233': {'A024': 4.5, 'A035': 4.5, 'A011': 4.5, 'A028': 18.0, 'A031': 18.0}, 'A234': {'A015': 1.5}, 'A235': {'A017': 0.5, 'A008': 1.5, 'A031': 0.5, 'A034': 2.0}, 'A236': {'A009': 2.0, 'A040': 0.5}, 'A237': {'A039': 0.5625, 'A013': 0.5, 'A034': 3.0, 'A037': 1.5, 'A024': 0.5, 'A018': 0.25}, 'A238': {'A020': 0.25, 'A032': 1.0, 'A011': 2.0, 'A041': 0.25, 'A026': 0.25}, 'A239': {'A047': 3.0, 'A035': 0.5, 'A022': 0.5}, 'A240': {'A039': 1.5}, 'A241': {'A041': 1.0, 'A012': 2.0, 'A028': 1.5}, 'A242': {'A039': 9.0, 'A013': 8.5, 'A023': 4.125, 'A043': 0.75, 'A045': 0.125, 'A047': 0.375, 'A035': 0.0625, 'A050': 0.5, 'A019': 0.375, 'A037': 0.5, 'A044': 0.125, 'A038': 1.0}, 'A243': {'A039': 0.28125, 'A013': 0.25, 'A034': 1.5, 'A037': 0.75, 'A024': 0.25, 'A018': 0.125, 'A038': 0.25, 'A049': 0.25, 'A044': 0.25}, 'A244': {'A022': 0.75, 'A028': 2.25}, 'A245': {'A050': 1.0, 'A045': 2.0}, 'A246': {'A007': 3.0}, 'A247': {'A041': 0.5}, 'A248': {'A031': 2.0}, 'A249': {'A001': 1.5}, 'A250': {'A040': 2.0, 'A034': 0.25, 'A041': 0.25, 'A016': 1.0}, 'A251': {'A035': 0.25, 'A007': 0.5}, 'A252': {'A049': 3.0, 'A031': 0.5, 'A011': 1.5, 'A044': 2.0, 'A048': 2.0}, 'A253': {'A019': 2.0, 'A048': 1.0}, 'A254': {'A038': 1.0, 'A050': 5.0, 'A014': 1.125, 'A025': 0.75, 'A021': 2.25, 'A041': 3.375, 'A028': 1.125, 'A049': 4.5, 'A013': 2.25, 'A022': 3.0, 'A007': 1.5, 'A018': 0.375, 'A023': 0.75}, 'A255': {'A009': 1.0, 'A016': 2.0, 'A013': 0.5, 'A043': 0.75, 'A045': 0.125, 'A047': 0.375, 'A035': 0.0625, 'A050': 0.5, 'A019': 0.375, 'A037': 0.5, 'A023': 0.125, 'A044': 0.125, 'A038': 1.0}, 'A256': {'A030': 1.5, 'A032': 0.375, 'A037': 0.03125, 'A050': 0.5, 'A027': 1.25, 'A033': 1.5}, 'A257': {'A035': 2.0, 'A029': 1.0, 'A048': 4.0, 'A017': 3.0, 'A003': 1.0, 'A002': 4.0, 'A011': 1.0}, 'A258': {'A040': 0.5}, 'A259': {'A045': 0.5, 'A018': 0.0625, 'A038': 0.0625, 'A015': 0.375, 'A030': 0.125}, 'A260': {'A002': 0.125, 'A050': 0.5, 'A039': 1.5, 'A033': 0.5, 'A037': 0.25, 'A001': 1.0, 'A012': 1.5}, 'A261': {'A046': 6.0, 'A038': 1.5, 'A008': 1.5, 'A016': 0.375, 'A010': 2.25, 'A013': 0.75, 'A041': 4.5, 'A009': 3.0, 'A020': 0.25}, 'A262': {'A013': 1.5, 'A039': 0.5, 'A010': 0.5, 'A038': 0.25, 'A043': 0.25}, 'A263': {'A016': 0.5, 'A034': 1.0}, 'A264': {'A004': 2.0, 'A024': 0.0625, 'A035': 0.0625, 'A011': 0.3125, 'A028': 0.25, 'A031': 0.25, 'A029': 0.5, 'A040': 1.5, 'A032': 1.5}, 'A265': {'A031': 1.5, 'A022': 2.0}, 'A266': {'A038': 1.5, 'A045': 1.5, 'A029': 0.75, 'A014': 1.5}, 'A267': {'A033': 1.5}, 'A268': {'A046': 0.25, 'A043': 0.5}, 'A269': {'A024': 0.25, 'A035': 0.25, 'A011': 0.25, 'A028': 1.0, 'A031': 1.0, 'A037': 0.25, 'A020': 1.5, 'A001': 1.5}, 'A270': {'A017': 2.0}, 'A271': {'A014': 0.5, 'A019': 1.25, 'A009': 2.0, 'A016': 4.0, 'A013': 1.0, 'A043': 1.5, 'A045': 0.25, 'A047': 0.75, 'A035': 0.125, 'A050': 1.0, 'A037': 1.0, 'A023': 0.25, 'A044': 0.25, 'A038': 2.0}, 'A272': {'A047': 2.0}, 'A273': {'A048': 0.25, 'A027': 0.25, 'A042': 0.5, 'A022': 2.0, 'A034': 2.0}, 'A274': {'A005': 0.25, 'A048': 1.5, 'A004': 1.5, 'A030': 5.0, 'A021': 2.0}, 'A275': {'A019': 0.5}, 'A276': {'A043': 2.0, 'A022': 1.25, 'A007': 12.75, 'A004': 1.5, 'A045': 4.0, 'A019': 1.0, 'A030': 1.0, 'A039': 0.25, 'A021': 1.0, 'A041': 0.5, 'A014': 0.25, 'A036': 0.5}, 'A277': {'A002': 0.375, 'A013': 0.75, 'A048': 0.5625, 'A039': 0.375, 'A032': 3.0, 'A006': 1.0}, 'A278': {'A028': 1.5, 'A039': 1.0, 'A016': 0.25, 'A027': 1.5}, 'A279': {'A047': 0.5, 'A017': 0.0625, 'A005': 0.5, 'A030': 0.375, 'A033': 0.375, 'A036': 1.5, 'A020': 0.375, 'A032': 1.5, 'A011': 3.0, 'A041': 0.375, 'A026': 0.375}, 'A280': {'A026': 1.5, 'A018': 0.25, 'A044': 0.5}, 'A281': {'A031': 0.5, 'A011': 1.0}, 'A282': {'A009': 2.0}, 'A283': {'A042': 0.53125, 'A012': 0.109375, 'A025': 0.03125, 'A040': 0.0625, 'A036': 0.046875, 'A047': 0.046875, 'A033': 0.0625, 'A027': 0.1875, 'A001': 0.125, 'A010': 0.25, 'A038': 0.75, 'A039': 0.125, 'A043': 0.0625, 'A009': 0.125, 'A026': 0.5}, 'A284': {'A014': 1.0, 'A047': 0.25, 'A043': 1.5, 'A016': 0.25, 'A018': 2.0, 'A023': 1.0, 'A024': 0.25}, 'A285': {'A025': 3.0}, 'A286': {'A018': 2.25, 'A001': 1.5, 'A005': 4.5}, 'A287': {'A043': 0.375, 'A045': 0.0625, 'A047': 0.1875, 'A035': 0.03125, 'A050': 0.25, 'A019': 0.1875, 'A037': 0.25, 'A023': 0.0625, 'A044': 0.0625, 'A008': 1.5, 'A020': 0.375, 'A042': 0.75, 'A030': 1.5, 'A001': 0.5}, 'A288': {'A027': 0.25, 'A040': 2.0, 'A002': 1.0, 'A030': 2.0}, 'A289': {'A014': 0.25, 'A030': 1.0}, 'A290': {'A034': 1.0, 'A036': 1.5}, 'A291': {'A038': 0.5}, 'A292': {'A023': 0.5, 'A039': 1.5, 'A012': 1.5, 'A036': 0.5, 'A042': 2.0}, 'A293': {'A031': 0.25, 'A036': 2.0, 'A046': 1.0, 'A044': 0.5}, 'A294': {'A007': 0.25, 'A037': 6.0, 'A043': 1.0, 'A017': 1.5}, 'A295': {'A041': 1.0, 'A014': 0.5, 'A038': 1.0}, 'A296': {'A019': 0.25, 'A032': 1.0, 'A015': 2.0}, 'A297': {'A041': 2.0, 'A002': 0.25, 'A044': 1.0, 'A017': 1.0}, 'A298': {'A003': 1.0, 'A049': 1.5}, 'A299': {'A018': 0.25, 'A005': 0.5, 'A010': 0.25, 'A014': 0.25, 'A050': 1.5}, 'A300': {'A008': 1.0, 'A015': 1.0, 'A037': 0.5, 'A017': 0.25, 'A010': 1.0}}
# RES-END
# VOL5-BEGIN
VOL5 = {"A001": 0.01451, "A002": 0.02628, "A003": 0.02328, "A004": 0.03154, "A005": 0.01360, "A006": 0.02146, "A007": 0.02167, "A008": 0.03189, "A009": 0.01773, "A010": 0.02465, "A011": 0.02232, "A012": 0.01945, "A013": 0.01599, "A014": 0.02501, "A015": 0.02398, "A016": 0.02097, "A017": 0.02051, "A018": 0.01449, "A019": 0.03210, "A020": 0.03292, "A021": 0.02001, "A022": 0.03303, "A023": 0.02528, "A024": 0.01390, "A025": 0.02251, "A026": 0.02532, "A027": 0.02055, "A028": 0.02211, "A029": 0.03048, "A030": 0.02904, "A031": 0.02922, "A032": 0.01336, "A033": 0.02740, "A034": 0.02443, "A035": 0.02190, "A036": 0.02558, "A037": 0.02162, "A038": 0.03213, "A039": 0.01505, "A040": 0.02619, "A041": 0.02741, "A042": 0.02754, "A043": 0.02781, "A044": 0.01386, "A045": 0.03117, "A046": 0.01467, "A047": 0.02380, "A048": 0.02554, "A049": 0.02614, "A050": 0.02327, "A051": 0.02032, "A052": 0.01458, "A053": 0.01708, "A054": 0.01253, "A055": 0.01178, "A056": 0.02442, "A057": 0.01042, "A058": 0.01688, "A059": 0.02314, "A060": 0.01289, "A061": 0.00898, "A062": 0.01168, "A063": 0.01053, "A064": 0.01361, "A065": 0.01052, "A066": 0.01082, "A067": 0.02234, "A068": 0.01424, "A069": 0.01553, "A070": 0.00925, "A071": 0.01038, "A072": 0.01893, "A073": 0.01369, "A074": 0.03155, "A075": 0.02162, "A076": 0.01260, "A077": 0.01258, "A078": 0.01508, "A079": 0.01113, "A080": 0.01109, "A081": 0.01002, "A082": 0.02530, "A083": 0.00935, "A084": 0.01389, "A085": 0.00882, "A086": 0.01529, "A087": 0.03116, "A088": 0.03214, "A089": 0.01361, "A090": 0.01390, "A091": 0.00921, "A092": 0.02146, "A093": 0.00885, "A094": 0.01699, "A095": 0.01325, "A096": 0.02618, "A097": 0.01563, "A098": 0.01085, "A099": 0.02529, "A100": 0.02629, "A101": 0.01469, "A102": 0.02171, "A103": 0.01997, "A104": 0.01836, "A105": 0.01452, "A106": 0.02145, "A107": 0.01130, "A108": 0.01039, "A109": 0.02164, "A110": 0.02112, "A111": 0.01390, "A112": 0.00898, "A113": 0.01019, "A114": 0.02211, "A115": 0.01361, "A116": 0.01178, "A117": 0.01230, "A118": 0.02043, "A119": 0.01763, "A120": 0.01631, "A121": 0.02056, "A122": 0.01132, "A123": 0.00892, "A124": 0.02118, "A125": 0.03214, "A126": 0.01164, "A127": 0.01790, "A128": 0.02262, "A129": 0.01914, "A130": 0.01238, "A131": 0.01206, "A132": 0.02444, "A133": 0.02277, "A134": 0.02531, "A135": 0.01071, "A136": 0.02261, "A137": 0.02114, "A138": 0.01141, "A139": 0.02559, "A140": 0.01168, "A141": 0.02167, "A142": 0.01915, "A143": 0.00999, "A144": 0.01666, "A145": 0.01264, "A146": 0.01323, "A147": 0.01697, "A148": 0.01627, "A149": 0.02251, "A150": 0.00961, "A151": 0.00951, "A152": 0.01320, "A153": 0.01363, "A154": 0.00850, "A155": 0.02545, "A156": 0.01146, "A157": 0.01468, "A158": 0.02098, "A159": 0.02782, "A160": 0.01360, "A161": 0.00741, "A162": 0.01388, "A163": 0.01865, "A164": 0.03118, "A165": 0.01251, "A166": 0.01324, "A167": 0.01451, "A168": 0.01012, "A169": 0.01599, "A170": 0.02621, "A171": 0.01428, "A172": 0.02113, "A173": 0.01093, "A174": 0.02234, "A175": 0.02168, "A176": 0.00874, "A177": 0.01615, "A178": 0.02712, "A179": 0.01216, "A180": 0.00958, "A181": 0.02264, "A182": 0.01471, "A183": 0.01361, "A184": 0.01076, "A185": 0.02443, "A186": 0.02629, "A187": 0.01494, "A188": 0.01924, "A189": 0.01450, "A190": 0.02023, "A191": 0.01030, "A192": 0.01280, "A193": 0.01917, "A194": 0.01192, "A195": 0.01214, "A196": 0.00986, "A197": 0.01204, "A198": 0.01392, "A199": 0.01772, "A200": 0.00853, "A201": 0.02005, "A202": 0.01367, "A203": 0.01828, "A204": 0.01698, "A205": 0.02558, "A206": 0.01251, "A207": 0.00809, "A208": 0.01600, "A209": 0.01617, "A210": 0.02339, "A211": 0.01126, "A212": 0.01126, "A213": 0.02619, "A214": 0.01398, "A215": 0.02345, "A216": 0.01169, "A217": 0.03152, "A218": 0.02620, "A219": 0.02057, "A220": 0.02191, "A221": 0.01633, "A222": 0.00922, "A223": 0.01615, "A224": 0.01589, "A225": 0.01616, "A226": 0.01528, "A227": 0.01995, "A228": 0.01110, "A229": 0.02394, "A230": 0.00915, "A231": 0.01306, "A232": 0.00866, "A233": 0.01323, "A234": 0.02399, "A235": 0.01682, "A236": 0.01479, "A237": 0.01260, "A238": 0.01013, "A239": 0.01751, "A240": 0.01507, "A241": 0.01387, "A242": 0.00882, "A243": 0.01039, "A244": 0.01920, "A245": 0.02228, "A246": 0.02166, "A247": 0.02741, "A248": 0.02922, "A249": 0.01452, "A250": 0.01570, "A251": 0.01575, "A252": 0.01075, "A253": 0.02713, "A254": 0.00849, "A255": 0.00981, "A256": 0.01404, "A257": 0.01282, "A258": 0.02621, "A259": 0.01574, "A260": 0.00821, "A261": 0.00910, "A262": 0.01040, "A263": 0.01658, "A264": 0.01085, "A265": 0.02508, "A266": 0.01578, "A267": 0.02742, "A268": 0.01835, "A269": 0.01090, "A270": 0.02052, "A271": 0.00936, "A272": 0.02380, "A273": 0.01772, "A274": 0.01450, "A275": 0.03210, "A276": 0.01069, "A277": 0.00869, "A278": 0.01105, "A279": 0.00778, "A280": 0.01677, "A281": 0.01777, "A282": 0.01772, "A283": 0.01083, "A284": 0.01172, "A285": 0.02252, "A286": 0.00923, "A287": 0.01099, "A288": 0.01543, "A289": 0.01973, "A290": 0.01784, "A291": 0.03213, "A292": 0.01402, "A293": 0.01003, "A294": 0.01730, "A295": 0.01641, "A296": 0.01146, "A297": 0.01298, "A298": 0.01889, "A299": 0.01053, "A300": 0.01389}
# VOL5-END


def group_of(c):
    x = ACC.get(c, .5)
    return "smart" if x > .52 else "dumb" if x < .48 else "noise"


class Dealer:
    def __init__(self, lean_mult=1.0, edge_k=1.0, lean_cap=0.5, soft=0.6, chunk_bp=2.0, room=0.9, hold_s=12.5, fade=1, rho_in=1.0, adapt=1, adapt_tol=2500.0, adapt_min=0.2,
                 buy=0, buy_frac=0.3, buy_seed=2000.0, buy_cap=15.0, buy_pct=10.0, limit=1, pool=1.0,
                 e_dumb=2.0, f_dumb=-6.0, e_noise=6.0, f_noise=2.0, learn=1, quote_smart=0, end_intervals=3,
                 detect_indep=45, fast=1, net=1, skew_bp=4.0, skew_away=1.0):
        self.lean_mult, self.edge_k, self.lean_cap, self.soft = lean_mult, edge_k, lean_cap, soft
        self.chunk_bp, self.room, self.end_intervals = chunk_bp, room, end_intervals
        self.hold_s, self.fade, self.rho_in = hold_s, fade, rho_in
        self.adapt, self.adapt_tol, self.adapt_min = adapt, adapt_tol, adapt_min
        # buy=1: pay for extra orders (linear scoring, ROUND6_FINDINGS 3i). Subsidy spent <= buy_frac x positive PnL +
        # buy_seed; each order at most buy_cap through fair, bidding the buy_pct percentile of rivals' winning edges.
        self.buy, self.buy_frac, self.buy_seed, self.buy_cap, self.buy_pct = buy, buy_frac, buy_seed, buy_cap, buy_pct
        self.spent = 0.0
        self.pnl = 0.0
        self.limit = limit                      # limit prices on lean entries
        self.pool = pool                        # weight of the legs' share of a formula product's signal
        self.pending = deque()                  # per trades batch sent: product -> lean lots (undone if refused)
        self.gin = None
        self.qroom = ({}, {})
        self.lean_pnl = 0.0                     # the lean book marked to the screen, after its real fill costs
        self.lean_frac = {}                     # product -> share of our last trade there that was lean
        self.scale = 1.0                        # lean size multiplier: 1 while the lean pays, down to adapt_min if not
        self.detect_indep = detect_indep
        self.fast = fast
        self.net, self.skew_bp, self.skew_away = net, skew_bp, skew_away   # skew_away 0: discount-only      # net: lean absorbs same-way inventory; skew: quotes priced by target
        self.base = {"dumb": e_dumb, "noise": e_noise}
        self.floor = {"dumb": f_dumb, "noise": f_noise}
        self.learn, self.quote_smart = learn, quote_smart
        self.ready = False
        self.signals = deque()                  # (interval, product index, signed expected move as a fraction)
        self.seen = set()
        self.rival = {"dumb": deque(maxlen=400), "noise": deque(maxlen=400)}
        self.qinfo = {}                         # order_id -> (fair, dir, group) at our last quote
        self.lean = None
        self.last_px = None
        self.last_ver = -1
        self.me = None
        self.dead = False
        self.clock = 0                          # clock moves seen (ticks and boundaries)
        self.traded_at = -1                     # clock move of our last exchange trade: at most one trade per clock move

    # ---------------- set-up and state ----------------
    def _setup(self, market):
        prods = market["products"]
        self.ids = sorted(prods)
        self.ix = {p: i for i, p in enumerate(self.ids)}
        n = len(self.ids)
        f = lambda key, d=0.0: np.array([float(prods[p].get(key) or d) for p in self.ids])
        self.k = f("liquidity", 1e9)
        self.hl = f("impact_half_life", 1e9)
        self.fee = f("fee_rate")
        self.lim_i = np.array([float(prods[p].get("interval_max_long") or prods[p].get("max_long") or 1e9) for p in self.ids])
        self.lim_s = np.array([float(prods[p].get("max_long") or 1e9) for p in self.ids])
        self.vol = np.array([VOL5.get(p, 0.02) for p in self.ids])
        self.indep = np.array([prods[p].get("liquidity", 0) and p in VOL5 and int(p[1:]) <= 50 for p in self.ids], bool)
        if self.indep.sum() < 10:                # unknown universe: fall back to the most liquid fifth
            self.indep = self.k >= np.quantile(self.k, 0.8)
        self.detect_indep = min(self.detect_indep, int(0.9 * self.indep.sum()))
        self.I = np.zeros(n)
        self.lean = np.zeros(n)
        self.groups = []
        for g in market.get("groups") or ():
            w = np.zeros(n)
            for p, x in g["weights"].items():
                if p in self.ix:
                    w[self.ix[p]] = x
            lim = g.get("interval_limit") or g.get("limit")
            if lim is not None:
                self.groups.append((w, float(lim), float(g.get("limit") or lim)))
        info = market.get("round") or {}
        self.n_int = int(info.get("NUM_INTERVALS") or 400)
        # lots per unit of |2x - 1|: (E - round trip) x k / 2, E = edge_k x .798 x |2x - 1| x VOL5
        self.move = self.edge_k * 0.798 * self.vol
        # pooling (ROUND6_FINDINGS 7): an informed RFQ on a formula product p also predicts each resolved leg b. With
        # independent legs, E[r_b | r_p] = beta r_p, beta = s_b sigma_b^2 / sigma_p^2, s_b = w_b P_b / P_p (value share).
        self.legs = {}
        for p, expo in RES.items():
            j = self.ix.get(p)
            if j is None:
                continue
            self.legs[j] = [(self.ix[b], w) for b, w in expo.items() if b in self.ix]
        self.chunk = np.maximum(1.0, np.floor(self.chunk_bp * 1e-4 * self.k))   # lots whose walk is ~chunk_bp / 2 bp
        self.rho = 1 - 0.5 ** (self.hold_s / self.hl)
        self.ready = True

    def _prices(self, market):
        """Advance the impact estimate to this price version. Called by quote() and hedge() on every update."""
        ver = market.get("price_version", 0)
        px = np.array([float(market["prices"][p]) for p in self.ids])
        if self.last_px is not None and ver != self.last_ver:
            if self.lean is not None:
                self.lean_pnl += float(self.lean @ (px - self.last_px))   # every move, ticks and impacts alike
            ch = px != self.last_px
            nch = int(ch.sum())
            # a clock move shifts nearly every independent (~34 bp, always past a tick); a trade batch only what it traded
            if int(ch[self.indep].sum()) >= self.detect_indep:   # clock tick (or boundary): impacts decay 0.5 s
                self.I *= 0.5 ** (0.5 / self.hl)
                self.clock += 1
            elif nch:                            # an exchange trade by someone: its products moved
                self.I[ch] += np.log(px[ch] / self.last_px[ch])
        self.last_px, self.last_ver = px, ver
        self.px = px
        self.fair = px * np.exp(-self.I)
        self.interval = int(market.get("interval_id", 0))
        while self.signals and self.signals[0][0] <= self.interval - HORIZON:
            self.signals.popleft()
        if self.adapt:
            self.scale = 1.0 if self.lean_pnl >= 0 else max(self.adapt_min, 1.0 + self.lean_pnl / self.adapt_tol)

    def _signal(self, o):
        """Register an RFQ's signal once (its interval is the current one)."""
        if o["order_id"] in self.seen:
            return
        self.seen.add(o["order_id"])
        x = ACC.get(o["customer_id"])
        j = self.ix.get(o["product_id"])
        if x is None or j is None:
            return
        d = 1 if o["side"] == "BUY" else -1
        e = d * (2 * x - 1) * self.move[j]
        self.signals.append((self.interval, j, e))
        if self.pool and j in self.legs:
            pj = self.px[j]
            for b, w in self.legs[j]:
                beta = w * self.px[b] / pj * self.vol[b] ** 2 / self.vol[j] ** 2
                eb = self.pool * beta * e                                    # e is r_p's expected move
                if abs(eb) > 1e-5:
                    self.signals.append((self.interval, b, eb))


    def _targets(self, ahead=0):
        """(enter, keep) lean targets in lots: enter up to (|G| - c) k / 2, keep up to (|G| + fee) k / 2.
        ahead=1: as they will be at the next interval (one more interval of every signal used up)."""
        E = np.zeros(len(self.ids))
        t = self.interval + ahead
        for s0, j, e in self.signals:
            if t - s0 < HORIZON:
                E[j] += e * (HORIZON - (t - s0)) / HORIZON
        if self.adapt:
            E *= self.scale
        G = E - (self.rho * self.I if self.fade else 0.0)
        # entering: the crowd that pushed the price also exits with us, so count all of the visible impact as lost
        Gin = E - self.rho_in * self.I
        Gin = np.where(np.sign(Gin) == np.sign(G), np.sign(Gin) * np.minimum(np.abs(Gin), np.abs(G)), 0.0)
        enter = np.sign(Gin) * np.maximum(0.0, np.abs(Gin) - 4 * self.fee) * self.k / 2 * self.lean_mult
        keep = np.sign(G) * np.maximum(0.0, np.abs(G) + self.fee) * self.k / 2 * self.lean_mult
        self.gin = np.abs(Gin)
        cap = self.lean_cap * self.lim_i
        if self.n_int - self.interval < self.end_intervals:
            cap = np.minimum(cap, self.lean_cap * self.lim_s)
        return np.clip(enter, -cap, cap), np.clip(keep, -cap, cap)

    # ---------------- callbacks ----------------
    def hedge(self, market, portfolio):
        try:
            if self.dead:
                return []
            if not self.ready:
                self._setup(market)
            self._prices(market)
            if self.traded_at == self.clock:     # our own trade's impact update re-calls hedge(): wait for the next clock move
                return []
            return self._plan(market, portfolio, lean_only=False)
        except Exception:
            return []

    def on_market(self, market, portfolio, exchange):
        """fast=1: at a new interval's market (it carries the new RFQs) send the lean at once. The runner calls on_market
        before quote(), the fills, every customer result and the portfolio, so this beats a lean sent from hedge()."""
        try:
            if not self.fast or self.dead or market.get("closing"):
                return None
            if not self.ready:
                self._setup(market)
            self._prices(market)
            if self.traded_at == self.clock:
                return None
            for o in market.get("active_orders") or ():
                self._signal(o)
            # ONE batched action: exchange.buy() per product would send a message per product (a price update each, and
            # the runner stops a bot that returns more than 200 actions from one call)
            return trades_action(self._plan(market, portfolio, lean_only=True))
        except Exception:
            return None

    def _plan(self, market, portfolio, lean_only):
        if True:
            pos = np.array([float(portfolio["positions"].get(p, 0.0)) for p in self.ids])
            closing = bool(market.get("closing"))
            if closing:
                want = -self.lean
            else:
                enter, keep = self._targets()
                L = self.lean
                # move to enter when short of it (or on the wrong side), back to keep when beyond it, else hold
                short_of = np.where(enter >= 0, L < enter, L > enter)
                beyond = np.where(keep >= 0, (L > keep) | (L < 0), (L < keep) | (L > 0))
                want = np.where(short_of, enter - L, np.where(beyond, np.where(np.sign(L) == np.sign(keep), keep - L, enter - L), 0.0))
                want = np.round(want)
                if self.net:                     # customer inventory already pointing the lean's way IS lean: absorb it,
                    inv = pos - self.lean        # so the exchange trades only what the net book lacks (entries and exits)
                    a = np.where(np.sign(inv) == np.sign(want), np.sign(want) * np.minimum(np.abs(inv), np.abs(want)), 0.0)
                    self.lean += a
                    want = want - a
            inv = pos - self.lean
            end = closing or self.n_int - self.interval < self.end_intervals
            cap = (0.9 * self.lim_s) if end else self.soft * self.lim_i
            after = pos + want
            over = np.where(after > cap, cap - after, np.where(after < -cap, -cap - after, 0.0))   # inventory unwind
            step = np.clip(over, -self.chunk, self.chunk) if not closing else over
            if lean_only:
                step = np.zeros_like(step)
            elif not end:                          # unwind into a screen pushed our way, not against us, unless near the limit
                hard = np.abs(after) > 0.85 * self.lim_i
                step = np.where((np.sign(step) * self.I > 1e-4) & ~hard, 0.0, step)
            trade = np.round(want + step)
            pre = trade.copy()
            # never trade further past the interval limit, or a group's. From on_market the match's fills are still on
            # their way (the runner sends them after the market), so assume every quote of the last interval filled.
            lo, sh = pos.copy(), pos.copy()
            if lean_only:
                for p, v in self.qroom[0].items():
                    if p in self.ix:
                        lo[self.ix[p]] += v
                for p, v in self.qroom[1].items():
                    if p in self.ix:
                        sh[self.ix[p]] += v
                self.qroom = ({}, {})
            trade = np.clip(trade, np.minimum(0.0, -self.lim_i * self.room - sh), np.maximum(0.0, self.lim_i * self.room - lo))
            for w, lim, _ in self.groups:
                gnow = float(w @ pos)
                gnew = float(w @ (pos + trade))
                if abs(gnew) > lim * self.room and abs(gnew) > abs(gnow):
                    trade[w != 0] = 0.0
            # Snap exchange quantities to product lot sizes before accounting.
            for j in np.nonzero(trade)[0]:
                spec_j = market['products'].get(self.ids[j], {})
                lot_j = max(1.0, float(spec_j.get('lot_size') or 1.0))
                qty_j = math.floor((abs(trade[j]) + 1e-8) / lot_j) * lot_j
                trade[j] = math.copysign(qty_j, trade[j])
            out = []
            if trade.any():
                self.traded_at = self.clock
            self.lean += want + (trade - pre)       # what limits clipped comes off the lean part
            for j in np.nonzero(trade)[0]:
                self.lean_frac[self.ids[j]] = min(1.0, abs(want[j]) / max(1e-9, abs(want[j]) + abs(step[j])))
            batch = {}
            for j in np.nonzero(trade)[0]:
                q = float(abs(trade[j]))
                side = "BUY" if trade[j] > 0 else "SELL"
                pure_entry = step[j] == 0 and want[j] != 0 and abs(self.lean[j]) > abs(self.lean[j] - want[j])
                if self.limit and pure_entry and not closing:
                    # a lean entry: refuse to pay a push that landed before us (a faster racer) beyond half the edge
                    sgn = 1.0 if trade[j] > 0 else -1.0
                    # average fill of q lots ~ P e^((q + 1) / 2k); + one tick of published-price rounding; + half the edge
                    slack = (q + 1) / (2 * self.k[j]) + 0.01 / self.px[j] + 0.5 * max(1e-4, float(self.gin[j]) - 4 * self.fee[j])
                    out.append((self.ids[j], side, q, float(self.px[j] * math.exp(sgn * slack))))
                    batch[self.ids[j]] = float(want[j])
                else:
                    out.append((self.ids[j], side, q))
            if out:
                self.pending.append(batch)          # acks come back in send order
            return out

    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            if self.dead:
                return out
            if not self.ready:
                self._setup(market)
            self._prices(market)
            for o in orders:
                self._signal(o)
            pos = {p: float(v) for p, v in portfolio["positions"].items()}
            self.pnl = float(portfolio.get("pnl", 0.0))
            room_buy = self.buy_frac * max(0.0, self.pnl) + self.buy_seed - self.spent if self.buy else 0.0
            D = self._targets(ahead=1)[0] if self.skew_bp else None
            # most valuable first: dumb, then noise; smart declined
            rank = {"dumb": 0, "noise": 1, "smart": 2}
            longroom, shortroom = {}, {}
            gcum = [0.0] * len(self.groups)
            gpos = [float(sum(w[self.ix[p]] * v for p, v in pos.items() if p in self.ix)) for w, _, _ in self.groups]
            for o in sorted(orders, key=lambda o: rank[group_of(o["customer_id"])]):
                g = group_of(o["customer_id"])
                if g == "smart" and not self.quote_smart:
                    continue
                p = o["product_id"]
                j = self.ix.get(p)
                if j is None:
                    continue
                q = float(o["quantity"])
                d = 1 if o["side"] == "BUY" else -1                         # customer BUY: we sell q
                signed = -d * q
                lim = self.lim_i[j] * self.room
                if self.n_int - self.interval < self.end_intervals:
                    lim = min(lim, self.lim_s[j])
                x = pos.get(p, 0.0)
                if signed > 0:
                    used = longroom.get(p, 0.0)
                    if x + used + signed > lim:
                        continue
                else:
                    used = shortroom.get(p, 0.0)
                    if x + used + signed < -lim:
                        continue
                bad = False
                for gi, (w, glim, _) in enumerate(self.groups):
                    if w[j] and abs(gpos[gi] + gcum[gi] + w[j] * signed) > glim * self.room:
                        bad = True
                if bad:
                    continue
                e = self._edge(g)
                if D is not None:                # worth more if the fill moves us toward next interval's target
                    xe = x + (longroom.get(p, 0.0) if signed > 0 else shortroom.get(p, 0.0))
                    gain = abs(xe - D[j]) - abs(xe + signed - D[j])
                    e -= self.skew_bp * gain / q * (1.0 if gain > 0 else self.skew_away)
                if room_buy > 0 and len(self.rival[g]) >= 30:            # buy the order if it is cheap enough
                    beat = float(np.percentile(np.array(self.rival[g]), self.buy_pct)) - 0.3
                    cost = max(0.0, -beat) * 1e-4 * float(self.fair[j]) * q
                    if beat < e and cost <= self.buy_cap:
                        e = beat
                        room_buy -= cost
                fair = float(self.fair[j])
                price = fair * (1 + d * e * 1e-4)
                price = math.ceil(price * 100 - 1e-9) / 100 if d > 0 else math.floor(price * 100 + 1e-9) / 100
                if price <= 0:
                    continue
                out[o["order_id"]] = price
                self.qinfo[o["order_id"]] = (fair, d, g)
                if signed > 0:
                    longroom[p] = longroom.get(p, 0.0) + signed
                else:
                    shortroom[p] = shortroom.get(p, 0.0) + signed
                for gi, (w, _, _) in enumerate(self.groups):
                    if w[j]:
                        gcum[gi] += w[j] * signed
            self.qroom = (longroom, shortroom)       # worst-case fills of these quotes, for on_market's lean
            return out
        except Exception:
            return {o["order_id"]: None for o in orders}

    def on_fill(self, fill, portfolio, exchange):
        """Customer fills: the subsidy paid through our fair (for the buy budget). Charge each exchange fill's real cost (walk from the published price before it, and the fee) to the lean book
        in proportion to the lean share of that trade."""
        try:
            if fill.get("source") == "customer" and self.buy:
                info = self.qinfo.get(fill.get("order_id"))
                if info is not None:
                    fair, d, _ = info
                    self.spent += max(0.0, -d * (fill["price"] - fair) * fill["quantity"])
            if fill.get("source") == "exchange" and fill.get("price_before"):
                sq = fill["quantity"] if fill["side"] == "BUY" else -fill["quantity"]
                cost = sq * (fill["price_before"] - fill["price"]) - fill.get("fee", 0.0)
                self.lean_pnl += self.lean_frac.get(fill["product_id"], 0.0) * cost
        except Exception:
            pass
        return None

    def _edge(self, g):
        base, floor = self.base[g], self.floor[g]
        r = self.rival[g]
        if not self.learn or len(r) < 30:
            return base
        beat = float(np.percentile(np.array(r), 30)) - 0.3
        return max(floor, min(base, beat))

    def on_ack(self, ack):
        """A lean entry refused by its limit price never happened: take it out of the lean book."""
        try:
            if self.pending and "executions" in ack:
                done = {f.get("product_id") for f in ack.get("executions") or ()}
                for p, w in self.pending.popleft().items():
                    if p not in done:
                        self.lean[self.ix[p]] -= w
        except Exception:
            pass
        return None

    def on_customer_result(self, result):
        try:
            info = self.qinfo.pop(result.get("order_id"), None)
            if info is None or not result.get("winner") or result.get("traded"):
                return
            fair, d, g = info
            if g in self.rival and result.get("price"):
                self.rival[g].append(d * (float(result["price"]) - fair) / fair * 1e4)
        except Exception:
            pass

# Shared-CPU fast market lean / direct-price undercut hybrid.
_LeanBase = Dealer
class Dealer(_LeanBase):
    def __init__(self, rival_lr=0.20, rival_undercut_bps=0.25, **kwargs):
        cfg = dict(lean_mult=0.82, edge_k=0.94, lean_cap=0.33,
                   soft=0.58, room=0.78, hold_s=11.0, adapt=1,
                   adapt_tol=1900.0, adapt_min=0.3,
                   fast=1, limit=1, net=1, skew_bp=4.6,
                   e_dumb=2.7, e_noise=6.2, f_dumb=-4.2, f_noise=2.0,
                   buy=0, quote_smart=0, end_intervals=5)
        cfg.update(kwargs)
        super().__init__(**cfg)
        self._rival_lr = float(rival_lr)
        self._rival_undercut = float(rival_undercut_bps)
        self._rival_target = {}
        self._rival_n = {}
        self._tracked = {}

    def quote(self, orders, market, portfolio):
        output = super().quote(orders, market, portfolio)
        if not self.ready:
            return output
        try:
            for o in orders:
                oid = o['order_id']
                original = output.get(oid)
                if original is None:
                    continue
                cid, pid = o['customer_id'], o['product_id']
                b = (cid, 0 if o['quantity'] <= 2 else (1 if o['quantity'] <= 4 else 2))
                i = self.ix[pid]
                fair = float(self.fair[i])
                side = 1 if o['side'] == 'BUY' else -1
                self._tracked[oid] = (int(self.interval), b, fair, side)
                if self._rival_n.get(b, 0) < 6:
                    continue
                margin = self._rival_target[b]
                floor = self.floor.get(group_of(cid), 2.0)
                # Do not quote informed flow or aggressively cross estimated
                # adverse selection/fee floor; super() already checks risk.
                margin = max(floor + 0.65, margin)
                target = fair * (1.0 + side * margin * 1e-4)
                if (side > 0 and target < original) or (side < 0 and target > original):
                    tick = float(market['products'][pid].get('tick_size') or 0.01)
                    price = math.ceil(target / tick - 1e-9) * tick if side > 0 else math.floor(target / tick + 1e-9) * tick
                    if price > 0:
                        output[oid] = float(round(price, 8))
            if len(self._tracked) > 4000:
                iv = int(self.interval)
                self._tracked = {k: v for k,v in self._tracked.items() if v[0] >= iv-4}
        except Exception:
            pass
        return output

    def on_customer_result(self, result):
        try:
            rec = self._tracked.pop(result.get('order_id'), None)
            if rec is not None and not result.get('traded') and result.get('winner') is not None:
                _, bucket, fair, side = rec
                px = next((result[k] for k in ('winning_price','price','winner_price','fill_price','clearing_price') if result.get(k) is not None), None)
                if px is not None and fair > 0:
                    bp = side * (float(px) / fair - 1.0) * 1e4 - self._rival_undercut
                    if math.isfinite(bp) and -10.0 < bp < 45.0:
                        old = self._rival_target.get(bucket, bp)
                        self._rival_target[bucket] = (1-self._rival_lr)*old + self._rival_lr*bp
                        self._rival_n[bucket] = self._rival_n.get(bucket, 0) + 1
        except Exception:
            pass
        return super().on_customer_result(result)
