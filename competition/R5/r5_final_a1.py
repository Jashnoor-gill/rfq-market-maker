"""Round 5 bot (ported from the attached R4 bot; R5 rules/vol/customers regenerated): joint gap engine on the exchange + every RFQ quoted off the exchange price.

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
    'P031': 'LAST_PRICE',
    'P032': 'LAST_PRICE',
    'P033': 'LAST_PRICE',
    'P034': 'LAST_PRICE',
    'P035': 'LAST_PRICE',
    'P036': 'LAST_PRICE',
    'P037': 'LAST_PRICE',
    'P038': 'LAST_PRICE',
    'P039': 'LAST_PRICE',
    'P040': 'LAST_PRICE',
    'P041': 'LAST_PRICE',
    'P042': 'LAST_PRICE',
    'P043': 'LAST_PRICE',
    'P044': 'LAST_PRICE',
    'P045': 'LAST_PRICE',
    'P046': 'LAST_PRICE',
    'P047': 'LAST_PRICE',
    'P048': 'LAST_PRICE',
    'P049': 'LAST_PRICE',
    'P050': 'LAST_PRICE',
    'P051': 'P007 - 0.5*P020 + 312.66',
    'P052': '0.5*P051 + 1.5*P049 + 0.5*P013 + 16.75',
    'P053': '1.5*P051 + 2*P033 + 1.5*P005 + 1.5*P011',
    'P054': 'P022 + 0.25*P004 + 0.5*P030 + 1.5*P052',
    'P055': '0.5*P053 + 0.25*P044 + 2*P024 + 1.5*P014',
    'P056': '0.5*P041 + 1.5*P051 + 2*P031 + rand(-10, 10)',
    'P057': '1.5*P055 + 0.25*P017 + P039 + 1.5*P012 + 1.5*P053',
    'P058': 'P054 + 0.5*P053 + 14.43',
    'P059': '1.5*P058 + 0.5*P029 + 32.08',
    'P060': '0.5*P006 + 0.25*P056 + 0.25*P058 + 2*P009',
    'P061': 'P034 + 0.5*P055 + P057 + P037 + 0.25*P044',
    'P062': 'P037 - P051 + 1319.9',
    'P063': '0.5*P010 + 1.5*P059 + 0.5*P055 + 0.5*P049 + 2*P050',
    'P064': '2*P038 + rand(-5, 5)',
    'P065': '0.25*P059 + 0.25*P051',
    'P066': 'P033 + 2*P040 + 0.25*P031 + rand(0, 10)',
    'P067': 'P034 - 0.25*P060 + 946.75',
    'P068': '0.25*P022 + 2*P060 + 0.25*P066',
    'P069': '1.5*P055 + P002',
    'P070': '0.5*P065 + 1.5*P060 + 2*P007 + 0.5*P014',
    'P071': '2*P047 + 0.5*P012',
    'P072': '0.25*P006 + 1.5*P001 + 0.25*P066',
    'P073': '3*P001',
    'P074': 'P050 + 0.5*P059 + P022 + 33.07',
    'P075': '0.25*P067 + 2*P066 + 2*P074 + 0.5*P072',
    'P076': '0.25*P026 + P054 + P002 + 2*P007 + 0.25*P033 + rand(0, 10)',
    'P077': '0.25*P062 + 0.25*P032 + 19.75',
    'P078': '1.5*P071',
    'P079': '2*P014',
    'P080': '2*P044 + 2*P028 + 2*P014',
    'P081': 'P080 - 0.25*P015 + 7.94',
    'P082': 'P002 + P045 + 0.25*P010 + rand(-10, 10)',
    'P083': '0.25*P013 + 0.5*P020 + 2*P022 + 0.25*P053 + 1.5*P016',
    'P084': '1.5*P052 + 0.25*P081 + P015 + 9.99',
    'P085': '3*P003',
    'P086': '0.25*P049 + 0.25*P063 + P002',
    'P087': 'P044 + 0.5*P011 + 1.5*P018 + 0.5*P064 + 27.34 + rand(0, 63)',
    'P088': '0.25*P034 + 0.5*P047 + 1.5*P064',
    'P089': '2*P009 + 0.5*P005 + 1.5*P077 + 45.26 + rand(-10, 10)',
    'P090': '2*P046 + 2*P056 + P051 + P073 + 15.3',
    'P091': '1.5*P034 + P053 + 1.5*P017 + 1.5*P001 + P025 + 23.84',
    'P092': 'P045 + 1.5*P050',
    'P093': '1.5*P039 + 0.5*P042 + 1.5*P012 + 1.5*P015 + 10.89',
    'P094': '3*P021',
    'P095': 'P094 + 0.25*P093 + P084 + 36.82',
    'P096': '1.5*P016 + 2*P021 + 0.5*P031 + 2*P068 + P053',
    'P097': '1.5*P014 + 0.5*P062 + 1.5*P091 + P046',
    'P098': 'P041 - 0.25*P078 + 680.03',
    'P099': 'P052 + P067',
    'P100': '3*P011',
    'P101': '0.5*P008',
    'P102': '1.5*P021 + 2*P066 + 0.25*P014 + 18.16',
    'P103': 'P096 - 0.25*P020 + 10.44',
    'P104': '0.25*P005 + 2*P066 + 0.5*P013 + 1.5*P057 + 1.5*P031 + 27.39',
    'P105': '0.25*P041 + 1.5*P081 + 0.25*P030 + rand(-5, 5)',
    'P106': '1.5*P012 + 0.5*P011',
    'P107': '2*P105 + 1.5*P096 + 2*P002 + P075',
    'P108': '2*P039 + 0.25*P023 + P030',
    'P109': '2*P021',
    'P110': '2*P003 + 2*P086 + P106 + 1.5*P107 + 13.88',
    'P111': '0.5*P011 + 1.5*P012 + 2*P063 + P078',
    'P112': 'P103 - 0.5*P082 + 13.23',
    'P113': '1.5*P084 + P045',
    'P114': 'P030 + P093 + rand(-5, 5)',
    'P115': '0.25*P018 + 0.25*P088 + P022 + 0.25*P004',
    'P116': '2*P103 + 1.5*P023 + rand(0, 20)',
    'P117': 'P014 - 0.5*P021 + 138.49',
    'P118': 'P037 + 0.5*P020 + 0.5*P033',
    'P119': '0.25*P005 + 0.25*P063 + 1.5*P037 + 46.6',
    'P120': '3*P078 + rand(-105, 105)',
    'P121': '2*P068 + 0.5*P107 + 2*P097',
    'P122': 'P037 - 0.5*P106 + 582.24 + rand(-29, 29)',
    'P123': '0.5*P041 + 0.5*P039 + P046 + 0.25*P031 + 2*P043',
    'P124': '1.5*P040 + P022 + 0.25*P061 + 2*P042 + 0.5*P046',
    'P125': '1.5*P015 + 2*P096 + 0.25*P100 + 0.25*P094',
    'P126': '0.5*P025 + rand(0, 20)',
    'P127': 'P068 - 0.5*P045 + 12.97 + rand(-10, 10)',
    'P128': 'P068 - 0.25*P098 + 100.93',
    'P129': '2*P054',
    'P130': 'P003 - P030 + 476.84',
    'P131': '2*P030 + 1.5*P121 + 2*P002 + 2*P008 + 0.5*P064',
    'P132': 'P002 - P042 + 214.68',
    'P133': '2*P061 + 1.5*P033 + 0.25*P005 + 1.5*P110 + 0.25*P036',
    'P134': '0.5*P034',
    'P135': '2*P046',
    'P136': '2*P111 + rand(-1099, 1100)',
    'P137': 'P132 - 0.5*P031 + 300.53 + rand(-23, 24)',
    'P138': '0.5*P036',
    'P139': '0.5*P041',
    'P140': '0.5*P042 + 0.5*P003 + 1.5*P127 + P007 + 1.5*P102 + 22.6 + rand(0, 517)',
    'P141': 'P025 - 0.25*P095 + 1474.85',
    'P142': '0.25*P037 + 2*P111',
    'P143': 'P008 - 0.5*P036 + 219.01',
    'P144': 'P134 - P034 + 496.58',
    'P145': 'P092 - 0.25*P050 + 91.43',
    'P146': 'P088 + 0.5*P026 + 0.5*P128 + 2*P006 + 23.37',
    'P147': 'P016 + 2*P027 + 0.5*P121 + 0.5*P057',
    'P148': '2*P119 + P029 + rand(-5, 5)',
    'P149': '2*P063',
    'P150': '1.5*P034',
    'P151': '2*P088 + 0.5*P036 + 1.5*P114 + 2*P044 + 1.5*P136',
    'P152': '1.5*P046 + 1.5*P038 + P044',
    'P153': '0.5*P019',
    'P154': '1.5*P074 + 0.25*P039 + P052 + 1.5*P151 + 8.7 + rand(-2783, 2783)',
    'P155': '3*P045 + rand(-10, 10)',
    'P156': '1.5*P005 + 1.5*P007 + 29.62',
    'P157': 'P120 - 0.5*P033 + 9',
    'P158': '0.5*P002 + 0.25*P013 + 14.65',
    'P159': 'P045 + 1.5*P114 + 1.5*P038',
    'P160': '0.25*P031 + P080 + 0.5*P021 + P073 + 1.5*P006 + 34.25',
    'P161': 'P079 - 0.5*P043 + 18.88 + rand(0, 20)',
    'P162': '0.5*P139 + 0.25*P102 + 0.25*P078 + 0.25*P055',
    'P163': 'P023 + P036 + 1.5*P076 + 2*P042 + P105',
    'P164': '1.5*P130',
    'P165': '1.5*P133 + 1.5*P110 + P047',
    'P166': 'P046 + 2*P019 + 0.25*P008 + 0.5*P125',
    'P167': '2*P013 + P012 + 1.5*P140 + rand(-5, 5)',
    'P168': '0.5*P006',
    'P169': '0.25*P017 + P048 + 0.25*P007 + P035 + P038',
    'P170': '0.5*P028 + P010 + 1.5*P048',
    'P171': '0.5*P159 + 0.25*P024 + 0.25*P129 + rand(-54, 55)',
    'P172': '0.25*P007 + P004 + 0.5*P033 + 0.5*P014 + 1.5*P060',
    'P173': 'P017 + 0.5*P042',
    'P174': '2*P010',
    'P175': '2*P060',
    'P176': '0.5*P013 + 1.5*P024 + 0.25*P147 + 2*P026 + 1.5*P167',
    'P177': '2*P137',
    'P178': '1.5*P081 + 1.5*P145 + P006',
    'P179': '0.5*P036 + 2*P057 + 0.25*P018 + 0.25*P038 + P008 + 49.47',
    'P180': '0.25*P047 + 1.5*P008 + 0.5*P001 + 0.25*P014 + 0.25*P009',
    'P181': '0.5*P076',
    'P182': 'P031 - P004 + 609.71',
    'P183': '3*P003',
    'P184': '0.25*P139 + 0.5*P113',
    'P185': '0.5*P027 + rand(0, 10)',
    'P186': '3*P170',
    'P187': 'P039 + 0.25*P142 + 2*P038 + 1.5*P008 + 2*P028 + rand(-10, 10)',
    'P188': '0.25*P158 + 0.5*P038 + 13.26 + rand(-5, 5)',
    'P189': '0.25*P150 + 1.5*P023 + P021 + P017',
    'P190': '0.5*P001 + P024',
    'P191': '2*P023',
    'P192': '0.25*P176 + 2*P110 + rand(0, 20)',
    'P193': '1.5*P048 + 0.5*P014 + 0.25*P012 + P015 + 1.5*P021 + 33.69',
    'P194': 'P016 + 0.5*P048',
    'P195': '3*P052',
    'P196': '3*P030',
    'P197': '0.5*P074',
    'P198': '0.5*P042',
    'P199': '0.25*P033 + 2*P005',
    'P200': '2*P039 + 0.5*P013 + 1.5*P046 + 0.5*P005 + 0.25*P028 + 44.78',
    'P201': '1.5*P167',
    'P202': '0.5*P030 + 2*P069 + P020 + rand(-5, 5)',
    'P203': 'P102 - 0.5*P025 + 14.8',
    'P204': '0.5*P007 + 0.25*P037 + 30.39',
    'P205': '1.5*P042',
    'P206': 'P046 - P130 + 1708.74',
    'P207': '1.5*P041 + rand(0, 10)',
    'P208': 'P152 + P095 + P135 + P003 + 11.95',
    'P209': '2*P099',
    'P210': '2*P059 + P162 + 0.25*P123 + 38.39',
    'P211': 'P016 + 0.5*P050 + 0.5*P132',
    'P212': 'P049 - P060 + 3843.02',
    'P213': '1.5*P050 + P006 + P065 + 0.25*P005 + 2*P197',
    'P214': '1.5*P028',
    'P215': '2*P005 + 0.5*P019 + P060 + 2*P169',
    'P216': '2*P063 + 1.5*P045 + P038 + rand(-5, 5)',
    'P217': '1.5*P122 + rand(0, 10)',
    'P218': '2*P024 + 0.25*P021 + 2*P025 + 0.5*P074 + 7.27',
    'P219': 'P030 + 1.5*P167 + P113 + 2*P048',
    'P220': '1.5*P038 + P030 + 0.5*P059 + 0.5*P014 + 24.11',
    'P221': '1.5*P218',
    'P222': '3*P024',
    'P223': '1.5*P048 + 0.5*P012',
    'P224': 'P097 - P001 + 7.31',
    'P225': '3*P100',
    'P226': '2*P077 + 0.5*P013 + 1.5*P211',
    'P227': 'P030 + 1.5*P108 + 2*P166 + P158 + 1.5*P031 + 32.29',
    'P228': 'P171 + 0.5*P025 + 0.25*P028 + 3.97',
    'P229': 'P015 - 0.5*P216 + 20482.1',
    'P230': 'P012 - P077 + 1260.61 + rand(-5, 5)',
    'P231': '0.5*P033 + 0.5*P168 + 0.5*P046',
    'P232': '1.5*P021 + 2*P158 + 2*P028 + 1.5*P047',
    'P233': '3*P156',
    'P234': 'P050 - 0.25*P036 + 82.69',
    'P235': '0.5*P189 + 0.25*P021 + P229 + rand(0, 1564)',
    'P236': '0.5*P013 + 0.5*P004 + rand(0, 20)',
    'P237': 'P139 + 0.25*P166 + 2*P048 + 0.25*P034 + 37.43',
    'P238': '1.5*P033 + 2*P022 + 0.25*P004 + 2*P167 + 45.81',
    'P239': '0.25*P235 + P135',
    'P240': '2*P014 + rand(0, 39)',
    'P241': 'P168 + 0.5*P001 + P069 + P021 + 0.25*P132 + 33.66',
    'P242': 'P016 - 0.25*P042 + 54.62 + rand(-10, 10)',
    'P243': '0.25*P102 + 0.25*P037',
    'P244': '1.5*P158',
    'P245': '0.5*P003',
    'P246': 'P108 - 0.25*P044 + 65.56 + rand(0, 20)',
    'P247': '3*P034',
    'P248': 'P027 - 0.5*P128 + 4106.47 + rand(0, 10)',
    'P249': '2*P004 + 0.25*P008 + 0.25*P149 + P029 + P147 + rand(0, 10)',
    'P250': '2*P002 + 2*P046 + 0.5*P019',
    'P251': '2*P011 + 0.5*P015 + 1.5*P032',
    'P252': '3*P004 + rand(0, 48)',
    'P253': '0.25*P176 + 1.5*P010 + 1.5*P209',
    'P254': '0.25*P098 + 2*P247 + 1.5*P044 + 1.5*P006 + 0.25*P140 + rand(-10, 10)',
    'P255': '0.5*P098 + 0.5*P015 + 0.5*P087 + 0.5*P045',
    'P256': 'P203 - 0.5*P036 + 13.92',
    'P257': '2*P037 + P229',
    'P258': '1.5*P038 + 2*P022 + 0.25*P017 + 0.5*P047',
    'P259': 'P230 + P016 + 0.25*P035 + P006 + 0.5*P177 + 42.64',
    'P260': 'P232 + 2*P163 + 0.25*P032 + 1.5*P214 + 2*P003 + rand(-10, 10)',
    'P261': '0.25*P031 + 1.5*P215 + 1.5*P001',
    'P262': '2*P129 + 0.25*P123 + 0.5*P207 + 35.49',
    'P263': 'P004 + 2*P013 + 1.5*P006 + 0.25*P010 + 36.15',
    'P264': 'P142 - P154 + 217143',
    'P265': 'P028 + 0.25*P055 + 2*P025 + P047 + 28.17',
    'P266': 'P014 - P027 + 264.4 + rand(0, 20)',
    'P267': '1.5*P137 + rand(-5, 5)',
    'P268': '0.5*P003 + 0.5*P034 + 0.25*P095',
    'P269': '2*P236 + 2*P025 + rand(0, 36)',
    'P270': 'P038 - P036 + 450.98',
    'P271': 'P137 - 0.5*P034 + 152.03',
    'P272': '2*P196',
    'P273': '0.25*P037 + 2*P110',
    'P274': '1.5*P016 + P164 + 1.5*P020 + 0.25*P127 + 1.5*P008 + 32.06',
    'P275': '2*P074 + 1.5*P023 + 0.25*P116',
    'P276': '2*P013',
    'P277': '2*P011',
    'P278': 'P103 + 1.5*P243 + P163 + 0.5*P245 + 20.13',
    'P279': '0.5*P008 + 0.25*P077 + 1.5*P016 + 1.5*P042 + 2*P088',
    'P280': '0.5*P131 + 1.5*P008 + 1.5*P011 + 0.25*P200 + 2*P061',
    'P281': 'P249 - P007 + 7.49',
    'P282': 'P123 + 2*P014',
    'P283': '1.5*P021 + 0.25*P042 + P157 + 0.5*P048 + P011 + rand(0, 10)',
    'P284': '1.5*P003',
    'P285': '1.5*P033 + 0.25*P008 + P013 + 1.5*P096',
    'P286': '2*P046',
    'P287': 'P041 - 0.25*P026 + 46.45',
    'P288': '1.5*P215',
    'P289': 'P009 - 0.25*P234 + 205.06',
    'P290': '0.5*P048 + P232 + 0.5*P015 + 2*P047',
    'P291': '0.25*P255 + 0.5*P009 + rand(0, 24)',
    'P292': 'P002 - 0.25*P019 + 57.13 + rand(0, 10)',
    'P293': '0.25*P095 + 1.5*P242 + 0.25*P043 + 0.5*P009',
    'P294': '1.5*P268 + P027',
    'P295': 'P230 + 0.25*P006 + 2*P044 + 0.5*P027 + 17.03',
    'P296': '1.5*P079 + 0.25*P042 + 9.18 + rand(0, 20)',
    'P297': '0.25*P005 + 0.5*P014 + 2*P034 + rand(0, 10)',
    'P298': '3*P258',
    'P299': '2*P050 + 1.5*P155 + P004',
    'P300': '0.25*P020 + P095 + 1.5*P001 + P016 + P296',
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
            # price_version may be absent from the market message: count hedge calls (one per price tick) ourselves
            if market.get("interval_id") != self.iv[0]:
                self.iv = (market.get("interval_id"), 0)
            tick = self.iv[1]                      # 0..9 within the interval; the match follows tick 9
            self.iv = (self.iv[0], tick + 1)
            glide = False
            if self.terminal and not market.get("closing"):   # make_nf terminal: glide the cap to the end limit
                self.close_pv0 = None
                iid = market.get("interval_id")
                if isinstance(iid, int) and iid <= self.n_intervals:
                    utc = (self.n_intervals - iid) * 10 + max(10 - tick, 0)
                    g = min(1.0, max(0.0, (utc - self.final_updates - 1) / max(self.glide_updates, 1)))
                    if g < 1:
                        glide = True
                        lim = np.floor(self.E + (self.L - self.E) * g + 1e-9)
                        hi, lo = lim.copy(), -lim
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
            if self.hold and not market.get("closing") and tick < self.hold_end and not glide:
                hi, lo = np.maximum(hi, x), np.minimum(lo, x)   # a customer-fill breach may stay until the next check
            Wc = self.W if market.get("closing") and self.rand_neutral else self.Wb   # settle rand-neutral
            nf = getattr(self, "net_free", "")
            cc = self.fee * (1 + self.hurdle)
            if self.terminal and market.get("closing"):   # make_nf terminal: cure only, flip at the last update
                pv = tick                          # closing window: ticks since the interval id changed
                if self.close_pv0 is None:
                    self.close_pv0 = 0
                y = np.clip(x, lo, hi)
                if pv - self.close_pv0 >= self.final_updates:
                    y = np.where(d > self.fee, lo, np.where(-d > self.fee, hi, y))
                    y[:self.nb] = np.clip(x[:self.nb], lo[:self.nb], hi[:self.nb])
                lam = np.zeros(Wc.shape[1])
            elif nf and Wc.shape[1] > self.nb:   # make_nf: closing window, keep only the rand-neutral rows
                y, lr = solve(d, x, lo, hi, cc, Wc[:, self.nb:])
                lam = np.concatenate([np.zeros(self.nb), lr])
            elif nf:                           # make_nf: no zero-net-base rows, each product to its limit when |gap| beats the cost
                dl = d - self._lean(market) if self.info_book else d   # make_nf info: lean with labelled flow
                y = np.where(-dl > cc, hi, np.where(dl > cc, lo, np.clip(x, lo, hi)))
                lam = np.zeros(Wc.shape[1])
            else:
                y, lam = solve(d, x, lo, hi, cc, Wc)
            self.red = d - Wc @ lam
            nb = self.nb
            y[nb:] = np.clip(np.round(y[nb:]), lo[nb:], hi[nb:])
            if nf == "open":                   # make_nf: base exposure left open, bases keep what they hold
                y[:nb] = np.clip(np.round(x[:nb]), lo[:nb], hi[:nb])
            else:
                tb = -np.round(self.Wb[nb:].T @ y[nb:])
                if nf and not market.get("closing"):   # make_nf: hedge within base_frac of the limit, rebalance past base_band
                    tb = np.clip(tb, np.ceil(self.base_frac * lo[:nb]), np.floor(self.base_frac * hi[:nb]))
                    xb = np.round(x[:nb])
                    tb = np.where((np.abs(tb - xb) < self.base_band) & (xb >= lo[:nb]) & (xb <= hi[:nb]), xb, tb)
                y[:nb] = np.clip(tb, lo[:nb], hi[:nb])
            self.tgt = y.copy()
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
        best = e
        if len(cand):
            okm = (~cens)[None, :] | (B[None, :] >= cand[:, None])
            nok = okm.sum(1)
            surv = ((B[None, :] > cand[:, None]) & okm).sum(1) / np.maximum(nok, 1)
            sc = np.where(nok >= self.learn_min, surv * (cand - wtp), -np.inf)
            k = int(np.argmax(sc))
            if np.isfinite(sc[k]):
                best = float(cand[k])
        return best

    def on_customer_result(self, result):
        try:
            k = self.seen.pop(result.get("order_id"), None)
            if k is None or result.get("winner") is None or result.get("price") is None:
                return
            key, z, sg, ref = k
            ob = self.obs.setdefault(key, [])
            ob.append((z, sg * (ref - float(result["price"])), 1.0 if result.get("traded") else 0.0))
            if result.get("traded"):                     # make_nf budget: our own subsidy spent
                self.spent += key[0] * max(0.0, -sg * (ref - float(result["price"])))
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
            if self.info_book:
                self._note(orders, market)
            iid = market.get("interval_id")             # make_nf side/budget
            if isinstance(iid, int) and iid < self._iid_q:
                self.spent = 0.0                         # a new session in a reused object
            self._iid_q = iid if isinstance(iid, int) else self._iid_q
            dl_q = dg - self._lean(market) if self.info_book else dg
            tgt = getattr(self, "tgt", None)
            mult = 1.0
            if self.budget_frac > 0:
                bud = self.budget_frac * max(float(portfolio.get("pnl", 0.0)) - x @ dg, 0.0) + self.budget_floor
                mult = 1.0 + (self.budget_mmax - 1.0) * min(max((bud - self.spent) / max(bud, 1.0), 0.0), 1.0)
            brake = float(portfolio.get("pnl", 0.0)) - x @ dg < self.brake_pnl   # fair-value PnL
            px = np.array([float(market["prices"][p]) for p in self.names])
            dref = np.where(self.isder, px - (self.C1 + self.W1 @ px), 0.0)   # gap vs the one-level formula fair
            for o in orders:
                p, q = o["product_id"], float(o["quantity"])
                i = self.ix[p]
                sg = 1.0 if o["side"] == "SELL" else -1.0          # we buy from a selling customer
                sk = 1.0
                if self.side_k != 1.0:                   # make_nf side: against the book's wanted direction
                    dirn = np.sign(tgt[i] - x[i]) if tgt is not None and abs(tgt[i] - x[i]) >= 1 else np.sign(-dl_q[i])
                    if sg * dirn < 0:
                        sk = self.side_k
                cap = self.shift_cap * self.fee[i]
                shift = float(np.clip(-sg * self.red[i], -cap, cap))
                e = self.edge_a + self.edge_b / q + self.edge_n * px[i] - self.shift_w * shift
                if e < 0:
                    e *= sk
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
                    wtp = (self.wtp_a + self.wtp_b / q + self.wtp_n * ref) * sk * mult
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


# net-free variant (r4bots/make_nf.py): defaults = {"net_free": "open", "base_band": 0.0, "base_frac": 1.0, "terminal": true, "glide_updates": 6, "n_intervals": 100, "final_updates": 3, "info_book": 0.25, "info_scale": 0.8, "info_high": 2.0, "info_dumb": 1.0, "info_qty": 0.5, "info_prop": 0.5, "side_k": 1.0, "budget_frac": 0.06, "budget_mmax": 3.0, "budget_floor": 300.0, "_kw": {"wtp_a": 0.0, "wtp_b": -4.0, "wtp_n": -0.00045}}
_LABELS = {'TC8R': 'smart', 'BL2Y': 'smart', 'PG1H': 'smart', 'UD5M': 'smart', 'VN9G': 'dumb', 'YK3S': 'dumb'}
_DRIFT_REMAIN = (0.30, 0.24, 0.21, 0.13, 0.08, 0.05)
_SIG = {'P001': 0.8965, 'P002': 0.24064, 'P003': 0.16605, 'P004': 0.71463, 'P005': 0.58453, 'P006': 0.63887, 'P007': 0.26185, 'P008': 0.28123, 'P009': 0.65399, 'P010': 0.23909, 'P011': 0.75713, 'P012': 0.47074, 'P013': 0.19273, 'P014': 0.63489, 'P015': 0.22268, 'P016': 0.24945, 'P017': 0.48996, 'P018': 0.70801, 'P019': 0.24847, 'P020': 0.35333, 'P021': 0.23865, 'P022': 0.39765, 'P023': 0.3219, 'P024': 0.4462, 'P025': 0.19492, 'P026': 0.24414, 'P027': 0.18585, 'P028': 0.73057, 'P029': 0.25944, 'P030': 0.22913, 'P031': 0.58827, 'P032': 0.18388, 'P033': 0.77775, 'P034': 0.48511, 'P035': 0.42169, 'P036': 0.62542, 'P037': 0.34163, 'P038': 0.51127, 'P039': 0.24417, 'P040': 0.37623, 'P041': 0.26041, 'P042': 0.16793, 'P043': 0.1242, 'P044': 0.47246, 'P045': 0.31921, 'P046': 0.47534, 'P047': 0.47339, 'P048': 0.68746, 'P049': 0.75073, 'P050': 0.47898, 'P051': 0.33121, 'P052': 1.1514, 'P053': 2.1934, 'P054': 1.7928, 'P055': 1.7026, 'P056': 1.3128, 'P057': 5.4183, 'P058': 2.1783, 'P059': 3.3154, 'P060': 1.5479, 'P061': 6.2705, 'P062': 0.52393, 'P063': 5.7884, 'P064': 1.0242, 'P065': 0.86415, 'P066': 1.0999, 'P067': 0.63193, 'P068': 3.1809, 'P069': 2.5867, 'P070': 2.7412, 'P071': 0.97917, 'P072': 1.3871, 'P073': 2.692, 'P074': 1.858, 'P075': 4.9194, 'P076': 1.999, 'P077': 0.15231, 'P078': 1.4743, 'P079': 1.2722, 'P080': 2.1173, 'P081': 2.1252, 'P082': 0.40412, 'P083': 1.0509, 'P084': 1.8281, 'P085': 0.49944, 'P086': 1.6237, 'P087': 1.3431, 'P088': 1.5503, 'P089': 1.38, 'P090': 3.9794, 'P091': 2.8024, 'P092': 0.7974, 'P093': 0.87388, 'P094': 0.71689, 'P095': 2.0033, 'P096': 7.4684, 'P097': 4.3441, 'P098': 0.4707, 'P099': 1.2201, 'P100': 2.2694, 'P101': 0.1421, 'P102': 2.2385, 'P103': 7.5551, 'P104': 9.5515, 'P105': 3.1992, 'P106': 0.80304, 'P107': 16.175, 'P108': 0.55131, 'P109': 0.47944, 'P110': 27.014, 'P111': 12.032, 'P112': 7.6314, 'P113': 2.7862, 'P114': 0.91161, 'P115': 0.61032, 'P116': 15.295, 'P117': 0.65208, 'P118': 0.55997, 'P119': 1.5961, 'P120': 4.4438, 'P121': 19.151, 'P122': 0.54192, 'P123': 0.58674, 'P124': 1.8092, 'P125': 15.301, 'P126': 0.098958, 'P127': 3.2005, 'P128': 3.1932, 'P129': 3.6204, 'P130': 0.29208, 'P131': 29.344, 'P132': 0.29565, 'P133': 50.263, 'P134': 0.24346, 'P135': 0.95191, 'P136': 24.314, 'P137': 0.42119, 'P138': 0.3134, 'P139': 0.13101, 'P140': 6.5452, 'P141': 0.57375, 'P142': 24.486, 'P143': 0.43477, 'P144': 0.256, 'P145': 0.69542, 'P146': 2.7451, 'P147': 11.749, 'P148': 3.2687, 'P149': 11.77, 'P150': 0.72876, 'P151': 37.521, 'P152': 1.1377, 'P153': 0.1258, 'P154': 60.427, 'P155': 0.95808, 'P156': 0.97183, 'P157': 4.4754, 'P158': 0.1322, 'P159': 1.6068, 'P160': 3.5651, 'P161': 1.2737, 'P162': 0.91155, 'P163': 4.5362, 'P164': 0.45375, 'P165': 116.51, 'P166': 7.7399, 'P167': 9.9744, 'P168': 0.31995, 'P169': 0.97365, 'P170': 1.1142, 'P171': 1.2422, 'P172': 2.5918, 'P173': 0.49656, 'P174': 0.47863, 'P175': 3.1224, 'P176': 17.463, 'P177': 0.8602, 'P178': 3.4523, 'P179': 10.982, 'P180': 0.6514, 'P181': 1.0084, 'P182': 0.92072, 'P183': 0.49976, 'P184': 1.4018, 'P185': 0.094524, 'P186': 3.3504, 'P187': 6.4388, 'P188': 0.25869, 'P189': 0.72639, 'P190': 0.62942, 'P191': 0.64547, 'P192': 58.732, 'P193': 1.1699, 'P194': 0.4265, 'P195': 3.4662, 'P196': 0.69062, 'P197': 0.94287, 'P198': 0.085425, 'P199': 1.1815, 'P200': 0.94913, 'P201': 15.131, 'P202': 5.1934, 'P203': 2.2555, 'P204': 0.15808, 'P205': 0.25262, 'P206': 0.60883, 'P207': 0.39136, 'P208': 2.8274, 'P209': 2.5108, 'P210': 7.0837, 'P211': 0.3861, 'P212': 1.6095, 'P213': 3.0598, 'P214': 1.0958, 'P215': 2.8264, 'P216': 11.789, 'P217': 0.82768, 'P218': 1.3784, 'P219': 16.243, 'P220': 1.9272, 'P221': 2.0799, 'P222': 1.3389, 'P223': 1.0628, 'P224': 4.035, 'P225': 6.8159, 'P226': 0.68531, 'P227': 15.999, 'P228': 1.2735, 'P229': 6.5245, 'P230': 0.52679, 'P231': 0.48338, 'P232': 1.6943, 'P233': 2.925, 'P234': 0.51048, 'P235': 7.1553, 'P236': 0.37179, 'P237': 2.4163, 'P238': 20.816, 'P239': 2.1614, 'P240': 1.2709, 'P241': 2.6794, 'P242': 0.25461, 'P243': 0.57249, 'P244': 0.19965, 'P245': 0.084664, 'P246': 0.56938, 'P247': 1.4571, 'P248': 1.7074, 'P249': 14.171, 'P250': 1.077, 'P251': 1.5409, 'P252': 2.1475, 'P253': 6.0059, 'P254': 3.6928, 'P255': 0.75601, 'P256': 2.2871, 'P257': 7.1242, 'P258': 1.1235, 'P259': 1.019, 'P260': 11.06, 'P261': 4.5399, 'P262': 7.3036, 'P263': 1.2778, 'P264': 51.875, 'P265': 1.0353, 'P266': 0.66651, 'P267': 0.64156, 'P268': 0.57115, 'P269': 0.84003, 'P270': 0.81454, 'P271': 0.49463, 'P272': 1.3898, 'P273': 55.207, 'P274': 1.1924, 'P275': 6.6554, 'P276': 0.38665, 'P277': 1.5141, 'P278': 10.261, 'P279': 3.1533, 'P280': 25.762, 'P281': 14.42, 'P282': 1.4228, 'P283': 4.5929, 'P284': 0.24948, 'P285': 11.799, 'P286': 0.95183, 'P287': 0.26825, 'P288': 4.2643, 'P289': 0.66861, 'P290': 2.289, 'P291': 0.37406, 'P292': 0.2507, 'P293': 0.7089, 'P294': 0.88831, 'P295': 1.1316, 'P296': 1.9099, 'P297': 1.0311, 'P298': 3.3945, 'P299': 1.9009, 'P300': 3.2994}
_TOP = ['P057', 'P059', 'P061', 'P063', 'P068', 'P069', 'P070', 'P075', 'P090', 'P091', 'P096', 'P097', 'P103', 'P104', 'P107', 'P110', 'P111', 'P112', 'P116', 'P120', 'P121', 'P125', 'P127', 'P128', 'P129', 'P131', 'P133', 'P136', 'P140', 'P142', 'P146', 'P147', 'P148', 'P149', 'P151', 'P154', 'P157', 'P160', 'P163', 'P165', 'P166', 'P167', 'P175', 'P176', 'P178', 'P179', 'P187', 'P192', 'P201', 'P202', 'P208', 'P209', 'P210', 'P212', 'P213', 'P215', 'P216', 'P219', 'P224', 'P227', 'P229', 'P235', 'P237', 'P238', 'P239', 'P241', 'P248', 'P249', 'P253', 'P254', 'P257', 'P260', 'P261', 'P262', 'P264', 'P273', 'P275', 'P278', 'P280', 'P281', 'P283', 'P285', 'P288', 'P300']
_NF = {'net_free': 'open', 'base_band': 0.0, 'base_frac': 1.0, 'terminal': True, 'glide_updates': 6, 'n_intervals': 100, 'final_updates': 3, 'info_book': 0.25, 'info_scale': 0.8, 'info_high': 2.0, 'info_dumb': 1.0, 'info_qty': 0.5, 'info_prop': 0.5, 'side_k': 1.0, 'budget_frac': 0.03, 'budget_mmax': 2.0, 'budget_floor': 300.0}
_KW = {'wtp_a': 0.0, 'wtp_b': -4.0, 'wtp_n': -0.00045}
_NFBase = Dealer


class Dealer(_NFBase):
    def __init__(self, **kw):
        nf = {k: kw.pop(k, v) for k, v in _NF.items()}
        super().__init__(**{**_KW, **kw})
        self.__dict__.update(nf)
        self.close_pv0 = None
        self.dsig, self._seen = [], {}
        self._sig = np.array([_SIG.get(p, 1e-6) for p in self.names])
        self._top = np.array([p in _TOP for p in self.names])
        self.spent, self._iid_q, self.tgt = 0.0, -1, None

    def _note(self, orders, market):
        iid = market.get("interval_id")
        if not isinstance(iid, int):
            return
        for o in orders:
            oid = o.get("order_id")
            if oid in self._seen:
                continue
            self._seen[oid] = iid
            t = _LABELS.get(o.get("customer_id"))
            if t and o.get("product_id") in self.ix:
                dd = (1.0 if t == "smart" else -self.info_dumb) * (1.0 if o.get("side") == "BUY" else -1.0)
                dd *= (max(float(o.get("quantity") or 0), 0.5) / 5.3) ** self.info_qty
                self.dsig.append((iid, self.ix[o["product_id"]], dd))
        if len(self._seen) > 4000:
            self._seen = {k: v for k, v in self._seen.items() if v >= iid - 3}

    def _lean(self, market):
        """Book shift info_book/info_scale x drift (price units, + = value expected to rise)."""
        iid = market.get("interval_id")
        if not isinstance(iid, int):
            return 0.0
        self.dsig = [e for e in self.dsig if 0 <= iid - e[0] < len(_DRIFT_REMAIN)]
        if not self.dsig:
            return 0.0
        tot = np.zeros(len(self.names))
        for i0, i, dd in self.dsig:
            tot[i] += dd * _DRIFT_REMAIN[iid - i0]
        own = self.info_scale * np.where(self._top, self.info_high, 1.0) * tot * self._sig
        Wf = self.Wb.copy()
        Wf[:self.nb] = np.eye(self.nb)
        den = (Wf * Wf).sum(1)
        dbase = (np.where(den > 0, own / np.maximum(den, 1e-12), 0.0)[:, None] * Wf).sum(0)
        drift = (1 - self.info_prop) * own + self.info_prop * (Wf @ dbase)
        return drift * self.info_book / self.info_scale
