"""Round 8 dealer (team 1960), core v7. ROUND8_FINDINGS parts A-D explain every rule.

Fair: screen minus a decayed, capped tracker D of all dealers' impact (clock moves are split off with a robust fit of the 50
independents). alpha = KAPPA x drift still to come from the customers' RFQs - rho x D - BETA x web mispricing of the impact-free prices.
Trades: only from hedge() (the runner never calls it with a trade un-acked, so the portfolio is exact), limit-priced, sized by the edge,
toward the interval limit; a second child at the same limit only fills when the price sits at its impact cap (free of walk).
A position is left only when alpha (with a small inventory skew) pays the costs of the other side.
Early trade: on_market() carries the new RFQs, so the first batch goes out there; the previous match's fills are not in the portfolio yet, so
every open quote (and a batch still un-acked) counts as filled on the bad side.
Customers: each RFQ is worth lam x (vo + vn x notional); bid where P(win) x (worth - bid) is largest on the learnt winning prices; lam follows a
budget that is a share of the profit before customer spend, and stops where we lead the best rival's orders / notional by `lead` (winners are public). Accuracies are learnt live from impact-free moves around the history's prior.
Live weights: the drift, displacement and mispricing weights are re-estimated every interval from what the screens did over the horizon, shrunk to the fitted values (_learn).
Headroom: all quotes of an interval may fill together without a max-risk breach. Announced events: exposure to that product is not increased."""
import gc
import math
import time
import numpy as np
try:
    from rfq.sdk import trades_action
except ImportError:                                  # offline tests only
    def trades_action(x):
        return x

XF = {'M051': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0}, 'M052': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M015': 0.5}, 'M053': {'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M054': {'M033': 3.75, 'M032': 0.9375, 'M042': 7.5, 'M015': 0.75}, 'M055': {'M034': 1.5}, 'M056': {'M033': 10.5, 'M032': 2.625, 'M042': 21.0, 'M015': 2.5, 'M001': 1.0, 'M034': 0.75, 'M018': 2.0}, 'M057': {'M022': 2.0, 'M006': 1.0, 'M024': 0.5, 'M042': 0.5}, 'M058': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M048': 0.5}, 'M059': {'M042': 1.5, 'M032': 1.5, 'M045': 1.5, 'M014': 0.5}, 'M060': {'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M061': {'M034': 3.0}, 'M062': {'M027': 3.0}, 'M063': {'M010': 0.25, 'M037': 0.25, 'M021': 0.25}, 'M064': {'M016': 0.5, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0, 'M049': 0.25}, 'M065': {'M040': 0.5}, 'M066': {'M021': 0.25, 'M012': 1.0, 'M001': 0.25}, 'M067': {'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M034': 2.0, 'M038': 1.5}, 'M068': {'M003': 1.0, 'M032': 0.25}, 'M069': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M070': {'M041': 1.0, 'M022': 1.5}, 'M071': {'M010': 0.75, 'M037': 0.75, 'M021': 0.75}, 'M072': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5}, 'M073': {'M022': 1.5}, 'M074': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125}, 'M075': {'M029': 0.25, 'M003': 1.0, 'M025': 1.5}, 'M076': {'M041': 0.75, 'M016': 0.75, 'M025': 0.5, 'M034': 1.0, 'M038': 0.75, 'M026': 0.25, 'M042': 2.0}, 'M077': {'M036': 0.5}, 'M078': {'M008': 2.0, 'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M079': {'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0}, 'M080': {'M003': 0.5, 'M032': 0.125, 'M006': 0.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}, 'M081': {'M003': 0.5}, 'M082': {'M008': 1.5, 'M014': 1.5, 'M033': 2.625, 'M032': 0.90625, 'M042': 5.25, 'M015': 0.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M003': 1.0}, 'M083': {'M008': 2.0, 'M033': 0.375, 'M032': 0.09375, 'M042': 0.75, 'M048': 0.125, 'M029': 2.0, 'M015': 0.25, 'M028': 2.0}, 'M084': {'M035': 1.5}, 'M085': {'M011': 1.0, 'M046': 0.25, 'M045': 0.5, 'M034': 5.0, 'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M038': 1.5, 'M026': 0.5, 'M042': 4.0}, 'M086': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25}, 'M087': {'M023': 1.125, 'M003': 0.125, 'M032': 0.03125, 'M006': 0.125, 'M050': 0.375, 'M035': 0.25, 'M018': 1.0, 'M027': 4.5}, 'M088': {'M039': 1.0, 'M034': 0.375, 'M006': 1.0, 'M003': 1.5, 'M032': 0.375}, 'M089': {'M012': 0.5}, 'M090': {'M040': 1.5}, 'M091': {'M033': 2.625, 'M032': 0.65625, 'M042': 5.25, 'M015': 2.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M010': 0.5, 'M036': 1.0}, 'M092': {'M010': 1.0, 'M022': 0.25, 'M029': 0.25, 'M003': 1.0, 'M025': 1.5, 'M015': 0.25}, 'M093': {'M012': 0.25, 'M015': 0.5}, 'M094': {'M041': 2.0}, 'M095': {'M001': 1.0, 'M031': 0.5, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M096': {'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M097': {'M030': 1.5}, 'M098': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5, 'M006': 0.25}, 'M099': {'M034': 1.5, 'M048': 1.0, 'M041': 1.0, 'M022': 1.5, 'M047': 0.25, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0}, 'M100': {'M047': 2.0}, 'M101': {'M007': 1.5}, 'M102': {'M031': 3.0}, 'M103': {'M021': 0.5}, 'M104': {'M011': 0.5}, 'M105': {'M008': 1.0, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M010': 2.5, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M036': 2.0, 'M031': 0.25}, 'M106': {'M011': 0.5}, 'M107': {'M029': 2.0, 'M028': 1.5, 'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.5, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M022': 0.5}, 'M108': {'M007': 0.5, 'M006': 0.5, 'M004': 0.5}, 'M109': {'M033': 0.5}, 'M110': {'M041': 0.375, 'M016': 1.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0, 'M030': 0.375}, 'M111': {'M026': 1.0, 'M042': 7.0, 'M009': 0.25, 'M011': 1.5, 'M046': 0.375, 'M045': 0.75, 'M034': 7.5, 'M041': 2.25, 'M016': 2.25, 'M025': 1.5, 'M038': 2.25, 'M024': 0.25}, 'M112': {'M041': 3.0}, 'M113': {'M036': 2.5, 'M043': 1.0, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M010': 1.0}, 'M114': {'M016': 1.0, 'M048': 0.25, 'M026': 2.0}, 'M115': {'M044': 3.0}, 'M116': {'M041': 2.0}, 'M117': {'M016': 1.0, 'M033': 6.0, 'M032': 1.5, 'M042': 12.0, 'M015': 2.0, 'M049': 0.5}, 'M118': {'M046': 1.5, 'M005': 0.5, 'M020': 1.0}, 'M119': {'M041': 4.5, 'M004': 1.5, 'M009': 1.5, 'M010': 2.0, 'M022': 0.5, 'M029': 0.5, 'M003': 2.0, 'M025': 3.0, 'M015': 0.5}, 'M120': {'M031': 1.5, 'M009': 0.25, 'M047': 0.5, 'M033': 5.625, 'M032': 1.40625, 'M042': 11.25, 'M015': 1.125, 'M036': 2.0}, 'M121': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0, 'M008': 2.0}, 'M122': {'M046': 2.0}, 'M123': {'M049': 0.5, 'M042': 2.25, 'M032': 2.25, 'M045': 2.25, 'M014': 0.75, 'M021': 0.5, 'M012': 2.0, 'M001': 0.5}, 'M124': {'M003': 1.0, 'M048': 1.0, 'M034': 0.25, 'M040': 1.0}, 'M125': {'M048': 2.0, 'M012': 0.375, 'M015': 0.75, 'M002': 1.5, 'M040': 1.5}, 'M126': {'M020': 0.25, 'M012': 0.5, 'M015': 1.0}, 'M127': {'M004': 1.5, 'M007': 2.0, 'M022': 0.25, 'M037': 0.5}, 'M128': {'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M129': {'M012': 0.5, 'M017': 2.0, 'M001': 0.5}, 'M130': {'M004': 2.0}, 'M131': {'M021': 1.0, 'M050': 1.0, 'M022': 0.25}, 'M132': {'M024': 2.0, 'M007': 0.5, 'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M133': {'M044': 1.0, 'M030': 0.5}, 'M134': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5}, 'M135': {'M003': 0.5, 'M024': 2.0, 'M046': 2.25, 'M005': 0.75, 'M020': 1.5}, 'M136': {'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M003': 0.03125, 'M032': 0.0078125, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M137': {'M010': 0.0625, 'M037': 0.0625, 'M021': 0.0625, 'M041': 3.0, 'M005': 0.25, 'M042': 1.5, 'M039': 0.5}, 'M138': {'M001': 0.5}, 'M139': {'M043': 0.5, 'M036': 0.25}, 'M140': {'M018': 1.5, 'M013': 0.25, 'M029': 1.0}, 'M141': {'M025': 1.5}, 'M142': {'M030': 3.0}, 'M143': {'M031': 2.25, 'M009': 0.375, 'M047': 0.75, 'M033': 8.4375, 'M032': 2.109375, 'M042': 16.875, 'M015': 1.6875, 'M036': 3.0}, 'M144': {'M029': 0.5, 'M004': 0.5, 'M050': 0.5, 'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.125}, 'M145': {'M020': 0.5}, 'M146': {'M041': 6.75, 'M004': 2.25, 'M009': 2.25, 'M010': 3.0, 'M022': 0.75, 'M029': 0.75, 'M003': 3.25, 'M025': 4.5, 'M015': 0.75, 'M023': 2.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M042': 0.5, 'M028': 0.5, 'M046': 4.0}, 'M147': {'M013': 0.5, 'M024': 1.0, 'M031': 2.0, 'M003': 0.5, 'M036': 0.5}, 'M148': {'M021': 0.5, 'M012': 2.0, 'M001': 0.5, 'M029': 1.5, 'M016': 1.0, 'M043': 1.0}, 'M149': {'M022': 1.0, 'M050': 1.0, 'M033': 0.5, 'M032': 0.125, 'M042': 1.0}, 'M150': {'M047': 1.5, 'M033': 0.65625, 'M032': 3.5390625, 'M042': 4.6875, 'M015': 0.65625, 'M001': 0.8125, 'M034': 0.046875, 'M018': 0.125, 'M010': 0.125, 'M036': 0.25, 'M031': 1.0, 'M049': 0.75, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0}, 'M151': {'M033': 21.0, 'M032': 5.25, 'M042': 43.0, 'M015': 5.0, 'M001': 2.0, 'M034': 2.0, 'M018': 4.0, 'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M038': 0.375, 'M026': 0.125, 'M036': 0.5}, 'M152': {'M004': 2.0, 'M038': 2.0}, 'M153': {'M001': 2.0, 'M025': 0.25}, 'M154': {'M033': 2.0}, 'M155': {'M013': 1.5, 'M024': 0.25, 'M026': 0.5, 'M044': 1.0}, 'M156': {'M018': 2.0, 'M029': 2.0}, 'M157': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25}, 'M158': {'M038': 1.0, 'M030': 1.5, 'M022': 1.0, 'M031': 0.5}, 'M159': {'M045': 0.25, 'M024': 0.25, 'M009': 0.5}, 'M160': {'M041': 13.5, 'M004': 4.5, 'M009': 4.5, 'M010': 6.5, 'M022': 1.5, 'M029': 1.5, 'M003': 6.5, 'M025': 9.0, 'M015': 1.5, 'M023': 4.5, 'M032': 1.625, 'M006': 0.5, 'M050': 1.5, 'M035': 1.0, 'M018': 4.0, 'M027': 18.0, 'M042': 1.0, 'M028': 1.0, 'M046': 8.0, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M002': 0.25, 'M033': 1.0}, 'M161': {'M013': 3.0}, 'M162': {'M041': 3.0}, 'M163': {'M005': 1.5}, 'M164': {'M043': 1.5}, 'M165': {'M002': 1.0, 'M005': 0.25}, 'M166': {'M044': 1.5}, 'M167': {'M047': 0.25, 'M021': 1.0}, 'M168': {'M002': 0.625, 'M016': 0.25, 'M006': 1.5, 'M048': 0.5, 'M012': 6.09375, 'M015': 0.1875, 'M040': 0.375, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0}, 'M169': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25, 'M041': 2.0, 'M025': 0.5}, 'M170': {'M041': 6.0}, 'M171': {'M044': 0.5}, 'M172': {'M041': 3.0, 'M016': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0}, 'M173': {'M043': 3.0}, 'M174': {'M007': 0.25, 'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M175': {'M038': 2.0}, 'M176': {'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M177': {'M050': 0.5}, 'M178': {'M044': 2.0, 'M023': 2.25, 'M003': 0.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M004': 0.25, 'M001': 2.0, 'M046': 0.25}, 'M179': {'M014': 1.5, 'M012': 0.5, 'M015': 1.0, 'M003': 0.25}, 'M180': {'M025': 0.5, 'M040': 1.0, 'M045': 1.0, 'M026': 1.5}, 'M181': {'M031': 0.75, 'M047': 0.25}, 'M182': {'M009': 0.5}, 'M183': {'M005': 1.5, 'M048': 0.5, 'M012': 0.09375, 'M015': 0.1875, 'M002': 0.375, 'M040': 0.375}, 'M184': {'M022': 2.0}, 'M185': {'M023': 1.5}, 'M186': {'M018': 1.5, 'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M187': {'M038': 2.0, 'M049': 0.25}, 'M188': {'M029': 1.5, 'M041': 6.0, 'M031': 2.0}, 'M189': {'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M190': {'M019': 2.0, 'M004': 0.25, 'M046': 0.5}, 'M191': {'M041': 0.5, 'M033': 1.5, 'M032': 0.375, 'M042': 3.0}, 'M192': {'M034': 1.0, 'M048': 1.0, 'M029': 1.0}, 'M193': {'M041': 2.0}, 'M194': {'M003': 1.5}, 'M195': {'M030': 2.0, 'M017': 2.0, 'M042': 1.0, 'M002': 0.25, 'M005': 0.0625}, 'M196': {'M043': 1.5, 'M045': 0.5, 'M024': 0.5, 'M009': 1.0}, 'M197': {'M017': 0.5}, 'M198': {'M030': 1.5}, 'M199': {'M025': 1.5}, 'M200': {'M012': 0.75, 'M017': 3.0, 'M001': 0.75, 'M035': 0.75}, 'M201': {'M046': 0.5, 'M045': 1.0}, 'M202': {'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M203': {'M044': 1.5}, 'M204': {'M009': 3.0}, 'M205': {'M011': 1.75, 'M046': 0.25, 'M019': 0.0625, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M206': {'M044': 3.0, 'M012': 2.0}, 'M207': {'M007': 2.0, 'M004': 1.5, 'M027': 0.75, 'M047': 0.5, 'M016': 0.25, 'M048': 0.0625, 'M026': 0.5}, 'M208': {'M034': 6.0}, 'M209': {'M008': 0.75, 'M014': 0.75, 'M033': 1.3125, 'M032': 0.453125, 'M042': 2.625, 'M015': 0.3125, 'M001': 0.125, 'M034': 0.09375, 'M018': 0.25, 'M003': 0.5, 'M049': 1.5, 'M044': 0.5}, 'M210': {'M018': 2.0, 'M006': 0.5, 'M026': 0.5, 'M015': 1.0, 'M045': 0.125, 'M024': 0.125, 'M009': 0.25}, 'M211': {'M002': 2.0, 'M019': 1.5}, 'M212': {'M022': 4.0, 'M006': 2.0, 'M024': 1.0, 'M042': 1.0, 'M023': 1.5, 'M050': 0.25, 'M013': 1.0, 'M012': 0.375, 'M017': 1.5, 'M001': 0.375, 'M035': 0.375}, 'M213': {'M018': 0.5, 'M010': 0.25, 'M027': 0.5, 'M043': 1.0, 'M030': 1.0}, 'M214': {'M008': 1.5, 'M012': 2.25, 'M038': 3.0, 'M003': 1.5, 'M027': 0.375, 'M010': 3.75, 'M033': 7.875, 'M032': 1.96875, 'M042': 15.75, 'M015': 7.875, 'M001': 0.75, 'M034': 0.5625, 'M018': 1.5, 'M036': 3.0, 'M031': 0.375}, 'M215': {'M012': 2.0, 'M010': 0.125, 'M037': 0.125, 'M021': 0.125, 'M041': 6.0, 'M005': 0.5, 'M042': 3.0, 'M039': 1.0}, 'M216': {'M020': 0.5}, 'M217': {'M003': 0.25, 'M034': 12.0, 'M016': 2.0, 'M048': 0.5, 'M026': 4.0, 'M018': 1.5}, 'M218': {'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M219': {'M015': 0.5}, 'M220': {'M003': 1.53125, 'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M032': 0.0078125, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M221': {'M046': 3.0}, 'M222': {'M002': 1.5}, 'M223': {'M032': 2.0, 'M034': 0.25}, 'M224': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 3.375, 'M048': 0.09375, 'M026': 0.75, 'M041': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0, 'M019': 0.5}, 'M225': {'M018': 1.5, 'M022': 1.5, 'M050': 1.5, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5}, 'M226': {'M016': 2.0}, 'M227': {'M030': 1.5, 'M033': 0.75, 'M032': 2.1875, 'M042': 1.5, 'M015': 0.25, 'M049': 0.25}, 'M228': {'M005': 0.5}, 'M229': {'M035': 0.5}, 'M230': {'M009': 0.25, 'M046': 2.0, 'M013': 1.5, 'M012': 2.0, 'M002': 1.5}, 'M231': {'M003': 3.0}, 'M232': {'M009': 1.0, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M037': 0.25}, 'M233': {'M043': 2.0, 'M013': 2.0, 'M003': 0.5, 'M035': 1.0, 'M022': 1.0}, 'M234': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M043': 1.5, 'M029': 0.25, 'M015': 0.5}, 'M235': {'M022': 1.5}, 'M236': {'M001': 0.5, 'M024': 1.5, 'M020': 1.0}, 'M237': {'M029': 0.375, 'M003': 1.5, 'M025': 3.875, 'M035': 1.5, 'M040': 0.25, 'M045': 0.25, 'M026': 0.375, 'M013': 1.5}, 'M238': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M050': 1.5}, 'M239': {'M035': 0.5, 'M031': 4.5, 'M009': 0.75, 'M047': 1.5, 'M033': 16.875, 'M032': 4.21875, 'M042': 33.75, 'M015': 3.375, 'M036': 6.0, 'M014': 0.25, 'M004': 0.5}, 'M240': {'M026': 3.0}, 'M241': {'M003': 2.0, 'M018': 2.0, 'M028': 1.0}, 'M242': {'M006': 0.5, 'M033': 1.0, 'M020': 1.5}, 'M243': {'M001': 0.5}, 'M244': {'M016': 1.5, 'M040': 0.5}, 'M245': {'M039': 1.0, 'M001': 0.5, 'M021': 2.0, 'M031': 0.25}, 'M246': {'M015': 0.25, 'M041': 0.25}, 'M247': {'M037': 1.5}, 'M248': {'M018': 1.5, 'M039': 0.25}, 'M249': {'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M250': {'M035': 2.0, 'M043': 0.75, 'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M251': {'M012': 3.0}, 'M252': {'M026': 0.5, 'M002': 1.5, 'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M253': {'M044': 0.25, 'M010': 0.25, 'M012': 1.0}, 'M254': {'M009': 1.0, 'M033': 0.25, 'M002': 1.0, 'M005': 1.0}, 'M255': {'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M048': 1.0, 'M039': 0.5}, 'M256': {'M038': 0.5, 'M036': 0.25, 'M030': 0.75}, 'M257': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M009': 0.5, 'M047': 2.0}, 'M258': {'M001': 2.0, 'M023': 1.5, 'M034': 1.5}, 'M259': {'M021': 0.25, 'M010': 0.5, 'M022': 0.125, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M015': 0.125, 'M041': 1.0, 'M048': 1.0, 'M027': 1.0}, 'M260': {'M042': 0.5}, 'M261': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 0.375, 'M048': 0.09375, 'M026': 0.75, 'M037': 1.0, 'M041': 6.0, 'M010': 0.5}, 'M262': {'M020': 1.5}, 'M263': {'M019': 6.0, 'M004': 0.75, 'M046': 1.5}, 'M264': {'M019': 0.5}, 'M265': {'M046': 1.5}, 'M266': {'M029': 1.5, 'M016': 2.0}, 'M267': {'M041': 0.5, 'M007': 1.0, 'M015': 0.25}, 'M268': {'M020': 0.5, 'M015': 2.0, 'M010': 0.25}, 'M269': {'M019': 1.0, 'M005': 0.375, 'M048': 0.125, 'M012': 0.0234375, 'M015': 0.046875, 'M002': 0.09375, 'M040': 0.09375, 'M025': 0.375}, 'M270': {'M012': 0.5}, 'M271': {'M026': 0.5, 'M015': 1.625, 'M010': 0.125, 'M048': 0.5, 'M007': 0.75, 'M045': 0.375, 'M043': 0.375, 'M029': 0.0625, 'M003': 2.0}, 'M272': {'M041': 0.25, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5, 'M028': 1.0}, 'M273': {'M049': 0.75, 'M042': 3.375, 'M032': 3.375, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0, 'M001': 0.75, 'M018': 2.0}, 'M274': {'M049': 1.5, 'M043': 1.5, 'M008': 3.0, 'M033': 0.5625, 'M032': 0.140625, 'M042': 1.125, 'M048': 0.1875, 'M029': 3.0, 'M015': 0.375, 'M028': 3.0, 'M016': 2.0, 'M023': 2.0}, 'M275': {'M007': 0.5, 'M015': 1.0, 'M005': 1.0, 'M026': 2.0, 'M011': 1.0}, 'M276': {'M041': 1.5, 'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M277': {'M048': 1.5, 'M023': 2.0, 'M011': 2.0, 'M018': 1.0}, 'M278': {'M008': 1.5}, 'M279': {'M044': 0.75, 'M038': 0.25, 'M008': 0.5, 'M002': 1.5, 'M005': 0.375, 'M012': 0.5}, 'M280': {'M030': 2.75, 'M016': 2.0, 'M033': 12.0, 'M032': 3.0, 'M042': 24.0, 'M015': 4.0, 'M049': 1.0, 'M003': 2.0, 'M028': 0.25}, 'M281': {'M027': 0.5}, 'M282': {'M023': 2.0, 'M046': 2.0, 'M008': 1.5, 'M032': 4.0, 'M034': 0.5}, 'M283': {'M008': 1.0, 'M028': 0.5, 'M013': 1.5}, 'M284': {'M018': 1.0, 'M015': 2.0}, 'M285': {'M008': 1.0, 'M027': 1.0, 'M040': 2.0, 'M017': 2.0, 'M009': 2.0}, 'M286': {'M044': 1.0}, 'M287': {'M037': 0.5, 'M002': 1.5, 'M014': 0.25}, 'M288': {'M013': 2.0}, 'M289': {'M032': 0.25, 'M046': 0.5, 'M045': 0.25}, 'M290': {'M048': 1.5, 'M015': 0.25}, 'M291': {'M007': 1.0, 'M028': 1.5, 'M027': 2.0, 'M010': 0.375, 'M037': 0.375, 'M021': 0.375}, 'M292': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25, 'M006': 0.5, 'M033': 1.0, 'M020': 1.5, 'M040': 1.5, 'M031': 0.25}, 'M293': {'M011': 0.25, 'M014': 0.375, 'M012': 0.125, 'M015': 0.25, 'M003': 0.0625}, 'M294': {'M031': 1.5, 'M036': 1.5, 'M029': 1.5, 'M009': 1.5}, 'M295': {'M045': 0.5}, 'M296': {'M020': 1.5}, 'M297': {'M042': 1.0, 'M017': 0.5, 'M041': 2.0, 'M020': 2.0, 'M029': 0.375, 'M031': 0.5}, 'M298': {'M018': 1.5, 'M047': 2.0, 'M044': 0.125}, 'M299': {'M021': 2.0, 'M009': 1.5, 'M005': 0.25, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M300': {'M007': 0.25, 'M014': 0.25, 'M003': 0.5, 'M032': 0.125, 'M006': 1.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}}            # formula product -> {independent: weight}
CUST = {'EL5P': 0.56, 'WL2X': 0.559, 'HL4I': 0.554, 'FI8G': 0.445, 'MH8G': 0.445, 'WC5L': 0.451}        # customer -> accuracy (others 0.5)
SB = {'M001': 0.0037656, 'M002': 0.0031332, 'M003': 0.0025334, 'M004': 0.0032917, 'M005': 0.0034984, 'M006': 0.0019077, 'M007': 0.0039856, 'M008': 0.0021954, 'M009': 0.0025093, 'M010': 0.0034552, 'M011': 0.0035839, 'M012': 0.0019983, 'M013': 0.0044269, 'M014': 0.0034578, 'M015': 0.0046369, 'M016': 0.0040724, 'M017': 0.0019191, 'M018': 0.0046501, 'M019': 0.0037157, 'M020': 0.0046633, 'M021': 0.0045436, 'M022': 0.0033971, 'M023': 0.0035605, 'M024': 0.003465, 'M025': 0.0024128, 'M026': 0.0036611, 'M027': 0.0018946, 'M028': 0.0043751, 'M029': 0.0032141, 'M030': 0.0022079, 'M031': 0.004172, 'M032': 0.003698, 'M033': 0.0047969, 'M034': 0.0031035, 'M035': 0.0034259, 'M036': 0.0028644, 'M037': 0.0047758, 'M038': 0.0029459, 'M039': 0.0023919, 'M040': 0.0022917, 'M041': 0.0039428, 'M042': 0.0021006, 'M043': 0.0034136, 'M044': 0.0022565, 'M045': 0.0050169, 'M046': 0.0034746, 'M047': 0.0021738, 'M048': 0.0033448, 'M049': 0.0023354, 'M050': 0.0039158}            # tick vol per independent
HT = 60            # horizon in ticks (0.5 s)
NOTB = (1e3, 3e3, 1e4, 3e4)


class Dealer:
    def __init__(self, kappa=0.55, beta_f=0.6, beta_b=0.9, rho_mult=1.0, hurdle=5.0, skew=12.0, size_c=0.5, nmax_frac=0.5, cap_child=1, pos_frac=0.88,
                 grp_frac=0.92, gap=1.0, caps=(0.009, 0.002), order_share=0.24, order_base=1500.0, vo=2.7, vn=0.0013, own_w=0.5, own_up=0.5, own_dn=0.5, own_c=15.0, hard=True, cust_on=True, glide=8,
                 fast=True, quiet=4.6, lead=1.1, lead_n=1.5, learn_n=4000.0, adv=0.0004, ev_bp=10.0, ev_cap=60e3, learn=True, tau=(.3, .25, .25), m_lo=.5, m_hi=1.4, end_cut=False, nl_d0=0.0, asel=0.5, guard_n=150, guard_z=2.5, kn=400.0):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.ready, self.iv, self.prev, self.pv = False, None, None, None
        self.t0 = self.tD = self.last_act = self.last_q = 0.0
        self.mu, self.spent, self.open_q, self.results = [], 0.0, {}, {}
        self.wins = [[] for _ in range(5)]                  # winning price over our reference / (vo + vn x notional), per ticket-size bin
        self.rv, self.own, self.wo, self.wn, self.so, self.sn, self.nb = {}, [0.0, 0.0], 1.0, 1.0, False, False, [500.0, 1700.0, 5500.0, 16000.0, 45000.0]
        self.bid, self.best, self.lam, self.stop, self.acc, self.hist = {}, [None] * 5, 1.0, False, {}, []
        self.offer, self.goffer, self.inflight = {}, {}, {}
        self.strict = False
        self.kap = 1.0
        self.m, self.smp, self.G, self.B, self.vr = np.ones(3), [], np.zeros((3, 3)), np.zeros(3), 0.0      # live multipliers of the drift, displacement and mispricing weights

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
        self.bi = np.array([i for i, p in enumerate(self.P) if p not in XF])
        self.fi = np.array([i for i, p in enumerate(self.P) if p in XF])
        ib = {self.P[i]: j for j, i in enumerate(self.bi)}
        self.W = np.zeros((len(self.fi), len(self.bi)))
        for r, i in enumerate(self.fi):
            for q, w in XF[self.P[i]].items():
                self.W[r, ib[q]] = w
        self.sb = np.array([SB[self.P[i]] for i in self.bi])
        lo, hi = math.log(self.k.min()), math.log(self.k.max())
        self.capbp = self.caps[0] * (self.caps[1] / self.caps[0]) ** ((np.log(self.k) - lo) / max(hi - lo, 1e-9)) * 1e4
        self.groups = [([(self.ix[p], float(w)) for p, w in gr["weights"].items()], float(gr["max_risk"]), float(gr.get("interval_limit") or gr["max_risk"]),
                        float(gr.get("limit") or gr["max_risk"])) for gr in (m.get("groups") or [])]
        self.pg = [[] for _ in range(n)]
        for gi, (mem, _, _, _) in enumerate(self.groups):
            for i, w in mem:
                self.pg[i].append((gi, w))
        self.N = int((m.get("round") or {}).get("NUM_INTERVALS", 400))
        self.HI = HT // 10
        self.rho = self.rho_mult * (1.0 - .5 ** (HT * .5 / self.hl))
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
        Sg = PO * self.sb[None, :] * math.sqrt(HT)
        self.C = Sg @ Sg.T
        self.sd = np.sqrt(np.diag(self.C))

    def _update(self, m):
        if not self.ready:
            self._setup(m)
        px, new = np.array([m["prices"][p] for p in self.P], float), False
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
            if self.learn:
                try:
                    self._learn(np.log(px))
                except Exception:                                    # never let the learner stop the engine
                    if self.strict:
                        raise
                    self.smp, self.m = [], np.ones(3)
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
            self.bid, self.last_act, new = {}, 0.0, True
        tau = min((time.monotonic() - self.t0) / 5.0, 1.0)
        drift = np.zeros(self.n)
        left = self.N - m["interval_id"] + 1.0 if self.end_cut else 1e9     # settlement is one interval after the close: drift beyond it never arrives
        for lag, mu in enumerate(self.mu):
            drift += mu * max(min(self.HI - lag - tau, left - tau), 0.0) / self.HI
        if self.nl_d0 > 0:                                           # strong (agreeing) signals move more than in proportion (R7 live, findings F13)
            drift = drift * np.minimum(1.0 + np.abs(drift) / self.nl_d0, 3.0)
        pf = px * np.exp(-self.D / 1e4)
        g = np.log(pf[self.fi]) - np.log(self.W @ pf[self.bi])
        x = self.M @ g
        w = np.empty(self.n)
        w[self.bi], w[self.fi] = -x * 1e4, (g - self.S @ x) * 1e4
        F = np.stack((self.kappa * drift, -self.rho * self.D, -self.beta * np.clip(w, -60, 60)), 1)
        if new:
            self.smp.append((np.log(px), F, self.S))
        self.A = F @ self.m
        self.px = px
        return px

    def _learn(self, lp):
        """how much of each part of alpha the screens really delivered over the horizon (bases; formula products net of their bases), shrunk to the fitted weights"""
        if len(self.smp) < self.HI:
            return
        l0, F, S = self.smp.pop(0)
        y = (lp - l0) * 1e4
        yr, Fr = y[self.fi] - S @ y[self.bi], F[self.fi] - S @ F[self.bi]
        yb, Fb, vb = np.clip(y[self.bi] / (self.sb * math.sqrt(HT) * 1e4), -4, 4), F[self.bi], self.sb * math.sqrt(HT) * 1e4
        v = float(np.mean(np.square(yr)))
        self.vr = v if self.vr == 0 else .95 * self.vr + .05 * v
        Xb, c = Fb / vb[:, None], math.sqrt(max(self.vr, 1.0))
        Xr, yr = Fr / c, np.clip(yr / c, -4, 4)
        self.G += Xb.T @ Xb / 6 + Xr.T @ Xr / 12                        # samples overlap over the horizon (and the residuals share bases)
        self.B += Xb.T @ (yb - Xb.sum(1)) / 6 + Xr.T @ (yr - Xr.sum(1)) / 12
        self.m = np.clip(1 + np.linalg.solve(self.G + np.diag(1 / np.square(self.tau)), self.B), self.m_lo, self.m_hi)

    def _kap(self):
        """shared customer-strength factor learnt from all scored RFQs, shrunk to 1 (kn pseudo-RFQs per customer)"""
        num = den = w0 = 0.0
        for c, x0 in CUST.items():
            d = x0 - .5
            w0 += d * d
            z = self.acc.get(c)
            if z:
                num += (z[1] - .5 * z[0]) * d
                den += z[0] * d * d
        w0 *= self.kn
        return min(max((num + w0) / (den + w0), 0.0), 1.2) if den + w0 > 0 else 1.0

    def _x(self, c):
        x0, z = CUST.get(c, .5), self.acc.get(c)
        if self.kn > 0:
            x0 = .5 + self.kap * (x0 - .5)
        if z is None or self.learn_n <= 0:
            return x0
        x = (x0 * self.learn_n + z[1]) / (self.learn_n + z[0])
        n = z[0]
        if self.guard_n and n >= self.guard_n:                         # live hit rate contradicts the prior: use it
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
            return trades_action(tr) if tr else None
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
        else:
            room = np.minimum(room, .97 * self.mrk - np.where(s > 0, up, -dn))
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
            if self.hard and (self.sn if b >= 2 else self.so):            # far enough ahead: small tickets are for the order rank, large ones for notional
                self.best[b] = None
                continue
            w = self.wins[b]
            if len(w) < 25:
                self.best[b] = .95
                continue
            x = np.sort(np.array(w[-500:]))
            g = np.quantile(x, np.arange(.05, .96, .05)) + .02
            V = self.vo + self.vn * self.nb[b]
            lam = self.lam * (self.wo * self.vo + self.wn * self.vn * self.nb[b]) / V          # worth of an order / of notional, less where we already lead
            ad = self.adv * self.nb[b] / V if b >= 2 else 0.0                            # large tickets move against us after the fill
            v = np.searchsorted(x, g) / len(x) * (lam - g - ad)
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
                self.so, self.sn = self.own[0] > self.lead * lo, self.own[1] > self.lead_n * ln
                self.wo = max(.05, min(1.0, self.wo * (.9 if self.own[0] > self.lead * lo else 1.15)))
                self.wn = max(.05, min(1.0, self.wn * (.9 if self.own[1] > self.lead_n * ln else 1.15)))
            self._plan_bids()
        out, offer, goff = dict(none), {}, {}
        left = self.N - m["interval_id"]
        lim = self.L if left <= 2 else .98 * self.IL
        gv = [sum(w * float(posd.get(self.P[i], 0.0)) for i, w in mem) for mem, _, _, _ in self.groups]
        for o in orders:
            oid, i, q = o["order_id"], self.ix[o["product_id"]], float(o["quantity"])
            s = -1.0 if o["side"] == "BUY" else 1.0                    # our side
            N = q * px[i]
            b = 0 if N < NOTB[0] else 1 if N < NOTB[1] else 2 if N < NOTB[2] else 3 if N < NOTB[3] else 4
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
                if abs(gv[gi] + g + d) > .95 * mr or abs(gv[gi] + .5 * g + d) > (.95 * il if left > 2 else sl):
                    ok = False
            if not ok:
                continue
            own = s * (self.A[i] - self.skew * p0 / self.L[i])          # bp: positive = the fill is what we want anyway
            val = max(-self.own_dn * V, min(self.own_up * V, self.own_w * max(-self.own_c, min(self.own_c, own)) / 1e4 * N))      # fills against our own signal cost far more than those with it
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
                self.spent += sub + (self.adv * N if b >= 2 else 0.0)                 # price paid plus the usual loss after a large fill
            self.wins[b].append((.9 if r.get("traded") else 1.0) * sub / V)       # ours won: the best rival was below it
            if len(self.wins[b]) > 1500:
                del self.wins[b][:700]
        except Exception:
            if self.strict:
                raise
