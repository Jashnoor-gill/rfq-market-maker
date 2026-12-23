"""Round 8 dealer claude_gs_1 (family flow, grid search). Assembled by arena/assemble.py; do not edit by hand.
Single file: stdlib + numpy + rfq.sdk; no file reads. Edge: public RFQ flow weighted by customer informedness -> drift
forecast per product -> positions held to settlement, informedness-aware quoting, limit-aware sizing."""
import math
import time

import numpy as np

from rfq.sdk import breach_count, price_events, risk_groups, round_info, round_quote, trades_action

PARAMS = {'horizon': 6, 'prem_bps': 12.0, 'cap_frac': 0.9139, 'end_glide': 8, 'end_frac': 0.95, 'sig_scale': 0.9833, 'mu_cap_sd': 1.0, 'min_abs_a': 0.025, 'kappa_prior_w': 4.4652, 'cust_live_n': 300.0, 'cust_fast_n': 40.0, 'cust_guard_z': 2.5, 'quote_m0_bps': 0.5, 'quote_emax_bps': 35.0, 'quote_save_w': 1.0, 'quote_inv_bps': 6.0, 'quote_count_cash': 0.0, 'ctrl_init_bps': 2.0, 'ctrl_up_bps': 1.5, 'ctrl_down_bps': 0.4, 'ctrl_lr': 0.25, 'ctrl_under_bps': 0.3, 'ctrl_lo_bps': -25.0, 'quote_guard_frac': 0.9486, 'max_risk_frac': 0.9, 'breach_reserve': 2, 'oit': 1, 'impact_cap': 0.012, 'limit_tol_bps': 1.5, 'max_slice_frac': 0.3918, 'factor_cap': 0.0, 'event_var': 1, 'vol_alpha': 0.01, 'early_on': 1, 'early_frac': 1.0, 'fade_w': 0.0, 'fade_prem_bps': 4.0, 'sat_gain': 1.0, 'sat_mix': 1.0}

# ---- embedded constants: XLEGS (formula legs, from the settlement rules), VOL_TICK_BPS (history per-tick vol prior, adapted online), CUST_X6 (history customer accuracy at h=6, prior shrunk toward live hit rates) ----
XLEGS = {'M051': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0}, 'M052': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M015': 0.5}, 'M053': {'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M054': {'M033': 3.75, 'M032': 0.9375, 'M042': 7.5, 'M015': 0.75}, 'M055': {'M034': 1.5}, 'M056': {'M033': 10.5, 'M032': 2.625, 'M042': 21.0, 'M015': 2.5, 'M001': 1.0, 'M034': 0.75, 'M018': 2.0}, 'M057': {'M022': 2.0, 'M006': 1.0, 'M024': 0.5, 'M042': 0.5}, 'M058': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M048': 0.5}, 'M059': {'M042': 1.5, 'M032': 1.5, 'M045': 1.5, 'M014': 0.5}, 'M060': {'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M061': {'M034': 3.0}, 'M062': {'M027': 3.0}, 'M063': {'M010': 0.25, 'M037': 0.25, 'M021': 0.25}, 'M064': {'M016': 0.5, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0, 'M049': 0.25}, 'M065': {'M040': 0.5}, 'M066': {'M021': 0.25, 'M012': 1.0, 'M001': 0.25}, 'M067': {'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M034': 2.0, 'M038': 1.5}, 'M068': {'M003': 1.0, 'M032': 0.25}, 'M069': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M070': {'M041': 1.0, 'M022': 1.5}, 'M071': {'M010': 0.75, 'M037': 0.75, 'M021': 0.75}, 'M072': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5}, 'M073': {'M022': 1.5}, 'M074': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125}, 'M075': {'M029': 0.25, 'M003': 1.0, 'M025': 1.5}, 'M076': {'M041': 0.75, 'M016': 0.75, 'M025': 0.5, 'M034': 1.0, 'M038': 0.75, 'M026': 0.25, 'M042': 2.0}, 'M077': {'M036': 0.5}, 'M078': {'M008': 2.0, 'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M079': {'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0}, 'M080': {'M003': 0.5, 'M032': 0.125, 'M006': 0.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}, 'M081': {'M003': 0.5}, 'M082': {'M008': 1.5, 'M014': 1.5, 'M033': 2.625, 'M032': 0.90625, 'M042': 5.25, 'M015': 0.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M003': 1.0}, 'M083': {'M008': 2.0, 'M033': 0.375, 'M032': 0.09375, 'M042': 0.75, 'M048': 0.125, 'M029': 2.0, 'M015': 0.25, 'M028': 2.0}, 'M084': {'M035': 1.5}, 'M085': {'M011': 1.0, 'M046': 0.25, 'M045': 0.5, 'M034': 5.0, 'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M038': 1.5, 'M026': 0.5, 'M042': 4.0}, 'M086': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25}, 'M087': {'M023': 1.125, 'M003': 0.125, 'M032': 0.03125, 'M006': 0.125, 'M050': 0.375, 'M035': 0.25, 'M018': 1.0, 'M027': 4.5}, 'M088': {'M039': 1.0, 'M034': 0.375, 'M006': 1.0, 'M003': 1.5, 'M032': 0.375}, 'M089': {'M012': 0.5}, 'M090': {'M040': 1.5}, 'M091': {'M033': 2.625, 'M032': 0.65625, 'M042': 5.25, 'M015': 2.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M010': 0.5, 'M036': 1.0}, 'M092': {'M010': 1.0, 'M022': 0.25, 'M029': 0.25, 'M003': 1.0, 'M025': 1.5, 'M015': 0.25}, 'M093': {'M012': 0.25, 'M015': 0.5}, 'M094': {'M041': 2.0}, 'M095': {'M001': 1.0, 'M031': 0.5, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M096': {'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M097': {'M030': 1.5}, 'M098': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5, 'M006': 0.25}, 'M099': {'M034': 1.5, 'M048': 1.0, 'M041': 1.0, 'M022': 1.5, 'M047': 0.25, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0}, 'M100': {'M047': 2.0}, 'M101': {'M007': 1.5}, 'M102': {'M031': 3.0}, 'M103': {'M021': 0.5}, 'M104': {'M011': 0.5}, 'M105': {'M008': 1.0, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M010': 2.5, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M036': 2.0, 'M031': 0.25}, 'M106': {'M011': 0.5}, 'M107': {'M029': 2.0, 'M028': 1.5, 'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.5, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M022': 0.5}, 'M108': {'M007': 0.5, 'M006': 0.5, 'M004': 0.5}, 'M109': {'M033': 0.5}, 'M110': {'M041': 0.375, 'M016': 1.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0, 'M030': 0.375}, 'M111': {'M026': 1.0, 'M042': 7.0, 'M009': 0.25, 'M011': 1.5, 'M046': 0.375, 'M045': 0.75, 'M034': 7.5, 'M041': 2.25, 'M016': 2.25, 'M025': 1.5, 'M038': 2.25, 'M024': 0.25}, 'M112': {'M041': 3.0}, 'M113': {'M036': 2.5, 'M043': 1.0, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M010': 1.0}, 'M114': {'M016': 1.0, 'M048': 0.25, 'M026': 2.0}, 'M115': {'M044': 3.0}, 'M116': {'M041': 2.0}, 'M117': {'M016': 1.0, 'M033': 6.0, 'M032': 1.5, 'M042': 12.0, 'M015': 2.0, 'M049': 0.5}, 'M118': {'M046': 1.5, 'M005': 0.5, 'M020': 1.0}, 'M119': {'M041': 4.5, 'M004': 1.5, 'M009': 1.5, 'M010': 2.0, 'M022': 0.5, 'M029': 0.5, 'M003': 2.0, 'M025': 3.0, 'M015': 0.5}, 'M120': {'M031': 1.5, 'M009': 0.25, 'M047': 0.5, 'M033': 5.625, 'M032': 1.40625, 'M042': 11.25, 'M015': 1.125, 'M036': 2.0}, 'M121': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0, 'M008': 2.0}, 'M122': {'M046': 2.0}, 'M123': {'M049': 0.5, 'M042': 2.25, 'M032': 2.25, 'M045': 2.25, 'M014': 0.75, 'M021': 0.5, 'M012': 2.0, 'M001': 0.5}, 'M124': {'M003': 1.0, 'M048': 1.0, 'M034': 0.25, 'M040': 1.0}, 'M125': {'M048': 2.0, 'M012': 0.375, 'M015': 0.75, 'M002': 1.5, 'M040': 1.5}, 'M126': {'M020': 0.25, 'M012': 0.5, 'M015': 1.0}, 'M127': {'M004': 1.5, 'M007': 2.0, 'M022': 0.25, 'M037': 0.5}, 'M128': {'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M129': {'M012': 0.5, 'M017': 2.0, 'M001': 0.5}, 'M130': {'M004': 2.0}, 'M131': {'M021': 1.0, 'M050': 1.0, 'M022': 0.25}, 'M132': {'M024': 2.0, 'M007': 0.5, 'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M133': {'M044': 1.0, 'M030': 0.5}, 'M134': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5}, 'M135': {'M003': 0.5, 'M024': 2.0, 'M046': 2.25, 'M005': 0.75, 'M020': 1.5}, 'M136': {'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M003': 0.03125, 'M032': 0.007812, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M137': {'M010': 0.0625, 'M037': 0.0625, 'M021': 0.0625, 'M041': 3.0, 'M005': 0.25, 'M042': 1.5, 'M039': 0.5}, 'M138': {'M001': 0.5}, 'M139': {'M043': 0.5, 'M036': 0.25}, 'M140': {'M018': 1.5, 'M013': 0.25, 'M029': 1.0}, 'M141': {'M025': 1.5}, 'M142': {'M030': 3.0}, 'M143': {'M031': 2.25, 'M009': 0.375, 'M047': 0.75, 'M033': 8.4375, 'M032': 2.109375, 'M042': 16.875, 'M015': 1.6875, 'M036': 3.0}, 'M144': {'M029': 0.5, 'M004': 0.5, 'M050': 0.5, 'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.125}, 'M145': {'M020': 0.5}, 'M146': {'M041': 6.75, 'M004': 2.25, 'M009': 2.25, 'M010': 3.0, 'M022': 0.75, 'M029': 0.75, 'M003': 3.25, 'M025': 4.5, 'M015': 0.75, 'M023': 2.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M042': 0.5, 'M028': 0.5, 'M046': 4.0}, 'M147': {'M013': 0.5, 'M024': 1.0, 'M031': 2.0, 'M003': 0.5, 'M036': 0.5}, 'M148': {'M021': 0.5, 'M012': 2.0, 'M001': 0.5, 'M029': 1.5, 'M016': 1.0, 'M043': 1.0}, 'M149': {'M022': 1.0, 'M050': 1.0, 'M033': 0.5, 'M032': 0.125, 'M042': 1.0}, 'M150': {'M047': 1.5, 'M033': 0.65625, 'M032': 3.539062, 'M042': 4.6875, 'M015': 0.65625, 'M001': 0.8125, 'M034': 0.046875, 'M018': 0.125, 'M010': 0.125, 'M036': 0.25, 'M031': 1.0, 'M049': 0.75, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0}, 'M151': {'M033': 21.0, 'M032': 5.25, 'M042': 43.0, 'M015': 5.0, 'M001': 2.0, 'M034': 2.0, 'M018': 4.0, 'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M038': 0.375, 'M026': 0.125, 'M036': 0.5}, 'M152': {'M004': 2.0, 'M038': 2.0}, 'M153': {'M001': 2.0, 'M025': 0.25}, 'M154': {'M033': 2.0}, 'M155': {'M013': 1.5, 'M024': 0.25, 'M026': 0.5, 'M044': 1.0}, 'M156': {'M018': 2.0, 'M029': 2.0}, 'M157': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25}, 'M158': {'M038': 1.0, 'M030': 1.5, 'M022': 1.0, 'M031': 0.5}, 'M159': {'M045': 0.25, 'M024': 0.25, 'M009': 0.5}, 'M160': {'M041': 13.5, 'M004': 4.5, 'M009': 4.5, 'M010': 6.5, 'M022': 1.5, 'M029': 1.5, 'M003': 6.5, 'M025': 9.0, 'M015': 1.5, 'M023': 4.5, 'M032': 1.625, 'M006': 0.5, 'M050': 1.5, 'M035': 1.0, 'M018': 4.0, 'M027': 18.0, 'M042': 1.0, 'M028': 1.0, 'M046': 8.0, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M002': 0.25, 'M033': 1.0}, 'M161': {'M013': 3.0}, 'M162': {'M041': 3.0}, 'M163': {'M005': 1.5}, 'M164': {'M043': 1.5}, 'M165': {'M002': 1.0, 'M005': 0.25}, 'M166': {'M044': 1.5}, 'M167': {'M047': 0.25, 'M021': 1.0}, 'M168': {'M002': 0.625, 'M016': 0.25, 'M006': 1.5, 'M048': 0.5, 'M012': 6.09375, 'M015': 0.1875, 'M040': 0.375, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0}, 'M169': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25, 'M041': 2.0, 'M025': 0.5}, 'M170': {'M041': 6.0}, 'M171': {'M044': 0.5}, 'M172': {'M041': 3.0, 'M016': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0}, 'M173': {'M043': 3.0}, 'M174': {'M007': 0.25, 'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M175': {'M038': 2.0}, 'M176': {'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M177': {'M050': 0.5}, 'M178': {'M044': 2.0, 'M023': 2.25, 'M003': 0.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M004': 0.25, 'M001': 2.0, 'M046': 0.25}, 'M179': {'M014': 1.5, 'M012': 0.5, 'M015': 1.0, 'M003': 0.25}, 'M180': {'M025': 0.5, 'M040': 1.0, 'M045': 1.0, 'M026': 1.5}, 'M181': {'M031': 0.75, 'M047': 0.25}, 'M182': {'M009': 0.5}, 'M183': {'M005': 1.5, 'M048': 0.5, 'M012': 0.09375, 'M015': 0.1875, 'M002': 0.375, 'M040': 0.375}, 'M184': {'M022': 2.0}, 'M185': {'M023': 1.5}, 'M186': {'M018': 1.5, 'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M187': {'M038': 2.0, 'M049': 0.25}, 'M188': {'M029': 1.5, 'M041': 6.0, 'M031': 2.0}, 'M189': {'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M190': {'M019': 2.0, 'M004': 0.25, 'M046': 0.5}, 'M191': {'M041': 0.5, 'M033': 1.5, 'M032': 0.375, 'M042': 3.0}, 'M192': {'M034': 1.0, 'M048': 1.0, 'M029': 1.0}, 'M193': {'M041': 2.0}, 'M194': {'M003': 1.5}, 'M195': {'M030': 2.0, 'M017': 2.0, 'M042': 1.0, 'M002': 0.25, 'M005': 0.0625}, 'M196': {'M043': 1.5, 'M045': 0.5, 'M024': 0.5, 'M009': 1.0}, 'M197': {'M017': 0.5}, 'M198': {'M030': 1.5}, 'M199': {'M025': 1.5}, 'M200': {'M012': 0.75, 'M017': 3.0, 'M001': 0.75, 'M035': 0.75}, 'M201': {'M046': 0.5, 'M045': 1.0}, 'M202': {'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M203': {'M044': 1.5}, 'M204': {'M009': 3.0}, 'M205': {'M011': 1.75, 'M046': 0.25, 'M019': 0.0625, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M206': {'M044': 3.0, 'M012': 2.0}, 'M207': {'M007': 2.0, 'M004': 1.5, 'M027': 0.75, 'M047': 0.5, 'M016': 0.25, 'M048': 0.0625, 'M026': 0.5}, 'M208': {'M034': 6.0}, 'M209': {'M008': 0.75, 'M014': 0.75, 'M033': 1.3125, 'M032': 0.453125, 'M042': 2.625, 'M015': 0.3125, 'M001': 0.125, 'M034': 0.09375, 'M018': 0.25, 'M003': 0.5, 'M049': 1.5, 'M044': 0.5}, 'M210': {'M018': 2.0, 'M006': 0.5, 'M026': 0.5, 'M015': 1.0, 'M045': 0.125, 'M024': 0.125, 'M009': 0.25}, 'M211': {'M002': 2.0, 'M019': 1.5}, 'M212': {'M022': 4.0, 'M006': 2.0, 'M024': 1.0, 'M042': 1.0, 'M023': 1.5, 'M050': 0.25, 'M013': 1.0, 'M012': 0.375, 'M017': 1.5, 'M001': 0.375, 'M035': 0.375}, 'M213': {'M018': 0.5, 'M010': 0.25, 'M027': 0.5, 'M043': 1.0, 'M030': 1.0}, 'M214': {'M008': 1.5, 'M012': 2.25, 'M038': 3.0, 'M003': 1.5, 'M027': 0.375, 'M010': 3.75, 'M033': 7.875, 'M032': 1.96875, 'M042': 15.75, 'M015': 7.875, 'M001': 0.75, 'M034': 0.5625, 'M018': 1.5, 'M036': 3.0, 'M031': 0.375}, 'M215': {'M012': 2.0, 'M010': 0.125, 'M037': 0.125, 'M021': 0.125, 'M041': 6.0, 'M005': 0.5, 'M042': 3.0, 'M039': 1.0}, 'M216': {'M020': 0.5}, 'M217': {'M003': 0.25, 'M034': 12.0, 'M016': 2.0, 'M048': 0.5, 'M026': 4.0, 'M018': 1.5}, 'M218': {'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M219': {'M015': 0.5}, 'M220': {'M003': 1.53125, 'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M032': 0.007812, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M221': {'M046': 3.0}, 'M222': {'M002': 1.5}, 'M223': {'M032': 2.0, 'M034': 0.25}, 'M224': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 3.375, 'M048': 0.09375, 'M026': 0.75, 'M041': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0, 'M019': 0.5}, 'M225': {'M018': 1.5, 'M022': 1.5, 'M050': 1.5, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5}, 'M226': {'M016': 2.0}, 'M227': {'M030': 1.5, 'M033': 0.75, 'M032': 2.1875, 'M042': 1.5, 'M015': 0.25, 'M049': 0.25}, 'M228': {'M005': 0.5}, 'M229': {'M035': 0.5}, 'M230': {'M009': 0.25, 'M046': 2.0, 'M013': 1.5, 'M012': 2.0, 'M002': 1.5}, 'M231': {'M003': 3.0}, 'M232': {'M009': 1.0, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M037': 0.25}, 'M233': {'M043': 2.0, 'M013': 2.0, 'M003': 0.5, 'M035': 1.0, 'M022': 1.0}, 'M234': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M043': 1.5, 'M029': 0.25, 'M015': 0.5}, 'M235': {'M022': 1.5}, 'M236': {'M001': 0.5, 'M024': 1.5, 'M020': 1.0}, 'M237': {'M029': 0.375, 'M003': 1.5, 'M025': 3.875, 'M035': 1.5, 'M040': 0.25, 'M045': 0.25, 'M026': 0.375, 'M013': 1.5}, 'M238': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M050': 1.5}, 'M239': {'M035': 0.5, 'M031': 4.5, 'M009': 0.75, 'M047': 1.5, 'M033': 16.875, 'M032': 4.21875, 'M042': 33.75, 'M015': 3.375, 'M036': 6.0, 'M014': 0.25, 'M004': 0.5}, 'M240': {'M026': 3.0}, 'M241': {'M003': 2.0, 'M018': 2.0, 'M028': 1.0}, 'M242': {'M006': 0.5, 'M033': 1.0, 'M020': 1.5}, 'M243': {'M001': 0.5}, 'M244': {'M016': 1.5, 'M040': 0.5}, 'M245': {'M039': 1.0, 'M001': 0.5, 'M021': 2.0, 'M031': 0.25}, 'M246': {'M015': 0.25, 'M041': 0.25}, 'M247': {'M037': 1.5}, 'M248': {'M018': 1.5, 'M039': 0.25}, 'M249': {'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M250': {'M035': 2.0, 'M043': 0.75, 'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M251': {'M012': 3.0}, 'M252': {'M026': 0.5, 'M002': 1.5, 'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M253': {'M044': 0.25, 'M010': 0.25, 'M012': 1.0}, 'M254': {'M009': 1.0, 'M033': 0.25, 'M002': 1.0, 'M005': 1.0}, 'M255': {'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M048': 1.0, 'M039': 0.5}, 'M256': {'M038': 0.5, 'M036': 0.25, 'M030': 0.75}, 'M257': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M009': 0.5, 'M047': 2.0}, 'M258': {'M001': 2.0, 'M023': 1.5, 'M034': 1.5}, 'M259': {'M021': 0.25, 'M010': 0.5, 'M022': 0.125, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M015': 0.125, 'M041': 1.0, 'M048': 1.0, 'M027': 1.0}, 'M260': {'M042': 0.5}, 'M261': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 0.375, 'M048': 0.09375, 'M026': 0.75, 'M037': 1.0, 'M041': 6.0, 'M010': 0.5}, 'M262': {'M020': 1.5}, 'M263': {'M019': 6.0, 'M004': 0.75, 'M046': 1.5}, 'M264': {'M019': 0.5}, 'M265': {'M046': 1.5}, 'M266': {'M029': 1.5, 'M016': 2.0}, 'M267': {'M041': 0.5, 'M007': 1.0, 'M015': 0.25}, 'M268': {'M020': 0.5, 'M015': 2.0, 'M010': 0.25}, 'M269': {'M019': 1.0, 'M005': 0.375, 'M048': 0.125, 'M012': 0.023438, 'M015': 0.046875, 'M002': 0.09375, 'M040': 0.09375, 'M025': 0.375}, 'M270': {'M012': 0.5}, 'M271': {'M026': 0.5, 'M015': 1.625, 'M010': 0.125, 'M048': 0.5, 'M007': 0.75, 'M045': 0.375, 'M043': 0.375, 'M029': 0.0625, 'M003': 2.0}, 'M272': {'M041': 0.25, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5, 'M028': 1.0}, 'M273': {'M049': 0.75, 'M042': 3.375, 'M032': 3.375, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0, 'M001': 0.75, 'M018': 2.0}, 'M274': {'M049': 1.5, 'M043': 1.5, 'M008': 3.0, 'M033': 0.5625, 'M032': 0.140625, 'M042': 1.125, 'M048': 0.1875, 'M029': 3.0, 'M015': 0.375, 'M028': 3.0, 'M016': 2.0, 'M023': 2.0}, 'M275': {'M007': 0.5, 'M015': 1.0, 'M005': 1.0, 'M026': 2.0, 'M011': 1.0}, 'M276': {'M041': 1.5, 'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M277': {'M048': 1.5, 'M023': 2.0, 'M011': 2.0, 'M018': 1.0}, 'M278': {'M008': 1.5}, 'M279': {'M044': 0.75, 'M038': 0.25, 'M008': 0.5, 'M002': 1.5, 'M005': 0.375, 'M012': 0.5}, 'M280': {'M030': 2.75, 'M016': 2.0, 'M033': 12.0, 'M032': 3.0, 'M042': 24.0, 'M015': 4.0, 'M049': 1.0, 'M003': 2.0, 'M028': 0.25}, 'M281': {'M027': 0.5}, 'M282': {'M023': 2.0, 'M046': 2.0, 'M008': 1.5, 'M032': 4.0, 'M034': 0.5}, 'M283': {'M008': 1.0, 'M028': 0.5, 'M013': 1.5}, 'M284': {'M018': 1.0, 'M015': 2.0}, 'M285': {'M008': 1.0, 'M027': 1.0, 'M040': 2.0, 'M017': 2.0, 'M009': 2.0}, 'M286': {'M044': 1.0}, 'M287': {'M037': 0.5, 'M002': 1.5, 'M014': 0.25}, 'M288': {'M013': 2.0}, 'M289': {'M032': 0.25, 'M046': 0.5, 'M045': 0.25}, 'M290': {'M048': 1.5, 'M015': 0.25}, 'M291': {'M007': 1.0, 'M028': 1.5, 'M027': 2.0, 'M010': 0.375, 'M037': 0.375, 'M021': 0.375}, 'M292': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25, 'M006': 0.5, 'M033': 1.0, 'M020': 1.5, 'M040': 1.5, 'M031': 0.25}, 'M293': {'M011': 0.25, 'M014': 0.375, 'M012': 0.125, 'M015': 0.25, 'M003': 0.0625}, 'M294': {'M031': 1.5, 'M036': 1.5, 'M029': 1.5, 'M009': 1.5}, 'M295': {'M045': 0.5}, 'M296': {'M020': 1.5}, 'M297': {'M042': 1.0, 'M017': 0.5, 'M041': 2.0, 'M020': 2.0, 'M029': 0.375, 'M031': 0.5}, 'M298': {'M018': 1.5, 'M047': 2.0, 'M044': 0.125}, 'M299': {'M021': 2.0, 'M009': 1.5, 'M005': 0.25, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M300': {'M007': 0.25, 'M014': 0.25, 'M003': 0.5, 'M032': 0.125, 'M006': 1.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}}
VOL_TICK_BPS = {'M001': 37.25, 'M002': 31.04, 'M003': 25.8, 'M004': 32.39, 'M005': 35.1, 'M006': 19.62, 'M007': 40.12, 'M008': 22.06, 'M009': 25.3, 'M010': 35.55, 'M011': 35.8, 'M012': 20.19, 'M013': 43.4, 'M014': 35.15, 'M015': 45.57, 'M016': 40.75, 'M017': 19.13, 'M018': 45.36, 'M019': 37.28, 'M020': 45.6, 'M021': 45.85, 'M022': 33.59, 'M023': 35.6, 'M024': 33.94, 'M025': 24.27, 'M026': 36.68, 'M027': 19.15, 'M028': 45.13, 'M029': 31.79, 'M030': 22.09, 'M031': 41.96, 'M032': 35.96, 'M033': 47.21, 'M034': 29.64, 'M035': 34.36, 'M036': 28.67, 'M037': 47.97, 'M038': 29.13, 'M039': 24.09, 'M040': 22.38, 'M041': 39.58, 'M042': 20.92, 'M043': 35.03, 'M044': 22.61, 'M045': 48.3, 'M046': 35.42, 'M047': 21.82, 'M048': 33.33, 'M049': 24.03, 'M050': 39.3}
CUST_X6 = {'EL5P': 0.5692, 'FI8G': 0.4415, 'HL4I': 0.5551, 'KY0S': 0.5095, 'MF4H': 0.4982, 'MH8G': 0.4418, 'MM8M': 0.491, 'QN1N': 0.4962, 'VC9Y': 0.5064, 'WC5L': 0.4535, 'WL2X': 0.5671, 'XA9V': 0.5089}

# ---- embedded constants: XLEGS (formula legs, from the settlement rules), VOL_TICK_BPS (history per-tick vol prior, adapted online), CUST_X6 (history customer accuracy at h=6, prior shrunk toward live hit rates) ----


# ---------------------------------------------------------------------------------------------------
# "flow" family core (hand-written 2026-11-26 from first principles; no rival code).
# Edge sources, in order of size (measured on r8 history, analysis in the operator session):
#   1. The public RFQ stream is a drift signal. Each customer is right a fixed fraction x_c of the time
#      about the product's fair move over ~6 intervals (knowledge/data/customer_accuracy.json, h=6).
#      An RFQ on product j with side s says E[dlog F_j] = (2x_c-1) s sqrt(2/pi) sigma_j,H. Mapped onto the
#      50 independent legs through the formula weights, summed over RFQs, decayed linearly over the horizon,
#      it is a calibrated forecast (history: slope 0.99, corr 0.2 vs the forward 6-interval move).
#   2. Positions taken on that forecast are held to settlement (fair price, no exit cost). Every product is
#      traded by the marginal-lot rule: buy lot l while mu - displacement - fee - premium - l/k > 0, up to a
#      band level k (|mu| - fee - prem); no unwind when a signal fades. Expensive formula products give the
#      same bps move for far less walk cost per unit of notional.
#   3. Quotes price the same forecast: informed flow is charged its expected move, contrarian flow is won
#      cheaply, fills that move us toward the band level save exchange costs. A per-customer edge controller
#      learns how tight competitors are from the public results.
#   4. Limits: interval/session/max-risk per product and per group, all quotes of an interval assumed to fill
#      together; caps glide to the session limits before the close.
#   5. (sat) The summed forecast is the first-order term of a log-odds posterior on each leg's direction; it is
#      saturated per leg as c*tanh(mu/c), c = sat_gain*sqrt(2/pi)*sd (slope 1 at 0, ceiling = E|move|).
# ---------------------------------------------------------------------------------------------------
SQRT2PI = math.sqrt(2.0 / math.pi)


class FlowDealer:
    def __init__(self, params):
        g = params.get
        self.H = int(g("horizon", 6))                      # signal horizon, intervals
        self.prem = g("prem_bps", 10.0) / 1e4              # extra hurdle for signal trades
        self.cap_frac = g("cap_frac", 0.8)                 # exchange positions <= cap_frac x interval limit
        self.end_glide = int(g("end_glide", 8))            # intervals over which caps glide to session limits
        self.end_frac = g("end_frac", 0.95)
        self.sig_scale = g("sig_scale", 1.0)               # multiplies the forecast
        self.mu_cap = g("mu_cap_sd", 1.0)                  # |mu_i| <= mu_cap x sigma_i,H
        self.min_a = g("min_abs_a", 0.025)                 # customers with |2x-1| below this are neutral
        self.kappa_w0 = g("kappa_prior_w", 6.0)
        self.cust_n1 = g("cust_live_n", 300.0)
        self.cust_n_fast = g("cust_fast_n", 40.0)
        self.cust_z = g("cust_guard_z", 2.5)
        self.q_m0 = g("quote_m0_bps", 0.5) / 1e4           # minimum margin over cost
        self.q_emax = g("quote_emax_bps", 35.0) / 1e4
        self.q_save = g("quote_save_w", 1.0)               # weight on exchange cost saved by a toward-band fill
        self.q_inv = g("quote_inv_bps", 6.0) / 1e4         # convex inventory charge at the cap
        self.q_cnt = g("quote_count_cash", 0.0)            # points bonus per filled order (cash)
        self.c_init = g("ctrl_init_bps", 2.0) / 1e4
        self.c_up = g("ctrl_up_bps", 0.15) / 1e4
        self.c_down = g("ctrl_down_bps", 0.4) / 1e4
        self.c_lr = g("ctrl_lr", 0.25)
        self.c_under = g("ctrl_under_bps", 0.3) / 1e4
        self.c_lo = g("ctrl_lo_bps", -25.0) / 1e4
        self.q_guard = g("quote_guard_frac", 0.95)         # worst-case fills <= this x interval limit
        self.mr_frac = g("max_risk_frac", 0.9)
        self.breach_reserve = int(g("breach_reserve", 2))
        self.oit = bool(g("oit", 1))                        # track other dealers' impact
        self.imp_cap = g("impact_cap", 0.012)
        self.tol = g("limit_tol_bps", 1.5) / 1e4
        self.max_slice = g("max_slice_frac", 0.35)         # max lots per tick as a fraction of cap
        self.fac_cap = g("factor_cap", 0.0)                 # 0 = off; else |exposure_i| <= fac_cap x 50 units
        self.event_var = bool(g("event_var", 1))
        self.vol_a = g("vol_alpha", 0.01)
        self.early_on = bool(g("early_on", 1))             # v2: trade the new RFQs' forecast from on_market
        self.early_frac = g("early_frac", 1.0)             # share of the band move done early
        # saturation of the aggregated forecast (Bayesian log-odds posterior)
        try:
            self.sat_gain = float(g("sat_gain", 1.0))
        except Exception:
            self.sat_gain = 1.0
        try:
            sm = float(g("sat_mix", 1.0))
        except Exception:
            sm = 1.0
        if not math.isfinite(sm):
            sm = 1.0
        self.sat_mix = max(0.0, min(1.0, sm))
        self.fade_w = g("fade_w", 0.0)                     # v3 (claude_bot_13): weight on fading the screen's impact displacement D
        self.fade_prem = g("fade_prem_bps", 4.0) / 1e4     # v3: extra hurdle for the fade part
        self.ready = False
        self.iv_quotes = {}                                 # v2: order_id -> (interval, j, d, q) of quotes sent

    # ------------------------------------------------------------------ setup
    def _setup(self, market):
        prods = market["products"]
        self.P = sorted(prods)
        self.ix = {p: i for i, p in enumerate(self.P)}
        n = len(self.P)
        self.n = n
        f = lambda key, d=0.0: np.array([float(prods[p].get(key) if prods[p].get(key) is not None else d) for p in self.P])
        self.k = np.maximum(f("liquidity", 1e9), 1.0)
        self.hl = np.maximum(f("impact_half_life", 15.0), 0.5)
        self.fee = f("fee_rate", 0.00025)
        self.lot = np.maximum(f("lot_size", 1.0), 1e-9)
        self.ilong, self.ishort = f("interval_max_long", 1e9), f("interval_max_short", 1e9)
        self.slong, self.sshort = f("max_long", 1e9), f("max_short", 1e9)
        self.mrisk = f("max_risk", 1e9)
        self.tick = np.maximum(f("tick_size", 0.01), 1e-9)
        self.trad = np.array([bool(prods[p].get("tradable_against_exchange", True)) for p in self.P])
        self.ind = [p for p in self.P if p not in XLEGS]
        self.ii = {p: i for i, p in enumerate(self.ind)}
        self.ind_ix = np.array([self.ix[p] for p in self.ind])
        m = len(self.ind)
        self.W = np.zeros((n, m))
        for p in self.P:
            legs = XLEGS.get(p)
            if legs is None:
                self.W[self.ix[p], self.ii[p]] = 1.0
            else:
                for l, w in legs.items():
                    if l in self.ii:
                        self.W[self.ix[p], self.ii[l]] += w
        v = np.array([VOL_TICK_BPS.get(p, 30.0) for p in self.ind]) / 1e4
        self.var_tick = v * v                                # per-tick variance of independents (prior)
        self.groups = []
        for gr in risk_groups(market):
            idx = [self.ix[p] for p in gr["weights"] if p in self.ix]
            w = np.array([float(gr["weights"][p]) for p in gr["weights"] if p in self.ix])
            if not idx:
                continue
            big = 1e9
            self.groups.append({"idx": np.array(idx), "w": w, "il": float(gr.get("interval_limit") or big),
                                "sl": float(gr.get("limit") or big), "mr": float(gr.get("max_risk") or big),
                                "gross": gr.get("measure") == "gross"})
        self.prod_groups = [[] for _ in range(n)]
        for gi, gr in enumerate(self.groups):
            for j, w in zip(gr["idx"], gr["w"]):
                self.prod_groups[j].append((gi, w))
        info = round_info(market)
        self.max_breaches = int(info.get("MAX_BREACHES") or 10)              # fix F5
        self.n_intervals = info.get("NUM_INTERVALS")
        # customers
        self.a0 = {}
        for c, x in CUST_X6.items():
            a = 2.0 * x - 1.0
            self.a0[c] = a if abs(a) >= self.min_a else 0.0
        self.cstat = {}                                       # c -> [n, hits]
        self.kxy, self.kxx = 0.0, 0.0
        self.kappa = 1.0
        # state
        self.px = None
        self.lpx = None
        self.ver = None
        self.t_last = None
        self.I_own = np.zeros(n)
        self.I_oth = np.zeros(n)
        self.own_pend = np.zeros(n)
        self.fair = None
        self.lfair = None
        self.sig = {}                                         # interval -> (t_start, vec)
        self.cur_iv = None
        self.iv_t0 = None
        self.iv_closes = None                                 # fix F1
        self.isec = 5.0                                       # fix F2
        self.seen = set()
        self.pending = {}                                     # interval -> list of (c, j, s, lfair)
        self.ctrl = {}
        self.qmem = {}                                        # order_id -> (edge, cls, fair, side)
        self.last_trade_tick = None
        self.mu_ind = np.zeros(m)
        self.mu_all = np.zeros(n)
        self.mu_tick = None
        self.ev = []
        self.ev_extra = np.zeros(m)                           # last event variance over the horizon (independents)
        self.ready = True

    # ------------------------------------------------------------------ prices / fair value
    def _now(self):
        return time.time()

    def _prices(self, market):
        ver = market.get("price_version")
        if ver == self.ver and self.fair is not None:
            return False
        pr = market["prices"]
        newp = np.array([float(pr.get(p) or 0.0) for p in self.P])
        newp = np.where(newp > 0, newp, self.px if self.px is not None else 1.0)
        now = self._now()
        tick = True
        if self.px is not None:
            dt = max(0.0, now - (self.t_last or now))
            if dt > 0:
                dec = 0.5 ** (dt / self.hl)
                self.I_own *= dec
                self.I_oth *= dec
            lnew = np.log(newp)
            diff = lnew - self.lpx
            ch = np.abs(diff) > 1e-12
            nch = int(ch.sum())
            tick = nch >= max(30, self.n // 6)
            if not tick:
                if self.oit:
                    oth = np.where(ch, diff - self.own_pend, 0.0)
                    self.I_oth = np.clip(self.I_oth + oth, -self.imp_cap, self.imp_cap)
                self.own_pend = np.where(ch, 0.0, self.own_pend)
            else:
                self.own_pend[:] = 0.0
                d_ind = diff[self.ind_ix]
                self.var_tick += self.vol_a * (np.minimum(d_ind * d_ind, 25.0 * self.var_tick) - self.var_tick)
        self.px = newp
        self.lpx = np.log(newp)
        self.ver = ver
        self.t_last = now
        imp = np.clip(self.I_own + self.I_oth, -self.imp_cap, self.imp_cap)
        self.lfair = self.lpx - imp
        self.fair = np.exp(self.lfair)
        return tick

    # ------------------------------------------------------------------ interval clock / customers
    def _iv_start(self, closes):
        """Interval start from the published deadline; a start in the future is a provisional pre-start deadline."""
        now = self._now()
        if not closes:
            return now
        t0 = float(closes) - self.isec
        return now if t0 > now + 0.5 else t0                            # fix F1

    def _interval(self, market):
        iv = market["interval_id"]
        isec = float(market.get("interval_seconds") or 5.0)
        self.isec = isec if isec > 0 else 5.0                           # fix F2: published interval length
        closes = market.get("closes_at")
        if iv == self.cur_iv:
            # fix F1: start() re-sends interval 1 with the real deadline after a pre-start wait: re-anchor its clock
            # (never in the closing window, whose deadline is the final window's)
            if closes and not market.get("closing") and closes != self.iv_closes:
                self.iv_closes = closes
                self.iv_t0 = self._iv_start(closes)
                if iv in self.sig:
                    self.sig[iv] = (self.iv_t0, self.sig[iv][1])
                    self.mu_tick = None
            return False
        self.cur_iv = iv
        self.iv_closes = closes
        self.iv_t0 = self._iv_start(closes)
        # score RFQs published H intervals ago (live informedness check)
        old = [t for t in self.pending if t <= iv - self.H]
        for t in old:
            for c, j, s, lf in self.pending.pop(t):
                y = 1.0 if s * (self.lfair[j] - lf) > 0 else -1.0
                st = self.cstat.setdefault(c, [0, 0])
                st[0] += 1
                st[1] += 1 if y > 0 else 0
                a = self.a0.get(c, 0.0)
                if a:
                    self.kxy += y * a
                    self.kxx += a * a
        prior_w = self.kappa_w0
        self.kappa = max(0.0, min(1.4, (self.kxy + prior_w) / (self.kxx + prior_w)))
        for t in [t for t in self.sig if t <= iv - self.H - 1]:
            del self.sig[t]
        if len(self.seen) > 20000:                              # keep ids of orders still open (no double counting)
            self.seen = {o for o in self.seen if o in self.open_ids} if hasattr(self, "open_ids") else set()
        if len(self.qmem) > 20000:
            self.qmem = {}
        return True

    def _a(self, c):
        """Informedness 2x-1 of customer c: history prior scaled by the pooled live strength kappa, shrunk toward
        the customer's own live hit rate; a live rate that contradicts the prior by > cust_z standard errors
        switches to a weak prior (roster changed)."""
        a = self.a0.get(c, 0.0) * self.kappa
        st = self.cstat.get(c)
        if st and st[0] > 30:
            n = float(st[0])
            a_live = 2.0 * st[1] / n - 1.0
            n0 = self.cust_n1
            if n >= 100 and abs(a_live - a) * math.sqrt(n) > self.cust_z:
                n0 = self.cust_n_fast
            a = (n * a_live + n0 * a) / (n + n0)
        return a

    def _event_var(self, market):
        """Extra variance over the horizon from announced jump windows (customers' sides include the jump)."""
        extra = np.zeros(len(self.ind))
        if not self.event_var:
            return extra
        t = market["interval_id"]
        for e in price_events(market):
            p = e.get("product_id")
            if p not in self.ii:
                continue
            lo, hi = int(e.get("first_interval", 0)), int(e.get("last_interval", 0))
            if hi < t or lo > t + self.H:
                continue
            span = max(1, hi - lo + 1)
            ov = max(0, min(hi, t + self.H) - max(lo, t) + 1)
            pj = min(1.0, ov / span)
            m = float(e.get("mean_abs_pct", 0.0)) / 100.0
            extra[self.ii[p]] += pj * (m * m) * 1.57          # E[x^2] for |x| ~ exponential-ish with mean m
        return extra

    def _new_orders(self, orders, market):
        self.open_ids = {o["order_id"] for o in orders}
        new = [o for o in orders if o["order_id"] not in self.seen and float(o.get("quantity") or 0) > 0]
        if not new:
            return
        for o in new:
            self.seen.add(o["order_id"])
        iv = market["interval_id"]
        js = np.array([self.ix.get(o["product_id"], -1) for o in new])
        ok = js >= 0
        if not ok.any():
            return
        new = [o for o, b in zip(new, ok) if b]
        js = js[ok]
        sgn = np.array([1.0 if o["side"] == "BUY" else -1.0 for o in new])
        pend = self.pending.setdefault(iv, [])
        for o, j, s in zip(new, js, sgn):
            pend.append((o["customer_id"], int(j), float(s), float(self.lfair[j])))
        a = np.array([self._a(o["customer_id"]) for o in new]) * self.sig_scale
        use = np.abs(a) > 1e-9
        if not use.any():
            return
        js, sgn, a = js[use], sgn[use], a[use]
        Fi = self.fair[self.ind_ix]
        B = self.W[js] * Fi[None, :] / self.fair[js][:, None]          # dlog F_j / dlog P_i
        ev = self._event_var(market)
        try:
            if np.shape(ev) == (len(self.ind),):
                self.ev_extra = np.array(ev, dtype=float)
        except Exception:
            pass
        sig2 = self.var_tick * (10.0 * self.H) + ev
        V = B * sig2[None, :]
        den = np.sqrt(np.maximum((B * V).sum(1), 1e-18))
        D = ((a * sgn * SQRT2PI) / den)[:, None] * V
        vec = D.sum(0)
        t0, old = self.sig.get(iv, (self.iv_t0, None))
        self.sig[iv] = (t0, vec if old is None else old + vec)
        self.mu_tick = None                                             # force recompute

    def _sat(self, mu, sd):
        """Per-leg saturation c*tanh(mu/c), c = sat_gain*sqrt(2/pi)*sd; blended with the linear mu by sat_mix."""
        try:
            mu = np.asarray(mu, dtype=float)
            sd = np.asarray(sd, dtype=float)
            if mu.shape != sd.shape:
                return mu
            mix = self.sat_mix
            if mix <= 0.0:
                return mu
            with np.errstate(all="ignore"):
                c = self.sat_gain * SQRT2PI * sd
                ok = np.isfinite(c) & (c > 1e-12)
                cs = np.where(ok, c, 1.0)
                mus = np.where(ok, cs * np.tanh(mu / cs), mu)
                mus = np.where(np.isfinite(mus), mus, mu)
            return (1.0 - mix) * mu + mix * mus
        except Exception:
            return mu

    def _mu(self):
        now = self._now()
        key = (self.ver, self.cur_iv)
        if self.mu_tick == key:
            return
        Ht = self.isec * self.H                                         # seconds (fix F2: published interval length)
        mu = np.zeros(len(self.ind))
        for t, (t0, vec) in self.sig.items():
            w = 1.0 - (now - t0) / Ht
            if w > 0:
                mu += w * vec
        base_var = self.var_tick * (10.0 * self.H)
        sd = np.sqrt(base_var)
        ev = getattr(self, "ev_extra", None)
        if ev is None or np.shape(ev) != np.shape(base_var):
            ev = np.zeros_like(base_var)
        with np.errstate(all="ignore"):
            sd_sat = np.sqrt(np.maximum(base_var + ev, 0.0))
        mu = self._sat(mu, sd_sat)
        mu = np.clip(mu, -self.mu_cap * sd, self.mu_cap * sd)
        self.mu_ind = mu
        Fi = self.fair[self.ind_ix]
        B = self.W * Fi[None, :] / self.fair[:, None]
        self.mu_all = B @ mu
        self.mu_tick = key

    # ------------------------------------------------------------------ caps
    def _caps(self, market):
        """Exchange-position caps (long, short) per product for this moment."""
        capL = np.minimum(self.cap_frac * self.ilong, self.mr_frac * self.mrisk)
        capS = np.minimum(self.cap_frac * self.ishort, self.mr_frac * self.mrisk)
        left = None
        if self.n_intervals:
            left = int(self.n_intervals) - int(market["interval_id"])
        if market.get("closing"):
            left = -1
        if left is not None and left < self.end_glide:
            f = max(0.0, (left + 1) / float(self.end_glide)) if left >= 0 else 0.0
            capL = np.minimum(capL, self.end_frac * self.slong + f * np.maximum(0.0, capL - self.end_frac * self.slong))
            capS = np.minimum(capS, self.end_frac * self.sshort + f * np.maximum(0.0, capS - self.end_frac * self.sshort))
        return capL, capS

    def _group_room(self, pos, j, side_sign, frac_il):
        """How many units product j can move in side_sign direction before a group limit (frac x interval limit)."""
        room = 1e18
        for gi, w in self.prod_groups[j]:
            gr = self.groups[gi]
            gp = float(np.dot(gr["w"], pos[gr["idx"]])) if not gr["gross"] else float(np.abs(gr["w"] * pos[gr["idx"]]).sum())
            lim = min(frac_il * gr["il"], self.mr_frac * gr["mr"])
            d = w * side_sign
            if gr["gross"]:                                     # gross: sum|w x pos|; only moves away from zero add
                pj = float(pos[j])
                if pj * side_sign >= 0:                         # increasing |pos_j| (or from flat)
                    room = min(room, max(0.0, (lim - gp) / max(abs(w), 1e-12)))
                continue
            if d > 0:
                room = min(room, max(0.0, (lim - gp) / d))
            elif d < 0:
                room = min(room, max(0.0, (lim + gp) / -d))
        return room

    # ------------------------------------------------------------------ hedge / signal trading
    def early(self, market, portfolio):
        """v2: on_market of a new interval carries the new RFQs; the last match's fills are not in the portfolio yet,
        so every quote still open from earlier intervals counts as filled on the side that hurts the cap check."""
        if not self.ready:
            self._setup(market)
            self.ind_set = set(int(x) for x in self.ind_ix)
        if not self.early_on:
            return []
        self._prices(market)
        self._interval(market)
        self._new_orders(market.get("active_orders") or [], market)
        self._mu()
        iv = market["interval_id"]
        ekey = (iv, market.get("price_version"))
        if ekey == getattr(self, "_early_key", None):                   # fix F8: same market again (live start(), reconnect):
            return []                                                   # the first batch is still in flight; hedge() follows
        self._early_key = ekey
        posd = portfolio.get("positions", {})
        pos = np.array([float(posd.get(p, 0.0)) for p in self.P])
        up, dn = pos.copy(), pos.copy()
        closing = bool(market.get("closing"))                           # fix F7: the closing window keeps the final id
        for oid, (t, j, d, q) in list(self.iv_quotes.items()):
            if t >= iv and not (closing and t == iv):
                continue
            if t < iv - 1:
                del self.iv_quotes[oid]
                continue
            if d > 0:
                up[j] += q
            else:
                dn[j] -= q
        return self.trades(market, portfolio, early=(up, dn))

    def trades(self, market, portfolio, early=None):
        if not self.ready:
            self._setup(market)
        tick = self._prices(market)
        self._interval(market)
        self._mu()
        posd = portfolio.get("positions", {})
        pos = np.array([float(posd.get(p, 0.0)) for p in self.P])
        if early is not None:
            posU, posD = early
        else:
            posU = posD = pos
        halted_soon = breach_count(portfolio) >= self.max_breaches - self.breach_reserve
        capL, capS = self._caps(market)
        closing = bool(market.get("closing"))
        D = self.lpx - self.lfair                                       # screen displacement over fair (log)
        fw = self.fade_w
        mu = self.mu_all - fw * D                                       # v3: alpha = forecast - fade_w x displacement
        hurdle = self.fee + self.prem + (self.fade_prem * min(1.0, fw) if fw > 0 else 0.0)
        out = []
        # forced reductions first (over caps, groups over interval limits)
        over_long = pos - capL
        over_short = -pos - capS
        if early is not None:                                           # no forced reductions on unknown fills
            over_long = np.zeros(self.n)
            over_short = np.zeros(self.n)
        lvl = np.sign(mu) * np.minimum(np.where(mu > 0, capL, capS), self.k * np.maximum(0.0, np.abs(mu) - hurdle))
        if halted_soon:
            lvl = np.zeros_like(lvl)
        want = np.zeros(self.n)
        # band: move toward lvl only in mu's direction, limited by the marginal-lot rule incl. displacement
        up = (mu > 0) & (posU < lvl)
        dn = (mu < 0) & (posD > lvl)
        Dr = (1.0 - min(1.0, fw)) * D                                   # displacement not already inside alpha
        room_up = np.floor(self.k * np.maximum(0.0, mu - Dr - hurdle - self.tol))
        room_dn = np.floor(self.k * np.maximum(0.0, -mu + Dr - hurdle - self.tol))
        ef = self.early_frac if early is not None else 1.0
        want = np.where(up, np.floor(ef * np.minimum(lvl - posU, room_up)), want)
        want = np.where(dn, -np.floor(ef * np.minimum(posD - lvl, room_dn)), want)
        if halted_soon:
            want = np.zeros(self.n)
        # forced reductions
        want = np.where(over_long > 0.5, -np.ceil(over_long), want)
        want = np.where(over_short > 0.5, np.ceil(over_short), want)
        sl = np.maximum(1.0, np.ceil(self.max_slice * np.maximum(capL, capS)))
        want = np.clip(want, -sl, sl)
        want = np.where(self.trad, want, 0.0)
        idx = np.nonzero(np.abs(want) >= 1.0)[0]
        if len(idx) == 0:
            self._last_batch = None
            return out
        eff = []                                                        # fix F6: own impact booked after the repeat check
        # factor exposure cap (optional)
        for j in idx[np.argsort(-np.abs(want[idx] * self.px[idx] * mu[idx]))][:150]:
            try:
                q = float(want[j])
                s = 1.0 if q > 0 else -1.0
                forced = (over_long[j] > 0.5 and s < 0) or (over_short[j] > 0.5 and s > 0)
                if not forced:
                    gr = self._group_room(posU if s > 0 else posD, j, s, self.cap_frac)
                    q = s * min(abs(q), math.floor(gr))
                q = s * math.floor(abs(q) / self.lot[j]) * self.lot[j]
                if abs(q) < self.lot[j]:
                    continue
                nl = abs(q) / self.lot[j]
                lim = self.px[j] * math.exp(s * ((nl + 1.0) / (2.0 * self.k[j]) + self.tol + (0.002 if forced else 0.0)))
                pid = self.P[j]
                out.append((pid, "BUY" if s > 0 else "SELL", float(abs(q)), float(round(lim, 6))))
                eff.append((j, s * nl / self.k[j]))                         # fix F6
                pos[j] += q
                if s > 0:
                    posU[j] = posU[j] + q if early is not None else pos[j]
                else:
                    posD[j] = posD[j] + q if early is not None else pos[j]
            except Exception:                                   # fix F4: one bad item never stops the rest
                self.err = getattr(self, "err", 0) + 1
                pass
        key = (market.get("price_version"), tuple((t[0], t[1], t[2]) for t in out))
        if out and key == getattr(self, "_last_batch", None):      # same batch, same prices: it was rejected -> stop
            self.n_dup = getattr(self, "n_dup", 0) + 1
            return []                                                   # fix F6: nothing sent -> no own impact booked
        self._last_batch = key
        for j, x in eff:                                                # fix F6
            self.own_pend[j] += x
            self.I_own[j] = max(-self.imp_cap, min(self.imp_cap, self.I_own[j] + x))
        return out

    def fill(self, fill):
        if fill.get("source") != "exchange" or not self.ready:
            return
        j = self.ix.get(fill.get("product_id"))
        if j is None:
            return
        pb, pa = fill.get("price_before"), fill.get("price_after")
        s = 1.0 if fill.get("side") == "BUY" else -1.0
        nl = float(fill.get("quantity", 0.0)) / self.lot[j]
        est = s * nl / self.k[j]
        if pb and pa and pb > 0 and pa > 0:
            real = math.log(pa / pb)
            self.I_own[j] = max(-self.imp_cap, min(self.imp_cap, self.I_own[j] + (real - est)))

    # ------------------------------------------------------------------ quoting
    def _cls(self, c, j):
        return (c, 1 if j in self.ind_set else 0)

    def quotes(self, orders, market, portfolio):
        if not self.ready:
            self._setup(market)
            self.ind_set = set(int(x) for x in self.ind_ix)
        if not hasattr(self, "ind_set"):
            self.ind_set = set(int(x) for x in self.ind_ix)
        self._prices(market)
        self._interval(market)
        self._new_orders(orders, market)
        self._mu()
        posd = portfolio.get("positions", {})
        pos = np.array([float(posd.get(p, 0.0)) for p in self.P])
        out = {}
        if breach_count(portfolio) >= self.max_breaches - self.breach_reserve:
            return {o["order_id"]: None for o in orders}
        capL, capS = self._caps(market)
        mu = self.mu_all
        cand = []
        for o in orders:
            try:
                oid = o["order_id"]
                j = self.ix.get(o["product_id"])
                if j is None:
                    out[oid] = None
                    continue
                F = self.fair[j]
                s = 1.0 if o["side"] == "BUY" else -1.0             # customer side
                d = -s                                                # our position change direction
                q = float(o["quantity"])
                if q <= 0:
                    out[oid] = None
                    continue
                drift_u = d * mu[j]                                   # value per unit of notional from the forecast
                lvl = math.copysign(min(capL[j] if mu[j] > 0 else capS[j], self.k[j] * max(0.0, abs(mu[j]) - self.fee[j] - self.prem)), mu[j])
                p0, p1 = pos[j], pos[j] + d * q
                toward = 0.0
                if (lvl - p0) * d > 0:
                    toward = min(q, abs(lvl - p0))
                save_u = self.q_save * (toward / q) * (self.fee[j] + 0.5 * toward / self.k[j])
                cap = capL[j] if p1 > 0 else capS[j]
                inv_u = 0.0
                if abs(p1) > abs(p0) and cap > 0:
                    fr = min(1.5, abs(p1) / cap)
                    inv_u = self.q_inv * fr * fr
                elif cap > 0:
                    fr = min(1.5, abs(p0) / cap)
                    inv_u = -0.5 * self.q_inv * fr * fr
                cnt_u = self.q_cnt / max(1e-9, q * F)
                e_min = self.q_m0 - drift_u - save_u + inv_u - cnt_u
                cls = self._cls(o["customer_id"], j)
                e_c = self.ctrl.get(cls, self.c_init)
                e = max(e_min, e_c)
                if e > self.q_emax:
                    out[oid] = None
                    continue
                value = q * F * (e - e_min + self.q_m0)
                cand.append((value, oid, j, d, q, e, F, o["side"], cls))
            except Exception:                                   # fix F4: one bad item never stops the rest
                self.err = getattr(self, "err", 0) + 1
                out[o.get("order_id")] = None
        # all quotes of the interval may fill together: worst-case product and group checks
        cand.sort(key=lambda t: -t[0])
        addL = np.zeros(self.n)
        addS = np.zeros(self.n)
        gL = [0.0] * len(self.groups)
        gS = [0.0] * len(self.groups)
        gpos = [float(np.dot(g["w"], pos[g["idx"]])) if not g["gross"] else float(np.abs(g["w"] * pos[g["idx"]]).sum())
                for g in self.groups]
        gG = [0.0] * len(self.groups)                           # gross groups: worst case = every quote fills, no netting
        limL = np.minimum(self.q_guard * self.ilong, self.mr_frac * self.mrisk)
        limS = np.minimum(self.q_guard * self.ishort, self.mr_frac * self.mrisk)
        for value, oid, j, d, q, e, F, side, cls in cand:
            try:
                if d > 0 and pos[j] + addL[j] + q > limL[j]:
                    out[oid] = None
                    continue
                if d < 0 and pos[j] - addS[j] - q < -limS[j]:
                    out[oid] = None
                    continue
                okg = True
                for gi, w in self.prod_groups[j]:
                    g = self.groups[gi]
                    lim = min(self.q_guard * g["il"], self.mr_frac * g["mr"])
                    dd = w * d * q
                    if g["gross"]:
                        if gpos[gi] + gG[gi] + abs(dd) > lim:
                            okg = False
                            break
                        continue
                    if dd > 0 and gpos[gi] + gL[gi] + dd > lim:
                        okg = False
                        break
                    if dd < 0 and gpos[gi] + gS[gi] + dd < -lim:
                        okg = False
                        break
                if not okg:
                    out[oid] = None
                    continue
                if d > 0:
                    addL[j] += q
                else:
                    addS[j] += q
                for gi, w in self.prod_groups[j]:
                    dd = w * d * q
                    if self.groups[gi]["gross"]:
                        gG[gi] += abs(dd)
                    elif dd > 0:
                        gL[gi] += dd
                    else:
                        gS[gi] += dd
                px = F * (1.0 + e) if side == "BUY" else F * (1.0 - e)
                if px <= 0:
                    out[oid] = None
                    continue
                out[oid] = round_quote(px, self.tick[j], side)
                self.qmem[oid] = (e, cls, F, side)
                self.iv_quotes[oid] = (market["interval_id"], j, d, q)
            except Exception:                                   # fix F4: one bad item never stops the rest
                self.err = getattr(self, "err", 0) + 1
                out[oid] = None
        return out

    def result(self, res):
        oid = res.get("order_id")
        self.iv_quotes.pop(oid, None)
        mem = self.qmem.pop(oid, None)
        if mem is None:
            return
        e, cls, F, side = mem
        c = self.ctrl.get(cls, self.c_init)
        win = res.get("traded")
        if win:
            c += self.c_up
        elif res.get("winner") and res.get("price"):
            ew = (res["price"] / F - 1.0) if side == "BUY" else (1.0 - res["price"] / F)
            if ew < c:
                c += self.c_lr * ((ew - self.c_under) - c)
        else:
            c -= self.c_down
        self.ctrl[cls] = max(self.c_lo, min(self.q_emax, c))


class Dealer:
    def __init__(self, **overrides):
        params = dict(PARAMS)
        params.update(overrides)
        self.core = FlowDealer(params)
        self.errors = 0

    @staticmethod
    def _clean(trades):                                                 # fix F3: never a NaN / inf to the runner
        return [t for t in trades or () if all(isinstance(x, str) or (x is not None and math.isfinite(x)) for x in t)]

    def quote(self, orders, market, portfolio):
        try:
            out = self.core.quotes(orders, market, portfolio)
            return {k: (v if v is None or math.isfinite(v) else None) for k, v in out.items()}   # fix F3
        except Exception:
            self.errors += 1
            try:
                return {o["order_id"]: None for o in orders}
            except Exception:
                return {}

    def hedge(self, market, portfolio):
        try:
            return self._clean(self.core.trades(market, portfolio))
        except Exception:
            self.errors += 1
            return []

    def on_fill(self, fill, portfolio=None, exchange=None):
        try:
            self.core.fill(fill)
        except Exception:
            self.errors += 1

    def on_customer_result(self, result):
        try:
            self.core.result(result)
        except Exception:
            self.errors += 1

    def on_market(self, market, portfolio=None, exchange=None):
        try:
            if not hasattr(self.core, "early"):
                return None
            tr = self._clean(self.core.early(market, portfolio or {}))
            return trades_action(tr) if tr else None
        except Exception:
            self.errors += 1
            return None
