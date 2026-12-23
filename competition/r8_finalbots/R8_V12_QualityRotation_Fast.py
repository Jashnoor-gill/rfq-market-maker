"""Round 8 standalone dealer bot. Derived from the user-provided R7_M8P_pend_caps.py;
R8-specific parameters and settlement exposures are from the VERIFIED ORIGINAL R8
release analysis, not from any synthetic generator. Inventory rotation among EXACT
proportional settlement classes and transient-impact fade are enabled.

This is a research candidate, not a certified winning bot. See README and ABlation plan.
"""
import os as _os
from collections import deque
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    _os.environ[_k] = '1'   # shared CPU fairness and deterministic latency
"""R7_M8P_pend_caps: PEND_ADJ + smaller interval/max-risk caps (0.85 / 0.75)"""

import math
import time

import numpy as np

from rfq.sdk import breach_count, impact_fill_price, risk_groups, round_info, round_lot, round_quote

IND = ['M001', 'M002', 'M003', 'M004', 'M005', 'M006', 'M007', 'M008', 'M009', 'M010', 'M011', 'M012', 'M013', 'M014', 'M015', 'M016', 'M017', 'M018', 'M019', 'M020', 'M021', 'M022', 'M023', 'M024', 'M025', 'M026', 'M027', 'M028', 'M029', 'M030', 'M031', 'M032', 'M033', 'M034', 'M035', 'M036', 'M037', 'M038', 'M039', 'M040', 'M041', 'M042', 'M043', 'M044', 'M045', 'M046', 'M047', 'M048', 'M049', 'M050']
XF = {'M051': {'M032': 0.25, 'M033': 1.0, 'M042': 2.0},
 'M052': {'M015': 0.5, 'M032': 0.375, 'M033': 1.5, 'M042': 3.0},
 'M053': {'M003': 1.0, 'M012': 1.5, 'M027': 0.25, 'M038': 2.0},
 'M054': {'M015': 0.75, 'M032': 0.9375, 'M033': 3.75, 'M042': 7.5},
 'M055': {'M034': 1.5},
 'M056': {'M001': 1.0, 'M015': 2.5, 'M018': 2.0, 'M032': 2.625, 'M033': 10.5, 'M034': 0.75, 'M042': 21.0},
 'M057': {'M006': 1.0, 'M022': 2.0, 'M024': 0.5, 'M042': 0.5},
 'M058': {'M032': 0.375, 'M033': 1.5, 'M042': 3.0, 'M048': 0.5},
 'M059': {'M014': 0.5, 'M032': 1.5, 'M042': 1.5, 'M045': 1.5},
 'M060': {'M003': 2.0, 'M012': 3.0, 'M027': 0.5, 'M038': 4.0},
 'M061': {'M034': 3.0},
 'M062': {'M027': 3.0},
 'M063': {'M010': 0.25, 'M021': 0.25, 'M037': 0.25},
 'M064': {'M015': 1.0, 'M016': 0.5, 'M032': 0.75, 'M033': 3.0, 'M042': 6.0, 'M049': 0.25},
 'M065': {'M040': 0.5},
 'M066': {'M001': 0.25, 'M012': 1.0, 'M021': 0.25},
 'M067': {'M016': 1.5, 'M025': 1.0, 'M034': 2.0, 'M038': 1.5, 'M041': 1.5},
 'M068': {'M003': 1.0, 'M032': 0.25},
 'M069': {'M003': 1.0, 'M012': 1.5, 'M025': 0.25, 'M027': 0.25, 'M032': 2.0, 'M037': 1.5, 'M038': 2.0},
 'M070': {'M022': 1.5, 'M041': 1.0},
 'M071': {'M010': 0.75, 'M021': 0.75, 'M037': 0.75},
 'M072': {'M011': 1.0, 'M018': 0.5, 'M019': 0.25, 'M046': 1.0},
 'M073': {'M022': 1.5},
 'M074': {'M001': 0.125,
          'M003': 4.0,
          'M012': 6.5,
          'M015': 0.375,
          'M021': 0.125,
          'M027': 1.0,
          'M032': 0.46875,
          'M033': 1.875,
          'M038': 8.0,
          'M042': 3.75,
          'M044': 1.0},
 'M075': {'M003': 1.0, 'M025': 1.5, 'M029': 0.25},
 'M076': {'M016': 0.75, 'M025': 0.5, 'M026': 0.25, 'M034': 1.0, 'M038': 0.75, 'M041': 0.75, 'M042': 2.0},
 'M077': {'M036': 0.5},
 'M078': {'M003': 2.0, 'M008': 2.0, 'M012': 3.0, 'M027': 0.5, 'M038': 4.0},
 'M079': {'M016': 0.375, 'M025': 0.25, 'M026': 0.125, 'M034': 0.5, 'M038': 0.375, 'M041': 0.375, 'M042': 1.0},
 'M080': {'M003': 0.5, 'M006': 0.5, 'M023': 0.5, 'M032': 0.125, 'M035': 1.0, 'M050': 1.5},
 'M081': {'M003': 0.5},
 'M082': {'M001': 0.25, 'M003': 1.0, 'M008': 1.5, 'M014': 1.5, 'M015': 0.625, 'M018': 0.5, 'M032': 0.90625, 'M033': 2.625, 'M034': 0.1875, 'M042': 5.25},
 'M083': {'M008': 2.0, 'M015': 0.25, 'M028': 2.0, 'M029': 2.0, 'M032': 0.09375, 'M033': 0.375, 'M042': 0.75, 'M048': 0.125},
 'M084': {'M035': 1.5},
 'M085': {'M011': 1.0, 'M016': 1.5, 'M025': 1.0, 'M026': 0.5, 'M034': 5.0, 'M038': 1.5, 'M041': 1.5, 'M042': 4.0, 'M045': 0.5, 'M046': 0.25},
 'M086': {'M003': 1.0, 'M014': 0.25, 'M032': 0.25, 'M038': 0.25},
 'M087': {'M003': 0.125, 'M006': 0.125, 'M018': 1.0, 'M023': 1.125, 'M027': 4.5, 'M032': 0.03125, 'M035': 0.25, 'M050': 0.375},
 'M088': {'M003': 1.5, 'M006': 1.0, 'M032': 0.375, 'M034': 0.375, 'M039': 1.0},
 'M089': {'M012': 0.5},
 'M090': {'M040': 1.5},
 'M091': {'M001': 0.25, 'M010': 0.5, 'M015': 2.625, 'M018': 0.5, 'M032': 0.65625, 'M033': 2.625, 'M034': 0.1875, 'M036': 1.0, 'M042': 5.25},
 'M092': {'M003': 1.0, 'M010': 1.0, 'M015': 0.25, 'M022': 0.25, 'M025': 1.5, 'M029': 0.25},
 'M093': {'M012': 0.25, 'M015': 0.5},
 'M094': {'M041': 2.0},
 'M095': {'M001': 1.0, 'M003': 0.0625, 'M006': 0.0625, 'M018': 0.5, 'M023': 0.5625, 'M027': 2.25, 'M031': 0.5, 'M032': 0.015625, 'M035': 0.125, 'M050': 0.1875},
 'M096': {'M003': 3.0, 'M012': 4.5, 'M027': 0.75, 'M038': 6.0},
 'M097': {'M030': 1.5},
 'M098': {'M006': 0.25, 'M011': 1.0, 'M018': 0.5, 'M019': 0.25, 'M046': 1.0},
 'M099': {'M015': 1.0, 'M022': 1.5, 'M032': 0.75, 'M033': 3.0, 'M034': 1.5, 'M041': 1.0, 'M042': 6.0, 'M047': 0.25, 'M048': 1.0},
 'M100': {'M047': 2.0},
 'M101': {'M007': 1.5},
 'M102': {'M031': 3.0},
 'M103': {'M021': 0.5},
 'M104': {'M011': 0.5},
 'M105': {'M001': 0.5,
          'M003': 1.0,
          'M008': 1.0,
          'M010': 2.5,
          'M012': 1.5,
          'M015': 5.25,
          'M018': 1.0,
          'M027': 0.25,
          'M031': 0.25,
          'M032': 1.3125,
          'M033': 5.25,
          'M034': 0.375,
          'M036': 2.0,
          'M038': 2.0,
          'M042': 10.5},
 'M106': {'M011': 0.5},
 'M107': {'M001': 0.125,
          'M003': 4.0,
          'M012': 6.5,
          'M015': 0.375,
          'M021': 0.125,
          'M022': 0.5,
          'M027': 1.5,
          'M028': 1.5,
          'M029': 2.0,
          'M032': 0.46875,
          'M033': 1.875,
          'M038': 8.0,
          'M042': 3.75,
          'M044': 1.0},
 'M108': {'M004': 0.5, 'M006': 0.5, 'M007': 0.5},
 'M109': {'M033': 0.5},
 'M110': {'M016': 1.375, 'M025': 0.25, 'M026': 0.125, 'M030': 0.375, 'M034': 0.5, 'M038': 0.375, 'M041': 0.375, 'M042': 1.0},
 'M111': {'M009': 0.25,
          'M011': 1.5,
          'M016': 2.25,
          'M024': 0.25,
          'M025': 1.5,
          'M026': 1.0,
          'M034': 7.5,
          'M038': 2.25,
          'M041': 2.25,
          'M042': 7.0,
          'M045': 0.75,
          'M046': 0.375},
 'M112': {'M041': 3.0},
 'M113': {'M001': 0.5, 'M010': 1.0, 'M015': 5.25, 'M018': 1.0, 'M032': 1.3125, 'M033': 5.25, 'M034': 0.375, 'M036': 2.5, 'M042': 10.5, 'M043': 1.0},
 'M114': {'M016': 1.0, 'M026': 2.0, 'M048': 0.25},
 'M115': {'M044': 3.0},
 'M116': {'M041': 2.0},
 'M117': {'M015': 2.0, 'M016': 1.0, 'M032': 1.5, 'M033': 6.0, 'M042': 12.0, 'M049': 0.5},
 'M118': {'M005': 0.5, 'M020': 1.0, 'M046': 1.5},
 'M119': {'M003': 2.0, 'M004': 1.5, 'M009': 1.5, 'M010': 2.0, 'M015': 0.5, 'M022': 0.5, 'M025': 3.0, 'M029': 0.5, 'M041': 4.5},
 'M120': {'M009': 0.25, 'M015': 1.125, 'M031': 1.5, 'M032': 1.40625, 'M033': 5.625, 'M036': 2.0, 'M042': 11.25, 'M047': 0.5},
 'M121': {'M008': 2.0, 'M032': 0.25, 'M033': 1.0, 'M042': 2.0},
 'M122': {'M046': 2.0},
 'M123': {'M001': 0.5, 'M012': 2.0, 'M014': 0.75, 'M021': 0.5, 'M032': 2.25, 'M042': 2.25, 'M045': 2.25, 'M049': 0.5},
 'M124': {'M003': 1.0, 'M034': 0.25, 'M040': 1.0, 'M048': 1.0},
 'M125': {'M002': 1.5, 'M012': 0.375, 'M015': 0.75, 'M040': 1.5, 'M048': 2.0},
 'M126': {'M012': 0.5, 'M015': 1.0, 'M020': 0.25},
 'M127': {'M004': 1.5, 'M007': 2.0, 'M022': 0.25, 'M037': 0.5},
 'M128': {'M021': 1.0, 'M023': 1.5, 'M027': 2.0},
 'M129': {'M001': 0.5, 'M012': 0.5, 'M017': 2.0},
 'M130': {'M004': 2.0},
 'M131': {'M021': 1.0, 'M022': 0.25, 'M050': 1.0},
 'M132': {'M003': 3.0, 'M007': 0.5, 'M012': 4.5, 'M024': 2.0, 'M027': 0.75, 'M038': 6.0},
 'M133': {'M030': 0.5, 'M044': 1.0},
 'M134': {'M007': 3.0, 'M010': 0.5, 'M045': 1.5, 'M048': 2.0},
 'M135': {'M003': 0.5, 'M005': 0.75, 'M020': 1.5, 'M024': 2.0, 'M046': 2.25},
 'M136': {'M001': 0.5,
          'M003': 0.03125,
          'M006': 0.03125,
          'M018': 0.25,
          'M023': 0.28125,
          'M027': 1.125,
          'M031': 0.25,
          'M032': 0.0078125,
          'M035': 0.0625,
          'M050': 0.09375},
 'M137': {'M005': 0.25, 'M010': 0.0625, 'M021': 0.0625, 'M037': 0.0625, 'M039': 0.5, 'M041': 3.0, 'M042': 1.5},
 'M138': {'M001': 0.5},
 'M139': {'M036': 0.25, 'M043': 0.5},
 'M140': {'M013': 0.25, 'M018': 1.5, 'M029': 1.0},
 'M141': {'M025': 1.5},
 'M142': {'M030': 3.0},
 'M143': {'M009': 0.375, 'M015': 1.6875, 'M031': 2.25, 'M032': 2.109375, 'M033': 8.4375, 'M036': 3.0, 'M042': 16.875, 'M047': 0.75},
 'M144': {'M004': 0.5, 'M011': 0.25, 'M018': 0.125, 'M019': 0.0625, 'M029': 0.5, 'M046': 0.25, 'M050': 0.5},
 'M145': {'M020': 0.5},
 'M146': {'M003': 3.25,
          'M004': 2.25,
          'M006': 0.25,
          'M009': 2.25,
          'M010': 3.0,
          'M015': 0.75,
          'M018': 2.0,
          'M022': 0.75,
          'M023': 2.25,
          'M025': 4.5,
          'M027': 9.0,
          'M028': 0.5,
          'M029': 0.75,
          'M032': 0.0625,
          'M035': 0.5,
          'M041': 6.75,
          'M042': 0.5,
          'M046': 4.0,
          'M050': 0.75},
 'M147': {'M003': 0.5, 'M013': 0.5, 'M024': 1.0, 'M031': 2.0, 'M036': 0.5},
 'M148': {'M001': 0.5, 'M012': 2.0, 'M016': 1.0, 'M021': 0.5, 'M029': 1.5, 'M043': 1.0},
 'M149': {'M022': 1.0, 'M032': 0.125, 'M033': 0.5, 'M042': 1.0, 'M050': 1.0},
 'M150': {'M001': 0.8125,
          'M010': 0.125,
          'M012': 3.0,
          'M014': 1.125,
          'M015': 0.65625,
          'M018': 0.125,
          'M021': 0.75,
          'M031': 1.0,
          'M032': 3.5390625,
          'M033': 0.65625,
          'M034': 0.046875,
          'M036': 0.25,
          'M042': 4.6875,
          'M045': 3.375,
          'M047': 1.5,
          'M049': 0.75},
 'M151': {'M001': 2.0,
          'M015': 5.0,
          'M016': 0.375,
          'M018': 4.0,
          'M025': 0.25,
          'M026': 0.125,
          'M032': 5.25,
          'M033': 21.0,
          'M034': 2.0,
          'M036': 0.5,
          'M038': 0.375,
          'M041': 0.375,
          'M042': 43.0},
 'M152': {'M004': 2.0, 'M038': 2.0},
 'M153': {'M001': 2.0, 'M025': 0.25},
 'M154': {'M033': 2.0},
 'M155': {'M013': 1.5, 'M024': 0.25, 'M026': 0.5, 'M044': 1.0},
 'M156': {'M018': 2.0, 'M029': 2.0},
 'M157': {'M004': 3.0, 'M005': 1.0, 'M012': 0.25, 'M015': 3.0, 'M016': 1.5, 'M031': 0.5, 'M032': 2.25, 'M033': 9.0, 'M038': 3.0, 'M042': 18.0, 'M049': 0.75},
 'M158': {'M022': 1.0, 'M030': 1.5, 'M031': 0.5, 'M038': 1.0},
 'M159': {'M009': 0.5, 'M024': 0.25, 'M045': 0.25},
 'M160': {'M002': 0.25,
          'M003': 6.5,
          'M004': 4.5,
          'M006': 0.5,
          'M007': 3.0,
          'M009': 4.5,
          'M010': 6.5,
          'M015': 1.5,
          'M018': 4.0,
          'M022': 1.5,
          'M023': 4.5,
          'M025': 9.0,
          'M027': 18.0,
          'M028': 1.0,
          'M029': 1.5,
          'M032': 1.625,
          'M033': 1.0,
          'M035': 1.0,
          'M041': 13.5,
          'M042': 1.0,
          'M045': 1.5,
          'M046': 8.0,
          'M048': 2.0,
          'M050': 1.5},
 'M161': {'M013': 3.0},
 'M162': {'M041': 3.0},
 'M163': {'M005': 1.5},
 'M164': {'M043': 1.5},
 'M165': {'M002': 1.0, 'M005': 0.25},
 'M166': {'M044': 1.5},
 'M167': {'M021': 1.0, 'M047': 0.25},
 'M168': {'M002': 0.625, 'M003': 4.0, 'M006': 1.5, 'M012': 6.09375, 'M015': 0.1875, 'M016': 0.25, 'M027': 1.0, 'M038': 8.0, 'M040': 0.375, 'M048': 0.5},
 'M169': {'M004': 3.0,
          'M005': 1.0,
          'M012': 0.25,
          'M015': 3.0,
          'M016': 1.5,
          'M025': 0.5,
          'M031': 0.5,
          'M032': 2.25,
          'M033': 9.0,
          'M038': 3.0,
          'M041': 2.0,
          'M042': 18.0,
          'M049': 0.75},
 'M170': {'M041': 6.0},
 'M171': {'M044': 0.5},
 'M172': {'M016': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0, 'M041': 3.0},
 'M173': {'M043': 3.0},
 'M174': {'M007': 0.25, 'M021': 1.0, 'M023': 1.5, 'M027': 2.0},
 'M175': {'M038': 2.0},
 'M176': {'M027': 1.5, 'M031': 1.5, 'M044': 2.0},
 'M177': {'M050': 0.5},
 'M178': {'M001': 2.0,
          'M003': 0.25,
          'M004': 0.25,
          'M006': 0.25,
          'M018': 2.0,
          'M023': 2.25,
          'M027': 9.0,
          'M032': 0.0625,
          'M035': 0.5,
          'M044': 2.0,
          'M046': 0.25,
          'M050': 0.75},
 'M179': {'M003': 0.25, 'M012': 0.5, 'M014': 1.5, 'M015': 1.0},
 'M180': {'M025': 0.5, 'M026': 1.5, 'M040': 1.0, 'M045': 1.0},
 'M181': {'M031': 0.75, 'M047': 0.25},
 'M182': {'M009': 0.5},
 'M183': {'M002': 0.375, 'M005': 1.5, 'M012': 0.09375, 'M015': 0.1875, 'M040': 0.375, 'M048': 0.5},
 'M184': {'M022': 2.0},
 'M185': {'M023': 1.5},
 'M186': {'M004': 1.0, 'M006': 1.0, 'M007': 1.0, 'M018': 1.5},
 'M187': {'M038': 2.0, 'M049': 0.25},
 'M188': {'M029': 1.5, 'M031': 2.0, 'M041': 6.0},
 'M189': {'M001': 0.5, 'M029': 2.0, 'M033': 1.0},
 'M190': {'M004': 0.25, 'M019': 2.0, 'M046': 0.5},
 'M191': {'M032': 0.375, 'M033': 1.5, 'M041': 0.5, 'M042': 3.0},
 'M192': {'M029': 1.0, 'M034': 1.0, 'M048': 1.0},
 'M193': {'M041': 2.0},
 'M194': {'M003': 1.5},
 'M195': {'M002': 0.25, 'M005': 0.0625, 'M017': 2.0, 'M030': 2.0, 'M042': 1.0},
 'M196': {'M009': 1.0, 'M024': 0.5, 'M043': 1.5, 'M045': 0.5},
 'M197': {'M017': 0.5},
 'M198': {'M030': 1.5},
 'M199': {'M025': 1.5},
 'M200': {'M001': 0.75, 'M012': 0.75, 'M017': 3.0, 'M035': 0.75},
 'M201': {'M045': 1.0, 'M046': 0.5},
 'M202': {'M006': 0.0625, 'M011': 0.25, 'M018': 0.375, 'M019': 0.0625, 'M020': 1.5, 'M046': 0.25},
 'M203': {'M044': 1.5},
 'M204': {'M009': 3.0},
 'M205': {'M006': 0.0625, 'M011': 1.75, 'M018': 0.375, 'M019': 0.0625, 'M020': 1.5, 'M046': 0.25},
 'M206': {'M012': 2.0, 'M044': 3.0},
 'M207': {'M004': 1.5, 'M007': 2.0, 'M016': 0.25, 'M026': 0.5, 'M027': 0.75, 'M047': 0.5, 'M048': 0.0625},
 'M208': {'M034': 6.0},
 'M209': {'M001': 0.125,
          'M003': 0.5,
          'M008': 0.75,
          'M014': 0.75,
          'M015': 0.3125,
          'M018': 0.25,
          'M032': 0.453125,
          'M033': 1.3125,
          'M034': 0.09375,
          'M042': 2.625,
          'M044': 0.5,
          'M049': 1.5},
 'M210': {'M006': 0.5, 'M009': 0.25, 'M015': 1.0, 'M018': 2.0, 'M024': 0.125, 'M026': 0.5, 'M045': 0.125},
 'M211': {'M002': 2.0, 'M019': 1.5},
 'M212': {'M001': 0.375, 'M006': 2.0, 'M012': 0.375, 'M013': 1.0, 'M017': 1.5, 'M022': 4.0, 'M023': 1.5, 'M024': 1.0, 'M035': 0.375, 'M042': 1.0, 'M050': 0.25},
 'M213': {'M010': 0.25, 'M018': 0.5, 'M027': 0.5, 'M030': 1.0, 'M043': 1.0},
 'M214': {'M001': 0.75,
          'M003': 1.5,
          'M008': 1.5,
          'M010': 3.75,
          'M012': 2.25,
          'M015': 7.875,
          'M018': 1.5,
          'M027': 0.375,
          'M031': 0.375,
          'M032': 1.96875,
          'M033': 7.875,
          'M034': 0.5625,
          'M036': 3.0,
          'M038': 3.0,
          'M042': 15.75},
 'M215': {'M005': 0.5, 'M010': 0.125, 'M012': 2.0, 'M021': 0.125, 'M037': 0.125, 'M039': 1.0, 'M041': 6.0, 'M042': 3.0},
 'M216': {'M020': 0.5},
 'M217': {'M003': 0.25, 'M016': 2.0, 'M018': 1.5, 'M026': 4.0, 'M034': 12.0, 'M048': 0.5},
 'M218': {'M004': 1.0, 'M006': 1.0, 'M007': 1.0},
 'M219': {'M015': 0.5},
 'M220': {'M001': 0.5,
          'M003': 1.53125,
          'M006': 0.03125,
          'M018': 0.25,
          'M023': 0.28125,
          'M027': 1.125,
          'M031': 0.25,
          'M032': 0.0078125,
          'M035': 0.0625,
          'M050': 0.09375},
 'M221': {'M046': 3.0},
 'M222': {'M002': 1.5},
 'M223': {'M032': 2.0, 'M034': 0.25},
 'M224': {'M004': 2.25,
          'M007': 3.0,
          'M016': 3.375,
          'M019': 0.5,
          'M025': 2.0,
          'M026': 0.75,
          'M027': 1.125,
          'M034': 4.0,
          'M038': 3.0,
          'M041': 3.0,
          'M047': 0.75,
          'M048': 0.09375},
 'M225': {'M018': 1.5, 'M022': 1.5, 'M032': 0.1875, 'M033': 0.75, 'M042': 1.5, 'M050': 1.5},
 'M226': {'M016': 2.0},
 'M227': {'M015': 0.25, 'M030': 1.5, 'M032': 2.1875, 'M033': 0.75, 'M042': 1.5, 'M049': 0.25},
 'M228': {'M005': 0.5},
 'M229': {'M035': 0.5},
 'M230': {'M002': 1.5, 'M009': 0.25, 'M012': 2.0, 'M013': 1.5, 'M046': 2.0},
 'M231': {'M003': 3.0},
 'M232': {'M003': 0.5, 'M009': 1.0, 'M025': 0.75, 'M029': 0.125, 'M037': 0.25},
 'M233': {'M003': 0.5, 'M013': 2.0, 'M022': 1.0, 'M035': 1.0, 'M043': 2.0},
 'M234': {'M007': 3.0, 'M010': 0.5, 'M015': 0.5, 'M029': 0.25, 'M043': 1.5, 'M045': 1.5, 'M048': 2.0},
 'M235': {'M022': 1.5},
 'M236': {'M001': 0.5, 'M020': 1.0, 'M024': 1.5},
 'M237': {'M003': 1.5, 'M013': 1.5, 'M025': 3.875, 'M026': 0.375, 'M029': 0.375, 'M035': 1.5, 'M040': 0.25, 'M045': 0.25},
 'M238': {'M001': 0.125,
          'M003': 4.0,
          'M012': 6.5,
          'M015': 0.375,
          'M021': 0.125,
          'M027': 1.0,
          'M032': 0.46875,
          'M033': 1.875,
          'M038': 8.0,
          'M042': 3.75,
          'M044': 1.0,
          'M050': 1.5},
 'M239': {'M004': 0.5,
          'M009': 0.75,
          'M014': 0.25,
          'M015': 3.375,
          'M031': 4.5,
          'M032': 4.21875,
          'M033': 16.875,
          'M035': 0.5,
          'M036': 6.0,
          'M042': 33.75,
          'M047': 1.5},
 'M240': {'M026': 3.0},
 'M241': {'M003': 2.0, 'M018': 2.0, 'M028': 1.0},
 'M242': {'M006': 0.5, 'M020': 1.5, 'M033': 1.0},
 'M243': {'M001': 0.5},
 'M244': {'M016': 1.5, 'M040': 0.5},
 'M245': {'M001': 0.5, 'M021': 2.0, 'M031': 0.25, 'M039': 1.0},
 'M246': {'M015': 0.25, 'M041': 0.25},
 'M247': {'M037': 1.5},
 'M248': {'M018': 1.5, 'M039': 0.25},
 'M249': {'M003': 0.25, 'M025': 0.375, 'M026': 1.0, 'M027': 2.0, 'M029': 0.0625, 'M034': 1.0},
 'M250': {'M027': 1.5, 'M031': 1.5, 'M035': 2.0, 'M043': 0.75, 'M044': 2.0},
 'M251': {'M012': 3.0},
 'M252': {'M001': 0.5, 'M002': 1.5, 'M026': 0.5, 'M029': 2.0, 'M033': 1.0},
 'M253': {'M010': 0.25, 'M012': 1.0, 'M044': 0.25},
 'M254': {'M002': 1.0, 'M005': 1.0, 'M009': 1.0, 'M033': 0.25},
 'M255': {'M032': 0.75, 'M033': 3.0, 'M039': 0.5, 'M042': 6.0, 'M048': 1.0},
 'M256': {'M030': 0.75, 'M036': 0.25, 'M038': 0.5},
 'M257': {'M003': 1.0, 'M009': 0.5, 'M012': 1.5, 'M025': 0.25, 'M027': 0.25, 'M032': 2.0, 'M037': 1.5, 'M038': 2.0, 'M047': 2.0},
 'M258': {'M001': 2.0, 'M023': 1.5, 'M034': 1.5},
 'M259': {'M003': 0.5, 'M010': 0.5, 'M015': 0.125, 'M021': 0.25, 'M022': 0.125, 'M025': 0.75, 'M027': 1.0, 'M029': 0.125, 'M041': 1.0, 'M048': 1.0},
 'M260': {'M042': 0.5},
 'M261': {'M004': 2.25, 'M007': 3.0, 'M010': 0.5, 'M016': 0.375, 'M026': 0.75, 'M027': 1.125, 'M037': 1.0, 'M041': 6.0, 'M047': 0.75, 'M048': 0.09375},
 'M262': {'M020': 1.5},
 'M263': {'M004': 0.75, 'M019': 6.0, 'M046': 1.5},
 'M264': {'M019': 0.5},
 'M265': {'M046': 1.5},
 'M266': {'M016': 2.0, 'M029': 1.5},
 'M267': {'M007': 1.0, 'M015': 0.25, 'M041': 0.5},
 'M268': {'M010': 0.25, 'M015': 2.0, 'M020': 0.5},
 'M269': {'M002': 0.09375, 'M005': 0.375, 'M012': 0.0234375, 'M015': 0.046875, 'M019': 1.0, 'M025': 0.375, 'M040': 0.09375, 'M048': 0.125},
 'M270': {'M012': 0.5},
 'M271': {'M003': 2.0, 'M007': 0.75, 'M010': 0.125, 'M015': 1.625, 'M026': 0.5, 'M029': 0.0625, 'M043': 0.375, 'M045': 0.375, 'M048': 0.5},
 'M272': {'M028': 1.0, 'M032': 0.1875, 'M033': 0.75, 'M041': 0.25, 'M042': 1.5},
 'M273': {'M001': 0.75, 'M012': 3.0, 'M014': 1.125, 'M018': 2.0, 'M021': 0.75, 'M032': 3.375, 'M042': 3.375, 'M045': 3.375, 'M049': 0.75},
 'M274': {'M008': 3.0,
          'M015': 0.375,
          'M016': 2.0,
          'M023': 2.0,
          'M028': 3.0,
          'M029': 3.0,
          'M032': 0.140625,
          'M033': 0.5625,
          'M042': 1.125,
          'M043': 1.5,
          'M048': 0.1875,
          'M049': 1.5},
 'M275': {'M005': 1.0, 'M007': 0.5, 'M011': 1.0, 'M015': 1.0, 'M026': 2.0},
 'M276': {'M003': 0.25, 'M025': 0.375, 'M026': 1.0, 'M027': 2.0, 'M029': 0.0625, 'M034': 1.0, 'M041': 1.5},
 'M277': {'M011': 2.0, 'M018': 1.0, 'M023': 2.0, 'M048': 1.5},
 'M278': {'M008': 1.5},
 'M279': {'M002': 1.5, 'M005': 0.375, 'M008': 0.5, 'M012': 0.5, 'M038': 0.25, 'M044': 0.75},
 'M280': {'M003': 2.0, 'M015': 4.0, 'M016': 2.0, 'M028': 0.25, 'M030': 2.75, 'M032': 3.0, 'M033': 12.0, 'M042': 24.0, 'M049': 1.0},
 'M281': {'M027': 0.5},
 'M282': {'M008': 1.5, 'M023': 2.0, 'M032': 4.0, 'M034': 0.5, 'M046': 2.0},
 'M283': {'M008': 1.0, 'M013': 1.5, 'M028': 0.5},
 'M284': {'M015': 2.0, 'M018': 1.0},
 'M285': {'M008': 1.0, 'M009': 2.0, 'M017': 2.0, 'M027': 1.0, 'M040': 2.0},
 'M286': {'M044': 1.0},
 'M287': {'M002': 1.5, 'M014': 0.25, 'M037': 0.5},
 'M288': {'M013': 2.0},
 'M289': {'M032': 0.25, 'M045': 0.25, 'M046': 0.5},
 'M290': {'M015': 0.25, 'M048': 1.5},
 'M291': {'M007': 1.0, 'M010': 0.375, 'M021': 0.375, 'M027': 2.0, 'M028': 1.5, 'M037': 0.375},
 'M292': {'M003': 1.0, 'M006': 0.5, 'M014': 0.25, 'M020': 1.5, 'M031': 0.25, 'M032': 0.25, 'M033': 1.0, 'M038': 0.25, 'M040': 1.5},
 'M293': {'M003': 0.0625, 'M011': 0.25, 'M012': 0.125, 'M014': 0.375, 'M015': 0.25},
 'M294': {'M009': 1.5, 'M029': 1.5, 'M031': 1.5, 'M036': 1.5},
 'M295': {'M045': 0.5},
 'M296': {'M020': 1.5},
 'M297': {'M017': 0.5, 'M020': 2.0, 'M029': 0.375, 'M031': 0.5, 'M041': 2.0, 'M042': 1.0},
 'M298': {'M018': 1.5, 'M044': 0.125, 'M047': 2.0},
 'M299': {'M003': 0.0625,
          'M005': 0.25,
          'M006': 0.0625,
          'M009': 1.5,
          'M018': 0.5,
          'M021': 2.0,
          'M023': 0.5625,
          'M027': 2.25,
          'M032': 0.015625,
          'M035': 0.125,
          'M050': 0.1875},
 'M300': {'M003': 0.5, 'M006': 1.5, 'M007': 0.25, 'M014': 0.25, 'M023': 0.5, 'M032': 0.125, 'M035': 1.0, 'M050': 1.5}}
SIG_IND_BPS = {'M001': 36.91225, 'M002': 30.91917, 'M003': 26.23552, 'M004': 32.46387, 'M005': 34.45099, 'M006': 19.30986, 'M007': 40.16164, 'M008': 22.24998, 'M009': 25.48679, 'M010': 34.37822, 'M011': 35.27254, 'M012': 20.04181, 'M013': 42.98379, 'M014': 34.52116, 'M015': 46.09575, 'M016': 40.77663, 'M017': 18.92946, 'M018': 45.22982, 'M019': 37.42814, 'M020': 45.49268, 'M021': 46.34499, 'M022': 33.90499, 'M023': 35.08773, 'M024': 33.49523, 'M025': 24.45352, 'M026': 36.88367, 'M027': 19.10385, 'M028': 44.89856, 'M029': 32.31697, 'M030': 22.23978, 'M031': 41.64632, 'M032': 35.79839, 'M033': 47.13195, 'M034': 29.64442, 'M035': 34.41076, 'M036': 28.2196, 'M037': 47.79695, 'M038': 28.8635, 'M039': 24.21084, 'M040': 22.38472, 'M041': 39.18963, 'M042': 21.02914, 'M043': 35.3997, 'M044': 22.79383, 'M045': 48.90807, 'M046': 35.0304, 'M047': 21.49348, 'M048': 32.95564, 'M049': 24.09457, 'M050': 39.1159}
CUST_X = {'EL5P': 0.577128, 'FI8G': 0.431103, 'HL4I': 0.550898, 'KY0S': 0.5, 'MF4H': 0.5, 'MH8G': 0.438679, 'MM8M': 0.5, 'QN1N': 0.5, 'VC9Y': 0.5, 'WC5L': 0.463997, 'WL2X': 0.558869, 'XA9V': 0.5}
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
                 quote_hold_bps=1.0, early_fill_adjust=True, band_fade_cap=0.0, band_fade_rho=False, band_skew_bps=0.0, unwind_guard=False, keep_exit=False, adapt_tol=0.0, adapt_min=0.3, market_once=False, path_cond=True, path_cap=2.0, kernel_rev=0.0, rev_ticks=100, grid_lo=-10.0):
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
        # Round 8 exact settlement-proportional classes (from original W).
        self._rot_keys, self._rot_scale = [], []
        for row in self.X:
            nonzero = np.flatnonzero(np.abs(row) > 1e-14)
            if len(nonzero):
                factor = float(row[nonzero[0]])
                norm = row / factor
                self._rot_keys.append(tuple(np.round(norm, 11)))
                self._rot_scale.append(abs(factor))
            else:
                self._rot_keys.append(("missing",len(self._rot_keys)))
                self._rot_scale.append(1.0)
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
        """Source-based simulation clock; never infer time from price_version.

        RFQ source data are published at interval boundaries; within-interval
        market time is used only when it can be established from tick metadata
        or broad fundamental price changes. No wall-clock extrapolation.
        """
        iid = max(1, int(market.get("interval_id") or 1))
        tick_s = float(self.tick_s)
        interval_s = 10.0 * tick_s
        start = (iid - 1) * interval_s
        for key in ("time_s", "sim_time_s", "sim_time", "timestamp_s"):
            v = market.get(key)
            if isinstance(v, (float, int)) and math.isfinite(v) and start - 1e-6 <= v < start + interval_s + 1e-6:
                return float(v)
        for key in ("tick_in_interval", "tick_index_in_interval", "market_tick"):
            v = market.get(key)
            if isinstance(v, int) and 0 <= v <= 10:
                return start + min(v, 10) * tick_s
        ind = self.ind
        px = market.get("prices") or {}
        base = np.asarray([float(px.get(x, 0.0) or 0.0) for x in ind])
        if getattr(self, "_clk_iid", None) != iid:
            self._clk_iid, self._clk_n = iid, 0
            self._clk_base = base.copy()
        else:
            prev = getattr(self, "_clk_base", None)
            if prev is not None and len(prev) == 50:
                good = (prev > 0) & (base > 0)
                moved = good & (np.abs(np.log(np.maximum(base,1e-12) / np.maximum(prev,1e-12))) > 1e-5)
                if int(np.count_nonzero(moved)) >= 35:
                    self._clk_n = min(9, getattr(self, "_clk_n", 0) + 1)
                    self._clk_base = base.copy()
        return start + getattr(self, "_clk_n", 0) * tick_s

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
                    and abs(math.log(f / prev[1])) * 1e4 < self.quote_hold:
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
        if getattr(self, '_om_pend', None) is not None:
            self._apply_pend(market, Q.copy(), Q)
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
        grid = self._v9_grid
        self._v9_F = F
        self._v9_prepare(orders,market,F,Q)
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
            else:
                dphi = 1e4 * (self._phi(i, Ql[i] + d, qfl[i]) - self._phi(i, Ql[i], qfl[i])) / q
            dphi += self._v9_inventory(i,d,q)
            hold_cost = as_hold + dphi - self.beta_hold * basis_gain
            hedge_cost = as_now + hc - self.beta_hedge * basis_gain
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
            if only_reduce and abs(Ql[i] + d) >= abs(Ql[i]):
                continue
            opt=self._v9_price(i,c,q,s,Fl[i],kappa,as_hold if plan=="hold" else as_now,oid,t)
            if opt is None:continue
            px,delta,pf,value=opt
            cands.append((value,oid,i,d,plan,px,delta,s))
            self.q_pf[oid]=pf
        self._v9_allocate(cands,self._positions(portfolio),market,t,left,out)
        mu_c = self._mu_over(None)*1e4 if self.alpha else np.zeros(len(self.P))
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
                if t >= t0 + (H_TICKS // 10):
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
        mult = float(getattr(self, "signal_scale", 1.0))
        vec *= mult
        if V is not None:
            V *= mult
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
            Q_raw = Q.copy()
            t, left = self._phase(market)
            if self.early_fill_adjust and self.exp_fill_all[0] == t - 1 and self.exp_fill_all[1] is not None:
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
            if self._bc >= 4:
                return
            if self._bc >= 2:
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
        cand = self._rotation_rank(cand, e_arr if bf else mu_arr, tgt, capL, capS)
        rot_used = {}
        alpha_trade_count = 0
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
            if alpha_trade_count >= self.alpha_max_trades:
                break
            fam = self._rot_keys[i]
            if self.rotation_on and rot_used.get(fam, 0) >= self.rotation_per_family:
                continue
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
                alpha_trade_count += 1
                if self.rotation_on:
                    rot_used[fam] = rot_used.get(fam, 0) + 1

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
            if fill.get("source") == "exchange":
                if self.crowd_aware:
                    ex = self.band_expect.pop(fill.get("product_id"), None)
                    px = fill.get("price")
                    if ex is not None and px and ex[0] == fill.get("side") and ex[1] > 0:
                        sgn = 1.0 if ex[0] == "BUY" else -1.0
                        s_bps = float(np.clip(sgn * (float(px) / ex[1] - 1.0) * 1e4, -50.0, 50.0))
                        self.slip += self.crowd_alpha * (s_bps - self.slip)
                if self.k[i] < 1e8:
                    self.imp[i] += signed / self.k[i]
                return
            plan = self.plans.get(fill.get("order_id"))
            if plan is None:
                return
            kind, _, d, t0 = plan
            if kind == "hedge":
                self.hedge_q[i] = self.hedge_q.get(i, 0.0) - signed
            else:
                self.holds.append([i, signed, t0 + (H_TICKS // 10)])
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

    def _rotation_rank(self, candidates, edge_bps, position, cap_long, cap_short):
        """Rank settlement-equivalent routes by expected net edge and risk headroom.

        The existing _band remains the ultimate guard for every individual
        product and group. This ranking only changes which instrument is tried
        first and limits repeated same-factor entries in one callback.
        """
        if not self.rotation_on:
            return candidates
        groups = self._rot_keys
        E = np.asarray(edge_bps, dtype=float)
        pos = np.asarray(position, dtype=float)
        scores = []
        try:
            G = self.Gm @ pos
        except Exception:
            G = np.zeros(len(self.groups))
        for i in candidates:
            side = 1 if E[i] > 0 else -1
            room = float((cap_long[i] if side > 0 else cap_short[i]) - side * pos[i])
            if room < 0.99:
                score = -1e12
            else:
                nprobe = min(float(room), max(1.0, min(8.0, self.k[i] * (abs(E[i])-self.fee[i]) / 1e4)))
                # Average exponential walk approx for ranking only; actual execution
                # retains the engine-provided fee, impact and limit semantics.
                walk = 1e4 * (nprobe + 1.0) / (2.0 * max(self.k[i], 1.0))
                net = abs(E[i]) - float(self.fee[i]) - walk
                crowd = 0.0
                for gi,w in self.p_groups[i]:
                    gr=self.groups[gi]
                    cap=max(1.0, min(float(gr['int']), float(gr['mr'])))
                    crowd += max(0.0, side * w * G[gi]) / cap
                unit = self._rot_scale[i]
                score = net * nprobe * self.cache[0][i] / max(unit, 1e-8) / (1.0+crowd)
            scores.append((-score, i))
        scores.sort()
        return [i for _, i in scores]

# R8 frozen configuration: independent one-file submission.
_JB = Dealer
class Dealer(_JB):
    def __init__(self, **kwargs):
        self.signal_scale = 0.9
        self.rotation_on = True
        self.rotation_per_family = 2
        self.alpha_max_trades = 24
        self.xs_adaptive = True
        self._message_times = deque()
        super().__init__(**{**{'adapt_min': 0.45,
 'adapt_tol': 18000.0,
 'alpha_glide': 15,
 'alpha_hyst': 1.5,
 'as_scale': 0.87,
 'band_fade_cap': 42.0,
 'band_fade_rho': True,
 'crowd_aware': True,
 'early_signal': True,
 'glide': 32,
 'guard': True,
 'int_frac': 0.77,
 'keep_exit': True,
 'lam_count': 0.0,
 'lam_notional': 0.0,
 'learn_kappa': True,
 'learn_x': False,
 'lim_margin_bps': 1.5,
 'market_once': True,
 'min_value': 0.05,
 'mr_frac': 0.67,
 'path_cond': True,
 'price_mode': 'auction',
 'qfree_frac': 0.85,
 'u_cap': 0.53,
 'u_size': 'entry',
 'unwind_guard': True}, **kwargs})

    def _rate_take(self, closing=False):
        if closing:
            return True
        now = time.monotonic()
        while self._message_times and self._message_times[0] < now - 1.0:
            self._message_times.popleft()
        if len(self._message_times) >= 220:
            return False
        self._message_times.append(now)
        return True

    def quote(self, orders, market, portfolio):
        if not self._rate_take(bool(market.get('closing'))):
            return {}
        return super().quote(orders, market, portfolio)

    def hedge(self, market, portfolio):
        # Experimental R8 anti-churn throttle. Fundamentally new price ticks
        # (NOT price_version updates from dealer impact) gate speculative
        # rebalancing. Keep an emergency override for actual risk violations.
        if not self._rate_take(bool(market.get('closing'))):
            return []
        try:
            if not self.ready:
                self._setup(market)
            iv = int(market.get('interval_id') or 1)
            now = float(self._clock(market))
            elapsed = max(0.0, now - (iv-1) * 10.0 * self.tick_s)
            tick = max(0, min(9, int(round(elapsed / max(self.tick_s, 1e-6)))))
            stamp = (iv, tick, bool(market.get('closing')))
            if getattr(self, '_cool_iv', None) != iv:
                self._cool_iv = iv
                self._cool_stage = 0
                self._cool_visited = set()
            # Repeated price_version updates on the same true tick do not
            # justify a new exchange trade; they may be our own price impact.
            if stamp in self._cool_visited:
                return []
            closing = bool(market.get('closing'))
            forced = False
            q = self._positions(portfolio)
            if np.any(q > self.int_long+1e-7) or np.any(-q > self.int_short+1e-7) or np.any(np.abs(q) > self.mr+1e-7):
                forced = True
            elif len(self.groups):
                ge = self.Gm @ q
                for gv,gr in zip(ge,self.groups):
                    if abs(gv) > min(gr['int'],gr['mr']) + 1e-7:
                        forced = True
                        break
            if not closing and not forced:
                if self._cool_stage == 0 and tick >= 1:
                    self._cool_stage = 1
                elif self._cool_stage == 1 and tick >= 8:
                    self._cool_stage = 2
                else:
                    return []
            self._cool_visited.add(stamp)
            return super().hedge(market, portfolio)
        except Exception:
            if self.strict:
                raise
            return []

    def on_market(self, market, portfolio=None, exchange=None):
        if not self._rate_take(bool(market.get('closing'))):
            return None
        return super().on_market(market,portfolio,exchange)
# V8 inventory/execution layer. Original strategy above is retained verbatim.
# The runner deduplicates quotes and their ACKs have no order IDs. Retain
# all possibly-live RFQs until auction resolution; never guess cancellation ACKs.
# One exchange batch in flight; execution ACK has executions (even if empty).
_InventoryBaseline = Dealer
class Dealer(_InventoryBaseline):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._r8qmeta = {}       # oid -> (product index, signed dealer quantity, interval)
        self._r8live = set()     # all possibly live quotes, including withdrawals until match
        self._r8closed = set()   # auction outcomes, even if a stale ack arrives later
        self._r8iv = None
        self._r8fifo = deque()  # at most one outstanding exchange batch; no quote ACK dependency
        self._r8ackids = set()
        self._r8fault = False
        self._r8lastbc = 0
        self._r8recovery = -100
        self._r8hardfrac = 1.0  # full hard capacity; joint-fill envelope, not expected fills
        self._r8stats = dict(quotes_blocked=0, exchange_clipped=0, exchange_blocked=0,
                            hard_repairs=0, checkpoint_repairs=0, ack_faults=0,
                            recovery_resumes=0, rejected_trade_lots=0.)
        self._r8lastrepair = None
        self._r8last_effective = 0

    def _r8setup(self, market):
        if not self.ready: self._setup(market)
        if hasattr(self, '_r8group_hard'): return
        # Round 8 defines only signed net groups. Fail closed for a different schema.
        if any(gr['gross'] for gr in self.groups):
            raise ValueError('V8 risk gate requires the Round 8 signed net group schema')
        self._r8group_hard = np.array([g['mr'] for g in self.groups],float)
        self._r8group_int = np.array([g['int'] for g in self.groups],float)
        self._r8group_ses = np.array([g['ses'] for g in self.groups],float)
        self._r8gp = np.array([float(g.get('breach_penalty_per_unit') or 0.) for g in risk_groups(market) if any(p in self.idx for p in g['weights'])])
        self._r8pp = np.array([float(market['products'][p].get('breach_penalty_per_unit') or 0.) for p in self.P])

    def _r8sync(self, market, portfolio):
        self._r8setup(market)
        iv = int(market.get('interval_id') or 1)
        if self._r8iv != iv:
            self._r8iv=iv
        # Only discard unresolved old quotes once an authoritative portfolio
        # for the NEW interval is available. The market arrives before fills.
        piv = int((portfolio or {}).get('interval_id') or 0)
        if piv:
            for oid, (_,_,oi) in list(self._r8qmeta.items()):
                if oi < piv:
                    self._r8live.discard(oid); self._r8qmeta.pop(oid,None)
        if len(self._r8ackids)>20000: self._r8ackids.clear()
        if len(self._r8closed)>20000: self._r8closed.intersection_update(self._r8qmeta)
        bc = int(breach_count(portfolio or {}))
        if bc > self._r8lastbc:
            self._r8recovery=iv+2
        self._r8lastbc=max(bc,self._r8lastbc)
        return self._positions(portfolio),iv

    def _r8pending_trade(self):
        return any(k=='trade' for k,_ in self._r8fifo)

    def _r8possible(self):
        return {oid:self._r8qmeta[oid] for oid in self._r8live if oid in self._r8qmeta and oid not in self._r8closed}

    def _r8bounds(self,Q,exclude=None):
        # Separate positive and negative legs. Opposite pending actions cannot
        # be assumed to offset: either one may execute alone.
        lo=Q.copy(); hi=Q.copy()
        gl=self.Gm@Q; gh=gl.copy()
        def add(i,d):
            if d>0:hi[i]+=d
            else:lo[i]+=d
            for j,w in self.p_groups[i]:
                v=w*d
                if v>0:gh[j]+=v
                else:gl[j]+=v
        for oid,(i,d,_) in self._r8possible().items():
            if oid!=exclude:add(i,d)
        for kind,p in self._r8fifo:
            if kind=='trade':
                for i,d in p['signed'].items():add(i,d)
        return lo,hi,gl,gh

    def _r8add(self,B,i,d):
        lo,hi,gl,gh=B
        if d>0:hi[i]+=d
        else:lo[i]+=d
        for j,w in self.p_groups[i]:
            v=w*d
            if v>0:gh[j]+=v
            else:gl[j]+=v

    def _r8remove(self,B,i,d):
        lo,hi,gl,gh=B
        if d>0:hi[i]-=d
        else:lo[i]-=d
        for j,w in self.p_groups[i]:
            v=w*d
            if v>0:gh[j]-=v
            else:gl[j]-=v

    def _r8room(self,B,i,sign,soft=False,closing=False):
        lo,hi,gl,gh=B
        cap=self.mr[i]*self._r8hardfrac
        room=cap-hi[i] if sign>0 else cap+lo[i]
        for j,w in self.p_groups[i]:
            if not w:continue
            c=self._r8group_hard[j]*self._r8hardfrac
            room=min(room,(c-gh[j])/abs(w) if w*sign>0 else (c+gl[j])/abs(w))
        if soft:
            pl=self.ses_long if closing else self.int_long
            ps=self.ses_short if closing else self.int_short
            gc=self._r8group_ses if closing else self._r8group_int
            room=min(room,max(0.,pl[i]-hi[i]) if sign>0 else max(0.,ps[i]+lo[i]))
            for j,w in self.p_groups[i]:
                if w:room=min(room,max(0.,gc[j]-gh[j])/abs(w) if w*sign>0 else max(0.,gc[j]+gl[j])/abs(w))
        return max(0.,float(room))

    def _r8hard(self,Q):
        return bool(np.any(np.abs(Q)>self.mr+1e-8) or np.any(np.abs(self.Gm@Q)>self._r8group_hard+1e-8))

    def _r8effective_portfolio(self,market,portfolio,Q,iv):
        # Keep real counter in this overlay. Replace only the old strategy's
        # cumulative lockout with a recovery state; all economics unchanged.
        bc=self._r8lastbc
        B=self._r8bounds(Q)
        safe=(not self._r8hard(Q) and not self._r8pending_trade() and
              np.all(B[0]>=-.95*self.mr-1e-8) and np.all(B[1]<=.95*self.mr+1e-8) and
              np.all(B[2]>=-.95*self._r8group_hard-1e-8) and np.all(B[3]<=.95*self._r8group_hard+1e-8))
        if bc>=self.max_breaches-2: effective=max(8,bc)
        elif bc>=2 and (iv<self._r8recovery or not safe):effective=2
        else:effective=min(bc,1)
        if self._r8last_effective>=2 and effective<2:self._r8stats['recovery_resumes']+=1
        self._r8last_effective=effective
        return {**(portfolio or {}),'breach_count':effective}

    def _r8late(self,market):
        iv=int(market.get('interval_id') or 1)
        now=float(getattr(self,'sim_now',0.) or 0.)
        return bool(market.get('closing')) or (now-(iv-1)*10*self.tick_s)>=7*self.tick_s-1e-8

    def _r8record_quotes(self,out):
        # A runner-deduplicated submission may have no ACK. Since quote ACKs
        # lack a correlation ID accessible at submission time, do NOT release
        # capacity on a withdrawal or quote rejection. Auction result/fill or
        # authoritative next-interval portfolio releases it. This is deliberately
        # conservative only at the immediate hard-risk boundary.
        self._r8live.update(str(oid) for oid,px in out.items() if px is not None and str(oid) not in self._r8closed)

    def quote(self,orders,market,portfolio):
        Q,iv=self._r8sync(market,portfolio)
        p=self._r8effective_portfolio(market,portfolio,Q,iv)
        possible=self._r8possible()
        prior_plans={oid:self.plans.get(oid) for oid in possible}
        out=super().quote(orders,market,p) or {}
        B=self._r8bounds(Q)
        late=self._r8late(market)
        hard=self._r8hard(Q)
        G=self.Gm@Q
        for o in orders:
            oid=str(o['order_id']); i=self.idx.get(o['product_id'])
            if i is None:continue
            d=float(o['quantity'])*(1 if o['side']=='SELL' else -1)
            self._r8qmeta[oid]=(i,d,iv)
            if out.get(oid) is None:continue
            # Existing quote repricing changes price, not quantity. It already
            # has reserved capacity. If a hard repair is needed withdraw it.
            room=self._r8room(B,i,1 if d>0 else -1,soft=late,closing=False)
            if oid in possible:
                # Remove this existing reservation just for the check.
                self._r8remove(B,i,d)
                room=self._r8room(B,i,1 if d>0 else -1,soft=late,closing=False)
                self._r8add(B,i,d)
            reduce=abs(Q[i]+d)<abs(Q[i])-1e-8 and all(abs(G[j]+w*d)<=abs(G[j])+1e-8 for j,w in self.p_groups[i])
            if self._r8fault or hard or abs(d)>room+1e-8 or (self._r8lastbc>=self.max_breaches-2 and not reduce):
                out[oid]=None;self._r8stats['quotes_blocked']+=1
                # Keep plans for still-live quotes until match; otherwise a
                # fill racing a withdrawal would lose its original attribution.
                if oid not in possible:
                    self.plans.pop(oid,None);self.our_delta.pop(oid,None);self.legacy.pop(oid,None)
                self.q_sent.pop(oid,None)
            elif oid not in possible:self._r8add(B,i,d)
        # Fault/actual hard breach: explicitly cancel every possibly live quote
        # in this auction, even if the base rate limiter returned an empty map.
        if hard or self._r8fault:
            for oid,(_,_,oi) in possible.items():
                if oi==iv:out[oid]=None
        for oid,plan in prior_plans.items():
            if plan is not None and out.get(oid) is None:self.plans[oid]=plan
        # Rebuild only expected-fill inventory bookkeeping, not alpha or price.
        if self.internalize or self.early_fill_adjust:
            e=np.zeros(len(self.P)); ea=e.copy()
            mu=self._mu_over(None)*1e4 if self.alpha else e
            for oid,px in out.items():
                pl=self.plans.get(oid)
                if px is None or pl is None or pl[3]!=iv:continue
                i,d=pl[1:3]; ef=float(self.q_pf.get(oid,0.))*d
                ea[i]+=ef
                if mu[i]*d>0:e[i]+=ef
            if out:self.exp_fill=(iv,e);self.exp_fill_all=(iv,ea)
        self._r8record_quotes(out)
        return out

    def _r8risk_state(self):
        return (self.alpha_book.copy(),dict(self.hedge_q),dict(self.own_dimp),set(self.own_pending))

    def _r8repair(self,market,Q,hard):
        # One indivisible exchange order. Find the smallest executable action
        # that clears every affected hard constraint, including overlapping
        # groups. If impossible, choose a strictly improving fallback only
        # when enough breach budget remains. For soft excess, pay only if the
        # estimated penalty saved exceeds conservative exchange cost.
        if self._r8pending_trade() or self._r8fault:return None
        G=self.Gm@Q; B=self._r8bounds(Q); lo,hi,gl,gh=B
        closing=bool(market.get('closing'))
        pcL=self.mr if hard else (self.ses_long if closing else self.int_long)
        pcS=self.mr if hard else (self.ses_short if closing else self.int_short)
        gc=self._r8group_hard if hard else (self._r8group_ses if closing else self._r8group_int)
        pe=np.maximum(0.,np.maximum(Q-pcL,-Q-pcS));ge=np.maximum(0.,np.abs(G)-gc)
        if not (np.any(pe>1e-8) or np.any(ge>1e-8)):return None
        total_bad=int(np.count_nonzero(pe>1e-8)+np.count_nonzero(ge>1e-8))
        rhp=np.maximum(0.,np.maximum(hi-self.mr,-lo-self.mr))
        rhg=np.maximum(0.,np.maximum(gh-self._r8group_hard,-gl-self._r8group_hard))
        total_robustbad=int(np.count_nonzero(rhp>1e-8)+np.count_nonzero(rhg>1e-8))
        candidates=set(np.flatnonzero(pe>1e-8))
        for j in np.flatnonzero(ge>1e-8):candidates.update(i for i,w in self.groups[j]['m'])
        screen=market['prices']; best=None
        for i in candidates:
            if not market['products'][self.P[i]].get('tradable_against_exchange',True):continue
            lot=float(self.lot[i]); px=float(screen.get(self.P[i],0.))
            if px<=0 or lot<=0:continue
            for s in (-1.,1.):
                maxq=(self.mr[i]-hi[i]) if s>0 else (self.mr[i]+lo[i])
                if not hard:maxq=min(maxq,abs(Q[i]) if Q[i]*s<0 else 0.)
                # All quantities in actual integer lot increments.
                for units in range(1, min(500,int(max(0.,maxq)/lot+1e-9))+1):
                    d=s*units*lot; qa=Q[i]+d
                    after=max(0.,qa-pcL[i],-qa-pcS[i]); before=float(pe[i])
                    bad=int(after>1e-8) if hard else 0
                    affected_before=int(before>1e-8)
                    robust_before=int(rhp[i]>1e-8)
                    saved=(before-after)*self._r8pp[i]; improved=before-after
                    # Check robust hard bounds AFTER this entire action fills.
                    hb=max(0.,hi[i]+d-self.mr[i],-lo[i]-d-self.mr[i]); h0=max(0.,hi[i]-self.mr[i],-lo[i]-self.mr[i])
                    if hb>h0+1e-8:continue
                    robustbad=int(hb>1e-8)
                    good=True
                    for j,w in self.p_groups[i]:
                        ga=G[j]+w*d; a=max(0.,abs(ga)-gc[j]); b=float(ge[j])
                        if a>b+1e-8:good=False;break
                        saved+=(b-a)*self._r8gp[j]; improved+=b-a
                        if hard:bad+=int(a>1e-8)
                        affected_before+=int(b>1e-8);robust_before+=int(rhg[j]>1e-8)
                        h=max(0.,gh[j]+w*d-self._r8group_hard[j],-gl[j]-w*d-self._r8group_hard[j]); old=max(0.,gh[j]-self._r8group_hard[j],-gl[j]-self._r8group_hard[j])
                        if h>old+1e-8:good=False;break
                        robustbad+=int(h>1e-8)
                    if not good or after>before+1e-8 or improved<=1e-8:continue
                    side='BUY' if s>0 else 'SELL'; qty=abs(d)
                    avg=impact_fill_price(px,side,qty,float(self.k[i]),lot)
                    cost=qty*(abs(avg-px)+avg*self.fee[i]/1e4)
                    if not hard:
                        fair=float(self.cache[0][i]) if getattr(self,'cache',None) is not None else px
                        cost+=max(0.,d*(px-fair))
                        if saved<=cost+0.01:continue
                        score=(0,0,-(saved-cost),qty)
                    else:
                        if bad and self._r8lastbc+bad>self.max_breaches:continue
                        # Minimize residual breach count first, then residual
                        # excess, then execution cost. Prefer clearing even
                        # if quote reservations have yet to resolve.
                        rem=total_bad-affected_before+bad
                        rrem=total_robustbad-robust_before+robustbad
                        score=(rem,rrem,-improved if rem or rrem else 0.,cost,qty)
                    if best is None or score<best[0]:best=(score,i,d)
        if best is None:return None
        _,i,d=best
        return (self.P[i],'BUY' if d>0 else 'SELL',float(abs(d)))

    def _r8filter(self,raw,market,Q,old,emergency=False):
        # Baseline may optimistically mutate its inventory attribution when
        # proposing a trade. Correct it for clipped/blocked actions and later
        # for actual rejected executions, so rejected trades do not become alpha.
        A0,H0,_,P0=old
        planned={}; items=[]
        for t in raw or []:
            z=dict(t) if isinstance(t,dict) else dict(zip(('product_id','side','quantity','limit_price'),t))
            i=self.idx.get(z.get('product_id')); qty=float(z.get('quantity') or 0.)
            if i is None or qty<=0:continue
            d=qty*(1 if z['side']=='BUY' else -1)
            planned[i]=planned.get(i,0.)+d;items.append((i,d,z))
        B=self._r8bounds(Q); sent={}; out=[]; late=self._r8late(market)
        blocked=self._r8fault or self._r8pending_trade()
        G=self.Gm@Q
        for i,d,z in items:
            if blocked:qty=0.
            elif emergency:qty=abs(d) # repair verified jointly above
            else:
                room=self._r8room(B,i,1 if d>0 else -1,soft=late and not market.get('closing'))
                qty=float(round_lot(min(abs(d),room),self.lot[i]))
                if self._r8lastbc>=self.max_breaches-2:
                    # Preserve final breach budget: reductions only, no group
                    # absolute exposure increase. This is not a normal cap.
                    dd=math.copysign(qty,d)
                    if abs(Q[i]+dd)>=abs(Q[i])-1e-8 or any(abs(G[j]+w*dd)>abs(G[j])+1e-8 for j,w in self.p_groups[i]):qty=0.
            if qty<=0:self._r8stats['exchange_blocked']+=1;continue
            if qty<abs(d)-1e-8:self._r8stats['exchange_clipped']+=1
            dd=math.copysign(qty,d);self._r8add(B,i,dd);sent[i]=sent.get(i,0.)+dd
            z['quantity']=qty;out.append(z)
        alpha_delta={}; hedge_delta={}
        for i,d in planned.items():
            fraction=min(1.,abs(sent.get(i,0.))/abs(d)) if d else 0.
            ad=float(self.alpha_book[i]-A0[i]); self.alpha_book[i]=A0[i]+ad*fraction
            alpha_delta[i]=ad*fraction
            hd=float(self.hedge_q.get(i,0.)-H0.get(i,0.)); val=H0.get(i,0.)+hd*fraction
            if abs(val)>1e-9:self.hedge_q[i]=val
            else:self.hedge_q.pop(i,None)
            hedge_delta[i]=hd*fraction
            removed=d-sent.get(i,0.)
            if self.oit_clock_frac is not None and self.k[i]<1e8 and i in self.own_dimp:
                self.own_dimp[i]-=removed/self.k[i]
                if abs(self.own_dimp[i])<1e-12:self.own_dimp.pop(i,None)
            if i not in sent:
                if i not in P0:self.own_pending.discard(i)
                self.band_expect.pop(self.P[i],None)
            elif abs(removed)>1e-8 and self.P[i] in self.band_expect:
                px=float(market['prices'][self.P[i]]);side='BUY' if sent[i]>0 else 'SELL'
                self.band_expect[self.P[i]]=(side,impact_fill_price(px,side,abs(sent[i]),float(self.k[i]),float(self.lot[i])))
        if getattr(self,'_om_pend',None) is not None:
            self._om_pend=(market.get('interval_id'),Q.copy(),sent.copy()) if sent else None
        if out:self._r8fifo.append(('trade',dict(signed=sent,alpha=alpha_delta,hedge=hedge_delta)))
        return out

    def _r8maybe_repair(self,market,portfolio,Q):
        if self._r8pending_trade() or self._r8fault:return None
        # No forced action against stale inventory during the match handoff.
        if int((portfolio or {}).get('interval_id',market.get('interval_id',1)))!=int(market.get('interval_id',1)):return None
        hard=self._r8hard(Q)
        if not hard and (not self._r8late(market) or market.get('closing')):return None
        if not hard:
            if not (np.any(Q>self.int_long+1e-8) or np.any(-Q>self.int_short+1e-8) or
                    np.any(np.abs(self.Gm@Q)>self._r8group_int+1e-8)):return None
            # Current valuation, not stale fair data, for the marginal cost.
            F,*_=self._fair(market);self._interval_tick(market,F)
        stamp=(market.get('interval_id'),round(float(self.sim_now)/max(self.tick_s,.01)),hard)
        if self._r8lastrepair==stamp:return None
        action=self._r8repair(market,Q,hard)
        if action is None:return None
        self._r8lastrepair=stamp
        self._r8stats['hard_repairs' if hard else 'checkpoint_repairs']+=1
        i=self.idx[action[0]];d=action[2]*(1 if action[1]=='BUY' else -1)
        old=self._r8risk_state()
        self._own_move(i,d);self.own_pending.add(i)
        # A repair removes alpha-book holdings first when applicable.
        if self.alpha_book[i]*d<0:self.alpha_book[i]+=math.copysign(min(abs(self.alpha_book[i]),abs(d)),d)
        return self._r8filter([action],market,Q,old,emergency=True)

    def hedge(self,market,portfolio):
        Q,iv=self._r8sync(market,portfolio)
        if self._r8pending_trade() or self._r8fault:return []
        p=self._r8effective_portfolio(market,portfolio,Q,iv)
        # Preserve original fair/clock/learning callbacks for emergency paths.
        self._clock(market)
        if self._r8hard(Q):
            F,*_=self._fair(market);self._interval_tick(market,F)
            return self._r8maybe_repair(market,portfolio,Q) or []
        # Normal strategy first, except a demonstrably expensive late excess.
        self.sim_now=self._clock(market)
        repair=self._r8maybe_repair(market,portfolio,Q)
        if repair:return repair
        old=self._r8risk_state()
        raw=super().hedge(market,p)
        return self._r8filter(raw,market,Q,old)

    def on_market(self,market,portfolio=None,exchange=None):
        Q,iv=self._r8sync(market,portfolio)
        p=self._r8effective_portfolio(market,portfolio,Q,iv)
        # The inherited early-signal path returns a single trades action.
        # Do not let it submit concurrently with an unacknowledged batch.
        if self._r8pending_trade() or self._r8fault or self._r8hard(Q):
            # Register public information even when execution is paused.
            F,_,_,sig,_=self._fair(market);self._interval_tick(market,F)
            if self.alpha:self._register_signals(market.get('active_orders') or [],F,sig)
            return None
        old=self._r8risk_state()
        result=super().on_market(market,p,exchange)
        raw=[]
        for a in result or []:
            if a.get('type')=='trades':raw.extend(a.get('trades') or [])
            elif a.get('type')=='trade':raw.append(a)
        out=self._r8filter(raw,market,Q,old)
        return [{'type':'trades','trades':out}] if out else None

    def on_fill(self,fill,portfolio=None,exchange=None):
        if fill.get('source')=='customer':
            oid=str(fill.get('order_id'));self._r8closed.add(oid);self._r8live.discard(oid);self._r8qmeta.pop(oid,None)
        return super().on_fill(fill,portfolio,exchange)

    def on_customer_result(self,result):
        oid=str(result.get('order_id'));self._r8closed.add(oid);self._r8live.discard(oid);self._r8qmeta.pop(oid,None)
        return super().on_customer_result(result)

    def on_ack(self,ack):
        aid=ack.get('action_id')
        if aid is not None and aid in self._r8ackids:return
        if aid is not None:self._r8ackids.add(aid)
        if not self._r8fifo:return
        has_exec='executions' in ack or 'execution' in ack
        rejected_trade=(ack.get('status')=='rejected' and ack.get('code') in ('STALE_PRICE','TRADING_HALTED','ENDED'))
        # Quote ACKs (including stale quote and partial quote errors) cannot
        # identify a pending trade. Never consume a trade reservation for one.
        # The engine returns executions=[] for an accepted batch with all items
        # rejected, so that batch is also unambiguously identifiable.
        if not (has_exec or rejected_trade):return
        kind,p=self._r8fifo.popleft()
        # Successful/rejected batch: runner has already applied authoritative
        # portfolio and called on_fill for actual executions.
        done={}
        for ex in (ack.get('executions') or ([ack['execution']] if ack.get('execution') else [])):
            i=self.idx.get(ex.get('product_id'))
            if i is not None:done[i]=done.get(i,0.)+float(ex['quantity'])*(1 if ex['side']=='BUY' else -1)
        for i,d in p['signed'].items():
            actual=done.get(i,0.);fraction=min(1.,abs(actual)/abs(d)) if d else 0.
            self.alpha_book[i]-=p['alpha'].get(i,0.)*(1-fraction)
            h=self.hedge_q.get(i,0.)-p['hedge'].get(i,0.)*(1-fraction)
            if abs(h)>1e-9:self.hedge_q[i]=h
            else:self.hedge_q.pop(i,None)
            rejected=d-actual
            self._r8stats['rejected_trade_lots']+=abs(rejected)
            if abs(rejected)>1e-8 and i in self.own_dimp and self.oit_clock_frac is not None and self.k[i]<1e8:
                self.own_dimp[i]-=rejected/self.k[i]
                if abs(self.own_dimp[i])<1e-12:self.own_dimp.pop(i,None)
            if not actual:self.own_pending.discard(i);self.band_expect.pop(self.P[i],None)
        self._om_pend=None

    def inventory_diagnostics(self):
        return {**self._r8stats,'true_breach_count':self._r8lastbc,
                'pending_messages':len(self._r8fifo),'ack_fault':self._r8fault,
                'effective_governor_count':self._r8last_effective}

V9_RICCATI = True
# V9: adaptive RFQ franchise objective and optional diagonal factor LQR.
# All observations arrive through the public callback API. No dataset access.
_V8Parent = Dealer
class Dealer(_V8Parent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._v9_riccati = V9_RICCATI
        self._v9_grid = np.arange(self.grid_lo, 40.01, .5)
        self._v9_meta = {}
        self._v9_pool = np.zeros((2,len(self._v9_grid)))
        self._v9_cells = {}
        self._v9_iv = -1
        self._v9_flow_iv = -1
        self._v9_flow = None
        self._v9_count = self._v9_wins = 0.
        self._v9_value = self._v9_wonvalue = 0.
        self._v9_lambda = np.ones(2)*.5
        self._v9_ref_notional = 0.
        self._v9_diag = dict(candidates=0,selected=0,capacity_rejected=0,observations=0,won=0,notional=0.,score_credit_paid=0.,predicted_loss=0.,quote_calls=0)
        self.quote_hold = 0.0   # runner already deduplicates unchanged ticks

    def _v9_cell(self,i,q):
        return (self.cls[i], 0 if q<=2 else 1 if q<=4 else 2)

    def _v9_prepare(self,orders,market,F,Q):
        t,left = self._phase(market)
        if self._v9_iv != t:
            gap = max(1,t-self._v9_iv) if self._v9_iv>=0 else 1
            discount = .98**min(gap,100)
            self._v9_pool *= discount
            for cell in self._v9_cells.values():cell *= discount
            self._v9_count*=discount;self._v9_wins*=discount
            self._v9_value*=discount;self._v9_wonvalue*=discount
            # Soft target: slightly above equal-share in a 23-dealer field.
            # Not a hard fill requirement or a promised achievable rate.
            target=1.5/23.
            if self._v9_count>=100 and self._v9_value>0:
                achieved=np.array([self._v9_wins/self._v9_count,self._v9_wonvalue/self._v9_value])
                self._v9_lambda=np.clip(self._v9_lambda+.06*(target-achieved)/target,0.,1.)
            self._v9_iv=t
            self._v9_meta={oid:m for oid,m in self._v9_meta.items() if m[5]>=t-2}
        W=self.cache_w
        g=np.nan_to_num(F[:,None]*W,nan=0.,posinf=0.,neginf=0.) if W is not None else None
        self._v9_fee_scale=max(.5,float(np.median(self.fee)))
        self._v9_g=g
        self._v9_E=Q@g if g is not None else None
        self._v9_curv=None
        if self._v9_flow_iv != t and orders:
            ns=[];flow=np.zeros(len(self.ind))
            for o in orders:
                i=self.idx.get(o.get('product_id'))
                if i is None or not np.isfinite(F[i]):continue
                q=float(o['quantity']);ns.append(q*F[i])
                if g is not None:flow+=q*np.abs(g[i])
            if ns:
                med=float(np.median(ns))
                self._v9_ref_notional=med if self._v9_ref_notional<=0 else .9*self._v9_ref_notional+.1*med
            # Estimated RFQ internalization liquidity in dollars per price tick.
            hit=(self._v9_wins+2.)/(self._v9_count+46.)
            flow*=hit/10.
            self._v9_flow=flow if self._v9_flow is None else .9*self._v9_flow+.1*flow
            self._v9_flow_iv=t
        if self._v9_riccati and g is not None:
            # Discrete finite-horizon Riccati, x'=x+u, stage cost
            # 0.5*(a*x^2+b*u^2), x and u in factor-dollar exposure.
            # a: risk aversion * per-tick relative variance.
            # b: external fee scale / observed internalization capacity.
            # Bounded horizon avoids assuming indefinite liquidation; actual
            # hard/group and checkpoint rules remain separate and unchanged.
            sig=np.asarray(self.sig_ind,float)
            a=float(self.gamma)*sig*sig
            fee=max(1e-6,float(np.median(self.fee))/1e4)
            flow=self._v9_flow if self._v9_flow is not None else np.zeros_like(a)
            # Positive floor: one typical base-product lot per tick, not a
            # forecast of actual fill availability.
            floor=np.maximum(1.,np.nan_to_num(F[self.ind_idx],nan=1.))
            b=fee/np.maximum(floor,flow)
            horizon=max(1,min(H_TICKS,10*left+13))
            P=np.zeros_like(a)
            for _ in range(horizon):P=a+b*P/(b+P)
            self._v9_curv=P
        self._v9_diag['quote_calls']+=1

    def _v9_inventory(self,i,d,q):
        if self._v9_curv is None:return 0.
        v=self._v9_g[i]*d
        cash=float(np.dot(self._v9_curv,self._v9_E*v+.5*v*v))
        # Positive curvature prices risk; negative value is the benefit of
        # internalization. Limit credits to a round trip of exchange fees,
        # so one offset cannot be sold at an unlimited speculative subsidy.
        n=max(1e-9,float(self._v9_F[i])*q)
        return max(-2.*self.fee[i],1e4*cash/n)

    def _v9_prob(self,cell,edges):
        grid=self._v9_grid
        # Weak exchange-fee-scale prior; live all-RFQ results dominate it.
        fee=self._v9_fee_scale
        prior=1./(1.+np.exp(np.clip((grid-fee)/fee,-40,40)))
        pool=self._v9_pool
        globalp=(pool[0]+20.*prior)/(pool[1]+20.)
        obs=self._v9_cells.get(cell)
        p=globalp if obs is None else (obs[0]+40.*globalp)/(obs[1]+40.)
        # A more expensive quote cannot have a larger win probability.
        p=np.minimum.accumulate(np.clip(p,.001,.999))
        return np.interp(edges,grid,p,left=p[0],right=p[-1])

    def _v9_price(self,i,c,q,s,f,kappa,adverse,oid,t):
        n=f*q; cell=self._v9_cell(i,q)
        # Equal weights for customer count/notional. Count credit is cash
        # (larger bps on small orders); volume credit is proportional to cash
        # notional. Both are bounded by the known exchange round-trip fee.
        # Toxicity discount uses the original adverse-selection cost.
        fee=float(self.fee[i]); ref=max(1.,self._v9_ref_notional or n)
        quality=1./(1.+max(0.,adverse)/max(.5,fee))
        credit=quality*min(2.*fee,fee*(self._v9_lambda[0]*ref/max(n,1e-9)+self._v9_lambda[1]))
        # Do not buy ranking points at settlement: retain original endgame.
        if self.N-t<=2:credit=0.
        grid=self._v9_grid
        raw=f*(1.+s*grid/1e4)/self.tick[i]
        ticks=np.ceil(raw-1e-9) if s>0 else np.floor(raw+1e-9)
        prices=ticks*self.tick[i]
        edges=s*(prices/f-1.)*1e4
        prob=self._v9_prob(cell,edges)
        vals=prob*(edges-kappa+credit)*n/1e4
        valid=(prices>0.)&(edges>=self.d_min-1e-8)&(edges<=self.d_max+1e-8)&(edges>=self.grid_lo-1e-8)
        vals=np.where(valid,vals,-np.inf)
        j=int(np.argmax(vals));v=float(vals[j])
        if not np.isfinite(v) or v<=0.:return None
        px=round_quote(float(f*(1.+s*grid[j]/1e4)),float(self.tick[i]),'BUY' if s>0 else 'SELL')
        # Decimal rounding of a float tick can occasionally add one tick;
        # evaluate the exact submitted quote, not the ideal grid edge.
        edge=s*(px/f-1.)*1e4
        pf=float(self._v9_prob(cell,np.array([edge]))[0])
        value=pf*(edge-kappa+credit)*n/1e4
        if value<=0 or edge>self.d_max+1e-8 or edge<self.grid_lo-1e-8:return None
        self._v9_meta[oid]=(f,s,cell,q,kappa,t,credit,edge,False)
        self._v9_diag['candidates']+=1
        return px,edge,pf,value

    def _v9_allocate(self,cands,Q,market,t,left,out):
        # One shared inventory envelope, including quotes from earlier
        # callbacks, not a second independent capacity allocator.
        B=self._r8bounds(Q); possible=self._r8possible()
        def room(i,d):
            return self._r8room(B,i,1 if d>0 else -1,soft=True,closing=left<=2)
        def priority(c):
            value,oid,i,d,*_=c
            # Total score-adjusted surplus per scarce capacity; don't divide
            # every RFQ by quantity, which systematically favors small lots.
            r=max(abs(d),room(i,d))
            scarcity=abs(d)/max(r,1e-9)
            return value/(1.+scarcity)
        cands.sort(key=priority,reverse=True)
        for value,oid,i,d,plan,px,delta,s in cands:
            old=possible.get(str(oid))
            if old is not None:self._r8remove(B,old[0],old[1])
            available=room(i,d)
            if old is not None:self._r8add(B,old[0],old[1])
            if abs(d)>available+1e-8:
                self._v9_diag['capacity_rejected']+=1;continue
            if old is None:self._r8add(B,i,d)
            out[oid]=px
            self.plans[oid]=(plan,i,d,t)
            self.our_delta[oid]=delta
            self.legacy[oid]=(self._v9_F[i],s,self.cls[i],delta)
            self._v9_diag['selected']+=1
        return out

    def quote(self,orders,market,portfolio):
        out=super().quote(orders,market,portfolio)
        # Record the last actual output after ALL closing and V8 gates.
        # A withdrawal is not assumed acknowledged or a failed fill.
        for o in orders:
            oid=o['order_id']
            if oid not in out:continue
            m=self._v9_meta.get(oid)
            if m is not None:
                self._v9_meta[oid]=(*m[:8],out[oid] is not None)
        return out

    def on_customer_result(self,result):
        try:
            oid=result.get('order_id'); m=self._v9_meta.pop(oid,None)
            # The parent stores fair/side for *all* observed RFQs, including
            # declines. Use those outcomes to learn auction competition.
            info=self.last_fair.get(oid)
            i=self.idx.get(result.get('product_id'));q=float(result.get('quantity') or 0.)
            if i is not None and q>0 and (m is not None or info is not None):
                f,s,cell=(m[0],m[1],m[2]) if m is not None else (info[0],info[1],self._v9_cell(i,q))
                if f>0 and math.isfinite(f):
                    n=f*q;self._v9_count+=1.;self._v9_value+=n
                    grid=self._v9_grid; z=np.zeros_like(grid); known=np.zeros_like(grid)
                    if result.get('status')=='filled' and result.get('price') is not None:
                        edge=s*(float(result['price'])/f-1.)*1e4
                        width=max(.5,1e4*self.tick[i]/f)
                        if result.get('traded'):
                            known=(grid<=edge+1e-9).astype(float);z=known.copy()
                            self._v9_wins+=1.;self._v9_wonvalue+=n
                            self._v9_diag['won']+=1;self._v9_diag['notional']+=n
                            if m is not None:
                                self._v9_diag['score_credit_paid']+=m[6]*n/1e4
                                self._v9_diag['predicted_loss']+=max(0.,m[4]-edge)*n/1e4
                        else:
                            # Rival's winning quote is an observable clearing
                            # threshold. Smooth for tick size and fair error.
                            known[:]=1.;z=1./(1.+np.exp(np.clip((grid-edge)/width,-40,40)))
                    elif result.get('status')=='expired' and m is not None and m[8]:
                        # Censored: worse prices also fail; better unknown.
                        known=(grid>=m[7]-1e-9).astype(float)
                    if np.any(known):
                        a=self._v9_cells.setdefault(cell,np.zeros_like(self._v9_pool))
                        a[0]+=z;a[1]+=known;self._v9_pool[0]+=z;self._v9_pool[1]+=known
                        self._v9_diag['observations']+=1
        except Exception:
            if self.strict:raise
        return super().on_customer_result(result)

    def franchise_diagnostics(self):
        return dict(self._v9_diag,riccati=self._v9_riccati,lambda_count=float(self._v9_lambda[0]),lambda_notional=float(self._v9_lambda[1]))


# Native auction/alpha engine derived from uploaded jsv408.py
"""jsv408: jsv407 + two safety fixes and two customer fixes (from a code audit; no parameter tuned):
  * on_ack: a rejected customer quote (STALE_QUOTE, or an ack carrying order_id) no longer wipes the record of an
    exchange batch still in flight, so on_market keeps sizing with the pending fills counted.
  * on_market sizing also stays inside 0.97 x max_risk (it already did in hedge()), in case 0.88 x interval limit is above it.
  * customer spend and the learnt winning prices are net of the asel adjustment: a tighter price to a wrong-way customer
    is expected profit, not subsidy, so it no longer throttles the budget or shifts the auction curve.
  * quotes are anchored on the impact-free fair price (screen less the dealer-impact tracker D), which is the customers'
    own reference; on a product pushed +20 bp by dealers we no longer pay 20 bp over fair.
jsv407: jsv401 + four changes, each with its own reason (no parameter tuned on a test session):
  * order_share 0.20 (back to r8_core_v6): jsv401's 0.12 was picked in a weak local field; in the team's 23-bot test
    it left notional at rank 12 ($8.1M against $17-23M for the top four) while PnL was 1st.
  * customer-priced quotes (asel 0.5): each quote gives up half the customer's expected move against us,
    (2x - 1) x 0.798 x sd x notional. Informed customers get wider prices, wrong-way customers tighter ones.
  * adv 0.0008 -> 0.0004: the flat after-fill charge on large tickets made jsv401 win almost only small tickets
    ($1.3k average against $4.4-5.5k for the notional leaders); the customer part of that loss is now priced per customer.
  * customer guard (as in n_r8_agroXL): after 150 scored RFQs a customer whose live hit rate is more than 2.5 standard
    errors from the built-in prior switches to the live rate, and counts as informed only when that rate is itself
    2 standard errors from 0.5. Protects against a changed customer roster without the noise of fast learning.
jsv401 = r8_core_v6 with two changes to its customer budget and lead control:
  * order_share 0.20 -> 0.12: customer spend per interval may reach order_base + order_share x (PnL + spend so far).
  * separate leads: stop paying for orders at 1.1 x the best rival's order count (was 1.2), keep buying notional
    until 1.3 x the best rival's notional (was 1.2). The old single lead overspent on orders and left notional thin.
Local tests (400 intervals, late-execution sim), 17-bot field with jsv001/004/004s/005 and 12 GitHub bots, F2/W0/K0:
  jsv401 4857 pts: PnL 1st 275.0k (next 244.7k), orders 1st, notional 2nd ($25.5M vs $26.4M), 0 breaches
  order_share 0.12 alone (jsv201): 4857 pts, PnL 268.7k (next 248.7k), notional $24.9M vs $27.5M
  r8_core_v6: 4446 and 4857 pts in two runs, PnL 249.6k / 259.3k

Base: core v6. ROUND8_FINDINGS parts A-D explain every rule.

Fair: screen minus a decayed, capped tracker D of all dealers' impact (clock moves are split off with a robust fit of the 50
independents). alpha = KAPPA x drift still to come from the customers' RFQs - rho x D - BETA x web mispricing of the impact-free prices.
Trades: only from hedge() (the runner never calls it with a trade un-acked, so the portfolio is exact), limit-priced, sized by the edge,
toward the interval limit; a second child at the same limit only fills when the price sits at its impact cap (free of walk).
A position is left only when alpha (with a small inventory skew) pays the costs of the other side.
Early trade: on_market() carries the new RFQs, so the first batch goes out there; the previous match's fills are not in the portfolio yet, so
every open quote (and a batch still un-acked) counts as filled on the bad side.
Customers: each RFQ is worth lam x (vo + vn x notional); bid where P(win) x (worth - bid) is largest on the learnt winning prices; lam follows a
budget that is a share of the profit before customer spend, and stops where we lead the best rival's orders / notional by `lead` (winners are public). Accuracies are learnt live from impact-free moves around the history's prior.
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

N12_XF = {'M051': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0}, 'M052': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M015': 0.5}, 'M053': {'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M054': {'M033': 3.75, 'M032': 0.9375, 'M042': 7.5, 'M015': 0.75}, 'M055': {'M034': 1.5}, 'M056': {'M033': 10.5, 'M032': 2.625, 'M042': 21.0, 'M015': 2.5, 'M001': 1.0, 'M034': 0.75, 'M018': 2.0}, 'M057': {'M022': 2.0, 'M006': 1.0, 'M024': 0.5, 'M042': 0.5}, 'M058': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M048': 0.5}, 'M059': {'M042': 1.5, 'M032': 1.5, 'M045': 1.5, 'M014': 0.5}, 'M060': {'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M061': {'M034': 3.0}, 'M062': {'M027': 3.0}, 'M063': {'M010': 0.25, 'M037': 0.25, 'M021': 0.25}, 'M064': {'M016': 0.5, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0, 'M049': 0.25}, 'M065': {'M040': 0.5}, 'M066': {'M021': 0.25, 'M012': 1.0, 'M001': 0.25}, 'M067': {'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M034': 2.0, 'M038': 1.5}, 'M068': {'M003': 1.0, 'M032': 0.25}, 'M069': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M070': {'M041': 1.0, 'M022': 1.5}, 'M071': {'M010': 0.75, 'M037': 0.75, 'M021': 0.75}, 'M072': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5}, 'M073': {'M022': 1.5}, 'M074': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125}, 'M075': {'M029': 0.25, 'M003': 1.0, 'M025': 1.5}, 'M076': {'M041': 0.75, 'M016': 0.75, 'M025': 0.5, 'M034': 1.0, 'M038': 0.75, 'M026': 0.25, 'M042': 2.0}, 'M077': {'M036': 0.5}, 'M078': {'M008': 2.0, 'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M079': {'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0}, 'M080': {'M003': 0.5, 'M032': 0.125, 'M006': 0.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}, 'M081': {'M003': 0.5}, 'M082': {'M008': 1.5, 'M014': 1.5, 'M033': 2.625, 'M032': 0.90625, 'M042': 5.25, 'M015': 0.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M003': 1.0}, 'M083': {'M008': 2.0, 'M033': 0.375, 'M032': 0.09375, 'M042': 0.75, 'M048': 0.125, 'M029': 2.0, 'M015': 0.25, 'M028': 2.0}, 'M084': {'M035': 1.5}, 'M085': {'M011': 1.0, 'M046': 0.25, 'M045': 0.5, 'M034': 5.0, 'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M038': 1.5, 'M026': 0.5, 'M042': 4.0}, 'M086': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25}, 'M087': {'M023': 1.125, 'M003': 0.125, 'M032': 0.03125, 'M006': 0.125, 'M050': 0.375, 'M035': 0.25, 'M018': 1.0, 'M027': 4.5}, 'M088': {'M039': 1.0, 'M034': 0.375, 'M006': 1.0, 'M003': 1.5, 'M032': 0.375}, 'M089': {'M012': 0.5}, 'M090': {'M040': 1.5}, 'M091': {'M033': 2.625, 'M032': 0.65625, 'M042': 5.25, 'M015': 2.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M010': 0.5, 'M036': 1.0}, 'M092': {'M010': 1.0, 'M022': 0.25, 'M029': 0.25, 'M003': 1.0, 'M025': 1.5, 'M015': 0.25}, 'M093': {'M012': 0.25, 'M015': 0.5}, 'M094': {'M041': 2.0}, 'M095': {'M001': 1.0, 'M031': 0.5, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M096': {'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M097': {'M030': 1.5}, 'M098': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5, 'M006': 0.25}, 'M099': {'M034': 1.5, 'M048': 1.0, 'M041': 1.0, 'M022': 1.5, 'M047': 0.25, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0}, 'M100': {'M047': 2.0}, 'M101': {'M007': 1.5}, 'M102': {'M031': 3.0}, 'M103': {'M021': 0.5}, 'M104': {'M011': 0.5}, 'M105': {'M008': 1.0, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M010': 2.5, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M036': 2.0, 'M031': 0.25}, 'M106': {'M011': 0.5}, 'M107': {'M029': 2.0, 'M028': 1.5, 'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.5, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M022': 0.5}, 'M108': {'M007': 0.5, 'M006': 0.5, 'M004': 0.5}, 'M109': {'M033': 0.5}, 'M110': {'M041': 0.375, 'M016': 1.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0, 'M030': 0.375}, 'M111': {'M026': 1.0, 'M042': 7.0, 'M009': 0.25, 'M011': 1.5, 'M046': 0.375, 'M045': 0.75, 'M034': 7.5, 'M041': 2.25, 'M016': 2.25, 'M025': 1.5, 'M038': 2.25, 'M024': 0.25}, 'M112': {'M041': 3.0}, 'M113': {'M036': 2.5, 'M043': 1.0, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M010': 1.0}, 'M114': {'M016': 1.0, 'M048': 0.25, 'M026': 2.0}, 'M115': {'M044': 3.0}, 'M116': {'M041': 2.0}, 'M117': {'M016': 1.0, 'M033': 6.0, 'M032': 1.5, 'M042': 12.0, 'M015': 2.0, 'M049': 0.5}, 'M118': {'M046': 1.5, 'M005': 0.5, 'M020': 1.0}, 'M119': {'M041': 4.5, 'M004': 1.5, 'M009': 1.5, 'M010': 2.0, 'M022': 0.5, 'M029': 0.5, 'M003': 2.0, 'M025': 3.0, 'M015': 0.5}, 'M120': {'M031': 1.5, 'M009': 0.25, 'M047': 0.5, 'M033': 5.625, 'M032': 1.40625, 'M042': 11.25, 'M015': 1.125, 'M036': 2.0}, 'M121': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0, 'M008': 2.0}, 'M122': {'M046': 2.0}, 'M123': {'M049': 0.5, 'M042': 2.25, 'M032': 2.25, 'M045': 2.25, 'M014': 0.75, 'M021': 0.5, 'M012': 2.0, 'M001': 0.5}, 'M124': {'M003': 1.0, 'M048': 1.0, 'M034': 0.25, 'M040': 1.0}, 'M125': {'M048': 2.0, 'M012': 0.375, 'M015': 0.75, 'M002': 1.5, 'M040': 1.5}, 'M126': {'M020': 0.25, 'M012': 0.5, 'M015': 1.0}, 'M127': {'M004': 1.5, 'M007': 2.0, 'M022': 0.25, 'M037': 0.5}, 'M128': {'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M129': {'M012': 0.5, 'M017': 2.0, 'M001': 0.5}, 'M130': {'M004': 2.0}, 'M131': {'M021': 1.0, 'M050': 1.0, 'M022': 0.25}, 'M132': {'M024': 2.0, 'M007': 0.5, 'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M133': {'M044': 1.0, 'M030': 0.5}, 'M134': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5}, 'M135': {'M003': 0.5, 'M024': 2.0, 'M046': 2.25, 'M005': 0.75, 'M020': 1.5}, 'M136': {'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M003': 0.03125, 'M032': 0.0078125, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M137': {'M010': 0.0625, 'M037': 0.0625, 'M021': 0.0625, 'M041': 3.0, 'M005': 0.25, 'M042': 1.5, 'M039': 0.5}, 'M138': {'M001': 0.5}, 'M139': {'M043': 0.5, 'M036': 0.25}, 'M140': {'M018': 1.5, 'M013': 0.25, 'M029': 1.0}, 'M141': {'M025': 1.5}, 'M142': {'M030': 3.0}, 'M143': {'M031': 2.25, 'M009': 0.375, 'M047': 0.75, 'M033': 8.4375, 'M032': 2.109375, 'M042': 16.875, 'M015': 1.6875, 'M036': 3.0}, 'M144': {'M029': 0.5, 'M004': 0.5, 'M050': 0.5, 'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.125}, 'M145': {'M020': 0.5}, 'M146': {'M041': 6.75, 'M004': 2.25, 'M009': 2.25, 'M010': 3.0, 'M022': 0.75, 'M029': 0.75, 'M003': 3.25, 'M025': 4.5, 'M015': 0.75, 'M023': 2.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M042': 0.5, 'M028': 0.5, 'M046': 4.0}, 'M147': {'M013': 0.5, 'M024': 1.0, 'M031': 2.0, 'M003': 0.5, 'M036': 0.5}, 'M148': {'M021': 0.5, 'M012': 2.0, 'M001': 0.5, 'M029': 1.5, 'M016': 1.0, 'M043': 1.0}, 'M149': {'M022': 1.0, 'M050': 1.0, 'M033': 0.5, 'M032': 0.125, 'M042': 1.0}, 'M150': {'M047': 1.5, 'M033': 0.65625, 'M032': 3.5390625, 'M042': 4.6875, 'M015': 0.65625, 'M001': 0.8125, 'M034': 0.046875, 'M018': 0.125, 'M010': 0.125, 'M036': 0.25, 'M031': 1.0, 'M049': 0.75, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0}, 'M151': {'M033': 21.0, 'M032': 5.25, 'M042': 43.0, 'M015': 5.0, 'M001': 2.0, 'M034': 2.0, 'M018': 4.0, 'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M038': 0.375, 'M026': 0.125, 'M036': 0.5}, 'M152': {'M004': 2.0, 'M038': 2.0}, 'M153': {'M001': 2.0, 'M025': 0.25}, 'M154': {'M033': 2.0}, 'M155': {'M013': 1.5, 'M024': 0.25, 'M026': 0.5, 'M044': 1.0}, 'M156': {'M018': 2.0, 'M029': 2.0}, 'M157': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25}, 'M158': {'M038': 1.0, 'M030': 1.5, 'M022': 1.0, 'M031': 0.5}, 'M159': {'M045': 0.25, 'M024': 0.25, 'M009': 0.5}, 'M160': {'M041': 13.5, 'M004': 4.5, 'M009': 4.5, 'M010': 6.5, 'M022': 1.5, 'M029': 1.5, 'M003': 6.5, 'M025': 9.0, 'M015': 1.5, 'M023': 4.5, 'M032': 1.625, 'M006': 0.5, 'M050': 1.5, 'M035': 1.0, 'M018': 4.0, 'M027': 18.0, 'M042': 1.0, 'M028': 1.0, 'M046': 8.0, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M002': 0.25, 'M033': 1.0}, 'M161': {'M013': 3.0}, 'M162': {'M041': 3.0}, 'M163': {'M005': 1.5}, 'M164': {'M043': 1.5}, 'M165': {'M002': 1.0, 'M005': 0.25}, 'M166': {'M044': 1.5}, 'M167': {'M047': 0.25, 'M021': 1.0}, 'M168': {'M002': 0.625, 'M016': 0.25, 'M006': 1.5, 'M048': 0.5, 'M012': 6.09375, 'M015': 0.1875, 'M040': 0.375, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0}, 'M169': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25, 'M041': 2.0, 'M025': 0.5}, 'M170': {'M041': 6.0}, 'M171': {'M044': 0.5}, 'M172': {'M041': 3.0, 'M016': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0}, 'M173': {'M043': 3.0}, 'M174': {'M007': 0.25, 'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M175': {'M038': 2.0}, 'M176': {'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M177': {'M050': 0.5}, 'M178': {'M044': 2.0, 'M023': 2.25, 'M003': 0.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M004': 0.25, 'M001': 2.0, 'M046': 0.25}, 'M179': {'M014': 1.5, 'M012': 0.5, 'M015': 1.0, 'M003': 0.25}, 'M180': {'M025': 0.5, 'M040': 1.0, 'M045': 1.0, 'M026': 1.5}, 'M181': {'M031': 0.75, 'M047': 0.25}, 'M182': {'M009': 0.5}, 'M183': {'M005': 1.5, 'M048': 0.5, 'M012': 0.09375, 'M015': 0.1875, 'M002': 0.375, 'M040': 0.375}, 'M184': {'M022': 2.0}, 'M185': {'M023': 1.5}, 'M186': {'M018': 1.5, 'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M187': {'M038': 2.0, 'M049': 0.25}, 'M188': {'M029': 1.5, 'M041': 6.0, 'M031': 2.0}, 'M189': {'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M190': {'M019': 2.0, 'M004': 0.25, 'M046': 0.5}, 'M191': {'M041': 0.5, 'M033': 1.5, 'M032': 0.375, 'M042': 3.0}, 'M192': {'M034': 1.0, 'M048': 1.0, 'M029': 1.0}, 'M193': {'M041': 2.0}, 'M194': {'M003': 1.5}, 'M195': {'M030': 2.0, 'M017': 2.0, 'M042': 1.0, 'M002': 0.25, 'M005': 0.0625}, 'M196': {'M043': 1.5, 'M045': 0.5, 'M024': 0.5, 'M009': 1.0}, 'M197': {'M017': 0.5}, 'M198': {'M030': 1.5}, 'M199': {'M025': 1.5}, 'M200': {'M012': 0.75, 'M017': 3.0, 'M001': 0.75, 'M035': 0.75}, 'M201': {'M046': 0.5, 'M045': 1.0}, 'M202': {'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M203': {'M044': 1.5}, 'M204': {'M009': 3.0}, 'M205': {'M011': 1.75, 'M046': 0.25, 'M019': 0.0625, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M206': {'M044': 3.0, 'M012': 2.0}, 'M207': {'M007': 2.0, 'M004': 1.5, 'M027': 0.75, 'M047': 0.5, 'M016': 0.25, 'M048': 0.0625, 'M026': 0.5}, 'M208': {'M034': 6.0}, 'M209': {'M008': 0.75, 'M014': 0.75, 'M033': 1.3125, 'M032': 0.453125, 'M042': 2.625, 'M015': 0.3125, 'M001': 0.125, 'M034': 0.09375, 'M018': 0.25, 'M003': 0.5, 'M049': 1.5, 'M044': 0.5}, 'M210': {'M018': 2.0, 'M006': 0.5, 'M026': 0.5, 'M015': 1.0, 'M045': 0.125, 'M024': 0.125, 'M009': 0.25}, 'M211': {'M002': 2.0, 'M019': 1.5}, 'M212': {'M022': 4.0, 'M006': 2.0, 'M024': 1.0, 'M042': 1.0, 'M023': 1.5, 'M050': 0.25, 'M013': 1.0, 'M012': 0.375, 'M017': 1.5, 'M001': 0.375, 'M035': 0.375}, 'M213': {'M018': 0.5, 'M010': 0.25, 'M027': 0.5, 'M043': 1.0, 'M030': 1.0}, 'M214': {'M008': 1.5, 'M012': 2.25, 'M038': 3.0, 'M003': 1.5, 'M027': 0.375, 'M010': 3.75, 'M033': 7.875, 'M032': 1.96875, 'M042': 15.75, 'M015': 7.875, 'M001': 0.75, 'M034': 0.5625, 'M018': 1.5, 'M036': 3.0, 'M031': 0.375}, 'M215': {'M012': 2.0, 'M010': 0.125, 'M037': 0.125, 'M021': 0.125, 'M041': 6.0, 'M005': 0.5, 'M042': 3.0, 'M039': 1.0}, 'M216': {'M020': 0.5}, 'M217': {'M003': 0.25, 'M034': 12.0, 'M016': 2.0, 'M048': 0.5, 'M026': 4.0, 'M018': 1.5}, 'M218': {'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M219': {'M015': 0.5}, 'M220': {'M003': 1.53125, 'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M032': 0.0078125, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M221': {'M046': 3.0}, 'M222': {'M002': 1.5}, 'M223': {'M032': 2.0, 'M034': 0.25}, 'M224': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 3.375, 'M048': 0.09375, 'M026': 0.75, 'M041': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0, 'M019': 0.5}, 'M225': {'M018': 1.5, 'M022': 1.5, 'M050': 1.5, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5}, 'M226': {'M016': 2.0}, 'M227': {'M030': 1.5, 'M033': 0.75, 'M032': 2.1875, 'M042': 1.5, 'M015': 0.25, 'M049': 0.25}, 'M228': {'M005': 0.5}, 'M229': {'M035': 0.5}, 'M230': {'M009': 0.25, 'M046': 2.0, 'M013': 1.5, 'M012': 2.0, 'M002': 1.5}, 'M231': {'M003': 3.0}, 'M232': {'M009': 1.0, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M037': 0.25}, 'M233': {'M043': 2.0, 'M013': 2.0, 'M003': 0.5, 'M035': 1.0, 'M022': 1.0}, 'M234': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M043': 1.5, 'M029': 0.25, 'M015': 0.5}, 'M235': {'M022': 1.5}, 'M236': {'M001': 0.5, 'M024': 1.5, 'M020': 1.0}, 'M237': {'M029': 0.375, 'M003': 1.5, 'M025': 3.875, 'M035': 1.5, 'M040': 0.25, 'M045': 0.25, 'M026': 0.375, 'M013': 1.5}, 'M238': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M050': 1.5}, 'M239': {'M035': 0.5, 'M031': 4.5, 'M009': 0.75, 'M047': 1.5, 'M033': 16.875, 'M032': 4.21875, 'M042': 33.75, 'M015': 3.375, 'M036': 6.0, 'M014': 0.25, 'M004': 0.5}, 'M240': {'M026': 3.0}, 'M241': {'M003': 2.0, 'M018': 2.0, 'M028': 1.0}, 'M242': {'M006': 0.5, 'M033': 1.0, 'M020': 1.5}, 'M243': {'M001': 0.5}, 'M244': {'M016': 1.5, 'M040': 0.5}, 'M245': {'M039': 1.0, 'M001': 0.5, 'M021': 2.0, 'M031': 0.25}, 'M246': {'M015': 0.25, 'M041': 0.25}, 'M247': {'M037': 1.5}, 'M248': {'M018': 1.5, 'M039': 0.25}, 'M249': {'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M250': {'M035': 2.0, 'M043': 0.75, 'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M251': {'M012': 3.0}, 'M252': {'M026': 0.5, 'M002': 1.5, 'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M253': {'M044': 0.25, 'M010': 0.25, 'M012': 1.0}, 'M254': {'M009': 1.0, 'M033': 0.25, 'M002': 1.0, 'M005': 1.0}, 'M255': {'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M048': 1.0, 'M039': 0.5}, 'M256': {'M038': 0.5, 'M036': 0.25, 'M030': 0.75}, 'M257': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M009': 0.5, 'M047': 2.0}, 'M258': {'M001': 2.0, 'M023': 1.5, 'M034': 1.5}, 'M259': {'M021': 0.25, 'M010': 0.5, 'M022': 0.125, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M015': 0.125, 'M041': 1.0, 'M048': 1.0, 'M027': 1.0}, 'M260': {'M042': 0.5}, 'M261': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 0.375, 'M048': 0.09375, 'M026': 0.75, 'M037': 1.0, 'M041': 6.0, 'M010': 0.5}, 'M262': {'M020': 1.5}, 'M263': {'M019': 6.0, 'M004': 0.75, 'M046': 1.5}, 'M264': {'M019': 0.5}, 'M265': {'M046': 1.5}, 'M266': {'M029': 1.5, 'M016': 2.0}, 'M267': {'M041': 0.5, 'M007': 1.0, 'M015': 0.25}, 'M268': {'M020': 0.5, 'M015': 2.0, 'M010': 0.25}, 'M269': {'M019': 1.0, 'M005': 0.375, 'M048': 0.125, 'M012': 0.0234375, 'M015': 0.046875, 'M002': 0.09375, 'M040': 0.09375, 'M025': 0.375}, 'M270': {'M012': 0.5}, 'M271': {'M026': 0.5, 'M015': 1.625, 'M010': 0.125, 'M048': 0.5, 'M007': 0.75, 'M045': 0.375, 'M043': 0.375, 'M029': 0.0625, 'M003': 2.0}, 'M272': {'M041': 0.25, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5, 'M028': 1.0}, 'M273': {'M049': 0.75, 'M042': 3.375, 'M032': 3.375, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0, 'M001': 0.75, 'M018': 2.0}, 'M274': {'M049': 1.5, 'M043': 1.5, 'M008': 3.0, 'M033': 0.5625, 'M032': 0.140625, 'M042': 1.125, 'M048': 0.1875, 'M029': 3.0, 'M015': 0.375, 'M028': 3.0, 'M016': 2.0, 'M023': 2.0}, 'M275': {'M007': 0.5, 'M015': 1.0, 'M005': 1.0, 'M026': 2.0, 'M011': 1.0}, 'M276': {'M041': 1.5, 'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M277': {'M048': 1.5, 'M023': 2.0, 'M011': 2.0, 'M018': 1.0}, 'M278': {'M008': 1.5}, 'M279': {'M044': 0.75, 'M038': 0.25, 'M008': 0.5, 'M002': 1.5, 'M005': 0.375, 'M012': 0.5}, 'M280': {'M030': 2.75, 'M016': 2.0, 'M033': 12.0, 'M032': 3.0, 'M042': 24.0, 'M015': 4.0, 'M049': 1.0, 'M003': 2.0, 'M028': 0.25}, 'M281': {'M027': 0.5}, 'M282': {'M023': 2.0, 'M046': 2.0, 'M008': 1.5, 'M032': 4.0, 'M034': 0.5}, 'M283': {'M008': 1.0, 'M028': 0.5, 'M013': 1.5}, 'M284': {'M018': 1.0, 'M015': 2.0}, 'M285': {'M008': 1.0, 'M027': 1.0, 'M040': 2.0, 'M017': 2.0, 'M009': 2.0}, 'M286': {'M044': 1.0}, 'M287': {'M037': 0.5, 'M002': 1.5, 'M014': 0.25}, 'M288': {'M013': 2.0}, 'M289': {'M032': 0.25, 'M046': 0.5, 'M045': 0.25}, 'M290': {'M048': 1.5, 'M015': 0.25}, 'M291': {'M007': 1.0, 'M028': 1.5, 'M027': 2.0, 'M010': 0.375, 'M037': 0.375, 'M021': 0.375}, 'M292': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25, 'M006': 0.5, 'M033': 1.0, 'M020': 1.5, 'M040': 1.5, 'M031': 0.25}, 'M293': {'M011': 0.25, 'M014': 0.375, 'M012': 0.125, 'M015': 0.25, 'M003': 0.0625}, 'M294': {'M031': 1.5, 'M036': 1.5, 'M029': 1.5, 'M009': 1.5}, 'M295': {'M045': 0.5}, 'M296': {'M020': 1.5}, 'M297': {'M042': 1.0, 'M017': 0.5, 'M041': 2.0, 'M020': 2.0, 'M029': 0.375, 'M031': 0.5}, 'M298': {'M018': 1.5, 'M047': 2.0, 'M044': 0.125}, 'M299': {'M021': 2.0, 'M009': 1.5, 'M005': 0.25, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M300': {'M007': 0.25, 'M014': 0.25, 'M003': 0.5, 'M032': 0.125, 'M006': 1.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}}            # formula product -> {independent: weight}
N12_CUST = dict(CUST_X)
N12_SB = {'M001': 0.0037656, 'M002': 0.0031332, 'M003': 0.0025334, 'M004': 0.0032917, 'M005': 0.0034984, 'M006': 0.0019077, 'M007': 0.0039856, 'M008': 0.0021954, 'M009': 0.0025093, 'M010': 0.0034552, 'M011': 0.0035839, 'M012': 0.0019983, 'M013': 0.0044269, 'M014': 0.0034578, 'M015': 0.0046369, 'M016': 0.0040724, 'M017': 0.0019191, 'M018': 0.0046501, 'M019': 0.0037157, 'M020': 0.0046633, 'M021': 0.0045436, 'M022': 0.0033971, 'M023': 0.0035605, 'M024': 0.003465, 'M025': 0.0024128, 'M026': 0.0036611, 'M027': 0.0018946, 'M028': 0.0043751, 'M029': 0.0032141, 'M030': 0.0022079, 'M031': 0.004172, 'M032': 0.003698, 'M033': 0.0047969, 'M034': 0.0031035, 'M035': 0.0034259, 'M036': 0.0028644, 'M037': 0.0047758, 'M038': 0.0029459, 'M039': 0.0023919, 'M040': 0.0022917, 'M041': 0.0039428, 'M042': 0.0021006, 'M043': 0.0034136, 'M044': 0.0022565, 'M045': 0.0050169, 'M046': 0.0034746, 'M047': 0.0021738, 'M048': 0.0033448, 'M049': 0.0023354, 'M050': 0.0039158}            # tick vol per independent
N12_HT = 60            # horizon in ticks (0.5 s)
N12_NOTB = (1e3, 3e3, 1e4, 3e4)


class _Native12:
    def __init__(self, kappa=0.55, beta_f=0.6, beta_b=0.9, rho_mult=1.0, hurdle=5.0, skew=12.0, size_c=0.5, nmax_frac=0.5, cap_child=1, pos_frac=0.88,
                 grp_frac=0.92, gap=1.0, caps=(0.009, 0.002), order_share=0.28, order_base=1500.0, vo=2.7, vn=0.001, own_w=0.0, hard=False, cust_on=True, glide=8,
                 fast=True, quiet=4.6, lead=1.1, lead_n=1.3, learn_n=6000.0, adv=0.0004, ev_bp=10.0, ev_cap=60e3, asel=0.5, guard_n=150, guard_z=2.5):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.ready, self.iv, self.prev, self.pv = False, None, None, None
        self.t0 = self.tD = self.last_act = self.last_q = 0.0
        self.mu, self.spent, self.open_q, self.results = [], 0.0, {}, {}
        self.wins = [[] for _ in range(5)]                  # winning price over our reference / (vo + vn x notional), per ticket-size bin
        self.rv, self.own, self.wo, self.wn, self.so, self.sn, self.nb = {}, [0.0, 0.0], 1.0, 1.0, False, False, [500.0, 1700.0, 5500.0, 16000.0, 45000.0]
        self.bid, self.best, self.lam, self.stop, self.acc, self.hist = {}, [None] * 5, 1.0, False, {}, []
        self.offer, self.goffer, self.inflight = {}, {}, {}
        self.strict = False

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
        self.bi = np.array([i for i, p in enumerate(self.P) if p not in N12_XF])
        self.fi = np.array([i for i, p in enumerate(self.P) if p in N12_XF])
        ib = {self.P[i]: j for j, i in enumerate(self.bi)}
        self.W = np.zeros((len(self.fi), len(self.bi)))
        for r, i in enumerate(self.fi):
            for q, w in N12_XF[self.P[i]].items():
                self.W[r, ib[q]] = w
        self.sb = np.array([N12_SB[self.P[i]] for i in self.bi])
        lo, hi = math.log(self.k.min()), math.log(self.k.max())
        self.capbp = self.caps[0] * (self.caps[1] / self.caps[0]) ** ((np.log(self.k) - lo) / max(hi - lo, 1e-9)) * 1e4
        self.groups = [([(self.ix[p], float(w)) for p, w in gr["weights"].items()], float(gr["max_risk"]), float(gr.get("interval_limit") or gr["max_risk"]),
                        float(gr.get("limit") or gr["max_risk"])) for gr in (m.get("groups") or [])]
        self.pg = [[] for _ in range(n)]
        for gi, (mem, _, _, _) in enumerate(self.groups):
            for i, w in mem:
                self.pg[i].append((gi, w))
        self.N = int((m.get("round") or {}).get("NUM_INTERVALS", 400))
        self.HI = N12_HT // 10
        self.rho = self.rho_mult * (1.0 - .5 ** (N12_HT * .5 / self.hl))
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
        Sg = PO * self.sb[None, :] * math.sqrt(N12_HT)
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
                if int((np.abs(d) > 1e-9).sum()) > 200 or m["interval_id"] != self.iv:              # a clock move (with trades mixed in when we skipped updates)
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
        mu = self.kappa * drift - self.beta * np.clip(w, -60, 60)
        # Full estimated physically capped displacement, decay over H.
        disp = np.clip(self.D, -self.capbp, self.capbp)
        rho = 1.0 - .5 ** (N12_HT * .5 / self.hl)
        self.A = mu - rho * disp
        self.px = px
        return px

    def _x(self, c):
        x0, z = N12_CUST.get(c, .5), self.acc.get(c)
        if z is None or self.learn_n <= 0:
            return x0
        x = (x0 * self.learn_n + z[1]) / (self.learn_n + z[0])
        n = z[0]
        if self.guard_n and n >= self.guard_n:                         # live hit rate contradicts the prior: use it
            h = z[1] / n
            if abs(h - x0) > self.guard_z * math.sqrt(max(x0 * (1 - x0), 1e-6) / n):
                x = h if abs(h - .5) > 2.0 * math.sqrt(.25 / n) else .5      # informed only when significant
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
        over = (np.abs(pos) - np.maximum(cap, np.minimum(self.IL, self.mrk))) * (pend is None and now - self.t0 >= 3.5) if left > self.glide else (np.abs(pos) - cap) * (pend is None)                                       # outside the cap (customer fills, glide): come back whatever alpha says
        cand = np.flatnonzero(q >= 1)
        cand = self.rotate_rank(cand, al, pos, cap)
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
        for gi, (mem, mr, il, sl) in enumerate(self.groups if pend is None and (left <= self.glide or now - self.t0 >= 3.5) else ()):           # a group over its limit: the cheapest member back first
            if abs(gv[gi]) > glim[gi] + 1e-9:
                for i, w in sorted(mem, key=lambda z: -abs(z[1] * pos[z[0]])):
                    if w * pos[i] * gv[gi] > 0 and abs(gv[gi]) > glim[gi]:
                        qty = min(abs(pos[i]), math.ceil((abs(gv[gi]) - glim[gi]) / abs(w)))
                        sd = -1.0 if pos[i] > 0 else 1.0
                        for g2, w2 in self.pg[i]:
                            gv[g2] += w2 * sd * qty
                        out.append((self.P[i], "BUY" if sd > 0 else "SELL", float(qty), float(px[i] * math.exp(sd * 30e-4))))
        repaired_products = {p for p, *_ in out}
        fam_used = {}
        for i in cand:
            i = int(i)
            fam = self.rot_keys[i]
            if self.P[i] in repaired_products:
                continue
            if over[i] >= 1:
                continue
            sd, qty = float(s[i]), float(q[i])
            lim = float(px[i] * math.exp(sd * (abs(al[i]) - self.fee[i] - .5 * self.hurdle) / 1e4))
            got = add(i, sd, qty, lim)
            if got: fam_used[fam] = fam_used.get(fam, 0) + 1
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
            b = 0 if N < N12_NOTB[0] else 1 if N < N12_NOTB[1] else 2 if N < N12_NOTB[2] else 3 if N < N12_NOTB[3] else 4
            V = self.vo + self.vn * N
            ref = px[i] * math.exp(-self.D[i] / 1e4)            # the customers' reference: impact-free fair
            self.open_q[oid] = [i, s, q, b, ref, V, 0.0]                # every RFQ's result teaches the price, quoted or not
            x = self._x(o.get("customer_id"))
            aa = self.asel * (2*x-1) * .79788 * self.sd[i] * N if abs(x-.5) > .015 else 0.
            self.open_q[oid][6] = aa
            base_bid = 0. if self.best[b] is None or self.stop else self.best[b]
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
            val = max(-.6 * V, min(.6 * V, self.own_w * own / 1e4 * N))
            sub = base_bid * V + val
            sub -= aa
            sub -= self.inventory_charge(i,s,q,ref)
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
            sub += aa                                              # spend and auction curve net of the customer pricing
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

V12_QUALITY = True
# V12 single native engine + V8 shared execution gate. No dataset or opponent code read at runtime.
_V12Parent = Dealer
class Dealer(_V12Parent):
    def __init__(self, **kwargs):
        native_params=kwargs.pop('native_params', {})
        super().__init__(**kwargs)
        self.native=_Native12(**native_params)
        self.native.strict=self.strict
        self.native.rotate_rank=self._v12_rank
        self.native.inventory_charge=self._v12_inventory_charge
        self.quote_hold=0.
        self.internalize=False;self.early_fill_adjust=False
        self._v12_market_iv=None
        self._v12_stats=dict(native_quotes=0,native_batches=0,native_lots=0,rfq_results=0,rotation_calls=0)
        self._v12_results=set()
    def _v12_rank(self,cand,edge,pos,cap):
        # Reuse original V9 rotation ranking, with native impact-free fair.
        self._v12_stats['rotation_calls']+=1
        # Keep the native signal ordering across unrelated products. Only
        # change the relative order within settlement-equivalent families.
        seq=sorted(map(int,cand),key=lambda i:-abs(edge[i]))
        family={}
        for i in seq:family.setdefault(self._rot_keys[i],[]).append(i)
        ordered={k:iter(self._rotation_rank(v,edge,pos,cap,cap) if len(v)>1 else v) for k,v in family.items()}
        return [next(ordered[self._rot_keys[i]]) for i in seq]
    def _v12_inventory_charge(self,i,s,q,f):
        # Quality variant: original Riccati marginal value, bounded to one
        # exchange fee in either direction so it cannot starve the auction.
        if not V12_QUALITY:return 0.
        bps=float(self._v9_inventory(i,s*q,q))
        return float(np.clip(bps,-self.fee[i],self.fee[i]))*f*q/1e4
    def _fair(self,market):
        # One fair estimator. Maintain risk-shell API, not two competing
        # trackers. Native _update has its own version gate and interval clock.
        if not self.ready:self._setup(market)
        self.sim_now=self._clock(market)
        self.native.strict=self.strict
        px=self.native._update(market)
        if self.native.P!=self.P:raise ValueError('product order mismatch')
        self.native.rot_keys=self._rot_keys
        F=px*np.exp(-self.native.D/1e4)
        V=self.X@F[self.ind_idx];V=np.where(V>0,V,F)
        W=self.X*F[self.ind_idx][None,:]/V[:,None]
        self.cache_w=W
        sig=np.sqrt((W**2)@(self.sig_ind**2))*1e4
        b=np.where(self.is_ind,0.,np.log(F/V)*1e4)
        self.cache=(F,V,b,sig,px);self.cache_pv=(market.get('price_version'),market.get('interval_id'));self.cache_t=time.time()
        return self.cache
    def _quote(self,orders,market,portfolio):
        F,V,b,sig,px=self._fair(market)
        self._interval_tick(market,F)
        Q=self._positions(portfolio);t,left=self._phase(market)
        if V12_QUALITY:
            self._v9_F=F;self._v9_prepare(orders,market,F,Q)
        out=self.native._quote(orders,market,portfolio)
        for o in orders:
            oid=o['order_id'];i=self.idx.get(o['product_id'])
            if i is None:continue
            s=1. if o['side']=='BUY' else -1.
            self.last_fair[oid]=(F[i],s,self.cls[i])
            if out.get(oid) is not None:
                self.plans[oid]=('hold',i,-s*float(o['quantity']),t)
                self._v12_stats['native_quotes']+=1
        return out
    def _v12_propose(self,market,portfolio,early=False):
        Q,iv=self._r8sync(market,portfolio)
        self._fair(market)
        self._interval_tick(market,self.cache[0])
        if self._r8pending_trade() or self._r8fault:return []
        p=self._r8effective_portfolio(market,portfolio,Q,iv)
        if self._r8hard(Q):
            return self._r8maybe_repair(market,portfolio,Q) or []
        if not early:
            repair=self._r8maybe_repair(market,portfolio,Q)
            if repair:return repair
        old=self._r8risk_state()
        # Native early sizing receives prior RFQ reservations through the
        # shared outer gate. Do not rely on the native's mutable offer map.
        # An exact current-portfolio view is guaranteed only in hedge().
        if early:
            # Construct prior-fill envelope in native representation.
            off={};goff={}
            for i,d,_ in self._r8possible().values():
                s=1. if d>0 else -1.;off[i,s]=off.get((i,s),0.)+abs(d)
                for j,w in self.p_groups[i]:
                    key=(j,w*d>0);goff[key]=goff.get(key,0.)+w*d
            raw=self.native._hedge(market,p,(off,goff,{}))
        else:
            # Replace native local offer with exact V8 outstanding set.
            off={};goff={}
            for i,d,_ in self._r8possible().values():
                s=1. if d>0 else -1.;off[i,s]=off.get((i,s),0.)+abs(d)
                for j,w in self.p_groups[i]:
                    key=(j,w*d>0);goff[key]=goff.get(key,0.)+w*d
            self.native.offer,self.native.goffer=off,goff
            raw=self.native._hedge(market,p)
        # Avoid opposite directions for a product within the same batch,
        # since V8 acknowledgement attribution is signed per product.
        safe=[];sides={}
        for item in raw or []:
            pid,side=item[:2]
            if pid in sides and sides[pid]!=side:continue
            sides[pid]=side;safe.append(item)
        out=self._r8filter(safe,market,Q,old)
        if out:
            self._v12_stats['native_batches']+=1
            self._v12_stats['native_lots']+=sum(x['quantity'] for x in out)
        return out
    def hedge(self,market,portfolio):
        try:return self._v12_propose(market,portfolio)
        except Exception:
            if self.strict:raise
            return []
    def on_market(self,market,portfolio=None,exchange=None):
        try:
            if market.get('closing') or self._v12_market_iv==market.get('interval_id'):return None
            self._v12_market_iv=market.get('interval_id')
            out=self._v12_propose(market,portfolio,True)
            return trades_action(out) if out else None
        except Exception:
            if self.strict:raise
            return None
    def on_customer_result(self,result):
        oid=result.get('order_id')
        if oid in self._v12_results:return
        self._v12_results.add(oid)
        if len(self._v12_results)>100000:self._v12_results={oid}
        rec=self.native.open_q.get(oid)
        if V12_QUALITY and rec is not None:
            self._v9_count+=1.;self._v9_value+=float(rec[2])*float(rec[4])
            if result.get('traded') and result.get('status')=='filled':
                self._v9_wins+=1.;self._v9_wonvalue+=float(rec[2])*float(result['price'])
        self.native.on_customer_result(result)
        self._v12_stats['rfq_results']+=1
        return _V8Parent.on_customer_result(self,result)
    def hybrid_diagnostics(self):
        return dict(self._v12_stats,spend=self.native.spent,lam=self.native.lam,own=self.native.own,risk=self.inventory_diagnostics())
