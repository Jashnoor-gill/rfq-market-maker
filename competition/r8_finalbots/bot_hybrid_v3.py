"""
V2 Champion 1: Ultra-Fast GLFT Multi-Objective Leader
Standalone submission: stdlib + numpy + rfq.sdk only; zero file reads.
DSA & Vectorization: O(N*50) factored covariance, BLAS G_mat @ pos, zero tuple-hash arrays,
pre-cached customer posteriors, net-value budget accounting, and asymmetric hard_lead.
"""
import gc
import math
import time
import numpy as np
try:
    from rfq.sdk import trades_action, breach_count, price_events, risk_groups, round_info
except ImportError:
    def trades_action(x):
        return {"action": "trades", "trades": x}
    def breach_count(pf):
        return int(pf.get("breaches", pf.get("breach_count", 0)) or 0)
    def price_events(m):
        return m.get("events", [])
    def risk_groups(m):
        return m.get("groups", [])
    def round_info(m):
        return m.get("round", {})

XF = {'M051': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0}, 'M052': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M015': 0.5}, 'M053': {'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M054': {'M033': 3.75, 'M032': 0.9375, 'M042': 7.5, 'M015': 0.75}, 'M055': {'M034': 1.5}, 'M056': {'M033': 10.5, 'M032': 2.625, 'M042': 21.0, 'M015': 2.5, 'M001': 1.0, 'M034': 0.75, 'M018': 2.0}, 'M057': {'M022': 2.0, 'M006': 1.0, 'M024': 0.5, 'M042': 0.5}, 'M058': {'M033': 1.5, 'M032': 0.375, 'M042': 3.0, 'M048': 0.5}, 'M059': {'M042': 1.5, 'M032': 1.5, 'M045': 1.5, 'M014': 0.5}, 'M060': {'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M061': {'M034': 3.0}, 'M062': {'M027': 3.0}, 'M063': {'M010': 0.25, 'M037': 0.25, 'M021': 0.25}, 'M064': {'M016': 0.5, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0, 'M049': 0.25}, 'M065': {'M040': 0.5}, 'M066': {'M021': 0.25, 'M012': 1.0, 'M001': 0.25}, 'M067': {'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M034': 2.0, 'M038': 1.5}, 'M068': {'M003': 1.0, 'M032': 0.25}, 'M069': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25}, 'M070': {'M041': 1.0, 'M022': 1.5}, 'M071': {'M010': 0.75, 'M037': 0.75, 'M021': 0.75}, 'M072': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5}, 'M073': {'M022': 1.5}, 'M074': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125}, 'M075': {'M029': 0.25, 'M003': 1.0, 'M025': 1.5}, 'M076': {'M041': 0.75, 'M016': 0.75, 'M025': 0.5, 'M034': 1.0, 'M038': 0.75, 'M026': 0.25, 'M042': 2.0}, 'M077': {'M036': 0.5}, 'M078': {'M008': 2.0, 'M012': 3.0, 'M038': 4.0, 'M003': 2.0, 'M027': 0.5}, 'M079': {'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0}, 'M080': {'M003': 0.5, 'M032': 0.125, 'M006': 0.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}, 'M081': {'M003': 0.5}, 'M082': {'M008': 1.5, 'M014': 1.5, 'M033': 2.625, 'M032': 0.90625, 'M042': 5.25, 'M015': 0.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M003': 1.0}, 'M083': {'M008': 2.0, 'M033': 0.375, 'M032': 0.09375, 'M042': 0.75, 'M048': 0.125, 'M029': 2.0, 'M015': 0.25, 'M028': 2.0}, 'M084': {'M035': 1.5}, 'M085': {'M011': 1.0, 'M046': 0.25, 'M045': 0.5, 'M034': 5.0, 'M041': 1.5, 'M016': 1.5, 'M025': 1.0, 'M038': 1.5, 'M026': 0.5, 'M042': 4.0}, 'M086': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25}, 'M087': {'M023': 1.125, 'M003': 0.125, 'M032': 0.03125, 'M006': 0.125, 'M050': 0.375, 'M035': 0.25, 'M018': 1.0, 'M027': 4.5}, 'M088': {'M039': 1.0, 'M034': 0.375, 'M006': 1.0, 'M003': 1.5, 'M032': 0.375}, 'M089': {'M012': 0.5}, 'M090': {'M040': 1.5}, 'M091': {'M033': 2.625, 'M032': 0.65625, 'M042': 5.25, 'M015': 2.625, 'M001': 0.25, 'M034': 0.1875, 'M018': 0.5, 'M010': 0.5, 'M036': 1.0}, 'M092': {'M010': 1.0, 'M022': 0.25, 'M029': 0.25, 'M003': 1.0, 'M025': 1.5, 'M015': 0.25}, 'M093': {'M012': 0.25, 'M015': 0.5}, 'M094': {'M041': 2.0}, 'M095': {'M001': 1.0, 'M031': 0.5, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M096': {'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M097': {'M030': 1.5}, 'M098': {'M046': 1.0, 'M019': 0.25, 'M011': 1.0, 'M018': 0.5, 'M006': 0.25}, 'M099': {'M034': 1.5, 'M048': 1.0, 'M041': 1.0, 'M022': 1.5, 'M047': 0.25, 'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M015': 1.0}, 'M100': {'M047': 2.0}, 'M101': {'M007': 1.5}, 'M102': {'M031': 3.0}, 'M103': {'M021': 0.5}, 'M104': {'M011': 0.5}, 'M105': {'M008': 1.0, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M010': 2.5, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M036': 2.0, 'M031': 0.25}, 'M106': {'M011': 0.5}, 'M107': {'M029': 2.0, 'M028': 1.5, 'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.5, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M022': 0.5}, 'M108': {'M007': 0.5, 'M006': 0.5, 'M004': 0.5}, 'M109': {'M033': 0.5}, 'M110': {'M041': 0.375, 'M016': 1.375, 'M025': 0.25, 'M034': 0.5, 'M038': 0.375, 'M026': 0.125, 'M042': 1.0, 'M030': 0.375}, 'M111': {'M026': 1.0, 'M042': 7.0, 'M009': 0.25, 'M011': 1.5, 'M046': 0.375, 'M045': 0.75, 'M034': 7.5, 'M041': 2.25, 'M016': 2.25, 'M025': 1.5, 'M038': 2.25, 'M024': 0.25}, 'M112': {'M041': 3.0}, 'M113': {'M036': 2.5, 'M043': 1.0, 'M033': 5.25, 'M032': 1.3125, 'M042': 10.5, 'M015': 5.25, 'M001': 0.5, 'M034': 0.375, 'M018': 1.0, 'M010': 1.0}, 'M114': {'M016': 1.0, 'M048': 0.25, 'M026': 2.0}, 'M115': {'M044': 3.0}, 'M116': {'M041': 2.0}, 'M117': {'M016': 1.0, 'M033': 6.0, 'M032': 1.5, 'M042': 12.0, 'M015': 2.0, 'M049': 0.5}, 'M118': {'M046': 1.5, 'M005': 0.5, 'M020': 1.0}, 'M119': {'M041': 4.5, 'M004': 1.5, 'M009': 1.5, 'M010': 2.0, 'M022': 0.5, 'M029': 0.5, 'M003': 2.0, 'M025': 3.0, 'M015': 0.5}, 'M120': {'M031': 1.5, 'M009': 0.25, 'M047': 0.5, 'M033': 5.625, 'M032': 1.40625, 'M042': 11.25, 'M015': 1.125, 'M036': 2.0}, 'M121': {'M033': 1.0, 'M032': 0.25, 'M042': 2.0, 'M008': 2.0}, 'M122': {'M046': 2.0}, 'M123': {'M049': 0.5, 'M042': 2.25, 'M032': 2.25, 'M045': 2.25, 'M014': 0.75, 'M021': 0.5, 'M012': 2.0, 'M001': 0.5}, 'M124': {'M003': 1.0, 'M048': 1.0, 'M034': 0.25, 'M040': 1.0}, 'M125': {'M048': 2.0, 'M012': 0.375, 'M015': 0.75, 'M002': 1.5, 'M040': 1.5}, 'M126': {'M020': 0.25, 'M012': 0.5, 'M015': 1.0}, 'M127': {'M004': 1.5, 'M007': 2.0, 'M022': 0.25, 'M037': 0.5}, 'M128': {'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M129': {'M012': 0.5, 'M017': 2.0, 'M001': 0.5}, 'M130': {'M004': 2.0}, 'M131': {'M021': 1.0, 'M050': 1.0, 'M022': 0.25}, 'M132': {'M024': 2.0, 'M007': 0.5, 'M012': 4.5, 'M038': 6.0, 'M003': 3.0, 'M027': 0.75}, 'M133': {'M044': 1.0, 'M030': 0.5}, 'M134': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5}, 'M135': {'M003': 0.5, 'M024': 2.0, 'M046': 2.25, 'M005': 0.75, 'M020': 1.5}, 'M136': {'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M003': 0.03125, 'M032': 0.0078125, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M137': {'M010': 0.0625, 'M037': 0.0625, 'M021': 0.0625, 'M041': 3.0, 'M005': 0.25, 'M042': 1.5, 'M039': 0.5}, 'M138': {'M001': 0.5}, 'M139': {'M043': 0.5, 'M036': 0.25}, 'M140': {'M018': 1.5, 'M013': 0.25, 'M029': 1.0}, 'M141': {'M025': 1.5}, 'M142': {'M030': 3.0}, 'M143': {'M031': 2.25, 'M009': 0.375, 'M047': 0.75, 'M033': 8.4375, 'M032': 2.109375, 'M042': 16.875, 'M015': 1.6875, 'M036': 3.0}, 'M144': {'M029': 0.5, 'M004': 0.5, 'M050': 0.5, 'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.125}, 'M145': {'M020': 0.5}, 'M146': {'M041': 6.75, 'M004': 2.25, 'M009': 2.25, 'M010': 3.0, 'M022': 0.75, 'M029': 0.75, 'M003': 3.25, 'M025': 4.5, 'M015': 0.75, 'M023': 2.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M042': 0.5, 'M028': 0.5, 'M046': 4.0}, 'M147': {'M013': 0.5, 'M024': 1.0, 'M031': 2.0, 'M003': 0.5, 'M036': 0.5}, 'M148': {'M021': 0.5, 'M012': 2.0, 'M001': 0.5, 'M029': 1.5, 'M016': 1.0, 'M043': 1.0}, 'M149': {'M022': 1.0, 'M050': 1.0, 'M033': 0.5, 'M032': 0.125, 'M042': 1.0}, 'M150': {'M047': 1.5, 'M033': 0.65625, 'M032': 3.5390625, 'M042': 4.6875, 'M015': 0.65625, 'M001': 0.8125, 'M034': 0.046875, 'M018': 0.125, 'M010': 0.125, 'M036': 0.25, 'M031': 1.0, 'M049': 0.75, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0}, 'M151': {'M033': 21.0, 'M032': 5.25, 'M042': 43.0, 'M015': 5.0, 'M001': 2.0, 'M034': 2.0, 'M018': 4.0, 'M041': 0.375, 'M016': 0.375, 'M025': 0.25, 'M038': 0.375, 'M026': 0.125, 'M036': 0.5}, 'M152': {'M004': 2.0, 'M038': 2.0}, 'M153': {'M001': 2.0, 'M025': 0.25}, 'M154': {'M033': 2.0}, 'M155': {'M013': 1.5, 'M024': 0.25, 'M026': 0.5, 'M044': 1.0}, 'M156': {'M018': 2.0, 'M029': 2.0}, 'M157': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25}, 'M158': {'M038': 1.0, 'M030': 1.5, 'M022': 1.0, 'M031': 0.5}, 'M159': {'M045': 0.25, 'M024': 0.25, 'M009': 0.5}, 'M160': {'M041': 13.5, 'M004': 4.5, 'M009': 4.5, 'M010': 6.5, 'M022': 1.5, 'M029': 1.5, 'M003': 6.5, 'M025': 9.0, 'M015': 1.5, 'M023': 4.5, 'M032': 1.625, 'M006': 0.5, 'M050': 1.5, 'M035': 1.0, 'M018': 4.0, 'M027': 18.0, 'M042': 1.0, 'M028': 1.0, 'M046': 8.0, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M002': 0.25, 'M033': 1.0}, 'M161': {'M013': 3.0}, 'M162': {'M041': 3.0}, 'M163': {'M005': 1.5}, 'M164': {'M043': 1.5}, 'M165': {'M002': 1.0, 'M005': 0.25}, 'M166': {'M044': 1.5}, 'M167': {'M047': 0.25, 'M021': 1.0}, 'M168': {'M002': 0.625, 'M016': 0.25, 'M006': 1.5, 'M048': 0.5, 'M012': 6.09375, 'M015': 0.1875, 'M040': 0.375, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0}, 'M169': {'M004': 3.0, 'M038': 3.0, 'M016': 1.5, 'M033': 9.0, 'M032': 2.25, 'M042': 18.0, 'M015': 3.0, 'M049': 0.75, 'M031': 0.5, 'M005': 1.0, 'M012': 0.25, 'M041': 2.0, 'M025': 0.5}, 'M170': {'M041': 6.0}, 'M171': {'M044': 0.5}, 'M172': {'M041': 3.0, 'M016': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0}, 'M173': {'M043': 3.0}, 'M174': {'M007': 0.25, 'M021': 1.0, 'M027': 2.0, 'M023': 1.5}, 'M175': {'M038': 2.0}, 'M176': {'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M177': {'M050': 0.5}, 'M178': {'M044': 2.0, 'M023': 2.25, 'M003': 0.25, 'M032': 0.0625, 'M006': 0.25, 'M050': 0.75, 'M035': 0.5, 'M018': 2.0, 'M027': 9.0, 'M004': 0.25, 'M001': 2.0, 'M046': 0.25}, 'M179': {'M014': 1.5, 'M012': 0.5, 'M015': 1.0, 'M003': 0.25}, 'M180': {'M025': 0.5, 'M040': 1.0, 'M045': 1.0, 'M026': 1.5}, 'M181': {'M031': 0.75, 'M047': 0.25}, 'M182': {'M009': 0.5}, 'M183': {'M005': 1.5, 'M048': 0.5, 'M012': 0.09375, 'M015': 0.1875, 'M002': 0.375, 'M040': 0.375}, 'M184': {'M022': 2.0}, 'M185': {'M023': 1.5}, 'M186': {'M018': 1.5, 'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M187': {'M038': 2.0, 'M049': 0.25}, 'M188': {'M029': 1.5, 'M041': 6.0, 'M031': 2.0}, 'M189': {'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M190': {'M019': 2.0, 'M004': 0.25, 'M046': 0.5}, 'M191': {'M041': 0.5, 'M033': 1.5, 'M032': 0.375, 'M042': 3.0}, 'M192': {'M034': 1.0, 'M048': 1.0, 'M029': 1.0}, 'M193': {'M041': 2.0}, 'M194': {'M003': 1.5}, 'M195': {'M030': 2.0, 'M017': 2.0, 'M042': 1.0, 'M002': 0.25, 'M005': 0.0625}, 'M196': {'M043': 1.5, 'M045': 0.5, 'M024': 0.5, 'M009': 1.0}, 'M197': {'M017': 0.5}, 'M198': {'M030': 1.5}, 'M199': {'M025': 1.5}, 'M200': {'M012': 0.75, 'M017': 3.0, 'M001': 0.75, 'M035': 0.75}, 'M201': {'M046': 0.5, 'M045': 1.0}, 'M202': {'M046': 0.25, 'M019': 0.0625, 'M011': 0.25, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M203': {'M044': 1.5}, 'M204': {'M009': 3.0}, 'M205': {'M011': 1.75, 'M046': 0.25, 'M019': 0.0625, 'M018': 0.375, 'M006': 0.0625, 'M020': 1.5}, 'M206': {'M044': 3.0, 'M012': 2.0}, 'M207': {'M007': 2.0, 'M004': 1.5, 'M027': 0.75, 'M047': 0.5, 'M016': 0.25, 'M048': 0.0625, 'M026': 0.5}, 'M208': {'M034': 6.0}, 'M209': {'M008': 0.75, 'M014': 0.75, 'M033': 1.3125, 'M032': 0.453125, 'M042': 2.625, 'M015': 0.3125, 'M001': 0.125, 'M034': 0.09375, 'M018': 0.25, 'M003': 0.5, 'M049': 1.5, 'M044': 0.5}, 'M210': {'M018': 2.0, 'M006': 0.5, 'M026': 0.5, 'M015': 1.0, 'M045': 0.125, 'M024': 0.125, 'M009': 0.25}, 'M211': {'M002': 2.0, 'M019': 1.5}, 'M212': {'M022': 4.0, 'M006': 2.0, 'M024': 1.0, 'M042': 1.0, 'M023': 1.5, 'M050': 0.25, 'M013': 1.0, 'M012': 0.375, 'M017': 1.5, 'M001': 0.375, 'M035': 0.375}, 'M213': {'M018': 0.5, 'M010': 0.25, 'M027': 0.5, 'M043': 1.0, 'M030': 1.0}, 'M214': {'M008': 1.5, 'M012': 2.25, 'M038': 3.0, 'M003': 1.5, 'M027': 0.375, 'M010': 3.75, 'M033': 7.875, 'M032': 1.96875, 'M042': 15.75, 'M015': 7.875, 'M001': 0.75, 'M034': 0.5625, 'M018': 1.5, 'M036': 3.0, 'M031': 0.375}, 'M215': {'M012': 2.0, 'M010': 0.125, 'M037': 0.125, 'M021': 0.125, 'M041': 6.0, 'M005': 0.5, 'M042': 3.0, 'M039': 1.0}, 'M216': {'M020': 0.5}, 'M217': {'M003': 0.25, 'M034': 12.0, 'M016': 2.0, 'M048': 0.5, 'M026': 4.0, 'M018': 1.5}, 'M218': {'M007': 1.0, 'M006': 1.0, 'M004': 1.0}, 'M219': {'M015': 0.5}, 'M220': {'M003': 1.53125, 'M001': 0.5, 'M031': 0.25, 'M023': 0.28125, 'M032': 0.0078125, 'M006': 0.03125, 'M050': 0.09375, 'M035': 0.0625, 'M018': 0.25, 'M027': 1.125}, 'M221': {'M046': 3.0}, 'M222': {'M002': 1.5}, 'M223': {'M032': 2.0, 'M034': 0.25}, 'M224': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 3.375, 'M048': 0.09375, 'M026': 0.75, 'M041': 3.0, 'M025': 2.0, 'M034': 4.0, 'M038': 3.0, 'M019': 0.5}, 'M225': {'M018': 1.5, 'M022': 1.5, 'M050': 1.5, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5}, 'M226': {'M016': 2.0}, 'M227': {'M030': 1.5, 'M033': 0.75, 'M032': 2.1875, 'M042': 1.5, 'M015': 0.25, 'M049': 0.25}, 'M228': {'M005': 0.5}, 'M229': {'M035': 0.5}, 'M230': {'M009': 0.25, 'M046': 2.0, 'M013': 1.5, 'M012': 2.0, 'M002': 1.5}, 'M231': {'M003': 3.0}, 'M232': {'M009': 1.0, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M037': 0.25}, 'M233': {'M043': 2.0, 'M013': 2.0, 'M003': 0.5, 'M035': 1.0, 'M022': 1.0}, 'M234': {'M010': 0.5, 'M048': 2.0, 'M007': 3.0, 'M045': 1.5, 'M043': 1.5, 'M029': 0.25, 'M015': 0.5}, 'M235': {'M022': 1.5}, 'M236': {'M001': 0.5, 'M024': 1.5, 'M020': 1.0}, 'M237': {'M029': 0.375, 'M003': 1.5, 'M025': 3.875, 'M035': 1.5, 'M040': 0.25, 'M045': 0.25, 'M026': 0.375, 'M013': 1.5}, 'M238': {'M044': 1.0, 'M012': 6.5, 'M038': 8.0, 'M003': 4.0, 'M027': 1.0, 'M033': 1.875, 'M032': 0.46875, 'M042': 3.75, 'M015': 0.375, 'M021': 0.125, 'M001': 0.125, 'M050': 1.5}, 'M239': {'M035': 0.5, 'M031': 4.5, 'M009': 0.75, 'M047': 1.5, 'M033': 16.875, 'M032': 4.21875, 'M042': 33.75, 'M015': 3.375, 'M036': 6.0, 'M014': 0.25, 'M004': 0.5}, 'M240': {'M026': 3.0}, 'M241': {'M003': 2.0, 'M018': 2.0, 'M028': 1.0}, 'M242': {'M006': 0.5, 'M033': 1.0, 'M020': 1.5}, 'M243': {'M001': 0.5}, 'M244': {'M016': 1.5, 'M040': 0.5}, 'M245': {'M039': 1.0, 'M001': 0.5, 'M021': 2.0, 'M031': 0.25}, 'M246': {'M015': 0.25, 'M041': 0.25}, 'M247': {'M037': 1.5}, 'M248': {'M018': 1.5, 'M039': 0.25}, 'M249': {'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M250': {'M035': 2.0, 'M043': 0.75, 'M027': 1.5, 'M044': 2.0, 'M031': 1.5}, 'M251': {'M012': 3.0}, 'M252': {'M026': 0.5, 'M002': 1.5, 'M001': 0.5, 'M033': 1.0, 'M029': 2.0}, 'M253': {'M044': 0.25, 'M010': 0.25, 'M012': 1.0}, 'M254': {'M009': 1.0, 'M033': 0.25, 'M002': 1.0, 'M005': 1.0}, 'M255': {'M033': 3.0, 'M032': 0.75, 'M042': 6.0, 'M048': 1.0, 'M039': 0.5}, 'M256': {'M038': 0.5, 'M036': 0.25, 'M030': 0.75}, 'M257': {'M032': 2.0, 'M037': 1.5, 'M025': 0.25, 'M012': 1.5, 'M038': 2.0, 'M003': 1.0, 'M027': 0.25, 'M009': 0.5, 'M047': 2.0}, 'M258': {'M001': 2.0, 'M023': 1.5, 'M034': 1.5}, 'M259': {'M021': 0.25, 'M010': 0.5, 'M022': 0.125, 'M029': 0.125, 'M003': 0.5, 'M025': 0.75, 'M015': 0.125, 'M041': 1.0, 'M048': 1.0, 'M027': 1.0}, 'M260': {'M042': 0.5}, 'M261': {'M007': 3.0, 'M004': 2.25, 'M027': 1.125, 'M047': 0.75, 'M016': 0.375, 'M048': 0.09375, 'M026': 0.75, 'M037': 1.0, 'M041': 6.0, 'M010': 0.5}, 'M262': {'M020': 1.5}, 'M263': {'M019': 6.0, 'M004': 0.75, 'M046': 1.5}, 'M264': {'M019': 0.5}, 'M265': {'M046': 1.5}, 'M266': {'M029': 1.5, 'M016': 2.0}, 'M267': {'M041': 0.5, 'M007': 1.0, 'M015': 0.25}, 'M268': {'M020': 0.5, 'M015': 2.0, 'M010': 0.25}, 'M269': {'M019': 1.0, 'M005': 0.375, 'M048': 0.125, 'M012': 0.0234375, 'M015': 0.046875, 'M002': 0.09375, 'M040': 0.09375, 'M025': 0.375}, 'M270': {'M012': 0.5}, 'M271': {'M026': 0.5, 'M015': 1.625, 'M010': 0.125, 'M048': 0.5, 'M007': 0.75, 'M045': 0.375, 'M043': 0.375, 'M029': 0.0625, 'M003': 2.0}, 'M272': {'M041': 0.25, 'M033': 0.75, 'M032': 0.1875, 'M042': 1.5, 'M028': 1.0}, 'M273': {'M049': 0.75, 'M042': 3.375, 'M032': 3.375, 'M045': 3.375, 'M014': 1.125, 'M021': 0.75, 'M012': 3.0, 'M001': 0.75, 'M018': 2.0}, 'M274': {'M049': 1.5, 'M043': 1.5, 'M008': 3.0, 'M033': 0.5625, 'M032': 0.140625, 'M042': 1.125, 'M048': 0.1875, 'M029': 3.0, 'M015': 0.375, 'M028': 3.0, 'M016': 2.0, 'M023': 2.0}, 'M275': {'M007': 0.5, 'M015': 1.0, 'M005': 1.0, 'M026': 2.0, 'M011': 1.0}, 'M276': {'M041': 1.5, 'M026': 1.0, 'M034': 1.0, 'M029': 0.0625, 'M003': 0.25, 'M025': 0.375, 'M027': 2.0}, 'M277': {'M048': 1.5, 'M023': 2.0, 'M011': 2.0, 'M018': 1.0}, 'M278': {'M008': 1.5}, 'M279': {'M044': 0.75, 'M038': 0.25, 'M008': 0.5, 'M002': 1.5, 'M005': 0.375, 'M012': 0.5}, 'M280': {'M030': 2.75, 'M016': 2.0, 'M033': 12.0, 'M032': 3.0, 'M042': 24.0, 'M015': 4.0, 'M049': 1.0, 'M003': 2.0, 'M028': 0.25}, 'M281': {'M027': 0.5}, 'M282': {'M023': 2.0, 'M046': 2.0, 'M008': 1.5, 'M032': 4.0, 'M034': 0.5}, 'M283': {'M008': 1.0, 'M028': 0.5, 'M013': 1.5}, 'M284': {'M018': 1.0, 'M015': 2.0}, 'M285': {'M008': 1.0, 'M027': 1.0, 'M040': 2.0, 'M017': 2.0, 'M009': 2.0}, 'M286': {'M044': 1.0}, 'M287': {'M037': 0.5, 'M002': 1.5, 'M014': 0.25}, 'M288': {'M013': 2.0}, 'M289': {'M032': 0.25, 'M046': 0.5, 'M045': 0.25}, 'M290': {'M048': 1.5, 'M015': 0.25}, 'M291': {'M007': 1.0, 'M028': 1.5, 'M027': 2.0, 'M010': 0.375, 'M037': 0.375, 'M021': 0.375}, 'M292': {'M014': 0.25, 'M003': 1.0, 'M032': 0.25, 'M038': 0.25, 'M006': 0.5, 'M033': 1.0, 'M020': 1.5, 'M040': 1.5, 'M031': 0.25}, 'M293': {'M011': 0.25, 'M014': 0.375, 'M012': 0.125, 'M015': 0.25, 'M003': 0.0625}, 'M294': {'M031': 1.5, 'M036': 1.5, 'M029': 1.5, 'M009': 1.5}, 'M295': {'M045': 0.5}, 'M296': {'M020': 1.5}, 'M297': {'M042': 1.0, 'M017': 0.5, 'M041': 2.0, 'M020': 2.0, 'M029': 0.375, 'M031': 0.5}, 'M298': {'M018': 1.5, 'M047': 2.0, 'M044': 0.125}, 'M299': {'M021': 2.0, 'M009': 1.5, 'M005': 0.25, 'M023': 0.5625, 'M003': 0.0625, 'M032': 0.015625, 'M006': 0.0625, 'M050': 0.1875, 'M035': 0.125, 'M018': 0.5, 'M027': 2.25}, 'M300': {'M007': 0.25, 'M014': 0.25, 'M003': 0.5, 'M032': 0.125, 'M006': 1.5, 'M050': 1.5, 'M023': 0.5, 'M035': 1.0}}
SB = {'M001': 0.0037656, 'M002': 0.0031332, 'M003': 0.0025334, 'M004': 0.0032917, 'M005': 0.0034984, 'M006': 0.0019077, 'M007': 0.0039856, 'M008': 0.0021954, 'M009': 0.0025093, 'M010': 0.0034552, 'M011': 0.0035839, 'M012': 0.0019983, 'M013': 0.0044269, 'M014': 0.0034578, 'M015': 0.0046369, 'M016': 0.0040724, 'M017': 0.0019191, 'M018': 0.0046501, 'M019': 0.0037157, 'M020': 0.0046633, 'M021': 0.0045436, 'M022': 0.0033971, 'M023': 0.0035605, 'M024': 0.003465, 'M025': 0.0024128, 'M026': 0.0036611, 'M027': 0.0018946, 'M028': 0.0043751, 'M029': 0.0032141, 'M030': 0.0022079, 'M031': 0.004172, 'M032': 0.003698, 'M033': 0.0047969, 'M034': 0.0031035, 'M035': 0.0034259, 'M036': 0.0028644, 'M037': 0.0047758, 'M038': 0.0029459, 'M039': 0.0023919, 'M040': 0.0022917, 'M041': 0.0039428, 'M042': 0.0021006, 'M043': 0.0034136, 'M044': 0.0022565, 'M045': 0.0050169, 'M046': 0.0034746, 'M047': 0.0021738, 'M048': 0.0033448, 'M049': 0.0023354, 'M050': 0.0039158}
GROUPS_FALLBACK = [({'M151': 2.0, 'M153': 2.0, 'M178': 2.0}, 50, 100, 150), ({'M211': 2.0, 'M125': 1.5, 'M222': 1.5}, 50, 100, 150), ({'M160': 6.5, 'M074': 4.0, 'M107': 4.0}, 50, 100, 150), ({'M160': 4.5, 'M157': 3.0, 'M169': 3.0}, 50, 100, 150), ({'M163': 1.5, 'M183': 1.5, 'M157': 1.0}, 50, 100, 150), ({'M212': 2.0, 'M168': 1.5, 'M300': 1.5}, 50, 100, 150), ({'M134': 3.0, 'M160': 3.0, 'M224': 3.0}, 50, 100, 150), ({'M274': 3.0, 'M078': 2.0, 'M083': 2.0}, 50, 100, 150), ({'M160': 4.5, 'M204': 3.0, 'M146': 2.25}, 50, 100, 150), ({'M160': 6.5, 'M214': 3.75, 'M146': 3.0}, 50, 100, 150), ({'M277': 2.0, 'M205': 1.75, 'M111': 1.5}, 50, 100, 150), ({'M074': 6.5, 'M107': 6.5, 'M238': 6.5}, 50, 100, 150), ({'M161': 3.0, 'M233': 2.0, 'M288': 2.0}, 50, 100, 150), ({'M082': 1.5, 'M179': 1.5, 'M150': 1.12}, 50, 100, 150), ({'M214': 7.88, 'M105': 5.25, 'M113': 5.25}, 50, 100, 150), ({'M224': 3.38, 'M172': 3.0, 'M111': 2.25}, 50, 100, 150), ({'M200': 3.0, 'M129': 2.0, 'M195': 2.0}, 50, 100, 150), ({'M151': 4.0, 'M160': 4.0, 'M056': 2.0}, 50, 100, 150), ({'M263': 6.0, 'M190': 2.0, 'M211': 1.5}, 50, 100, 150), ({'M297': 2.0, 'M135': 1.5, 'M202': 1.5}, 50, 100, 150), ({'M245': 2.0, 'M299': 2.0, 'M128': 1.0}, 50, 100, 150), ({'M212': 4.0, 'M057': 2.0, 'M184': 2.0}, 50, 100, 150), ({'M160': 4.5, 'M146': 2.25, 'M178': 2.25}, 50, 100, 150), ({'M132': 2.0, 'M135': 2.0, 'M236': 1.5}, 50, 100, 150), ({'M160': 9.0, 'M146': 4.5, 'M237': 3.88}, 50, 100, 150), ({'M217': 4.0, 'M240': 3.0, 'M114': 2.0}, 50, 100, 150), ({'M160': 18.0, 'M146': 9.0, 'M178': 9.0}, 50, 100, 150), ({'M274': 3.0, 'M083': 2.0, 'M107': 1.5}, 50, 100, 150), ({'M274': 3.0, 'M083': 2.0, 'M107': 2.0}, 50, 100, 150), ({'M142': 3.0, 'M280': 2.75, 'M195': 2.0}, 50, 100, 150), ({'M239': 4.5, 'M102': 3.0, 'M143': 2.25}, 50, 100, 150), ({'M151': 5.25, 'M239': 4.22, 'M282': 4.0}, 50, 100, 150), ({'M151': 21.0, 'M239': 16.88, 'M280': 12.0}, 50, 100, 150), ({'M217': 12.0, 'M111': 7.5, 'M208': 6.0}, 50, 100, 150), ({'M250': 2.0, 'M084': 1.5, 'M237': 1.5}, 50, 100, 150), ({'M239': 6.0, 'M143': 3.0, 'M214': 3.0}, 50, 100, 150), ({'M069': 1.5, 'M247': 1.5, 'M257': 1.5}, 50, 100, 150), ({'M074': 8.0, 'M107': 8.0, 'M168': 8.0}, 50, 100, 150), ({'M088': 1.0, 'M215': 1.0, 'M245': 1.0}, 50, 100, 150), ({'M285': 2.0, 'M090': 1.5, 'M125': 1.5}, 50, 100, 150), ({'M160': 13.5, 'M146': 6.75, 'M170': 6.0}, 50, 100, 150), ({'M151': 43.0, 'M239': 33.75, 'M280': 24.0}, 50, 100, 150), ({'M173': 3.0, 'M233': 2.0, 'M164': 1.5}, 50, 100, 150), ({'M115': 3.0, 'M206': 3.0, 'M176': 2.0}, 50, 100, 150), ({'M150': 3.38, 'M273': 3.38, 'M123': 2.25}, 50, 100, 150), ({'M160': 8.0, 'M146': 4.0, 'M221': 3.0}, 50, 100, 150), ({'M100': 2.0, 'M257': 2.0, 'M298': 2.0}, 50, 100, 150), ({'M125': 2.0, 'M134': 2.0, 'M160': 2.0}, 50, 100, 150), ({'M209': 1.5, 'M274': 1.5, 'M280': 1.0}, 50, 100, 150), ({'M080': 1.5, 'M160': 1.5, 'M225': 1.5}, 50, 100, 150)]
CUST_PRIORS = {
    "WL2X": 0.556, "EL5P": 0.555, "HL4I": 0.542,
    "FI8G": 0.457, "MH8G": 0.458, "WC5L": 0.461,
}
HT = 60
NOTB_ARR = np.array([1e3, 3e3, 1e4, 3e4], dtype=float)


class Dealer:
    def __init__(
        self,
        # Fair & Alpha parameters
        kappa=0.58, fade_w=1.00, beta_f=0.65, beta_b=0.92,
        hurdle_bps=5.0, skew_bps=12.0,
        size_c=0.50, nmax_frac=0.50, cap_child=1, pos_frac=0.88, grp_frac=0.92,
        caps=(0.009, 0.002), gap=1.0, quiet=4.6, glide=8,
        ev_bp=10.0, ev_cap=60e3, learn_n=5000.0, tail_z=3.0,
        # Multi-Objective GLFT + Cartea-Jaimungal Quoting parameters
        vo=2.7, vn=0.001, order_share=0.22, order_base=1500.0,
        lead=1.22, hard_lead=True, adv_large=0.0008,
        save_w=0.60, toxic_w=55.0, wrong_w=45.0,
        # Risk & Breaches
        stop_breaches=8, fast=True,
    ):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.ready = False
        self.iv = None
        self.pv = None
        self.prev_lp = None
        self.t0 = 0.0
        self.tD = 0.0
        self.last_act = 0.0
        self.last_q = 0.0
        self.mu_hist = []
        self.hist = []
        self.acc = {}
        self.x_cache = dict(CUST_PRIORS)
        self.open_q = {}
        self.wins = [[] for _ in range(5)]
        self.nb = [500.0, 1700.0, 5500.0, 16000.0, 45000.0]
        self.best = [0.95] * 5
        self.rv = {}
        self.own = [0.0, 0.0]
        self.wo = 1.0
        self.wn = 1.0
        self.so = False
        self.sn = False
        self.lam = 1.0
        self.spent = 0.0
        self.stop_cust = False
        self.bid = {}
        self.offer_up = None
        self.offer_dn = None
        self.goff_up = None
        self.goff_dn = None
        self.inflight = {}

    def _setup(self, m):
        pr = m["products"]
        self.P = list(pr)
        self.ix = {p: i for i, p in enumerate(self.P)}
        n = self.n = len(self.P)

        def g(f, default=0.0):
            return np.array([float(pr[p].get(f) or default) for p in self.P])

        self.L = g("max_long", 50.0)
        self.IL = g("interval_max_long", 100.0)
        self.k = np.maximum(g("liquidity", 10000.0), 1.0)
        self.fee = g("fee_rate", 0.00025) * 1e4
        self.tick = np.maximum(g("tick_size", 0.01), 1e-6)
        self.hl = np.maximum(g("impact_half_life", 15.0), 0.5)
        self.mrk = g("max_risk", 150.0)
        self.il_96 = 0.96 * self.IL
        self.mrk_96 = 0.96 * self.mrk

        self.bi = np.array([i for i, p in enumerate(self.P) if p not in XF], dtype=int)
        self.fi = np.array([i for i, p in enumerate(self.P) if p in XF], dtype=int)
        ib = {self.P[i]: j for j, i in enumerate(self.bi)}
        self.W = np.zeros((len(self.fi), len(self.bi)))
        for r, i in enumerate(self.fi):
            for q, w in XF[self.P[i]].items():
                if q in ib:
                    self.W[r, ib[q]] = w
        self.sb = np.array([SB.get(self.P[i], 0.003) for i in self.bi])
        self.var_b = (self.sb * self.sb) * HT

        lo, hi = math.log(self.k.min()), math.log(self.k.max())
        self.capbp = self.caps[0] * (self.caps[1] / self.caps[0]) ** (
            (np.log(self.k) - lo) / max(hi - lo, 1e-9)
        ) * 1e4

        raw_grps = risk_groups(m) or []
        self.groups = []
        if raw_grps:
            for gr in raw_grps:
                mem = [(self.ix[p], float(w)) for p, w in gr["weights"].items() if p in self.ix]
                mr = float(gr.get("max_risk", 150.0))
                il = float(gr.get("interval_limit") or mr)
                sl = float(gr.get("limit") or mr)
                self.groups.append((mem, mr, il, sl))
        else:
            for wdict, sl, il, mr in GROUPS_FALLBACK:
                mem = [(self.ix[p], float(w)) for p, w in wdict.items() if p in self.ix]
                self.groups.append((mem, float(mr), float(il), float(sl)))

        ng = self.ng = len(self.groups)
        self.G_mat = np.zeros((ng, n), dtype=float)
        self.g_mr = np.zeros(ng, dtype=float)
        self.g_il = np.zeros(ng, dtype=float)
        self.g_sl = np.zeros(ng, dtype=float)
        self.pg = [[] for _ in range(n)]
        for gi, (mem, mr, il, sl) in enumerate(self.groups):
            self.g_mr[gi] = mr
            self.g_il[gi] = il
            self.g_sl[gi] = sl
            for i, w in mem:
                self.G_mat[gi, i] = w
                self.pg[i].append((gi, w))
        self.g_mr_94 = 0.94 * self.g_mr
        self.g_mr_96 = 0.96 * self.g_mr
        self.g_il_94 = 0.94 * self.g_il

        self.N = int((round_info(m) or {}).get("NUM_INTERVALS", 400))
        self.HI = HT // 10
        self.rho = self.fade_w * (1.0 - 0.5 ** (HT * 0.5 / self.hl))
        self.beta = np.where(np.isin(np.arange(n), self.bi), self.beta_b, self.beta_f)
        self.D = np.zeros(n)
        self.tD = time.monotonic()
        self.A = np.zeros(n)
        self.EX = np.zeros((n, len(self.bi)))
        self.offer_up = np.zeros(n, dtype=float)
        self.offer_dn = np.zeros(n, dtype=float)
        self.goff_up = np.zeros(ng, dtype=float)
        self.goff_dn = np.zeros(ng, dtype=float)
        self._eye_b = np.eye(len(self.bi))
        self.ready = True
        gc.freeze()

    def _refit(self, px):
        # O(N*50) factored covariance (no 300x300 matrix allocation!)
        px_b = px[self.bi]
        val = np.maximum(self.W @ px_b, 1e-6)
        S = self.S = self.W * px_b / val[:, None]
        G = S.T @ S + self._eye_b
        self.Mi = np.linalg.solve(G, self._eye_b)
        self.M = self.Mi @ S.T
        PO = np.zeros((self.n, len(self.bi)))
        PO[self.bi, np.arange(len(self.bi))] = 1.0
        PO[self.fi] = S
        self.EX = PO
        self.sd = np.maximum(np.sqrt((PO * PO) @ self.var_b), 1e-9)

    def _update(self, m):
        if not self.ready:
            self._setup(m)
        pv = m.get("price_version")
        iv = m.get("interval_id", 1)
        if pv == self.pv and iv == self.iv:
            return self.px

        px = np.array([float(m["prices"].get(p) or 100.0) for p in self.P], float)
        if pv != self.pv:
            self.pv = pv
            lp, t = np.log(np.maximum(px, 1e-6)), time.monotonic()
            self.D *= 0.5 ** (min(max(t - self.tD, 0.0), 6.0) / self.hl)
            self.tD = t
            if self.prev_lp is not None:
                d = lp - self.prev_lp
                if int((np.abs(d) > 1e-9).sum()) > 200:
                    dd = d
                    for _ in range(2):
                        dx = self.Mi @ (self.S.T @ dd[self.fi] + dd[self.bi])
                        fit = np.empty(self.n)
                        fit[self.bi], fit[self.fi] = dx, self.S @ dx
                        r = d - fit
                        dd = fit + np.clip(r, -4e-4, 4e-4)
                    d = np.where(np.abs(r) > 8e-4, r, 0.0)
                self.D = np.clip(self.D + d * 1e4, -self.capbp, self.capbp)
            self.prev_lp = lp

        if iv != self.iv:
            self.iv, self.t0 = iv, time.monotonic()
            self._refit(px)
            lf = np.log(np.maximum(px, 1e-6)) - self.D / 1e4
            if len(self.hist) >= self.HI:
                l0, rq = self.hist.pop(0)
                mv = lf - l0
                for c, i, sd in rq:
                    z = self.acc.setdefault(c, [0.0, 0.0])
                    z[0] += 1.0
                    z[1] += (mv[i] * sd > 0)
                # Refresh cached customer accuracies once per interval
                for c, z in self.acc.items():
                    x0 = CUST_PRIORS.get(c, 0.5)
                    self.x_cache[c] = (x0 * self.learn_n + z[1]) / (self.learn_n + z[0]) if self.learn_n > 0 else x0

            e, rq = np.zeros(self.n), []
            xc_get = self.x_cache.get
            ix_dict = self.ix
            for o in (m.get("active_orders") or ()):
                p_id = o["product_id"]
                i = ix_dict.get(p_id)
                if i is None:
                    continue
                c = o["customer_id"]
                sd = 1.0 if o["side"] == "BUY" else -1.0
                rq.append((c, i, sd))
                x = xc_get(c, 0.5)
                if abs(x - 0.5) > 0.015:
                    e[i] += (2.0 * x - 1.0) * 0.79788 * sd
            self.hist.append((lf, rq))
            # O(N*50) associative covariance propagation + tail clipping
            v_norm = e / self.sd
            mu_raw = (self.EX @ (self.var_b * (self.EX.T @ v_norm))) * 1e4
            mu_cap = self.tail_z * self.sd * 1e4
            self.mu_hist.insert(0, np.clip(mu_raw, -mu_cap, mu_cap))
            del self.mu_hist[self.HI:]
            self.bid, self.last_act = {}, 0.0

        tau = min(max((time.monotonic() - self.t0) / 5.0, 0.0), 1.0)
        drift = np.zeros(self.n)
        for lag, mu in enumerate(self.mu_hist):
            drift += mu * max(self.HI - lag - tau, 0.0) / self.HI

        pf = px * np.exp(-self.D / 1e4)
        g = np.log(np.maximum(pf[self.fi], 1e-6)) - np.log(np.maximum(self.W @ pf[self.bi], 1e-6))
        x = self.M @ g
        w = np.empty(self.n)
        w[self.bi], w[self.fi] = -x * 1e4, (g - self.S @ x) * 1e4
        self.A = self.kappa * drift - self.rho * self.D - self.beta * np.clip(w, -60.0, 60.0)
        self.px = px
        self.fair = pf
        return px

    def _pos_vec(self, pf):
        pos = np.zeros(self.n, dtype=float)
        ix_get = self.ix.get
        for p, q in pf.get("positions", {}).items():
            i = ix_get(p)
            if i is not None:
                pos[i] = float(q)
        return pos

    def on_market(self, m, pf, exchange=None):
        try:
            if not self.fast or m.get("closing") or m.get("interval_id") == self.iv:
                return None
            tr = self._hedge(m, pf, True)
            self.offer_up.fill(0.0)
            self.offer_dn.fill(0.0)
            self.goff_up.fill(0.0)
            self.goff_dn.fill(0.0)
            return trades_action(tr) if tr else None
        except Exception:
            return None

    def on_ack(self, a):
        try:
            if "executions" in a or a.get("status") == "rejected":
                self.inflight = {}
        except Exception:
            pass

    def hedge(self, m, pf):
        try:
            self.inflight = {}
            return self._hedge(m, pf, False)
        except Exception:
            return []

    def _hedge(self, m, pf, is_early=False):
        px = self._update(m)
        pos = self._pos_vec(pf)
        left = self.N - m.get("interval_id", 1)
        if m.get("closing") or left <= 0:
            return self._close(pos)

        now = time.monotonic()
        if not is_early and (now - self.last_act < self.gap or now - self.t0 > self.quiet):
            return []

        f = min(1.0, max(0.0, left - 1) / self.glide)
        cap = np.floor(np.maximum(self.L + f * (self.pos_frac * self.IL - self.L), 0.0) if f < 1 else self.pos_frac * self.IL)
        bc = breach_count(pf)
        gfrac = self.grp_frac * (1.0 if bc < 5 else 0.75 if bc < 8 else 0.50)

        if is_early:
            up = pos + self.offer_up
            dn = pos - self.offer_dn
            for i, q in self.inflight.items():
                if q > 0:
                    up[i] += q
                else:
                    dn[i] += q
            mid_pos = 0.5 * (up + dn)
        else:
            up = dn = mid_pos = pos

        al = self.A - self.skew_bps * mid_pos / np.maximum(self.L, 1.0)
        for v in (price_events(m) or ()):
            i0 = self.ix.get(v.get("product_id"))
            if i0 is not None and v.get("first_interval", 0) - 1 <= m.get("interval_id", 1) <= v.get("last_interval", 0):
                pos_b = np.searchsorted(self.bi, i0)
                if pos_b < len(self.bi) and self.bi[pos_b] == i0:
                    x = float((pos * px) @ self.EX[:, pos_b])
                    al = al - self.EX[:, pos_b] * max(-1.0, min(1.0, x / self.ev_cap)) * self.ev_bp * float(v.get("mean_abs_pct") or 1.0)

        e = np.abs(al) - self.fee - self.hurdle_bps
        s = np.sign(al)
        room = cap - np.where(s > 0, up, -dn)
        if not is_early:
            room = np.minimum(room, self.mrk_96 - np.where(s > 0, pos + self.offer_up, self.offer_dn - pos))

        q = np.floor(np.minimum(self.size_c * self.k * np.maximum(0.0, e) / 1e4, np.maximum(1.0, self.nmax_frac * self.IL)))
        q = np.minimum(q, np.floor(np.maximum(0.0, room)))
        over = (np.abs(pos) - cap) * (not is_early)
        cand = np.flatnonzero(q >= 1)
        cand = cand[np.argsort(-e[cand])]

        # Single BLAS dgemv for all 50 group positions
        gv = self.G_mat @ pos
        if is_early:
            gx_up = self.goff_up.copy()
            gx_dn = self.goff_dn.copy()
            for i, qq in self.inflight.items():
                for gi, w in self.pg[i]:
                    d = w * qq
                    if d > 0:
                        gx_up[gi] += d
                    else:
                        gx_dn[gi] += d
        glim = gfrac * np.minimum(self.g_mr, self.g_sl + f * (self.g_il - self.g_sl))
        out = []
        pg = self.pg
        P_names = self.P
        goff_up, goff_dn, g_mr_96 = self.goff_up, self.goff_dn, self.g_mr_96

        def add(i, sd, qty, lim):
            for gi, w in pg[i]:
                d = w * sd
                if is_early:
                    r = glim[gi] - (1.0 if d > 0 else -1.0) * (gv[gi] + (gx_up[gi] if d > 0 else gx_dn[gi]))
                else:
                    r = glim[gi] - (1.0 if d > 0 else -1.0) * gv[gi]
                    r = min(r, g_mr_96[gi] - (goff_up[gi] if d > 0 else goff_dn[gi]) - (1.0 if d > 0 else -1.0) * gv[gi])
                aw = abs(w)
                if aw * qty > r:
                    qty = math.floor(max(0.0, r) / aw)
            if qty < 1:
                return 0
            for gi, w in pg[i]:
                gv[gi] += w * sd * qty
            out.append((P_names[i], "BUY" if sd > 0 else "SELL", float(qty), lim))
            return qty

        for i in np.flatnonzero(over >= 1):
            sd = -1.0 if pos[i] > 0 else 1.0
            add(int(i), sd, float(math.floor(over[i])), float(px[i] * math.exp(sd * 30e-4)))

        if not is_early:
            for gi in np.flatnonzero(np.abs(gv) > glim + 1e-9):
                mem = self.groups[gi][0]
                for i, w in sorted(mem, key=lambda z: -abs(z[1] * pos[z[0]])):
                    if w * pos[i] * gv[gi] > 0 and abs(gv[gi]) > glim[gi]:
                        qty = min(abs(pos[i]), math.ceil((abs(gv[gi]) - glim[gi]) / abs(w)))
                        sd = -1.0 if pos[i] > 0 else 1.0
                        for g2, w2 in pg[i]:
                            gv[g2] += w2 * sd * qty
                        out.append((P_names[i], "BUY" if sd > 0 else "SELL", float(qty), float(px[i] * math.exp(sd * 30e-4))))

        for i in cand:
            i = int(i)
            if over[i] >= 1:
                continue
            sd, qty = float(s[i]), float(q[i])
            lim = float(px[i] * math.exp(sd * (abs(al[i]) - self.fee[i] - 0.5 * self.hurdle_bps) / 1e4))
            got = add(i, sd, qty, lim)
            for _ in range(self.cap_child):
                if got and room[i] - got >= 1:
                    extra = add(i, sd, float(min(qty, math.floor(room[i] - got))), lim)
                    got += extra
            if len(out) > 420:
                break

        out = out[:480]
        if out:
            self.last_act = now
            self.inflight = {}
            ix_dict = self.ix
            for p, sd, q_tr, _ in out:
                idx_p = ix_dict[p]
                self.inflight[idx_p] = self.inflight.get(idx_p, 0.0) + (q_tr if sd == "BUY" else -q_tr)
        return out

    def _close(self, pos):
        pos, out = pos.copy(), []
        P_names = self.P
        def cut(i, q):
            q = float(min(math.ceil(q - 1e-9), abs(pos[i])))
            if q >= 1:
                out.append((P_names[i], "SELL" if pos[i] > 0 else "BUY", q))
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

    def _plan_bids(self):
        for b in range(5):
            if self.hard_lead and (self.sn if b >= 2 else self.so):
                self.best[b] = None
                continue
            w = self.wins[b]
            if len(w) < 25:
                self.best[b] = 0.95
                continue
            x = np.sort(np.array(w[-500:]))
            g = np.quantile(x, np.arange(0.05, 0.96, 0.05)) + 0.02
            V = self.vo + self.vn * self.nb[b]
            lam = self.lam * (self.wo * self.vo + self.wn * self.vn * self.nb[b]) / V
            ad = self.adv_large * self.nb[b] / V if b >= 2 else 0.0
            v = (np.searchsorted(x, g) / len(x)) * (lam - g - ad)
            j = int(np.argmax(v))
            self.best[b] = float(g[j]) if v[j] > 0 else None

    def quote(self, orders, m, pf):
        try:
            self._update(m)
            bc = breach_count(pf)
            if m.get("closing") or bc >= self.stop_breaches:
                self.offer_up.fill(0.0)
                self.offer_dn.fill(0.0)
                self.goff_up.fill(0.0)
                self.goff_dn.fill(0.0)
                return {o["order_id"]: None for o in orders}
            now = time.monotonic()
            if self.bid and now - self.last_q < 0.35:
                return {}
            self.last_q = now

            pnl = float(pf.get("pnl", 0.0) or 0.0)
            if not self.bid:
                allowed = self.order_base + self.order_share * max(pnl + self.spent, 0.0)
                self.lam = max(0.25, min(2.2, self.lam * (0.94 if self.spent > allowed else 1.04)))
                self.stop_cust = self.spent > 1.2 * allowed + 1500.0
                if m.get("interval_id", 1) > 20 and self.rv:
                    lo, ln = max(z[0] for z in self.rv.values()), max(z[1] for z in self.rv.values())
                    self.so = self.own[0] > self.lead * lo
                    self.sn = self.own[1] > self.lead * ln
                    self.wo = max(0.05, min(1.0, self.wo * (0.90 if self.so else 1.15)))
                    self.wn = max(0.05, min(1.0, self.wn * (0.90 if self.sn else 1.15)))
                self._plan_bids()

            pos = self._pos_vec(pf)
            gv = self.G_mat @ pos
            offer_up = self.offer_up
            offer_dn = self.offer_dn
            goff_up = self.goff_up
            goff_dn = self.goff_dn
            offer_up.fill(0.0)
            offer_dn.fill(0.0)
            goff_up.fill(0.0)
            goff_dn.fill(0.0)

            left = self.N - m.get("interval_id", 1)
            lim = self.L if left <= 2 else self.il_96
            g_lim_check = self.g_il_94 if left > 2 else self.g_sl
            g_mr_94 = self.g_mr_94

            out = {}
            best = self.best
            if self.stop_cust:
                return {o["order_id"]: None for o in orders}

            # Local bindings for maximum Python inner-loop speed (FCFS edge!)
            ix_get = self.ix.get
            xc_get = self.x_cache.get
            fair = self.fair
            fee = self.fee
            k_arr = self.k
            tick_arr = self.tick
            pg = self.pg
            vo, vn = self.vo, self.vn
            save_w, toxic_w, wrong_w = self.save_w, self.toxic_w, self.wrong_w
            open_q = self.open_q
            bid = self.bid
            m_ceil = math.ceil
            m_floor = math.floor
            stop_c = self.stop_cust

            for o in orders:
                oid = o["order_id"]
                i = ix_get(o["product_id"])
                if i is None:
                    out[oid] = None
                    continue
                q = float(o["quantity"])
                s = -1.0 if o["side"] == "BUY" else 1.0
                fi = float(fair[i])
                N = q * fi
                b = 0 if N < 1e3 else 1 if N < 3e3 else 2 if N < 1e4 else 3 if N < 3e4 else 4
                V = vo + vn * N
                bb = best[b]
                open_q[oid] = (i, s, q, b, fi, V, bb)
                if bb is None:
                    out[oid] = None
                    continue

                p0 = pos[i]
                used = offer_up[i] if s > 0 else offer_dn[i]
                new_abs = abs(p0 + s * (used + q))
                if not (new_abs <= lim[i] or (s * p0 < 0 and new_abs < abs(p0))):
                    out[oid] = None
                    continue

                ok = True
                for gi, w in pg[i]:
                    d = w * s * q
                    g_u = goff_up[gi] if d > 0 else goff_dn[gi]
                    g_base = gv[gi] + d
                    if abs(g_base + g_u) > g_mr_94[gi] or abs(g_base + 0.5 * g_u) > g_lim_check[gi]:
                        ok = False
                        break
                if not ok:
                    out[oid] = None
                    continue

                # Net-Value Asymmetric Quoting:
                # Charge toxic flow (edge_c > 0.02), small credit on unwinds/wrong-way without inflating self.spent!
                is_unwind = (s * p0 < 0)
                save_bps = save_w * (fee[i] + 0.5 * q / k_arr[i] * 1e4) if is_unwind else 0.0
                edge_c = 2.0 * xc_get(o["customer_id"], 0.5) - 1.0
                if edge_c > 0.02:
                    tox_bps = -toxic_w * edge_c
                elif edge_c < -0.02:
                    tox_bps = wrong_w * (-edge_c)
                else:
                    tox_bps = 0.0

                adj = max(-0.50 * V, min(0.65 * V, (save_bps + tox_bps) / 1e4 * N))
                sub = bb * V + adj
                if sub <= 0.0:
                    out[oid] = None
                    continue

                bid[oid] = sub
                if s > 0:
                    offer_up[i] = used + q
                else:
                    offer_dn[i] = used + q
                for gi, w in pg[i]:
                    d = w * s * q
                    if d > 0:
                        goff_up[gi] += d
                    else:
                        goff_dn[gi] -= d

                p = fi + s * sub / q
                t = tick_arr[i]
                p = m_ceil(p / t - 1e-9) * t if s < 0 else m_floor(p / t + 1e-9) * t
                out[oid] = round(p, 4) if p > 0 else None

            bid.setdefault("", 0.0)
            return out
        except Exception:
            return {o["order_id"]: None for o in orders}

    def on_customer_result(self, r):
        try:
            o = self.open_q.pop(r.get("order_id"), None)
            if r.get("status") != "filled" or r.get("price") is None or o is None:
                return
            i, s, q, b, ref, V, bb = o
            sub = s * (float(r["price"]) - ref) * q
            N = q * ref
            z = self.own if r.get("traded") else self.rv.setdefault(r.get("winner"), [0.0, 0.0])
            z[0] += 1.0
            z[1] += N
            self.nb[b] += 0.01 * (N - self.nb[b])
            if r.get("traded"):
                # Net-Value Budget Accounting: only charge base bid cost (not self-funding unwind/wrong-way credit)
                base_cost = min(sub, bb * V) if bb is not None else sub
                self.spent += base_cost + (self.adv_large * N if b >= 2 else 0.0)
            self.wins[b].append((0.9 if r.get("traded") else 1.0) * sub / V)
            if len(self.wins[b]) > 1500:
                del self.wins[b][:700]
        except Exception:
            pass


_BASE_DEALER = Dealer

class Dealer(_BASE_DEALER):
    """
    Final Orthogonal Hybrid Champion (bot_hybrid_v3):
    - FCFS Speed: <1.7 ms quote() via O(N*50) factored covariance, BLAS G_mat @ pos, zero-hash arrays.
    - Orthogonal Alpha: Online adapt_kappa + fade_guard + tail_z=3.0 + smart_gtrim.
    - Multi-Objective Customer Side: Net-Value Budget + Asymmetric lead_ord=1.25 / lead_not=1.60.
    """
    def __init__(self, **kw):
        self.lead_ord = float(kw.pop("lead_ord", 1.25))
        self.lead_not = float(kw.pop("lead_not", 1.60))
        self._base_kappa = float(kw.get("kappa", 0.56))
        self._fade_scale = 1.0
        defaults = dict(
            kappa=0.56, fade_w=1.00, beta_f=0.64, beta_b=0.90,
            hurdle_bps=5.2, skew_bps=12.0, size_c=0.50, cap_child=1,
            order_share=0.24, order_base=1550.0, lead=1.25, hard_lead=True,
            adv_large=0.0005, save_w=0.70, toxic_w=55.0, wrong_w=60.0,
        )
        defaults.update(kw)
        super().__init__(**defaults)

    def _update(self, m):
        prev_iv = self.iv
        px = super()._update(m)
        iv = m.get("interval_id", 1)
        if iv != prev_iv:
            # 1. Online adapt_kappa from realized 6-interval customer moves
            if self.acc:
                tot_n = sum(z[0] for z in self.acc.values())
                if tot_n > 60:
                    num, den = 0.0, 0.0
                    for c, x0 in CUST_PRIORS.items():
                        z = self.acc.get(c)
                        if z and z[0] > 0:
                            a0 = 2.0 * x0 - 1.0
                            al = 2.0 * z[1] / z[0] - 1.0
                            num += z[0] * a0 * al
                            den += z[0] * a0 * a0
                    prior_w = 200.0
                    k_est = (num + prior_w * 0.04) / (den + prior_w * 0.04)
                    self.kappa = self._base_kappa * max(0.55, min(1.35, k_est))

            # 2. Fade guard: attenuate impact fade during high-residual clock/jump regimes
            pf = self.fair
            g = np.log(np.maximum(pf[self.fi], 1e-6)) - np.log(np.maximum(self.W @ pf[self.bi], 1e-6))
            rms_bps = float(np.sqrt(np.mean(g * g))) * 1e4
            self._fade_scale = max(0.45, min(1.0, 14.0 / max(rms_bps, 14.0)))
            self.rho = (self.fade_w * self._fade_scale) * (1.0 - 0.5 ** (HT * 0.5 / self.hl))
        return px

    def quote(self, orders, m, pf):
        if not self.bid and m.get("interval_id", 1) > 20 and self.rv:
            lo = max(z[0] for z in self.rv.values())
            ln = max(z[1] for z in self.rv.values())
            self.so = self.own[0] > self.lead_ord * lo
            self.sn = self.own[1] > self.lead_not * ln
        return super().quote(orders, m, pf)
