"""Round 5 standalone hybrid dealer. Training: original R5 intervals 1-200 only.
R4 inspiration: v4_ABN flow, JS/negi inventory quoting, bot2 rival-aware margin,
negiStatArb formula value. R4 customer names and product rules intentionally excluded.
No file/network access, no torch, no external training at runtime.
Customer signal is uncertain and capped, not assumed to be true informedness.
"""
import math
from collections import defaultdict
from rfq.sdk import round_quote,round_lot
CUSTOMER_BPS={'BL2Y': 1.0217, 'EK6B': -0.0133, 'JH4X': -0.0692, 'LR8E': 0.0709, 'MW1V': -0.137, 'PG1H': 0.5304, 'QS3Z': 0.4064, 'TC8R': 0.9632, 'UD5M': 0.7184, 'VN9G': -0.9032, 'XF7A': -0.2222, 'YK3S': -1.0789}
# (dependency, weight), expected constant, random settlement half-width
RULES={'P051': ((('P007', 1.0), ('P020', -0.5)), 312.66, 0.0), 'P052': ((('P013', 0.5), ('P049', 1.5), ('P051', 0.5)), 16.75, 0.0), 'P053': ((('P005', 1.5), ('P011', 1.5), ('P033', 2.0), ('P051', 1.5)), 0.0, 0.0), 'P054': ((('P004', 0.25), ('P022', 1.0), ('P030', 0.5), ('P052', 1.5)), 0.0, 0.0), 'P055': ((('P014', 1.5), ('P024', 2.0), ('P044', 0.25), ('P053', 0.5)), 0.0, 0.0), 'P056': ((('P031', 2.0), ('P041', 0.5), ('P051', 1.5)), 0.0, 10.0), 'P057': ((('P012', 1.5), ('P017', 0.25), ('P039', 1.0), ('P053', 1.5), ('P055', 1.5)), 0.0, 0.0), 'P058': ((('P053', 0.5), ('P054', 1.0)), 14.43, 0.0), 'P059': ((('P029', 0.5), ('P058', 1.5)), 32.08, 0.0), 'P060': ((('P006', 0.5), ('P009', 2.0), ('P056', 0.25), ('P058', 0.25)), 0.0, 0.0), 'P061': ((('P034', 1.0), ('P037', 1.0), ('P044', 0.25), ('P055', 0.5), ('P057', 1.0)), 0.0, 0.0), 'P062': ((('P037', 1.0), ('P051', -1.0)), 1319.9, 0.0), 'P063': ((('P010', 0.5), ('P049', 0.5), ('P050', 2.0), ('P055', 0.5), ('P059', 1.5)), 0.0, 0.0), 'P064': ((('P038', 2.0),), 0.0, 5.0), 'P065': ((('P051', 0.25), ('P059', 0.25)), 0.0, 0.0), 'P066': ((('P031', 0.25), ('P033', 1.0), ('P040', 2.0)), 5.0, 5.0), 'P067': ((('P034', 1.0), ('P060', -0.25)), 946.75, 0.0), 'P068': ((('P022', 0.25), ('P060', 2.0), ('P066', 0.25)), 0.0, 0.0), 'P069': ((('P002', 1.0), ('P055', 1.5)), 0.0, 0.0), 'P070': ((('P007', 2.0), ('P014', 0.5), ('P060', 1.5), ('P065', 0.5)), 0.0, 0.0), 'P071': ((('P012', 0.5), ('P047', 2.0)), 0.0, 0.0), 'P072': ((('P001', 1.5), ('P006', 0.25), ('P066', 0.25)), 0.0, 0.0), 'P073': ((('P001', 3.0),), 0.0, 0.0), 'P074': ((('P022', 1.0), ('P050', 1.0), ('P059', 0.5)), 33.07, 0.0), 'P075': ((('P066', 2.0), ('P067', 0.25), ('P072', 0.5), ('P074', 2.0)), 0.0, 0.0), 'P076': ((('P002', 1.0), ('P007', 2.0), ('P026', 0.25), ('P033', 0.25), ('P054', 1.0)), 5.0, 5.0), 'P077': ((('P032', 0.25), ('P062', 0.25)), 19.75, 0.0), 'P078': ((('P071', 1.5),), 0.0, 0.0), 'P079': ((('P014', 2.0),), 0.0, 0.0), 'P080': ((('P014', 2.0), ('P028', 2.0), ('P044', 2.0)), 0.0, 0.0), 'P081': ((('P015', -0.25), ('P080', 1.0)), 7.94, 0.0), 'P082': ((('P002', 1.0), ('P010', 0.25), ('P045', 1.0)), 0.0, 10.0), 'P083': ((('P013', 0.25), ('P016', 1.5), ('P020', 0.5), ('P022', 2.0), ('P053', 0.25)), 0.0, 0.0), 'P084': ((('P015', 1.0), ('P052', 1.5), ('P081', 0.25)), 9.99, 0.0), 'P085': ((('P003', 3.0),), 0.0, 0.0), 'P086': ((('P002', 1.0), ('P049', 0.25), ('P063', 0.25)), 0.0, 0.0), 'P087': ((('P011', 0.5), ('P018', 1.5), ('P044', 1.0), ('P064', 0.5)), 58.84, 31.5), 'P088': ((('P034', 0.25), ('P047', 0.5), ('P064', 1.5)), 0.0, 0.0), 'P089': ((('P005', 0.5), ('P009', 2.0), ('P077', 1.5)), 45.26, 10.0), 'P090': ((('P046', 2.0), ('P051', 1.0), ('P056', 2.0), ('P073', 1.0)), 15.3, 0.0), 'P091': ((('P001', 1.5), ('P017', 1.5), ('P025', 1.0), ('P034', 1.5), ('P053', 1.0)), 23.84, 0.0), 'P092': ((('P045', 1.0), ('P050', 1.5)), 0.0, 0.0), 'P093': ((('P012', 1.5), ('P015', 1.5), ('P039', 1.5), ('P042', 0.5)), 10.89, 0.0), 'P094': ((('P021', 3.0),), 0.0, 0.0), 'P095': ((('P084', 1.0), ('P093', 0.25), ('P094', 1.0)), 36.82, 0.0), 'P096': ((('P016', 1.5), ('P021', 2.0), ('P031', 0.5), ('P053', 1.0), ('P068', 2.0)), 0.0, 0.0), 'P097': ((('P014', 1.5), ('P046', 1.0), ('P062', 0.5), ('P091', 1.5)), 0.0, 0.0), 'P098': ((('P041', 1.0), ('P078', -0.25)), 680.03, 0.0), 'P099': ((('P052', 1.0), ('P067', 1.0)), 0.0, 0.0), 'P100': ((('P011', 3.0),), 0.0, 0.0), 'P101': ((('P008', 0.5),), 0.0, 0.0), 'P102': ((('P014', 0.25), ('P021', 1.5), ('P066', 2.0)), 18.16, 0.0), 'P103': ((('P020', -0.25), ('P096', 1.0)), 10.44, 0.0), 'P104': ((('P005', 0.25), ('P013', 0.5), ('P031', 1.5), ('P057', 1.5), ('P066', 2.0)), 27.39, 0.0), 'P105': ((('P030', 0.25), ('P041', 0.25), ('P081', 1.5)), 0.0, 5.0), 'P106': ((('P011', 0.5), ('P012', 1.5)), 0.0, 0.0), 'P107': ((('P002', 2.0), ('P075', 1.0), ('P096', 1.5), ('P105', 2.0)), 0.0, 0.0), 'P108': ((('P023', 0.25), ('P030', 1.0), ('P039', 2.0)), 0.0, 0.0), 'P109': ((('P021', 2.0),), 0.0, 0.0), 'P110': ((('P003', 2.0), ('P086', 2.0), ('P106', 1.0), ('P107', 1.5)), 13.88, 0.0), 'P111': ((('P011', 0.5), ('P012', 1.5), ('P063', 2.0), ('P078', 1.0)), 0.0, 0.0), 'P112': ((('P082', -0.5), ('P103', 1.0)), 13.23, 0.0), 'P113': ((('P045', 1.0), ('P084', 1.5)), 0.0, 0.0), 'P114': ((('P030', 1.0), ('P093', 1.0)), 0.0, 5.0), 'P115': ((('P004', 0.25), ('P018', 0.25), ('P022', 1.0), ('P088', 0.25)), 0.0, 0.0), 'P116': ((('P023', 1.5), ('P103', 2.0)), 10.0, 10.0), 'P117': ((('P014', 1.0), ('P021', -0.5)), 138.49, 0.0), 'P118': ((('P020', 0.5), ('P033', 0.5), ('P037', 1.0)), 0.0, 0.0), 'P119': ((('P005', 0.25), ('P037', 1.5), ('P063', 0.25)), 46.6, 0.0), 'P120': ((('P078', 3.0),), 0.0, 105.0), 'P121': ((('P068', 2.0), ('P097', 2.0), ('P107', 0.5)), 0.0, 0.0), 'P122': ((('P037', 1.0), ('P106', -0.5)), 582.24, 29.0), 'P123': ((('P031', 0.25), ('P039', 0.5), ('P041', 0.5), ('P043', 2.0), ('P046', 1.0)), 0.0, 0.0), 'P124': ((('P022', 1.0), ('P040', 1.5), ('P042', 2.0), ('P046', 0.5), ('P061', 0.25)), 0.0, 0.0), 'P125': ((('P015', 1.5), ('P094', 0.25), ('P096', 2.0), ('P100', 0.25)), 0.0, 0.0), 'P126': ((('P025', 0.5),), 10.0, 10.0), 'P127': ((('P045', -0.5), ('P068', 1.0)), 12.97, 10.0), 'P128': ((('P068', 1.0), ('P098', -0.25)), 100.93, 0.0), 'P129': ((('P054', 2.0),), 0.0, 0.0), 'P130': ((('P003', 1.0), ('P030', -1.0)), 476.84, 0.0), 'P131': ((('P002', 2.0), ('P008', 2.0), ('P030', 2.0), ('P064', 0.5), ('P121', 1.5)), 0.0, 0.0), 'P132': ((('P002', 1.0), ('P042', -1.0)), 214.68, 0.0), 'P133': ((('P005', 0.25), ('P033', 1.5), ('P036', 0.25), ('P061', 2.0), ('P110', 1.5)), 0.0, 0.0), 'P134': ((('P034', 0.5),), 0.0, 0.0), 'P135': ((('P046', 2.0),), 0.0, 0.0), 'P136': ((('P111', 2.0),), 0.5, 1099.5), 'P137': ((('P031', -0.5), ('P132', 1.0)), 301.03, 23.5), 'P138': ((('P036', 0.5),), 0.0, 0.0), 'P139': ((('P041', 0.5),), 0.0, 0.0), 'P140': ((('P003', 0.5), ('P007', 1.0), ('P042', 0.5), ('P102', 1.5), ('P127', 1.5)), 281.1, 258.5), 'P141': ((('P025', 1.0), ('P095', -0.25)), 1474.85, 0.0), 'P142': ((('P037', 0.25), ('P111', 2.0)), 0.0, 0.0), 'P143': ((('P008', 1.0), ('P036', -0.5)), 219.01, 0.0), 'P144': ((('P034', -1.0), ('P134', 1.0)), 496.58, 0.0), 'P145': ((('P050', -0.25), ('P092', 1.0)), 91.43, 0.0), 'P146': ((('P006', 2.0), ('P026', 0.5), ('P088', 1.0), ('P128', 0.5)), 23.37, 0.0), 'P147': ((('P016', 1.0), ('P027', 2.0), ('P057', 0.5), ('P121', 0.5)), 0.0, 0.0), 'P148': ((('P029', 1.0), ('P119', 2.0)), 0.0, 5.0), 'P149': ((('P063', 2.0),), 0.0, 0.0), 'P150': ((('P034', 1.5),), 0.0, 0.0), 'P151': ((('P036', 0.5), ('P044', 2.0), ('P088', 2.0), ('P114', 1.5), ('P136', 1.5)), 0.0, 0.0), 'P152': ((('P038', 1.5), ('P044', 1.0), ('P046', 1.5)), 0.0, 0.0), 'P153': ((('P019', 0.5),), 0.0, 0.0), 'P154': ((('P039', 0.25), ('P052', 1.0), ('P074', 1.5), ('P151', 1.5)), 8.7, 2783.0), 'P155': ((('P045', 3.0),), 0.0, 10.0), 'P156': ((('P005', 1.5), ('P007', 1.5)), 29.62, 0.0), 'P157': ((('P033', -0.5), ('P120', 1.0)), 9.0, 0.0), 'P158': ((('P002', 0.5), ('P013', 0.25)), 14.65, 0.0), 'P159': ((('P038', 1.5), ('P045', 1.0), ('P114', 1.5)), 0.0, 0.0), 'P160': ((('P006', 1.5), ('P021', 0.5), ('P031', 0.25), ('P073', 1.0), ('P080', 1.0)), 34.25, 0.0), 'P161': ((('P043', -0.5), ('P079', 1.0)), 28.88, 10.0), 'P162': ((('P055', 0.25), ('P078', 0.25), ('P102', 0.25), ('P139', 0.5)), 0.0, 0.0), 'P163': ((('P023', 1.0), ('P036', 1.0), ('P042', 2.0), ('P076', 1.5), ('P105', 1.0)), 0.0, 0.0), 'P164': ((('P130', 1.5),), 0.0, 0.0), 'P165': ((('P047', 1.0), ('P110', 1.5), ('P133', 1.5)), 0.0, 0.0), 'P166': ((('P008', 0.25), ('P019', 2.0), ('P046', 1.0), ('P125', 0.5)), 0.0, 0.0), 'P167': ((('P012', 1.0), ('P013', 2.0), ('P140', 1.5)), 0.0, 5.0), 'P168': ((('P006', 0.5),), 0.0, 0.0), 'P169': ((('P007', 0.25), ('P017', 0.25), ('P035', 1.0), ('P038', 1.0), ('P048', 1.0)), 0.0, 0.0), 'P170': ((('P010', 1.0), ('P028', 0.5), ('P048', 1.5)), 0.0, 0.0), 'P171': ((('P024', 0.25), ('P129', 0.25), ('P159', 0.5)), 0.5, 54.5), 'P172': ((('P004', 1.0), ('P007', 0.25), ('P014', 0.5), ('P033', 0.5), ('P060', 1.5)), 0.0, 0.0), 'P173': ((('P017', 1.0), ('P042', 0.5)), 0.0, 0.0), 'P174': ((('P010', 2.0),), 0.0, 0.0), 'P175': ((('P060', 2.0),), 0.0, 0.0), 'P176': ((('P013', 0.5), ('P024', 1.5), ('P026', 2.0), ('P147', 0.25), ('P167', 1.5)), 0.0, 0.0), 'P177': ((('P137', 2.0),), 0.0, 0.0), 'P178': ((('P006', 1.0), ('P081', 1.5), ('P145', 1.5)), 0.0, 0.0), 'P179': ((('P008', 1.0), ('P018', 0.25), ('P036', 0.5), ('P038', 0.25), ('P057', 2.0)), 49.47, 0.0), 'P180': ((('P001', 0.5), ('P008', 1.5), ('P009', 0.25), ('P014', 0.25), ('P047', 0.25)), 0.0, 0.0), 'P181': ((('P076', 0.5),), 0.0, 0.0), 'P182': ((('P004', -1.0), ('P031', 1.0)), 609.71, 0.0), 'P183': ((('P003', 3.0),), 0.0, 0.0), 'P184': ((('P113', 0.5), ('P139', 0.25)), 0.0, 0.0), 'P185': ((('P027', 0.5),), 5.0, 5.0), 'P186': ((('P170', 3.0),), 0.0, 0.0), 'P187': ((('P008', 1.5), ('P028', 2.0), ('P038', 2.0), ('P039', 1.0), ('P142', 0.25)), 0.0, 10.0), 'P188': ((('P038', 0.5), ('P158', 0.25)), 13.26, 5.0), 'P189': ((('P017', 1.0), ('P021', 1.0), ('P023', 1.5), ('P150', 0.25)), 0.0, 0.0), 'P190': ((('P001', 0.5), ('P024', 1.0)), 0.0, 0.0), 'P191': ((('P023', 2.0),), 0.0, 0.0), 'P192': ((('P110', 2.0), ('P176', 0.25)), 10.0, 10.0), 'P193': ((('P012', 0.25), ('P014', 0.5), ('P015', 1.0), ('P021', 1.5), ('P048', 1.5)), 33.69, 0.0), 'P194': ((('P016', 1.0), ('P048', 0.5)), 0.0, 0.0), 'P195': ((('P052', 3.0),), 0.0, 0.0), 'P196': ((('P030', 3.0),), 0.0, 0.0), 'P197': ((('P074', 0.5),), 0.0, 0.0), 'P198': ((('P042', 0.5),), 0.0, 0.0), 'P199': ((('P005', 2.0), ('P033', 0.25)), 0.0, 0.0), 'P200': ((('P005', 0.5), ('P013', 0.5), ('P028', 0.25), ('P039', 2.0), ('P046', 1.5)), 44.78, 0.0), 'P201': ((('P167', 1.5),), 0.0, 0.0), 'P202': ((('P020', 1.0), ('P030', 0.5), ('P069', 2.0)), 0.0, 5.0), 'P203': ((('P025', -0.5), ('P102', 1.0)), 14.8, 0.0), 'P204': ((('P007', 0.5), ('P037', 0.25)), 30.39, 0.0), 'P205': ((('P042', 1.5),), 0.0, 0.0), 'P206': ((('P046', 1.0), ('P130', -1.0)), 1708.74, 0.0), 'P207': ((('P041', 1.5),), 5.0, 5.0), 'P208': ((('P003', 1.0), ('P095', 1.0), ('P135', 1.0), ('P152', 1.0)), 11.95, 0.0), 'P209': ((('P099', 2.0),), 0.0, 0.0), 'P210': ((('P059', 2.0), ('P123', 0.25), ('P162', 1.0)), 38.39, 0.0), 'P211': ((('P016', 1.0), ('P050', 0.5), ('P132', 0.5)), 0.0, 0.0), 'P212': ((('P049', 1.0), ('P060', -1.0)), 3843.02, 0.0), 'P213': ((('P005', 0.25), ('P006', 1.0), ('P050', 1.5), ('P065', 1.0), ('P197', 2.0)), 0.0, 0.0), 'P214': ((('P028', 1.5),), 0.0, 0.0), 'P215': ((('P005', 2.0), ('P019', 0.5), ('P060', 1.0), ('P169', 2.0)), 0.0, 0.0), 'P216': ((('P038', 1.0), ('P045', 1.5), ('P063', 2.0)), 0.0, 5.0), 'P217': ((('P122', 1.5),), 5.0, 5.0), 'P218': ((('P021', 0.25), ('P024', 2.0), ('P025', 2.0), ('P074', 0.5)), 7.27, 0.0), 'P219': ((('P030', 1.0), ('P048', 2.0), ('P113', 1.0), ('P167', 1.5)), 0.0, 0.0), 'P220': ((('P014', 0.5), ('P030', 1.0), ('P038', 1.5), ('P059', 0.5)), 24.11, 0.0), 'P221': ((('P218', 1.5),), 0.0, 0.0), 'P222': ((('P024', 3.0),), 0.0, 0.0), 'P223': ((('P012', 0.5), ('P048', 1.5)), 0.0, 0.0), 'P224': ((('P001', -1.0), ('P097', 1.0)), 7.31, 0.0), 'P225': ((('P100', 3.0),), 0.0, 0.0), 'P226': ((('P013', 0.5), ('P077', 2.0), ('P211', 1.5)), 0.0, 0.0), 'P227': ((('P030', 1.0), ('P031', 1.5), ('P108', 1.5), ('P158', 1.0), ('P166', 2.0)), 32.29, 0.0), 'P228': ((('P025', 0.5), ('P028', 0.25), ('P171', 1.0)), 3.97, 0.0), 'P229': ((('P015', 1.0), ('P216', -0.5)), 20482.1, 0.0), 'P230': ((('P012', 1.0), ('P077', -1.0)), 1260.61, 5.0), 'P231': ((('P033', 0.5), ('P046', 0.5), ('P168', 0.5)), 0.0, 0.0), 'P232': ((('P021', 1.5), ('P028', 2.0), ('P047', 1.5), ('P158', 2.0)), 0.0, 0.0), 'P233': ((('P156', 3.0),), 0.0, 0.0), 'P234': ((('P036', -0.25), ('P050', 1.0)), 82.69, 0.0), 'P235': ((('P021', 0.25), ('P189', 0.5), ('P229', 1.0)), 782.0, 782.0), 'P236': ((('P004', 0.5), ('P013', 0.5)), 10.0, 10.0), 'P237': ((('P034', 0.25), ('P048', 2.0), ('P139', 1.0), ('P166', 0.25)), 37.43, 0.0), 'P238': ((('P004', 0.25), ('P022', 2.0), ('P033', 1.5), ('P167', 2.0)), 45.81, 0.0), 'P239': ((('P135', 1.0), ('P235', 0.25)), 0.0, 0.0), 'P240': ((('P014', 2.0),), 19.5, 19.5), 'P241': ((('P001', 0.5), ('P021', 1.0), ('P069', 1.0), ('P132', 0.25), ('P168', 1.0)), 33.66, 0.0), 'P242': ((('P016', 1.0), ('P042', -0.25)), 54.62, 10.0), 'P243': ((('P037', 0.25), ('P102', 0.25)), 0.0, 0.0), 'P244': ((('P158', 1.5),), 0.0, 0.0), 'P245': ((('P003', 0.5),), 0.0, 0.0), 'P246': ((('P044', -0.25), ('P108', 1.0)), 75.56, 10.0), 'P247': ((('P034', 3.0),), 0.0, 0.0), 'P248': ((('P027', 1.0), ('P128', -0.5)), 4111.47, 5.0), 'P249': ((('P004', 2.0), ('P008', 0.25), ('P029', 1.0), ('P147', 1.0), ('P149', 0.25)), 5.0, 5.0), 'P250': ((('P002', 2.0), ('P019', 0.5), ('P046', 2.0)), 0.0, 0.0), 'P251': ((('P011', 2.0), ('P015', 0.5), ('P032', 1.5)), 0.0, 0.0), 'P252': ((('P004', 3.0),), 24.0, 24.0), 'P253': ((('P010', 1.5), ('P176', 0.25), ('P209', 1.5)), 0.0, 0.0), 'P254': ((('P006', 1.5), ('P044', 1.5), ('P098', 0.25), ('P140', 0.25), ('P247', 2.0)), 0.0, 10.0), 'P255': ((('P015', 0.5), ('P045', 0.5), ('P087', 0.5), ('P098', 0.5)), 0.0, 0.0), 'P256': ((('P036', -0.5), ('P203', 1.0)), 13.92, 0.0), 'P257': ((('P037', 2.0), ('P229', 1.0)), 0.0, 0.0), 'P258': ((('P017', 0.25), ('P022', 2.0), ('P038', 1.5), ('P047', 0.5)), 0.0, 0.0), 'P259': ((('P006', 1.0), ('P016', 1.0), ('P035', 0.25), ('P177', 0.5), ('P230', 1.0)), 42.64, 0.0), 'P260': ((('P003', 2.0), ('P032', 0.25), ('P163', 2.0), ('P214', 1.5), ('P232', 1.0)), 0.0, 10.0), 'P261': ((('P001', 1.5), ('P031', 0.25), ('P215', 1.5)), 0.0, 0.0), 'P262': ((('P123', 0.25), ('P129', 2.0), ('P207', 0.5)), 35.49, 0.0), 'P263': ((('P004', 1.0), ('P006', 1.5), ('P010', 0.25), ('P013', 2.0)), 36.15, 0.0), 'P264': ((('P142', 1.0), ('P154', -1.0)), 217143.0, 0.0), 'P265': ((('P025', 2.0), ('P028', 1.0), ('P047', 1.0), ('P055', 0.25)), 28.17, 0.0), 'P266': ((('P014', 1.0), ('P027', -1.0)), 274.4, 10.0), 'P267': ((('P137', 1.5),), 0.0, 5.0), 'P268': ((('P003', 0.5), ('P034', 0.5), ('P095', 0.25)), 0.0, 0.0), 'P269': ((('P025', 2.0), ('P236', 2.0)), 18.0, 18.0), 'P270': ((('P036', -1.0), ('P038', 1.0)), 450.98, 0.0), 'P271': ((('P034', -0.5), ('P137', 1.0)), 152.03, 0.0), 'P272': ((('P196', 2.0),), 0.0, 0.0), 'P273': ((('P037', 0.25), ('P110', 2.0)), 0.0, 0.0), 'P274': ((('P008', 1.5), ('P016', 1.5), ('P020', 1.5), ('P127', 0.25), ('P164', 1.0)), 32.06, 0.0), 'P275': ((('P023', 1.5), ('P074', 2.0), ('P116', 0.25)), 0.0, 0.0), 'P276': ((('P013', 2.0),), 0.0, 0.0), 'P277': ((('P011', 2.0),), 0.0, 0.0), 'P278': ((('P103', 1.0), ('P163', 1.0), ('P243', 1.5), ('P245', 0.5)), 20.13, 0.0), 'P279': ((('P008', 0.5), ('P016', 1.5), ('P042', 1.5), ('P077', 0.25), ('P088', 2.0)), 0.0, 0.0), 'P280': ((('P008', 1.5), ('P011', 1.5), ('P061', 2.0), ('P131', 0.5), ('P200', 0.25)), 0.0, 0.0), 'P281': ((('P007', -1.0), ('P249', 1.0)), 7.49, 0.0), 'P282': ((('P014', 2.0), ('P123', 1.0)), 0.0, 0.0), 'P283': ((('P011', 1.0), ('P021', 1.5), ('P042', 0.25), ('P048', 0.5), ('P157', 1.0)), 5.0, 5.0), 'P284': ((('P003', 1.5),), 0.0, 0.0), 'P285': ((('P008', 0.25), ('P013', 1.0), ('P033', 1.5), ('P096', 1.5)), 0.0, 0.0), 'P286': ((('P046', 2.0),), 0.0, 0.0), 'P287': ((('P026', -0.25), ('P041', 1.0)), 46.45, 0.0), 'P288': ((('P215', 1.5),), 0.0, 0.0), 'P289': ((('P009', 1.0), ('P234', -0.25)), 205.06, 0.0), 'P290': ((('P015', 0.5), ('P047', 2.0), ('P048', 0.5), ('P232', 1.0)), 0.0, 0.0), 'P291': ((('P009', 0.5), ('P255', 0.25)), 12.0, 12.0), 'P292': ((('P002', 1.0), ('P019', -0.25)), 62.13, 5.0), 'P293': ((('P009', 0.5), ('P043', 0.25), ('P095', 0.25), ('P242', 1.5)), 0.0, 0.0), 'P294': ((('P027', 1.0), ('P268', 1.5)), 0.0, 0.0), 'P295': ((('P006', 0.25), ('P027', 0.5), ('P044', 2.0), ('P230', 1.0)), 17.03, 0.0), 'P296': ((('P042', 0.25), ('P079', 1.5)), 19.18, 10.0), 'P297': ((('P005', 0.25), ('P014', 0.5), ('P034', 2.0)), 5.0, 5.0), 'P298': ((('P258', 3.0),), 0.0, 0.0), 'P299': ((('P004', 1.0), ('P050', 2.0), ('P155', 1.5)), 0.0, 0.0), 'P300': ((('P001', 1.5), ('P016', 1.0), ('P020', 0.25), ('P095', 1.0), ('P296', 1.0)), 0.0, 0.0)}
BASE_EDGE=0.14
ALPHA_MULT=1.3
INVENTORY_RISK=0.45
MAX_ALPHA_TRADES=6

def clip(x,lo,hi):return min(hi,max(lo,x))

def limits(spec,closing=False):
    if closing:return (spec.get('max_long') or 0,spec.get('max_short') or 0)
    return (spec.get('interval_max_long') or spec.get('max_long') or 0,
            spec.get('interval_max_short') or spec.get('max_short') or 0)

class Dealer:
    def __init__(self):
        self.interval=None
        self.orders_seen=set()
        self.last_early_tick=None
        self.flow=defaultdict(float)
        self.prices_prior={}
        self.formula_cache={}
        self.recent_results=defaultdict(lambda:[0,0])
        self.call_count=0
    def _observe(self,market):
        it=int(market.get('interval_id',0))
        if it!=self.interval:
            self.interval=it;self.orders_seen=set()
            self.flow=defaultdict(float,{k:v*.38 for k,v in self.flow.items() if abs(v)>0.01})
        # Only count new RFQ orders once, even if quote called on each price tick.
        for o in market.get('active_orders',()):
            oid=o['order_id']
            if oid in self.orders_seen:continue
            self.orders_seen.add(oid)
            k=o['product_id'];w=CUSTOMER_BPS.get(o.get('customer_id',''),0.)
            s=1 if o['side']=='BUY' else -1
            # log(1+q) reduces sensitivity to unrealistic big customer orders.
            self.flow[k]+=w*s*math.log1p(float(o['quantity']))
        self._gap_values(market)
    def _gap_values(self,market):
        version=int(market.get('price_version',0))
        if self.last_early_tick==version:return
        self.last_early_tick=version
        prices=market['prices'];vals=dict(prices)
        gaps={};uncert={}
        for k,(terms,c,radius) in RULES.items():
            implied=c
            for parent,weight in terms:implied+=weight*vals[parent]
            # Use latest parent *market* prices if formula-linked, not their own settlement fair;
            # recursively using implied fair would discard intermediate transient deviations.
            vals[k]=implied
            gaps[k]=clip(implied-prices[k],-0.02*prices[k],0.02*prices[k])
            uncert[k]=radius
        self.formula_cache=(gaps,uncert)
    def _forecast(self,k,p,closing=False):
        gap=self.formula_cache[0].get(k,0.)
        # Calibrated gap AR persistence ~0.93/tick; 10 ticks -> ~0.50 gap reversal.
        # Execution horizon is uncertain; partial/discounted convergence only.
        relative=clip(0.18*gap,-0.0006*p,0.0006*p)
        flow_bps=self.flow.get(k,0.)
        # Customer weights are derived from training intervals, strongly shrunk and capped.
        flow_alpha=clip(ALPHA_MULT*p*flow_bps*0.000012,-0.0005*p,0.0005*p)
        return relative+flow_alpha
    def quote(self,orders,market,portfolio):
        self._observe({**market,'active_orders':orders})
        if market.get('closing'):return {}
        prices=market['prices'];specs=market['products'];positions=portfolio['positions'];res={}
        projected=dict(positions)
        # Sort to avoid reserving risk capacity for the least attractive order first.
        ranked=sorted(orders,key=lambda o:(abs(self._forecast(o['product_id'],prices[o['product_id']])),float(o['quantity'])),reverse=True)
        for o in ranked:
            k=o['product_id'];p=float(prices[k]);spec=specs[k];q=float(o['quantity']);side=o['side']
            if q<=0 or p<=0:continue
            sign=-q if side=='BUY' else q
            new=projected[k]+sign
            mx,mn=limits(spec)
            # Reserve only 80% of intraday position capacity and tighten as final interval nears.
            factor=0.80 if self.interval<94 else (0.55 if self.interval<99 else 0.42)
            if new>mx*factor+1e-9 or new< -mn*factor-1e-9:continue
            # For high random-settlement uncertainty, avoid aggressive acceptance of huge tickets.
            rand_unc=self.formula_cache[1].get(k,0.)
            if rand_unc>0.15*p and q>=10:continue
            alpha=self._forecast(k,p)
            # Inventory utility: position needs to remain inside settlement limits.
            finalcap=max(float(spec.get('max_long') or 1),1)
            skew=-INVENTORY_RISK*0.08*(projected[k]/finalcap)
            edge=BASE_EDGE+0.018*abs(CUSTOMER_BPS.get(o.get('customer_id',''),0))*math.sqrt(q)
            # Quotes reward execution when moving inventory toward safety.
            improvement=abs(projected[k])-abs(new)
            edge-=clip(0.018*improvement,-0.035,0.035)
            edge+=clip(0.03*abs(projected[k])/finalcap,0,0.09)
            # Cap edge so giant-priced products aren't quoted at absurd proportional margins.
            edge=clip(edge,0.04,0.32)
            mid=p+alpha+skew
            price=mid+edge if side=='BUY' else mid-edge
            if price<=0:continue
            res[o['order_id']]=round_quote(price,spec['tick_size'],side)
            projected[k]=new
        return res
    def hedge(self,market,portfolio):
        self._observe(market)
        prices=market['prices'];specs=market['products'];pos=portfolio['positions']
        closing=bool(market.get('closing'))
        interval=int(market.get('interval_id',0))
        result=[];risk_trades=[];opportunities=[]
        for k,q0 in pos.items():
            q=float(q0);spec=specs[k];lot=float(spec['lot_size'])
            if lot<=0:continue
            mx,mn=limits(spec,closing)
            finalmax=float(spec.get('max_long') or 0);finalmin=float(spec.get('max_short') or 0)
            # At interval 100 boundary / closing, avoid ANY final-settlement limit breach.
            if closing or interval>=100:
                caplong=finalmax*.88;capshort=finalmin*.88
            elif interval>=95:
                caplong=min(mx*.82,finalmax*.88);capshort=min(mn*.82,finalmin*.88)
            else:
                caplong=min(mx*.62,finalmax*1.10);capshort=min(mn*.62,finalmin*1.10)
            wanted=clip(q,-capshort,caplong)
            if wanted!=q:
                amt=round_lot(abs(q-wanted),lot)
                if amt>=lot:
                    side='SELL' if q>wanted else 'BUY'
                    risk_trades.append((k,side,amt))
            if closing or interval>=95:continue
            if not spec.get('tradable_against_exchange',True):continue
            p=float(prices[k]);alpha=self._forecast(k,p)
            fee=float(spec.get('fee_per_unit',0.0))+p*float(spec.get('fee_rate',0.0))*float(spec.get('multiplier',1))
            # Avoid over-trading: one-way cost plus conservative alpha uncertainty buffer.
            hurdle=fee+max(.04,.00013*p)
            edge=abs(alpha)-hurdle
            if edge<=0:continue
            direction=1 if alpha>0 else -1
            dest=direction*min(caplong if direction>0 else capshort,round_lot(2.0+4.0*edge/(hurdle+0.02),lot))
            # Do not immediately recycle holdings in a way that worsens limits.
            after=clip(dest,-capshort,caplong)
            delta=after-q
            if direction*delta<=0:continue
            qty=round_lot(min(abs(delta),3*lot),lot)
            if qty>=lot:opportunities.append((edge/max(p,.01),k,'BUY' if delta>0 else 'SELL',qty))
        # Risk trades first; no duplicate buy/sell in same product on one hedge call.
        seen=set();trades=[]
        for k,s,q in sorted(risk_trades,key=lambda t:-t[2]):
            if k not in seen:trades.append((k,s,q));seen.add(k)
        for _,k,s,q in sorted(opportunities,reverse=True):
            if len(trades)>=max(MAX_ALPHA_TRADES,1)+len(risk_trades):break
            if k not in seen:trades.append((k,s,q));seen.add(k)
        return trades[:80]
    def on_customer_result(self,result):
        # Track online fills but never infer hidden counterfactual prices from non-wins.
        cid=result.get('customer_id')
        if cid:self.recent_results[cid][0]+=1
        if cid and result.get('winner'):
            self.recent_results[cid][1]+=1


# Extra research strategy: bounded 3-action x 3-scenario minimax planner.
# Inspired by adversarial game-tree reasoning (such as tic-tac-toe), NOT by an
# alleged 'tic-tac-toe trading algorithm'. No opponent private code is assumed.
_PARENT_DEALER = Dealer
class Dealer(_PARENT_DEALER):
    def hedge(self, market, portfolio):
        baseline = list(super().hedge(market, portfolio))
        if market.get('closing') or int(market.get('interval_id',0)) >= 90:
            return baseline
        prices=market['prices']; specs=market['products']; positions=portfolio['positions']
        occupied={item[0] for item in baseline}
        candidates=[]
        # Action space: do nothing, buy one lot, sell one lot.
        # Nature/opponent: down shock, flat, up shock around our alpha forecast.
        for pid,price in prices.items():
            if pid in occupied or not specs[pid].get('tradable_against_exchange',True):continue
            spec=specs[pid];p=float(price);lot=float(spec.get('lot_size') or 1)
            if p<=0 or lot<=0:continue
            q=float(positions[pid]);longcap,shortcap=limits(spec)
            longcap=min(float(longcap)*0.73,float(spec.get('max_long') or 0)*1.02)
            shortcap=min(float(shortcap)*0.73,float(spec.get('max_short') or 0)*1.02)
            fee=lot*(float(spec.get('fee_per_unit') or 0)+p*float(spec.get('fee_rate') or 0)*float(spec.get('multiplier') or 1))
            alpha=self._forecast(pid,p)
            # Conservative uncertainty stress ±3 bp of market price plus 50% forecast uncertainty.
            uncertainty=0.0003*p+0.5*abs(alpha)
            predicted=(alpha-uncertainty,alpha,alpha+uncertainty)
            cap=max(longcap,shortcap,1)
            outcomes=[]
            for action in (-1,0,1):
                if not (-shortcap-1e-9<=q+lot*action<=longcap+1e-9):continue
                scenario_values=[]
                for move in predicted:
                    # Incremental PnL minus fee, inventory risk, and downside aversion.
                    pnl=action*lot*move-(fee if action else 0)
                    inv=((q+lot*action)**2-q*q)/(cap*cap)
                    scenario_values.append(pnl-0.08*p*max(0,inv)*lot-0.025*abs(action)*lot*uncertainty)
                score=0.55*min(scenario_values)+0.45*sum(scenario_values)/3
                outcomes.append((score,action))
            if outcomes:
                score,act=max(outcomes)
                if act and score>max(0.015*p*0.001,fee*.12):
                    candidates.append((score/max(p,1),pid,act,lot))
        # Additional turnover kept very small. More aggressive than baseline at
        # favorable products, while still respecting per-product limits.
        for _,pid,act,lot in sorted(candidates,reverse=True)[:8]:
            baseline.append((pid,'BUY' if act>0 else 'SELL',lot))
        return baseline[:80]
