"""Live-like stand-ins for the hidden R6 settings, for 400-interval generated sessions (sim_r6 --hidden). GUESSES with the
live structure: the demo's values (r6/hidden_demo_config_r6.py) except the events, whose demo rule squeezes every event into
intervals 3-12. Events as the new history (r6_events.csv: 6 in 300 intervals, 10-interval windows, means .62-1.5%):
~8 per 400-interval session. Replace when live logs say more.
"""
ROSTER = {"DEMO": 0.5}          # unused (the RFQ files carry the customers)
HORIZON_INTERVALS = 5           # unused (gen_r6 bakes sides into the RFQ files)
LIMIT_BPS = (3.0, 25.0)         # demo value; history cannot tell
DAMPING = 0.01                  # demo value
IMPACT_CAP = (0.003, 0.012)     # demo value
HALF_LIFE_SIGMA = 0.4           # demo value
EVENT_RULES = [
    {"products": "independent", "count": 8, "earliest": 20, "latest": 390, "window": 10,
     "min_mean_pct": 0.6, "max_mean_pct": 1.5},
]
