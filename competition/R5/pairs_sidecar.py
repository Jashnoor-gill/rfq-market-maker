"""Exchange-only pairs sidecar for the Round 5 demo.

This is an offline-calibrated research bot. It declines every customer RFQ and trades
only the five deterministic derived-product pairs selected on price rows 0..999.
The fixed pair model and thresholds are intentionally embedded so the submission
does not read files at runtime.
"""

from rfq.sdk import round_lot


PAIRS = (
    # product A, product B, intercept, hedge ratio, training spread mean/std, A qty, B qty
    ("P052", "P195", -0.1622818306030353, 0.3334542183425672,
     0.0, 0.2113440401623246, 3, 1),
    ("P063", "P149", -8.395265925300919, 0.5008548215881575,
     0.0, 2.0239711603890584, 2, 1),
    ("P135", "P286", -0.5824798929525059, 1.002744170896783,
     0.0, 0.137307039166838, 1, 1),
    ("P198", "P205", -0.2349785250734797, 0.3361048236916897,
     0.0, 0.0452553561782568, 3, 1),
    ("P100", "P225", 0.4438338812454958, 0.3330998404755282,
     0.0, 0.2238531071482409, 3, 1),
)

ENTRY_Z = 1.25
EXIT_Z = 0.5
STOP_Z = 4.0
MAX_HOLD_UPDATES = 100


class Dealer:
    def __init__(self, size_multiplier=5, entry_z=ENTRY_Z, exit_z=EXIT_Z):
        # Five is the largest common scale that stays within the configured interval caps.
        self.size_multiplier = max(1, min(5, int(size_multiplier)))
        self.entry_z = max(0.25, float(entry_z))
        self.exit_z = max(0.0, min(float(exit_z), self.entry_z - 0.01))
        self.age = [0] * len(PAIRS)
        self.blocked = [False] * len(PAIRS)

    def quote(self, orders, market, portfolio):
        # This sidecar does not participate in customer dealing.
        return {order["order_id"]: None for order in orders}

    def hedge(self, market, portfolio):
        prices = market["prices"]
        positions = portfolio.get("positions", {})
        closing = bool(market.get("closing"))
        trades = []

        for i, pair in enumerate(PAIRS):
            a, b, alpha, beta, mean, sd, qty_a, qty_b = pair
            qty_a *= self.size_multiplier
            qty_b *= self.size_multiplier
            pa = float(positions.get(a, 0.0))
            pb = float(positions.get(b, 0.0))
            if abs(pa) < 1e-9 and abs(pb) < 1e-9:
                self.age[i] = 0
                direction = 0
            else:
                direction = 1 if pa > 0 else -1
                self.age[i] += 1

            spread = float(prices[a]) - alpha - beta * float(prices[b])
            z = (spread - mean) / sd if sd > 1e-12 else 0.0
            if abs(z) <= 1.0:
                self.blocked[i] = False
            target_direction = direction

            if closing:
                target_direction = 0
            elif direction == 0:
                if not self.blocked[i] and z >= self.entry_z:
                    target_direction = -1
                elif not self.blocked[i] and z <= -self.entry_z:
                    target_direction = 1
            elif abs(z) <= self.exit_z:
                target_direction = 0
            elif abs(z) >= STOP_Z or self.age[i] >= MAX_HOLD_UPDATES:
                target_direction = 0
                self.blocked[i] = True

            target_a = target_direction * qty_a
            target_b = -target_direction * qty_b
            for product_id, current, target in ((a, pa, target_a), (b, pb, target_b)):
                product = market["products"][product_id]
                if not product.get("tradable_against_exchange", False):
                    target = 0.0
                if closing:
                    target = 0.0
                delta = round_lot(abs(target - current), product["lot_size"])
                if delta > 0:
                    trades.append((product_id, "BUY" if target > current else "SELL", delta))

            if target_direction == 0:
                self.age[i] = 0
            elif direction == 0:
                self.age[i] = 0

        return trades
