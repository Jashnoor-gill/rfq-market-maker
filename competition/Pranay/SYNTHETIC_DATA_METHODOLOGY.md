# Round 5 — Complete Synthetic Data Generation Methodology

**Project:** Inter-IIT Tech Meet 15.0, IMC RFQ trading challenge — Round 5  
**Document date:** 3 November 2026  
**Scope:** How we analyzed the released Round 5 data, built and validated seven statistical/stress scenarios, and added an eighth conditional-GAN customer scenario.  
**Use:** **Offline research and local bot backtesting only.** These synthetic files are not official evaluation data and should not be uploaded as competition submissions.

---

> **GitHub `Pranay/` edition — 3 November 2026.** The code has been consolidated into **one generator** (`R5_SYNTHETIC_GENERATOR.py`) and **one backtester** (`R5_BACKTEST.py`). The eighth GAN scenario is supported by the pretrained `gan_model/round5_cgan.npz` checkpoint; there is no separate GAN generator script. The historical Round 5 price and RFQ CSVs must be copied into `r5/` locally before generating sessions. They are **not** included in this code-only GitHub upload, and no synthetic datasets are pushed. The local RFQ engine and official Round 5 product-specification module are included as dependencies.

## 1. Executive summary

We built a **hybrid, data-calibrated synthetic market generator**, not a purely random price simulator and not a model trained solely on competitors' trading logs.

Our design combines:

1. **Measured Round 5 price dynamics:** approximately Gaussian log returns for 50 base assets, with empirically estimated volatility and cross-asset covariance.
2. **Exact Round 5 product relationships:** 250 derived products are based on published formula dependencies and separately simulated, persistent pricing deviations.
3. **Joint customer-flow modelling:** actual Round 5 customer, product, and order-size combinations inform RFQ sampling; generated BUY/SELL directions depend on customer identity, product, quantity and a latent future-price signal.
4. **Stress testing:** intentionally weakened/reversed customer information, changed customer-role composition, volatility bursts and correlated price crashes.
5. **An optional conditional GAN:** trained offline on historical Round 5 RFQs to generate customer BUY/SELL directions conditional on market and RFQ features; this is an experimental eighth scenario, not a replacement for the statistical market model.

The earlier local testing kit contained **eight fully generated sample sessions**, one per scenario, each with **100 intervals × 150 RFQs = 15,000 RFQs**, **1,001 price observations**, and **300 products**. This totals **120,000 synthetic RFQs**. The code and scenario schedule can generate a larger **1,000-session local workload** (15 million RFQs); those 1,000 complete tapes are **not already bundled**.

---

## 2. Data hierarchy and what we actually used

### Primary data: Round 5 (highest priority)

| Input | What it provides | How it is used |
|---|---|---|
| `r5/r5_data.csv` | 3,001 historical price snapshots covering 300 products at 0.5-second spacing | Estimate return distribution, volatility, covariance, initial prices and derived-product pricing residuals |
| `r5/r5_rfqs.csv` | 30,000 historical RFQs, 100 per interval over 300 intervals | Estimate customer/product/size frequencies, baseline BUY probabilities and candidate customer-information relationships |
| `r5/r5_settlement_rules.csv` | 300 published settlement definitions | Preserve the 50 `LAST_PRICE` base assets and the exact graph of 250 derived-product formulas |
| `r5/r5_exchange.py` | Round 5 product setup, per-product trading limits, penalties, fees and session configuration | Populate the local matching/backtesting engine with the correct Round 5 constraints |
| `rfq/engine.py`, `rfq/models.py`, and other supplied `rfq/` files | Dealer quotes, customer fills, exchange trades, portfolio accounting and position-limit checks | Test bots in the same sequential RFQ engine mechanics rather than relying on a hand-written approximate fill model |

**Important format difference:** The historical tape includes 300 intervals with **100 RFQs each**, whereas the competition workload supplied by the user requires **100 intervals and 150 RFQs per session**. We explicitly synthesize 150 RFQs per interval instead of assuming the demo's RFQ-count argument changes replayed orders.

### Secondary evidence: Round 3 competitor session logs

We examined 500 historical Round 3 sessions, including Teams 7669, 2152, 5709, 9786, 8511 and 1960. Their observable trades suggest that **customer-specific, quantity-weighted order flow** can be an important input to directional trading, and that strategies differ substantially in customer fills, exchange exposure and inventory penalties.

The logs **do not** contain the teams' private training datasets, simulation code, model weights or parameter-search histories. We used them **only to motivate tests and rival archetypes**. We did **not** transfer their customer IDs or fitted signal coefficients to Round 5.

### Research literature

- **Glosten & Milgrom (1985):** information asymmetry and adverse selection in trading — https://doi.org/10.1016/0304-405X(85)90044-3
- **Cont, Kukanov & Stoikov (2014):** predictive relationships between order flow and price movements — https://doi.org/10.1093/jjfinec/nbt003
- **Avellaneda & Stoikov (2008):** inventory-aware quoting and trading risk — https://doi.org/10.1080/14697680701381228
- **Politis & Romano (1994):** stationary bootstrap for time-dependent data — https://doi.org/10.1080/01621459.1994.10476870
- **Vyetrenko et al. (2020):** realism checks for market simulators — https://arxiv.org/abs/1912.04941

These papers inform **methodology**, not claims about the organisers' hidden price generator.

---

## 3. Statistical analysis performed before simulation

### 3.1 The 50 base products

For the 50 `LAST_PRICE` products, we examined approximately 3,000 half-second log-return observations per product. The independently audited results were:

| Diagnostic | Result |
|---|---:|
| Median per-product half-second return volatility | **33.3715 basis points** |
| Median skewness | **+0.0064** |
| Median excess kurtosis | **−0.0040** |
| Median lag-1 return autocorrelation | **+0.00545** |
| Jarque–Bera normality rejections, per asset at 5% | **0 of 50** |
| Mean absolute pairwise correlation among base-product returns | **0.0149** |

A separate out-of-time distribution comparison found very similar Gaussian and fitted Student-t negative log-likelihoods (approximately 1.41831), with Laplace worse (approximately 1.46535). This supports using **Gaussian log-return shocks as a transparent baseline**. It does *not* prove that real or hidden markets are always Gaussian, so we add explicit stress regimes.

### 3.2 The 250 derived products

For every derived product, we evaluated its published settlement expression using contemporaneous parent-product prices and expected `rand(...)` terms for **intermediate pricing only**. We compared the formula-implied price to the observed market price.

| Diagnostic across derived products | Median |
|---|---:|
| Correlation with formula-implied price | **0.999868** |
| Absolute relative formula-price gap | **0.03304%** |
| Lag-1 autocorrelation of relative gap | **~0.9329** |
| AR(1) gap persistence | **~0.9330** |
| Gap innovation standard deviation | **~1.76 basis points** |
| Approximate gap half-life | **~10 price ticks** |

This indicated that a derived-product price should not be generated independently, nor set equal to the formula with zero pricing noise. It needs **formula consistency plus a mean-reverting pricing residual**.

### 3.3 Customer data and information quality

The released Round 5 RFQs contain **12 customer IDs**, and quantities **2, 4 and 10**, with broadly balanced BUY/SELL frequencies. We estimated customer information from signed future-price markouts, carefully distinguishing an **immediately following interval** from a **more delayed interval**. These horizons can produce materially different hit rates.

Our independent analysis reproduced the earlier customer hit rates under their original horizon definition. However, after testing all 12 customers and accounting for the limited effective number of intervals, **none of the individual customer effects passed a 5% multiple-testing false-discovery-rate threshold** in holdout analysis.

Therefore, the labels **informed**, **neutral/random** and **contrarian (“dumb”)** are **scenario hypotheses**, not established characteristics of the hidden Round 5 customers. We use deliberately uncertain, shrunk effects instead of asserting permanent customer types.

---

## 4. Base-asset synthetic price generator

We calibrated the statistical model on the **first 2,000 historical price transitions**, reserving later observations for diagnostic checks.

For the 50 base assets, define the vector of log returns at tick *t* as:

```text
r_t = log(P_t / P_(t-1))
r_t ~ multivariate Normal(mu, Sigma_shrunk)
P_t = P_(t-1) * exp(r_t)
```

The mean vector `mu` and covariance matrix `Sigma` come from the historical Round 5 base-product data. We apply **12% diagonal covariance shrinkage**, to reduce instability when estimating relationships among 50 assets from one history.

All 50 base assets are simulated **jointly**, not as completely unrelated products. Each standard session generates **1,000 price changes**, producing **1,001 price snapshots** for each product.

**Stress cases** modify volatility, shared shocks or drift relative to the calibrated baseline. They are robustness experiments and are not asserted to match hidden-event probabilities.

---

## 5. Generating the 250 derived-product prices and settlement

We retain the original Round 5 settlement dependency graph in its published order. Derived products inherit their main value from parent products, with an additional calibrated pricing discrepancy:

```text
formula_price_i,t = evaluate(published_formula_i, parent_prices_t,
                             rand_term = its expected value)

gap_i,t = intercept_i + phi_i * gap_i,t-1 + noise_i,t

market_price_i,t = formula_price_i,t * (1 + gap_i,t)
```

Each product has its own fitted AR(1) persistence and innovation scale. During volatility stresses we also allow residual uncertainty to increase. We ensure simulated market prices remain finite and positive.

**Settlement is different from live marking:** When a published settlement expression contains `rand(low, high)`, the settlement adapter draws the random component **at session settlement** and evaluates downstream dependencies using realized settled parent values. During the simulated session, bots see quoted market prices, not unrevealed random settlement values. The random payoff terms are not simply replaced by their means at settlement.

This separation is essential for realistic price-vs-settlement risk and inventory decisions.

---

## 6. Generating RFQs jointly with customer information

### 6.1 Preserve the actual Round 5 RFQ structure

Rather than drawing customer names, products and sizes independently, we resample **observed `(customer_id, product_id, quantity)` tuples** from Round 5 training data, using block-based mixing. This better preserves realistic combinations and produces exactly **150 orders each interval**.

For each tuple we generate a new synthetic `order_id`, retain the required product and customer identifiers and choose a BUY/SELL side from a conditional model. The exported RFQ CSV uses the same six public columns as the original history:

```csv
interval_id,order_id,customer_id,product_id,side,quantity
```

### 6.2 Smoothed customer/product BUY probabilities

Estimate `p0 = P(BUY | customer_id, product_id)` from historical RFQs, shrinking sparse customer/product combinations toward a customer-level prior (with a smoothing strength of **25 pseudocounts**). This avoids unstable estimates for rare product/customer pairings.

### 6.3 Quantity-weighted information signal

We combine a **product-local standardized future return** and a **common base-asset factor return**, then scale the strength of the signal according to the RFQ's size:

```text
z = (1 - w) * z_local + w * z_common         [default w = 0.25]
quantity_weight = clip((quantity / 4)^a, 0.4, 2.2)
                                                     [default a = 0.5]
P(BUY | c, p, q, future path)
    = sigmoid(logit(p0_c,p) + beta_c * quantity_weight * z)
```

- `c`, `p`, `q` are customer ID, product ID, and quantity.
- `beta_c` is a **small, shrunk, training-fitted customer-information coefficient**; its sign can be positive, negative or approximately zero.
- `z_local` captures information about that product's following move.
- `z_common` allows RFQs to carry information about *related assets*.
- The square-root quantity factor gives larger RFQs more informational weight without multiplying their effect linearly without bound.

A positively informed customer is slightly more likely to BUY before an upward move; a contrarian customer is slightly more likely to SELL before that move. Neutral customers have little directional tilt.

**Crucial distinction:** This is a method for **jointly generating RFQ sides and price paths**, not a claim that RFQs mechanically cause price changes. The generator can use future simulated prices privately to create an informed-order association. **The backtested bot cannot access those future values.** It sees only sequential market observations and public RFQ fields.

---

## 7. Seven statistical and stress-test scenarios

| Scenario | Market and/or customer change | Purpose |
|---|---|---|
| **1. `gaussian_calibrated`** | Shrunk multivariate Gaussian base returns; formula-linked AR(1) residuals; baseline customer-information coefficients | Main statistically calibrated benchmark |
| **2. `stationary_bootstrap`** | Resample historical 50-asset return vectors in shared dependent blocks | Test sensitivity to the assumed Gaussian return generator |
| **3. `informedness_weak`** | Multiply customer information strengths by **0.20** | Test whether bot profits disappear when customer information becomes weak |
| **4. `informedness_reversed`** | Reverse the signs of the informed/contrarian information effects | Test whether the bot is vulnerable to customer-role inversion |
| **5. `role_ratio_reversed`** | Change experimental composition from **4 informed / 4 contrarian / 4 neutral** to **2 informed / 6 contrarian / 4 neutral** | Test reliance on the assumed customer population |
| **6. `volatility_spike`** | Raise baseline volatility by roughly **1.45×** with temporary **2.5×** and **1.9×** bursts | Test hedging, drawdown, and limit management in large price swings |
| **7. `crash_correlation`** | Add a negative common-market shock, stronger shared movements, and partial recovery | Test correlated losses and portfolio concentration |

The coefficients and scenario mixture are **engineering stress assumptions**, not measured frequencies of future market events. The original seven scenario definitions are preserved in the consolidated generator. This GitHub code package does not commit any generated sample tapes.

---

## 8. Eighth scenario: a real conditional GAN for customer RFQs

### Why add GAN rather than replace the market model?

The existing statistical generator already captures the observed near-Gaussian base returns and the **known, exact** settlement dependencies. Training an unconstrained neural model for all 300 prices from only one historical tape risks inventing invalid product relationships or memorizing data.

We therefore trained a **small conditional adversarial network** for **customer BUY/SELL sides only**, holding the regular calibrated price generator constant in the eighth scenario. This isolates whether a learned conditional RFQ generator changes bot behaviour.

### GAN data and features

- **Training:** Historical Round 5 intervals **1–200**, corresponding to **20,000 RFQs**.
- **Holdout:** Intervals **201–300**, corresponding to **10,000 RFQs**, excluded from GAN fitting.
- **Conditioning inputs:** One-hot customer (12 IDs), product-family bucket (6), quantity (3), scaled product index, standardized next-interval product return, standardized next-interval common return, and square-root quantity weight: **25 features total**.
- **Architecture/purpose:** A conditional generator with latent noise creates probability-based customer-side outcomes; a discriminator learns to distinguish actual versus generated side events under matching conditions. A supervised binary-cross-entropy stabilization term is combined with adversarial training.
- **Training:** **12 epochs**, seed `20261103`. Saved learned weights: `gan_model/round5_cgan.npz`. The checkpoint was trained separately with PyTorch; **retraining code is not distributed in this code-focused GitHub folder**. Generating with the exported checkpoint uses NumPy and does not require PyTorch.

The GAN samples customer identity/product/quantity combinations from the **observed training joint distribution**, then generates the side. It does not invent a new independent generator for all RFQ attributes.

### Actual holdout results

| Metric | Trained conditional GAN | Smoothed customer-prior benchmark |
|---|---:|---:|
| Held-out binary log loss | **0.693486** | **0.693835** |
| Held-out accuracy | **49.43%** | **49.61%** |

The log-loss improvement is only **~0.00035**, and GAN accuracy is slightly worse than the prior baseline. **This is not credible evidence of superior customer prediction or tradable alpha.** We include the model as an **experimental distribution shift for testing**, not as a demonstrated improvement to the released data's conditional structure.

As with the statistical customer generator, the GAN has access to synthetic future-return indicators **only while constructing the offline tape**; those indicators are not written into the public RFQ CSV or exposed to dealer callbacks.

### Scenario 8

**`conditional_gan_customers`:** calibrated base prices + formula-linked derived prices + historical RFQ tuples + GAN-generated customer BUY/SELL directions. The other seven scenarios and their sample files remain unchanged.

---

## 9. Generating and testing locally with the unified GitHub package

This **GitHub-ready repository folder contains code and documentation only**; no sample datasets, original calibration CSVs, full backtest results, or 1,000 synthetic sessions are committed.

**Main scripts:**

| File | Role |
|---|---|
| `R5_SYNTHETIC_GENERATOR.py` | **One consolidated generator** for seven statistical/stress regimes and the eighth conditional GAN customer-side scenario |
| `R5_BACKTEST.py` | Sequential Round 5 exchange-engine backtester and quadratic-ranking CSV writer |
| `gan_model/round5_cgan.npz` | Saved offline-trained GAN checkpoint for inference, not training code |
| `rfq/` and `r5/r5_exchange.py` | Organiser-supplied engine mechanics and original Round 5 product specifications |

The unified generator requires the original `r5_data.csv`, `r5_rfqs.csv`, and `r5_settlement_rules.csv` to be supplied separately in `Pranay/r5/` on the local machine. The `.gitignore` excludes those three CSVs from GitHub commits.

```powershell
py -3.13 -m pip install -r .\requirements.txt

# One local session per each of the eight scenarios:
py -3.13 .\R5_SYNTHETIC_GENERATOR.py --sessions 8 --profile balanced --output .\R5_SYNTHETIC_OUTPUT

# OR generate the 1,000-session plan without creating massive market data:
py -3.13 .\R5_SYNTHETIC_GENERATOR.py --sessions 1000 --profile competition --plan-only --output .\R5_PLAN_ONLY

# Test the bots already located in the repository's R5 folder:
py -3.13 .\R5_BACKTEST.py --data-root .\R5_SYNTHETIC_OUTPUT --bots '../R5/*.py' --output .\MY_RESULTS
```

For 1,000 actual generated sessions, use `--sessions 1000 --profile competition` with a new output directory and sufficient local disk space. The `--plan-only` output must use a *different* directory from generated tapes. The generator is offline-only; do not upload generated datasets as competition submissions.

Offline GAN retraining is outside the scope of this GitHub-ready package. The bundled NumPy checkpoint was trained on the first 200 historical intervals; the last 100 were held out in the earlier study.

---

## 10. Validation and testing actually performed

We checked the generated sample sessions for:

1. Exactly **100 intervals**, **150 RFQs per interval**, **15,000 RFQs per session**.
2. Exactly **300 valid Round 5 product IDs**, **1,001 price snapshots** and valid CSV schemas.
3. Finite, positive prices and structurally valid settlement expressions.
4. RFQ order IDs, customer IDs, BUY/SELL fields and lot-compatible quantities.
5. Customer-wise and **customer × quantity** directional diagnostics.
6. Base volatility and derived-product formula-gap distributions against empirical R5 benchmarks.
7. Completion of engine-based four-example-bot head-to-head backtests across all eight generated sessions (**32 bot-session evaluations**).

Example measured output from the eight previously generated local samples:

| Scenario | Median base volatility, bp/tick | Median derived formula gap, % |
|---|---:|---:|
| Gaussian calibrated | 33.55 | 0.03279 |
| Historical bootstrap | 33.55 | 0.03291 |
| Weak information | 34.05 | 0.03257 |
| Reversed information | 33.46 | 0.03247 |
| Reversed customer mix | 33.99 | 0.03264 |
| Volatility spike | **56.23** | **0.05143** |
| Crash / correlation stress | **50.54** | **0.04713** |
| Conditional GAN customers | 34.10 | 0.03310 |

The actual R5 median base volatility is approximately **33.37 bp/tick**, so normal-market samples track this baseline reasonably closely. Stress samples deliberately deviate. These results establish **structural and selected statistical fidelity**, not proof of matching the hidden generator.

---

## 11. How synthetic datasets are used for bot backtesting

After generation, each price/RFQ tape is replayed with the supplied sequential `rfq.engine.Engine`:

- Bots receive **current** public market data, active RFQs and their portfolio state, then submit quotes and exchange trades.
- Customer orders are matched using the engine's quote selection and acceptance logic. Hidden acceptance offsets in the local harness are drawn using the Round 5 demo range **0.05–0.25 price units**; the organisers' hidden rule may differ.
- Exchange trades incur product-specific fees; positions face **intraday and settlement limits**, with engine-defined checks and penalties.
- Settlement follows the published formula graph, including session-specific random terms.
- The local runner **approximates the scheduling** of callbacks and price ticks; it does not fully reproduce organiser websocket latency, process isolation or live network timing.

The reporting system creates `ranking_summary.csv`, `overall_leaderboard.csv`, `session_details.csv`, `session_counts.csv`, plus `by_scenario/` rankings. These report **average and total net PnL, PnL rank, quadratic PS points/rank, customer notional and volume rank, customer fills/rank, fees, penalties, maximum intraday drawdown and session-level Sharpe**.

For the user-confirmed Round 5 quadratic scoring rule, category points use:

```text
category_points = weight * ((N - r) / N)^2
weights: mean PnL 1000; filled customer notional 500; customer RFQ fills 500
```

The local implementation accounts for ties and nonpositive average-PnL eligibility; **these rankings compare only the bots included in the local test**, not the organiser's full leaderboard. Sharpe is mean session net PnL divided by sample standard deviation across independent sessions (not annualized). Maximum drawdown is based on within-session mark-to-market PnL.

---

## 12. What is known, assumed, and not yet proven

| Category | Status |
|---|---|
| Round 5 historical prices and RFQs | **Observed**, supplied by the user |
| Round 5 product limits, fees and settlement formulas | **Supplied specifications**, preserved in the local harness |
| Gaussian-like base-return shape and AR(1) derived deviations | **Statistically measured** on the released history |
| Exact hidden organiser price and customer-generating process | **Unknown** |
| Customer IDs being permanently informed, dumb or neutral | **Unproven**; exploratory scenario model only |
| Customer hidden acceptance limits in official evaluation | **Unknown**; local harness uses demo offset range |
| Team 1960 or top-five teams' synthetic training code/method | **Unknown**; trading logs reveal executions only |
| Conditional GAN predictive advantage | **Not demonstrated**; holdout improvement is tiny |
| Full 1,000 synthetic sessions already generated in sample ZIP | **No**; generator and 1,000-session plan included |
| Live organiser latency/timing fidelity | **Approximate** in local backtester |
| Backtest performance generalizing to hidden evaluation | **Not established**; requires genuine out-of-sample evaluation |

### Practical conclusion

The final Round 5 synthetic system is best understood as a **research-calibrated robustness test bed**. It combines statistically plausible prices, exact known product formulas, exploratory quantity-weighted customer information, deliberately hostile stress regimes and one experimental neural RFQ generator. It enables controlled comparisons of trading strategies under varying customer-information and inventory conditions. **It does not reveal or reproduce the organisers' private market generator or competitors' private training systems.**

---

**Document compiled from the existing Round 5 generator source, released data audit, seven-scenario methodology, conditional-GAN training metrics, validation CSV and local backtesting documentation.**
