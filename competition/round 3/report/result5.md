# 100-Session Tournament Report: negiFolder
**Dataset Path / Character:** Hybrid 10 Worlds (Base, Wide, Stress Kappa 1.3-1.6, Null, Regimes)  
**Sessions Evaluated:** 100 Sessions  
**Harness:** 12 Parallel Worker Processes (4 cores reserved), 10 intervals × 50 RFQs/interval.  
**Execution Runtime:** Subset 1: 80.7s | Subset 2: 53.5s (Total: 134.1s)  

---

## 1. Dataset Characteristics & Tournament Context
- **Dataset:** `negiFolder`
- **Subset 1 (Aggressive Alpha & Volume Chasers):** 22 competing dealer algorithms.
- **Subset 2 (Risk-Governed & Multi-Regime Specialists):** 21 competing dealer algorithms.
- **Scoring System:** Official IMC Linear Scoring:
  $$\text{Total Score} = \text{PnL Rank Points} (1000 \cdot \frac{N - i}{N}) + \text{Vol Points} (500 \cdot \frac{N_p - i}{N_p}) + \text{Order Points} (500 \cdot \frac{N_p - i}{N_p})$$

---

## 2. Subset 1 Leaderboard (Aggressive / Volume Portfolio — 22 Bots)

| Rank | Bot Name | Net PnL | Mean PnL | Sharpe | Win Rate | Loss Rate | Worst Loss | Max DD | Cust Trds | Cust Vol | PnL Pts | Vol Pts | Total Pts |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `r3_rival_fixed_hi` | $28,623.00 | $286.23 | 0.45 | 5.0% | 34.0% | -$1,330.40 | $1,479.29 | 9,440 | $4,534.8k | 913.0 | 433.3 | **1,779.7** |
| **2** | `NegiHardCode4SuperAgro` | $24,233.00 | $242.33 | 0.42 | 2.0% | 34.0% | -$1,180.92 | $1,562.60 | 10,246 | $4,609.4k | 695.6 | 466.7 | **1,629.0** |
| **3** | `tps_r3_v8` | $28,427.00 | $284.27 | 0.52 | 25.0% | 28.0% | -$994.55 | $1,310.94 | 3,620 | $2,291.2k | 826.1 | 366.7 | **1,526.1** |
| **4** | `NegiEndgame3Harcode` | $25,889.00 | $258.89 | 0.41 | 5.0% | 35.0% | -$1,243.43 | $1,490.77 | 3,870 | $1,946.7k | 782.6 | 333.3 | **1,482.6** |
| **5** | `NegianchorBot` | $5,003.00 | $50.03 | 0.22 | 1.0% | 46.0% | -$326.64 | $895.15 | 10,949 | $5,915.1k | 478.3 | 500.0 | **1,478.3** |
| **6** | `r3_max_value` | $30,684.00 | $306.84 | 0.49 | 15.0% | 30.0% | -$1,311.48 | $1,414.89 | 1,524 | $488.0k | 1,000.0 | 233.3 | **1,466.7** |
| **7** | `NegiBasicGovBalanced` | $24,174.00 | $241.74 | 0.44 | 0.0% | 36.0% | -$733.85 | $1,342.84 | 5,328 | $3,333.6k | 652.2 | 400.0 | **1,452.2** |
| **8** | `JSv3` | $30,000.00 | $300.00 | 0.51 | 8.0% | 33.0% | -$742.95 | $1,286.15 | 30 | $36.1k | 956.5 | 200.0 | **1,356.5** |
| **9** | `NegicherryAdaptedR3` | $24,260.00 | $242.60 | 0.42 | 2.0% | 34.0% | -$859.47 | $1,286.56 | 2,616 | $1,942.3k | 739.1 | 300.0 | **1,339.1** |
| **10** | `JSv2` | $18,121.00 | $181.21 | 0.37 | 4.0% | 44.0% | -$911.39 | $1,515.85 | 2,237 | $1,503.6k | 608.7 | 266.7 | **1,142.0** |
| **11** | `agro1` | $28,561.00 | $285.61 | 0.43 | 20.0% | 32.0% | -$1,506.18 | $1,506.18 | 0 | $0.0k | 869.6 | 0.0 | **869.6** |
| **12** | `bot1_informed_follower` | $16,932.00 | $169.32 | 0.53 | 0.0% | 29.0% | -$559.76 | $726.28 | 28 | $30.5k | 565.2 | 133.3 | **865.2** |
| **13** | `JSv4` | $7,894.00 | $78.94 | 0.43 | 1.0% | 41.0% | -$80.01 | $137.29 | 27 | $34.9k | 521.7 | 166.7 | **821.7** |
| **14** | `ou_dp_tiered` | $306.00 | $3.06 | 0.60 | 1.0% | 7.0% | -$29.08 | $29.08 | 11 | $15.7k | 347.8 | 100.0 | **547.8** |
| **15** | `bot2` | $619.00 | $6.19 | 0.30 | 2.0% | 6.0% | -$34.01 | $34.01 | 9 | $12.5k | 391.3 | 66.7 | **524.6** |
| **16** | `JSv1` | $1,476.00 | $14.76 | 1.29 | 8.0% | 2.0% | -$1.76 | $1.76 | 7 | $9.5k | 434.8 | 33.3 | **501.4** |
| **17** | `dealer` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 282.6 | 0.0 | **282.6** |
| **17** | `pranay_starter` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 282.6 | 0.0 | **282.6** |
| **19** | `volume_adaptive` | -$37.00 | -$0.37 | -0.09 | 0.0% | 15.0% | -$32.41 | $39.85 | 58 | $81.3k | 217.4 | 0.0 | **217.4** |
| **20** | `abhinav_botv4_bayesian` | -$476.00 | -$4.76 | -0.28 | 1.0% | 90.0% | -$50.52 | $608.83 | 0 | $0.0k | 173.9 | 0.0 | **173.9** |
| **21** | `abhinav_botv2_dp` | -$485.00 | -$4.85 | -0.30 | 0.0% | 89.0% | -$50.16 | $582.29 | 0 | $0.0k | 130.4 | 0.0 | **130.4** |
| **22** | `abhinav_botv1` | -$493.00 | -$4.93 | -0.30 | 0.0% | 89.0% | -$49.64 | $604.40 | 0 | $0.0k | 87.0 | 0.0 | **87.0** |

---

## 3. Subset 2 Leaderboard (Risk-Governed / Balanced Portfolio — 21 Bots)

| Rank | Bot Name | Net PnL | Mean PnL | Sharpe | Win Rate | Loss Rate | Worst Loss | Max DD | Cust Trds | Cust Vol | PnL Pts | Vol Pts | Total Pts |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `Negi3BalancedWrongRemoved` | $27,731.00 | $277.31 | 0.45 | 3.0% | 34.0% | -$871.10 | $1,206.06 | 5,483 | $2,703.2k | 863.6 | 428.6 | **1,720.8** |
| **2** | `r3_max_pace` | $30,868.00 | $308.68 | 0.49 | 28.0% | 30.0% | -$1,271.33 | $1,980.81 | 4,021 | $1,758.6k | 1,000.0 | 285.7 | **1,642.8** |
| **3** | `NegiHard3Hardcode3` | $22,484.00 | $224.84 | 0.37 | 0.0% | 39.0% | -$1,224.54 | $1,635.35 | 10,741 | $5,413.8k | 681.8 | 464.3 | **1,610.4** |
| **4** | `NegiEndGamev3` | $27,517.00 | $275.17 | 0.45 | 6.0% | 35.0% | -$867.99 | $1,229.59 | 5,409 | $2,610.0k | 818.2 | 392.9 | **1,603.9** |
| **5** | `NegiCustomerNotionExploiter` | $4,392.00 | $43.92 | 0.20 | 0.0% | 48.0% | -$333.79 | $1,109.14 | 13,945 | $8,088.7k | 590.9 | 500.0 | **1,590.9** |
| **6** | `NegiConvservativeBalanced` | $26,814.00 | $268.14 | 0.42 | 13.0% | 37.0% | -$1,216.57 | $1,587.46 | 4,004 | $1,958.8k | 772.7 | 321.4 | **1,415.6** |
| **7** | `JSv2_2nd` | $26,792.00 | $267.92 | 0.48 | 2.0% | 36.0% | -$760.18 | $1,289.69 | 3,326 | $2,147.5k | 727.3 | 357.1 | **1,370.1** |
| **8** | `JSv2_3rd` | $29,969.00 | $299.69 | 0.51 | 11.0% | 33.0% | -$740.36 | $1,317.05 | 603 | $395.6k | 954.5 | 178.6 | **1,311.7** |
| **9** | `r3m1` | $29,395.00 | $293.95 | 0.47 | 17.0% | 32.0% | -$905.59 | $1,308.62 | 402 | $182.8k | 909.1 | 142.9 | **1,194.8** |
| **10** | `JSv5` | $12,940.00 | $129.40 | 0.47 | 0.0% | 45.0% | -$249.42 | $392.28 | 760 | $486.9k | 636.4 | 214.3 | **1,100.7** |
| **11** | `r3_cherry_champion` | $1,677.00 | $16.77 | 0.06 | 11.0% | 55.0% | -$370.00 | $2,046.63 | 725 | $526.7k | 545.5 | 250.0 | **1,009.7** |
| **12** | `bot2_basis_arb` | $998.00 | $9.98 | 0.99 | 4.0% | 13.0% | -$37.77 | $37.77 | 146 | $118.0k | 500.0 | 107.1 | **714.3** |
| **13** | `dp_adaptive` | $238.00 | $2.38 | 0.46 | 1.0% | 13.0% | -$16.68 | $29.30 | 107 | $109.5k | 454.6 | 71.4 | **597.4** |
| **14** | `ou_dp_safe_tiered` | $207.00 | $2.07 | 0.64 | 0.0% | 8.0% | -$8.10 | $12.56 | 66 | $74.6k | 409.1 | 35.7 | **480.5** |
| **15** | `bot_1_volume_chaser` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 340.9 | 0.0 | **340.9** |
| **15** | `dealer` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 340.9 | 0.0 | **340.9** |
| **17** | `pranay_starter_tight` | -$39.00 | -$0.39 | -0.14 | 0.0% | 26.0% | -$9.30 | $44.76 | 104 | $80.1k | 272.7 | 0.0 | **272.7** |
| **18** | `bot3` | -$135.00 | -$1.35 | -0.04 | 4.0% | 38.0% | -$101.43 | $473.81 | 158 | $130.2k | 227.3 | 0.0 | **227.3** |
| **19** | `abhinav_botv3_basis` | -$502.00 | -$5.02 | -0.31 | 0.0% | 90.0% | -$52.16 | $667.44 | 0 | $0.0k | 181.8 | 0.0 | **181.8** |
| **20** | `abhinav_botv2_dp_rival` | -$538.00 | -$5.38 | -0.32 | 0.0% | 90.0% | -$52.52 | $695.00 | 0 | $0.0k | 136.4 | 0.0 | **136.4** |
| **21** | `abhinav_botv4_bayesian_rival` | -$575.00 | -$5.75 | -0.33 | 0.0% | 90.0% | -$51.52 | $727.30 | 0 | $0.0k | 90.9 | 0.0 | **90.9** |

---

## 4. Key Performance Drivers & Top Bot Analysis

### Winner of Subset 1: `r3_rival_fixed_hi`
- **Total PnL:** $28,623.00 (Avg: $286.23/session)
- **Score:** 1779.7 pts | **Loss Rate:** 34.0% | **Worst Loss:** $-1330.40
- **Why it succeeded:** Superior customer adverse-selection shielding combined with aggressive quote extraction on safe un-informed customer flow. Maintained strong risk controls while competitors accumulated toxic inventory.

### Winner of Subset 2: `Negi3BalancedWrongRemoved`
- **Total PnL:** $27,731.00 (Avg: $277.31/session)
- **Score:** 1720.8 pts | **Loss Rate:** 34.0% | **Worst Loss:** $-871.10
- **Why it succeeded:** Highly disciplined inventory governance and dynamic spread adjustment. Safely minimized drawdowns across volatile sessions while steadily capturing risk-free dealer edge.

### Why Fragile Bots Struggled
- Bots with static spreads or unweighted customer models suffered severe adverse selection, especially when toxic customers traded large size (10 lots) into trending price action.
- Naive volume chasing without inventory penalties triggered steep inventory holding costs and negative terminal settlement liquidations.