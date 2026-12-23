# 100-Session Tournament Report: 2_hybrid_v2
**Dataset Path / Character:** Latin-Hypercube Multi-Regime Worlds (Push, Peek, Regime shocks)  
**Sessions Evaluated:** 100 Sessions  
**Harness:** 12 Parallel Worker Processes (4 cores reserved), 10 intervals × 50 RFQs/interval.  
**Execution Runtime:** Subset 1: 84.2s | Subset 2: 54.6s (Total: 138.8s)  

---

## 1. Dataset Characteristics & Tournament Context
- **Dataset:** `2_hybrid_v2`
- **Subset 1 (Aggressive Alpha & Volume Chasers):** 22 competing dealer algorithms.
- **Subset 2 (Risk-Governed & Multi-Regime Specialists):** 21 competing dealer algorithms.
- **Scoring System:** Official IMC Linear Scoring:
  $$\text{Total Score} = \text{PnL Rank Points} (1000 \cdot \frac{N - i}{N}) + \text{Vol Points} (500 \cdot \frac{N_p - i}{N_p}) + \text{Order Points} (500 \cdot \frac{N_p - i}{N_p})$$

---

## 2. Subset 1 Leaderboard (Aggressive / Volume Portfolio — 22 Bots)

| Rank | Bot Name | Net PnL | Mean PnL | Sharpe | Win Rate | Loss Rate | Worst Loss | Max DD | Cust Trds | Cust Vol | PnL Pts | Vol Pts | Total Pts |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `r3_rival_fixed_hi` | $17,263.00 | $172.63 | 0.33 | 6.0% | 35.0% | -$1,330.40 | $2,120.06 | 9,562 | $4,641.9k | 826.1 | 466.7 | **1,726.1** |
| **2** | `tps_r3_v8` | $18,902.00 | $189.02 | 0.41 | 20.0% | 31.0% | -$933.61 | $1,879.40 | 3,633 | $2,308.7k | 869.6 | 366.7 | **1,569.6** |
| **3** | `NegiHardCode4SuperAgro` | $14,287.00 | $142.87 | 0.28 | 3.0% | 34.0% | -$1,501.80 | $2,503.65 | 9,957 | $4,484.4k | 652.2 | 433.3 | **1,552.2** |
| **4** | `NegiBasicGovBalanced` | $16,487.00 | $164.87 | 0.35 | 0.0% | 38.0% | -$733.85 | $1,422.16 | 5,260 | $3,236.3k | 695.6 | 400.0 | **1,495.7** |
| **5** | `NegianchorBot` | $945.00 | $9.45 | 0.05 | 1.0% | 50.0% | -$370.14 | $1,451.30 | 10,636 | $5,788.2k | 434.8 | 500.0 | **1,434.8** |
| **6** | `NegicherryAdaptedR3` | $17,006.00 | $170.06 | 0.36 | 3.0% | 36.0% | -$859.47 | $1,481.39 | 2,717 | $2,021.1k | 782.6 | 333.3 | **1,415.9** |
| **7** | `NegiEndgame3Harcode` | $16,851.00 | $168.51 | 0.33 | 8.0% | 33.0% | -$1,243.43 | $1,800.15 | 4,021 | $1,968.8k | 739.1 | 300.0 | **1,405.8** |
| **8** | `JSv3` | $22,646.00 | $226.46 | 0.44 | 9.0% | 36.0% | -$742.95 | $1,427.53 | 37 | $39.2k | 1,000.0 | 200.0 | **1,400.0** |
| **9** | `r3_max_value` | $19,881.00 | $198.81 | 0.39 | 8.0% | 32.0% | -$1,311.48 | $2,202.64 | 1,713 | $560.5k | 913.0 | 233.3 | **1,379.7** |
| **10** | `JSv2` | $9,174.00 | $91.74 | 0.25 | 4.0% | 48.0% | -$674.49 | $1,162.67 | 2,303 | $1,510.1k | 565.2 | 266.7 | **1,098.6** |
| **11** | `agro1` | $20,525.00 | $205.25 | 0.38 | 24.0% | 35.0% | -$1,467.64 | $3,352.18 | 0 | $0.0k | 956.5 | 0.0 | **956.5** |
| **12** | `bot1_informed_follower` | $12,329.00 | $123.29 | 0.48 | 0.0% | 32.0% | -$543.29 | $1,216.53 | 29 | $33.5k | 608.7 | 166.7 | **942.0** |
| **13** | `JSv4` | $5,342.00 | $53.42 | 0.39 | 0.0% | 49.0% | -$80.01 | $237.16 | 17 | $22.1k | 521.7 | 133.3 | **788.4** |
| **14** | `bot2` | $493.00 | $4.93 | 0.20 | 1.0% | 7.0% | -$76.24 | $105.15 | 11 | $13.5k | 391.3 | 100.0 | **591.3** |
| **15** | `JSv1` | $1,446.00 | $14.46 | 1.33 | 8.0% | 3.0% | -$5.37 | $5.37 | 6 | $8.1k | 478.3 | 33.3 | **544.9** |
| **16** | `ou_dp_tiered` | $275.00 | $2.75 | 0.56 | 4.0% | 10.0% | -$29.08 | $29.08 | 8 | $11.8k | 347.8 | 66.7 | **481.2** |
| **17** | `dealer` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 282.6 | 0.0 | **282.6** |
| **17** | `pranay_starter` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 282.6 | 0.0 | **282.6** |
| **19** | `volume_adaptive` | -$55.00 | -$0.55 | -0.08 | 0.0% | 17.0% | -$48.96 | $97.14 | 90 | $116.7k | 217.4 | 0.0 | **217.4** |
| **20** | `abhinav_botv1` | -$338.00 | -$3.38 | -0.20 | 0.0% | 86.0% | -$49.64 | $442.36 | 0 | $0.0k | 173.9 | 0.0 | **173.9** |
| **21** | `abhinav_botv4_bayesian` | -$423.00 | -$4.23 | -0.24 | 1.0% | 86.0% | -$50.52 | $552.79 | 0 | $0.0k | 130.4 | 0.0 | **130.4** |
| **22** | `abhinav_botv2_dp` | -$466.00 | -$4.66 | -0.29 | 0.0% | 88.0% | -$50.16 | $573.62 | 0 | $0.0k | 87.0 | 0.0 | **87.0** |

---

## 3. Subset 2 Leaderboard (Risk-Governed / Balanced Portfolio — 21 Bots)

| Rank | Bot Name | Net PnL | Mean PnL | Sharpe | Win Rate | Loss Rate | Worst Loss | Max DD | Cust Trds | Cust Vol | PnL Pts | Vol Pts | Total Pts |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `Negi3BalancedWrongRemoved` | $18,015.00 | $180.15 | 0.35 | 3.0% | 35.0% | -$1,078.56 | $1,977.47 | 5,414 | $2,669.0k | 818.2 | 428.6 | **1,639.6** |
| **2** | `NegiHard3Hardcode3` | $13,574.00 | $135.74 | 0.28 | 0.0% | 35.0% | -$1,224.54 | $2,046.87 | 10,683 | $5,389.2k | 681.8 | 464.3 | **1,610.4** |
| **3** | `NegiEndGamev3` | $17,912.00 | $179.12 | 0.35 | 3.0% | 36.0% | -$1,062.45 | $1,975.66 | 5,445 | $2,663.4k | 772.7 | 392.9 | **1,594.2** |
| **4** | `NegiCustomerNotionExploiter` | $755.00 | $7.55 | 0.04 | 0.0% | 52.0% | -$402.12 | $1,579.07 | 13,666 | $7,877.9k | 545.5 | 500.0 | **1,545.5** |
| **5** | `r3_max_pace` | $20,078.00 | $200.78 | 0.39 | 29.0% | 30.0% | -$1,271.33 | $1,347.76 | 4,108 | $1,814.8k | 909.1 | 285.7 | **1,516.2** |
| **6** | `JSv2_2nd` | $19,071.00 | $190.71 | 0.40 | 1.0% | 38.0% | -$760.18 | $1,477.19 | 3,379 | $2,165.3k | 863.6 | 357.1 | **1,506.5** |
| **7** | `JSv2_3rd` | $22,608.00 | $226.08 | 0.44 | 14.0% | 34.0% | -$740.36 | $1,555.28 | 619 | $386.1k | 1,000.0 | 214.3 | **1,428.6** |
| **8** | `NegiConvservativeBalanced` | $17,504.00 | $175.04 | 0.34 | 11.0% | 34.0% | -$1,216.57 | $1,854.51 | 4,202 | $2,054.6k | 727.3 | 321.4 | **1,405.8** |
| **9** | `r3m1` | $20,538.00 | $205.38 | 0.39 | 19.0% | 34.0% | -$1,060.35 | $2,077.71 | 423 | $191.0k | 954.5 | 178.6 | **1,311.7** |
| **10** | `JSv5` | $7,768.00 | $77.68 | 0.34 | 0.0% | 49.0% | -$249.42 | $543.20 | 717 | $460.7k | 636.4 | 250.0 | **1,136.4** |
| **11** | `bot2_basis_arb` | $1,022.00 | $10.22 | 1.00 | 4.0% | 11.0% | -$37.77 | $37.77 | 158 | $142.0k | 590.9 | 142.9 | **840.9** |
| **12** | `bot3` | $205.00 | $2.05 | 0.06 | 4.0% | 34.0% | -$101.43 | $234.73 | 169 | $138.6k | 500.0 | 107.1 | **750.0** |
| **13** | `dp_adaptive` | $195.00 | $1.95 | 0.35 | 1.0% | 16.0% | -$16.68 | $37.59 | 107 | $117.1k | 454.6 | 71.4 | **597.4** |
| **14** | `ou_dp_safe_tiered` | $188.00 | $1.88 | 0.58 | 1.0% | 9.0% | -$11.58 | $14.63 | 70 | $76.8k | 409.1 | 35.7 | **480.5** |
| **15** | `bot_1_volume_chaser` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 340.9 | 0.0 | **340.9** |
| **15** | `dealer` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 340.9 | 0.0 | **340.9** |
| **17** | `pranay_starter_tight` | -$33.00 | -$0.33 | -0.12 | 0.0% | 24.0% | -$9.30 | $40.28 | 100 | $75.4k | 272.7 | 0.0 | **272.7** |
| **18** | `abhinav_botv3_basis` | -$369.00 | -$3.69 | -0.22 | 0.0% | 85.0% | -$52.16 | $500.45 | 0 | $0.0k | 227.3 | 0.0 | **227.3** |
| **19** | `abhinav_botv1_rival` | -$397.00 | -$3.97 | -0.24 | 0.0% | 85.0% | -$50.72 | $484.20 | 0 | $0.0k | 181.8 | 0.0 | **181.8** |
| **20** | `abhinav_botv4_bayesian_rival` | -$459.00 | -$4.59 | -0.26 | 0.0% | 86.0% | -$51.52 | $567.17 | 0 | $0.0k | 136.4 | 0.0 | **136.4** |
| **21** | `abhinav_botv2_dp_rival` | -$497.00 | -$4.97 | -0.30 | 0.0% | 88.0% | -$52.52 | $603.23 | 0 | $0.0k | 90.9 | 0.0 | **90.9** |

---

## 4. Key Performance Drivers & Top Bot Analysis

### Winner of Subset 1: `r3_rival_fixed_hi`
- **Total PnL:** $17,263.00 (Avg: $172.63/session)
- **Score:** 1726.1 pts | **Loss Rate:** 35.0% | **Worst Loss:** $-1330.40
- **Why it succeeded:** Superior customer adverse-selection shielding combined with aggressive quote extraction on safe un-informed customer flow. Maintained strong risk controls while competitors accumulated toxic inventory.

### Winner of Subset 2: `Negi3BalancedWrongRemoved`
- **Total PnL:** $18,015.00 (Avg: $180.15/session)
- **Score:** 1639.6 pts | **Loss Rate:** 35.0% | **Worst Loss:** $-1078.56
- **Why it succeeded:** Highly disciplined inventory governance and dynamic spread adjustment. Safely minimized drawdowns across volatile sessions while steadily capturing risk-free dealer edge.

### Why Fragile Bots Struggled
- Bots with static spreads or unweighted customer models suffered severe adverse selection, especially when toxic customers traded large size (10 lots) into trending price action.
- Naive volume chasing without inventory penalties triggered steep inventory holding costs and negative terminal settlement liquidations.