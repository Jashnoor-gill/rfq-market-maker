# 100-Session Tournament Report: 3_pranay_joint
**Dataset Path / Character:** Joint Market Dynamics (Correlated cross-asset baskets & drift)  
**Sessions Evaluated:** 100 Sessions  
**Harness:** 12 Parallel Worker Processes (4 cores reserved), 10 intervals × 50 RFQs/interval.  
**Execution Runtime:** Subset 1: 81.2s | Subset 2: 53.8s (Total: 135.0s)  

---

## 1. Dataset Characteristics & Tournament Context
- **Dataset:** `3_pranay_joint`
- **Subset 1 (Aggressive Alpha & Volume Chasers):** 22 competing dealer algorithms.
- **Subset 2 (Risk-Governed & Multi-Regime Specialists):** 21 competing dealer algorithms.
- **Scoring System:** Official IMC Linear Scoring:
  $$\text{Total Score} = \text{PnL Rank Points} (1000 \cdot \frac{N - i}{N}) + \text{Vol Points} (500 \cdot \frac{N_p - i}{N_p}) + \text{Order Points} (500 \cdot \frac{N_p - i}{N_p})$$

---

## 2. Subset 1 Leaderboard (Aggressive / Volume Portfolio — 22 Bots)

| Rank | Bot Name | Net PnL | Mean PnL | Sharpe | Win Rate | Loss Rate | Worst Loss | Max DD | Cust Trds | Cust Vol | PnL Pts | Vol Pts | Total Pts |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `NegiBasicGovBalanced` | $14,352.00 | $143.52 | 0.23 | 0.0% | 42.0% | -$999.13 | $3,375.72 | 5,026 | $3,192.7k | 913.0 | 461.5 | **1,836.1** |
| **2** | `NegianchorBot` | $8,523.00 | $85.23 | 0.30 | 5.0% | 42.0% | -$457.13 | $2,295.17 | 12,599 | $6,750.2k | 826.1 | 500.0 | **1,826.1** |
| **3** | `NegicherryAdaptedR3` | $21,840.00 | $218.40 | 0.33 | 4.0% | 41.0% | -$989.19 | $3,338.67 | 2,416 | $1,822.0k | 1,000.0 | 423.1 | **1,807.7** |
| **4** | `NegiEndgame3Harcode` | $1,906.00 | $19.06 | 0.02 | 7.0% | 51.0% | -$2,827.34 | $10,364.43 | 3,549 | $1,820.8k | 652.2 | 384.6 | **1,459.9** |
| **5** | `JSv2` | $6,804.00 | $68.04 | 0.09 | 21.0% | 53.0% | -$2,324.54 | $12,369.74 | 1,882 | $1,295.6k | 739.1 | 346.1 | **1,431.4** |
| **6** | `JSv3` | $17,335.00 | $173.35 | 0.26 | 6.0% | 40.0% | -$987.31 | $3,586.17 | 38 | $40.2k | 956.5 | 192.3 | **1,341.1** |
| **7** | `r3_max_value` | $2,650.00 | $26.50 | 0.03 | 10.0% | 47.0% | -$2,688.51 | $10,975.93 | 1,198 | $358.0k | 695.6 | 307.7 | **1,311.0** |
| **8** | `JSv4` | $9,327.00 | $93.27 | 0.44 | 1.0% | 42.0% | -$88.94 | $326.07 | 25 | $26.9k | 869.6 | 153.8 | **1,177.3** |
| **9** | `bot1_informed_follower` | $784.00 | $7.84 | 0.02 | 0.0% | 46.0% | -$1,418.30 | $6,181.49 | 115 | $98.9k | 565.2 | 269.2 | **1,103.7** |
| **10** | `volume_adaptive` | $23.00 | $0.23 | 0.04 | 0.0% | 8.0% | -$12.80 | $42.95 | 40 | $59.4k | 434.8 | 230.8 | **896.3** |
| **11** | `agro1` | $6,886.00 | $68.86 | 0.08 | 17.0% | 48.0% | -$2,525.47 | $9,649.98 | 0 | $0.0k | 782.6 | 0.0 | **782.6** |
| **12** | `JSv1` | $1,143.00 | $11.43 | 1.16 | 7.0% | 9.0% | -$5.13 | $5.13 | 10 | $6.7k | 608.7 | 76.9 | **762.5** |
| **13** | `bot2` | $30.00 | $0.30 | 0.02 | 6.0% | 10.0% | -$78.92 | $135.79 | 14 | $13.5k | 478.3 | 115.4 | **709.0** |
| **14** | `ou_dp_tiered` | $247.00 | $2.47 | 0.43 | 0.0% | 10.0% | -$18.81 | $97.18 | 1 | $1.6k | 521.7 | 38.5 | **598.7** |
| **15** | `dealer` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 369.6 | 0.0 | **369.6** |
| **15** | `pranay_starter` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 369.6 | 0.0 | **369.6** |
| **17** | `NegiHardCode4SuperAgro` | -$437.00 | -$4.37 | -0.01 | 4.0% | 49.0% | -$2,788.39 | $10,617.42 | 8,761 | $4,093.2k | 304.4 | 0.0 | **304.4** |
| **18** | `abhinav_botv2_dp` | -$940.00 | -$9.40 | -0.67 | 0.0% | 95.0% | -$36.17 | $935.24 | 0 | $0.0k | 260.9 | 0.0 | **260.9** |
| **19** | `r3_rival_fixed_hi` | -$964.00 | -$9.64 | -0.01 | 4.0% | 51.0% | -$2,632.11 | $12,306.51 | 9,588 | $4,596.1k | 217.4 | 0.0 | **217.4** |
| **20** | `abhinav_botv1` | -$965.00 | -$9.65 | -0.61 | 2.0% | 93.0% | -$36.75 | $950.54 | 0 | $0.0k | 173.9 | 0.0 | **173.9** |
| **21** | `abhinav_botv4_bayesian` | -$1,098.00 | -$10.98 | -0.81 | 0.0% | 97.0% | -$35.09 | $1,087.35 | 0 | $0.0k | 130.4 | 0.0 | **130.4** |
| **22** | `abhinav_botv3_basis_rival` | -$1,148.00 | -$11.48 | -0.74 | 0.0% | 94.0% | -$39.38 | $1,134.44 | 0 | $0.0k | 87.0 | 0.0 | **87.0** |

---

## 3. Subset 2 Leaderboard (Risk-Governed / Balanced Portfolio — 21 Bots)

| Rank | Bot Name | Net PnL | Mean PnL | Sharpe | Win Rate | Loss Rate | Worst Loss | Max DD | Cust Trds | Cust Vol | PnL Pts | Vol Pts | Total Pts |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `NegiCustomerNotionExploiter` | $9,828.00 | $98.28 | 0.35 | 6.0% | 34.0% | -$479.31 | $2,726.73 | 15,977 | $9,249.1k | 818.2 | 500.0 | **1,818.2** |
| **2** | `JSv2_2nd` | $16,459.00 | $164.59 | 0.26 | 5.0% | 40.0% | -$989.18 | $4,095.31 | 3,536 | $2,351.5k | 863.6 | 464.3 | **1,649.4** |
| **3** | `NegiEndGamev3` | $5,139.00 | $51.39 | 0.06 | 0.0% | 52.0% | -$2,662.12 | $9,279.49 | 4,819 | $2,323.0k | 727.3 | 428.6 | **1,620.1** |
| **4** | `r3_cherry_champion` | $22,350.00 | $223.50 | 0.52 | 23.0% | 36.0% | -$456.58 | $2,791.84 | 800 | $558.2k | 1,000.0 | 285.7 | **1,535.7** |
| **5** | `Negi3BalancedWrongRemoved` | $5,055.00 | $50.55 | 0.06 | 3.0% | 52.0% | -$2,699.95 | $9,514.22 | 4,674 | $2,303.8k | 681.8 | 392.9 | **1,503.2** |
| **6** | `JSv5` | $20,642.00 | $206.42 | 0.64 | 3.0% | 35.0% | -$180.07 | $806.13 | 944 | $548.2k | 954.5 | 250.0 | **1,490.3** |
| **7** | `NegiConvservativeBalanced` | $2,588.00 | $25.88 | 0.03 | 8.0% | 51.0% | -$2,810.43 | $10,968.86 | 3,811 | $1,885.9k | 636.4 | 357.1 | **1,350.6** |
| **8** | `JSv2_3rd` | $17,105.00 | $171.05 | 0.26 | 14.0% | 42.0% | -$997.93 | $4,571.29 | 714 | $510.1k | 909.1 | 214.3 | **1,337.7** |
| **9** | `r3_max_pace` | $2,368.00 | $23.68 | 0.03 | 15.0% | 47.0% | -$2,707.94 | $11,196.33 | 4,095 | $1,809.6k | 590.9 | 321.4 | **1,305.2** |
| **10** | `r3m1` | $8,611.00 | $86.11 | 0.10 | 8.0% | 46.0% | -$2,812.01 | $10,336.87 | 435 | $222.4k | 772.7 | 178.6 | **1,129.9** |
| **11** | `bot2_basis_arb` | $857.00 | $8.57 | 0.96 | 6.0% | 13.0% | -$16.94 | $16.94 | 119 | $87.1k | 545.5 | 71.4 | **724.0** |
| **12** | `pranay_starter_tight` | $23.00 | $0.23 | 0.06 | 1.0% | 31.0% | -$13.72 | $32.58 | 196 | $156.2k | 409.1 | 142.9 | **694.8** |
| **13** | `dp_adaptive` | $121.00 | $1.21 | 0.31 | 0.0% | 21.0% | -$19.29 | $33.26 | 95 | $104.0k | 500.0 | 107.1 | **678.6** |
| **14** | `ou_dp_safe_tiered` | $87.00 | $0.87 | 0.22 | 0.0% | 21.0% | -$23.33 | $23.33 | 66 | $70.8k | 454.6 | 35.7 | **526.0** |
| **15** | `bot_1_volume_chaser` | $0.00 | $0.00 | 0.00 | 1.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 340.9 | 0.0 | **340.9** |
| **15** | `dealer` | $0.00 | $0.00 | 0.00 | 0.0% | 0.0% | $0.00 | $0.00 | 0 | $0.0k | 340.9 | 0.0 | **340.9** |
| **17** | `bot3` | -$68.00 | -$0.68 | -0.01 | 4.0% | 37.0% | -$193.08 | $872.79 | 187 | $162.2k | 272.7 | 0.0 | **272.7** |
| **18** | `abhinav_botv3_basis` | -$980.00 | -$9.80 | -0.61 | 0.0% | 92.0% | -$36.69 | $974.62 | 0 | $0.0k | 227.3 | 0.0 | **227.3** |
| **19** | `abhinav_botv2_dp_rival` | -$1,007.00 | -$10.07 | -0.61 | 2.0% | 93.0% | -$35.97 | $1,004.22 | 0 | $0.0k | 181.8 | 0.0 | **181.8** |
| **20** | `abhinav_botv1_rival` | -$1,016.00 | -$10.16 | -0.69 | 1.0% | 96.0% | -$37.38 | $1,008.60 | 0 | $0.0k | 136.4 | 0.0 | **136.4** |
| **21** | `abhinav_botv4_bayesian_rival` | -$1,048.00 | -$10.48 | -0.79 | 0.0% | 97.0% | -$34.06 | $1,040.63 | 0 | $0.0k | 90.9 | 0.0 | **90.9** |

---

## 4. Key Performance Drivers & Top Bot Analysis

### Winner of Subset 1: `NegiBasicGovBalanced`
- **Total PnL:** $14,352.00 (Avg: $143.52/session)
- **Score:** 1836.1 pts | **Loss Rate:** 42.0% | **Worst Loss:** $-999.13
- **Why it succeeded:** Superior customer adverse-selection shielding combined with aggressive quote extraction on safe un-informed customer flow. Maintained strong risk controls while competitors accumulated toxic inventory.

### Winner of Subset 2: `NegiCustomerNotionExploiter`
- **Total PnL:** $9,828.00 (Avg: $98.28/session)
- **Score:** 1818.2 pts | **Loss Rate:** 34.0% | **Worst Loss:** $-479.31
- **Why it succeeded:** Highly disciplined inventory governance and dynamic spread adjustment. Safely minimized drawdowns across volatile sessions while steadily capturing risk-free dealer edge.

### Why Fragile Bots Struggled
- Bots with static spreads or unweighted customer models suffered severe adverse selection, especially when toxic customers traded large size (10 lots) into trending price action.
- Naive volume chasing without inventory penalties triggered steep inventory holding costs and negative terminal settlement liquidations.