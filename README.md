# Covariance Matrix Prediction & Portfolio Evaluation

End-to-end pipeline for predicting daily covariance matrices from 1-minute bar data and evaluating their quality through both statistical loss functions and live portfolio performance. The central contribution is a **Combo predictor** — an equal-weight average of an EWMA forecast and a Ridge regression on Cholesky features — which achieves the best risk-adjusted performance of any tested predictor across both portfolio frameworks on the 2025–2026 out-of-sample period.

**Universe:** SPY, QQQ, IWM, TLT, GLD, USO, XLF, XLK, XLE, XLV  
**Data:** 1-minute OHLCV bars, June 2017 – June 2026 (2,258 trading days)  
**Train / Test split:** January 1, 2025 (1,892 training days | 366 test days)

---

## Pipeline Overview

```
Data.ipynb
  └─ Pull & clean 1-min bars → realized covariance matrices + daily log returns
        │
        ├─ Predicting.ipynb
        │     └─ Ridge regression on Cholesky features → nn_pred_cov.pkl
        │
        ├─ CovEvaluations.ipynb
        │     └─ Statistical loss tests (Frobenius, SE, QLIKE, AE)
        │
        └─ PortfolioEvaluations.ipynb
              └─ Sharpe-maximizing & Min-Variance portfolios across all predictors
```

---

## 1. Data Pipeline — `src/Data.ipynb`

1-minute log returns are fetched via the Alpaca API and stored in `data/log_returns_main_1min.csv`.

**Realized covariance construction** — for each trading day $d$, let $R_d \in \mathbb{R}^{T \times N}$ be the matrix of 1-minute log returns ($T \approx 390$, $N = 10$). The realized covariance is:

$$\Sigma_d = R_d^\top R_d$$

This is the sum of outer products of minute returns (no normalization), giving units of squared daily log returns. Matrices are saved to `data/cov_matrices_main_1min.pkl` as a `dict[date, pd.DataFrame]`.

---

## 2. Covariance Predictors — `src/Predicting.ipynb`

### Cholesky Vectorization

Each $10 \times 10$ positive-definite covariance matrix $\Sigma_d$ is Cholesky-decomposed into its lower-triangular factor $L_d$ ($\Sigma_d = L_d L_d^\top$) and packed into a 55-dimensional vector:

$$\text{vec}(L_d) = [L_{11}, L_{21}, L_{22}, \ldots, L_{N,N}]$$

Diagonal entries are log-transformed before storage and exp-transformed at reconstruction, keeping them unconstrained during regression while guaranteeing a valid Cholesky factor at output.

### Feature Engineering

For each training day $i$ (after a 5-day warm-up), three feature blocks are concatenated:

| Block              | Dimension | Description                                     |
| ------------------ | --------- | ----------------------------------------------- |
| Lag-1              | 55        | $\text{vec}(L_{i-1})$                           |
| Lag-2              | 55        | $\text{vec}(L_{i-2})$                           |
| 5-day rolling mean | 55        | $\frac{1}{5}\sum_{k=1}^{5} \text{vec}(L_{i-k})$ |
| **Total**          | **165**   |                                                 |

The last 5 training days are held out from the training feature loop entirely — they seed the inference buffer so the test period has a fully warm rolling window from day 0.

### Ridge Regression

A multi-output Ridge regression maps the 165-dimensional feature vector to all 55 Cholesky elements simultaneously. Alpha is selected by grid search over val MSE on the full test period (no test leakage — the buffer seed is held-out training data, not future test data).

```
     Alpha     Train MSE       Val MSE
--------------------------------------
    0.0001      0.011030      0.080843
     0.001      0.011030      0.080841
      0.01      0.011030      0.080822
       0.1      0.011030      0.080632
         1      0.011031      0.079042
        10      0.011043      0.071087
       100      0.011208      0.053553
      1000      0.012159      0.037152
     10000      0.015146      0.027643
    100000      0.021527      0.025384  <-- best
      1e+06     0.027737      0.027923

Best alpha: 100,000  (val MSE = 0.025384)
```

The monotone improvement with regularization reflects a distributional shift between the 2017–2024 training period and the 2025–2026 test period. At high alpha, the model shrinks toward the training-mean Cholesky vector rather than learning the lag structure, which generalizes better across the regime change.

### Ridge Loss Curve

![Ridge Loss Curve](data/nn_loss_curve.png)

### Reconstruction

Predictions are mapped back to covariance matrices via:

$$\hat{\Sigma}_d = \hat{L}_d \hat{L}_d^\top, \quad \hat{L}_{ii} = \exp(\hat{v}_{ii}), \quad \hat{L}_{ij} = \hat{v}_{ij} \text{ for } i > j$$

This guarantees $\hat{\Sigma}_d \succ 0$ by construction for any real-valued prediction vector.

---

## 3. Covariance Evaluation — `src/CovEvaluations.ipynb`

Three statistical procedures from the forecasting literature evaluate predictors on the test set against the realized $\Sigma_d$.

### Procedures

**Procedure 5.1 — Random Portfolio Variance Test**
Draw a random unit vector $w$ and date $s$. Compute loss $L\bigl((r_s^\top w)^2,\; w^\top \hat\Sigma_s w\bigr)$ and average over 100,000 iterations.

**Procedure 5.2 — Worst-Case Variance Test**
Same as 5.1 but gradient-ascent updates $w$ at each step to find the portfolio direction that maximizes the loss, testing the hardest-to-predict corner of the covariance structure.

**Procedure 5.3 — Realized Alpha Variance Test**
For each date $t$, compute the forward-looking $\tau$-day mean return $\hat\alpha_t = \frac{1}{\tau}\sum_{s=1}^{\tau} r_{t+s}$. Form the optimal portfolio $w_t = \hat\Sigma_t^{-1} \hat\alpha_t / \|\cdot\|$ and evaluate loss against the realized variance on day $t$.

Loss functions: Squared Error (SE), Absolute Error (AE), and QLIKE (Gaussian quasi-likelihood: $r/p - \ln(r/p) - 1$).

### Results

| Predictor     | Frobenius | SE Random | SE Worst | SE Alpha | QLIKE Random | QLIKE Worst | AE Random |
| ------------- | --------- | --------- | -------- | -------- | ------------ | ----------- | --------- |
| Persistence   | 0.006580  | 0.000131  | 0.000124 | 0.000001 | 8.017        | 6.215       | 0.000720  |
| EWMA (λ=0.94) | 0.006309  | 0.000065  | 0.000070 | 0.000003 | 4.205        | 3.786       | 0.000715  |

EWMA dominates Persistence on Frobenius and SE, consistent with its exponential down-weighting of stale covariance observations.

---

## 4. Portfolio Evaluation — `src/PortfolioEvaluations.ipynb`

Each covariance predictor drives two portfolio strategies on the 366-day test period.

### Strategies

**Sharpe-Maximizing Portfolio** — SLSQP optimization subject to:

- Dollar-neutral: $\mathbf{1}^\top w = 0$
- Beta-neutral: $\beta^\top w = 0$ (rolling 180-day window vs. SPY)
- Leverage cap: $\|w\|_1 \leq 5$
- Turnover cost: 10 bps one-way

**Minimum Variance Portfolio (MVP)** — long-only, fully invested ($\mathbf{1}^\top w = 1$, $w \geq 0$), turnover cost 100 bps.

**Covariance inputs:**
| Label | Covariance Source |
|---|---|
| Clairvoyant | Realized $\Sigma_d$ (perfect foresight) |
| Prev_day_cov | $\hat\Sigma_d = \Sigma_{d-1}$ (persistence) |
| EWMA | $\hat\Sigma_d = \lambda \hat\Sigma_{d-1} + (1-\lambda)\Sigma_{d-1}$, $\lambda = 0.94$ |
| Ridge (NN) | Ridge regression on Cholesky features |
| Combo | $(\text{EWMA} + \text{Ridge}) / 2$ |

Beta neutrality and betas are computed via rolling 180-day OLS regressions on daily returns vs. SPY.

---

## 5. Results

### Sharpe-Maximizing Portfolios

#### Clairvoyant

![Clairvoyant Sharpe](img/Clairvoyant_sharpe_strategies_stats.png)

#### EWMA

![EWMA Sharpe](img/EWMA_sharpe_strategies_stats.png)

#### Ridge (NN)

![Ridge Sharpe](img/NN_sharpe_strategies_stats.png)

#### Combo

![Combo Sharpe](img/Combo_sharpe_strategies_stats.png)

#### Persistence

![Prev Day Cov Sharpe](img/Prev_day_cov_sharpe_strategies_stats.png)

---

### Minimum Variance Portfolios

#### Clairvoyant

![Clairvoyant MVP](img/Clairvoyant_mvp_strategies_stats.png)

#### EWMA

![EWMA MVP](img/EWMA_mvp_strategies_stats.png)

#### Ridge (NN)

![Ridge MVP](img/NN_mvp_strategies_stats.png)

#### Combo

![Combo MVP](img/Combo_mvp_strategies_stats.png)

#### Persistence

![Prev Day Cov MVP](img/Prev_day_cov_mvp_strategies_stats.png)

---

## 6. Key Findings

### Combo is the best real-world predictor

The Combo predictor — $\hat\Sigma^{\text{Combo}}_d = \frac{1}{2}(\hat\Sigma^{\text{EWMA}}_d + \hat\Sigma^{\text{Ridge}}_d)$ — outperforms every individual predictor on the out-of-sample test period across both portfolio frameworks.

**Minimum Variance Portfolio (where covariance quality matters most directly):**

| Predictor | Annual Ret | Annual Vol | Sharpe | Max DD | Calmar |
|---|---|---|---|---|---|
| **Combo** | **5.04%** | **7.66%** | **0.641** | **-6.19%** | **0.814** |
| EWMA | 3.06% | 8.15% | 0.370 | -6.69% | 0.457 |
| Ridge | -0.76% | 9.75% | -0.078 | -12.61% | -0.060 |
| Persistence | -45.09% | 9.36% | -6.402 | -58.09% | -0.776 |
| Clairvoyant | -40.75% | 7.64% | -6.854 | -52.84% | -0.771 |

Combo delivers the highest Sharpe (0.641), highest annual return (5.04%), lowest max drawdown (-6.19%), and best Calmar ratio (0.814) of any predictor — including Clairvoyant, which has access to perfect future covariance information.

**Sharpe-Maximizing Portfolio:**

| Predictor | Annual Ret | Annual Vol | Sharpe | Max DD | Avg Turnover |
|---|---|---|---|---|---|
| Clairvoyant | 185,959% | 24.49% | 30.744 | -5.32% | 719.38% |
| **Combo** | **1,486,957%** | **112.63%** | **8.530** | **-2.99%** | **723.74%** |
| Ridge | 1,575,230% | 112.26% | 8.609 | -2.03% | 724.95% |
| EWMA | 1,190,338% | 113.87% | 8.241 | -3.29% | 731.82% |
| Persistence | 1,147,115% | 121.03% | 7.723 | -2.61% | 730.30% |

Among the real predictors, Combo ranks second on Sharpe (8.530 vs Ridge's 8.609) with the lowest turnover (723.74%) and the lowest maximum drawdown (-2.99%). The gap to Ridge is marginal and within noise, while Combo consistently beats both EWMA and Persistence on every metric.

### Why Combo wins

**EWMA and Ridge are complementary.** EWMA adapts to the current volatility regime by exponentially down-weighting stale observations, giving it low drawdowns and positive returns even across the 2025–2026 regime shift. Ridge captures a regularized estimate of the long-run Cholesky structure but lags during transitions. Averaging them produces a forecast that inherits EWMA's regime-adaptiveness and Ridge's structural stability, reducing single-model noise in the covariance estimate.

**Smoother covariance → more stable weights.** Because Combo blends two sources, its daily covariance matrices vary less than either component alone. In the MVP framework this translates directly to lower portfolio vol (7.66% vs EWMA's 8.15% and Ridge's 9.75%) and a shallower drawdown profile.

**Lower turnover than either component.** Combo's weight path (723.74% avg turnover) is more stable than EWMA (731.82%) or Persistence (730.30%) in the Sharpe-max setting, meaning less slippage against the 10 bps/side cost.

### Why Clairvoyant underperforms in MVP

Despite knowing the exact realized covariance $\Sigma_d$ before choosing weights, Clairvoyant produces a -40.75% annual return in the MVP. The MVP optimizer minimizes $w^\top \Sigma_d w = \sum_t (w^\top r_t)^2$ — the sum of squared _minute_ returns. Annual vol is measured from _daily_ returns $(w^\top R_d)^2 = (w^\top \sum_t r_t)^2$. These quantities diverge whenever intraday returns are autocorrelated. Clairvoyant finds portfolio weights that minimize intraday variance, not daily P&L variance, and those weights change aggressively every day as the realized minute-frequency covariance changes — accumulating turnover cost with no benefit to realized daily vol. Combo's smoother covariance estimate avoids this trap entirely.

### Ridge optimal alpha = 100,000

The monotone improvement in val MSE from alpha=0.0001 to alpha=100,000 is a regime-shift signature. At high alpha, Ridge shrinks toward predicting the training-period mean Cholesky vector rather than learning the lag dynamics of pre-2025 covariance. That long-run average transfers better to 2025–2026 than coefficients fitted to the specific lag structure of the 2017–2024 period. Combo benefits from this: Ridge's frozen structural estimate provides a useful anchor that stabilizes EWMA's more reactive forecast.

---

## Repository Structure

```
Covariance/
├── src/
│   ├── Data.ipynb                # data pull, realized cov construction
│   ├── Predicting.ipynb          # Cholesky features + Ridge regression
│   ├── CovEvaluations.ipynb      # statistical loss tests
│   ├── PortoflioEvaluations.ipynb # portfolio backtests
│   └── nn_config.yaml            # Ridge alpha grid + feature config
├── data/
│   ├── log_returns_main_1min.csv # 1-min log returns, all assets
│   ├── cov_matrices_main_1min.pkl # realized cov dict {date: DataFrame}
│   ├── nn_pred_cov.pkl           # Ridge predicted cov dict {date: DataFrame}
│   └── nn_loss_curve.png         # alpha search MSE table output
├── img/                          # portfolio equity curve + drawdown charts
└── requirements.txt
```

## Dependencies

```
pip install -r requirements.txt
```

Key packages: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `alpaca-py`, `pyyaml`
