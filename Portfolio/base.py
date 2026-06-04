import pandas as pd
import numpy as np
import pickle


class Portfolio:

    def __init__(self, rcov_path: str, returns_path: str, fee_rate: float = 0.001):
        self.daily_rcov, self.daily_returns = self._load(rcov_path, returns_path)
        self.fee_rate = fee_rate
        self.port_returns: pd.Series | None = None
        self.weights: pd.DataFrame = None
        self.turnover: pd.Series | None = None

    def _load(self, rcov_path: str, returns_path: str) -> tuple[dict, pd.DataFrame]:
        with open(rcov_path, "rb") as f:
            daily_rcov = pickle.load(f)

        log_returns = pd.read_csv(returns_path)
        log_returns["timestamp"] = pd.to_datetime(log_returns["timestamp"], utc=True)
        log_returns = log_returns.set_index("timestamp")
        log_returns.index = log_returns.index.tz_convert("America/New_York")

        daily_returns = log_returns.groupby(log_returns.index.date).sum()
        daily_returns.index = pd.to_datetime(daily_returns.index)

        return daily_rcov, daily_returns

    def _weights(self, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
        # Minimum Variance Portfolio  
        cov_inv = np.linalg.pinv(cov)
        num = cov_inv @ np.ones(len(mu))
        den = np.ones(len(num)).T @ cov_inv @ np.ones(len(mu))
        w = num / den
        return w
        
    def sharpe(self, periods_per_year: int = 252) -> float:
        if self.port_returns is None:
            raise RuntimeError("Call run() before sharpe()")
        std = self.port_returns.std()
        return (self.port_returns.mean() / std) * np.sqrt(periods_per_year) if std > 0 else np.nan

    def summary(self) -> None:
        if self.port_returns is None:
            raise RuntimeError("Call run() before summary()")
        print(f"Realized Sharpe:   {self.sharpe():.4f}")
        print(f"Daily mean return: {self.port_returns.mean():.6f}")
        print(f"Daily vol:         {self.port_returns.std():.6f}")
        print(f"Trading days:      {len(self.port_returns)}")
        print(f"Cumulative return: {np.exp(self.port_returns.sum()) - 1:.2%}")
        print(f"Avg daily turnover:{self.turnover.mean():.4f}")
        print(f"Fee rate:          {self.fee_rate:.4%}")
        print(self.weights.describe())

    def run(self) -> pd.Series:
        dates = sorted(self.daily_rcov.keys())
        symbols = self.daily_returns.columns.tolist()
        returns, index, turnovers = [], [], []
        weights = {}
        prev_w = np.zeros(len(symbols))

        for i, today in enumerate(dates[:-1]):
            tomorrow = dates[i + 1]
            today_ts = pd.Timestamp(today)
            tomorrow_ts = pd.Timestamp(tomorrow)

            past = self.daily_returns.loc[self.daily_returns.index <= today_ts, symbols]
            if len(past) < 2 or tomorrow_ts not in self.daily_returns.index:
                continue

            mu = past.mean().values
            cov = self.daily_rcov[today].loc[symbols, symbols].values
            w = self._weights(mu, cov)

            turnover = np.abs(w - prev_w).sum()
            fee = turnover * self.fee_rate
            prev_w = w

            gross = w @ self.daily_returns.loc[tomorrow_ts, symbols].values
            returns.append(gross - fee)
            index.append(tomorrow_ts)
            turnovers.append(turnover)
            weights[tomorrow_ts] = pd.Series(w, index=symbols)

        self.port_returns = pd.Series(returns, index=index, name="portfolio_return")
        self.weights = pd.DataFrame(weights).T
        self.turnover = pd.Series(turnovers, index=index, name="turnover")
        return self.port_returns

def main():
    p = Portfolio(
        rcov_path="data/clean/daily_rcov.pkl",
        returns_path="data/clean/log_returns_1min.csv",
    )
    p.run()
    p.summary()

if __name__ == "__main__":
    main()
