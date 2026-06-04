import pandas as pd
import numpy as np
from zoneinfo import ZoneInfo

SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "USO", "XLF", "XLK", "XLE", "XLV"]


def load_and_filter(symbol: str) -> pd.Series:
    df = pd.read_csv(f"data/raw/{symbol}_9Y_1min.csv")
    df.drop(columns=["Unnamed: 0"], inplace=True)
    df.set_index("timestamp", inplace=True)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.tz_convert("America/New_York")

    df = df[
        (df.index.time >= pd.Timestamp("09:30").time()) &
        (df.index.time <  pd.Timestamp("16:00").time()) &
        (df.index >= pd.Timestamp("2017-06-06").tz_localize("America/New_York")) &
        (df.index <= pd.Timestamp("2026-06-03").tz_localize("America/New_York"))
    ]

    return df["close"].rename(symbol)


def main():
    series = {sym: load_and_filter(sym) for sym in SYMBOLS}

    # Align to shared timestamps only — required for covariance matrix
    common_index = series[SYMBOLS[0]].index
    for sym in SYMBOLS[1:]:
        common_index = common_index.intersection(series[sym].index)

    print(f"Common timestamps: {len(common_index)}")

    prices = pd.DataFrame({sym: series[sym].reindex(common_index) for sym in SYMBOLS})

    log_returns = np.log(prices / prices.shift(1)).dropna()

    print(f"Log returns shape: {log_returns.shape}")

    log_returns.to_csv("data/clean/log_returns_1min.csv")
    print("Saved: data/clean/log_returns_1min.csv")


if __name__ == '__main__':
    main()
