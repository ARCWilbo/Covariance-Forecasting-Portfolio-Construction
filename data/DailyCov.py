import pandas as pd
import numpy as np
import pickle

def main():
    df = pd.read_csv(f"data/clean/log_returns_1min.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc = True)
    df = df.set_index("timestamp")
    df.index = df.index.tz_convert("America/New_York")
    print(df.info())

    daily_rcov = {}

    for date, day_df in df.groupby(df.index.date):
        daily_rcov[date] = day_df.T @ day_df

    with open("data/clean/daily_rcov.pkl", "wb") as f:
        pickle.dump(daily_rcov, f)

    print(f"Saved {len(daily_rcov)} daily covariance matrices to data/clean/daily_rcov.pkl")

    print(list(daily_rcov.keys())[-1])
    print(daily_rcov[list(daily_rcov.keys())[-1]])

if __name__ == '__main__': 
    main()