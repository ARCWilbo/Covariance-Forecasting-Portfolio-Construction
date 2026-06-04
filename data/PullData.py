from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv
import os

load_dotenv()


class PullData:

    def __init__(self):
        self.client = StockHistoricalDataClient(
            api_key=os.getenv("ALPACA_API_KEY"),
            secret_key=os.getenv("ALPACA_API_SECRET")
        )

    def _build_request(self, symbol: str, start: datetime, end: datetime) -> StockBarsRequest:
        return StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Minute,
            start=start,
            end=end,
        )

    def fetch_bars(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        request = self._build_request(symbol, start, end)
        bars = self.client.get_stock_bars(request)
        df = bars.df

        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index()

        return df


def main():
    symbols = ["SPY", "QQQ", "IWM", "TLT", "GLD", "USO", "XLF", "XLK", "XLE", "XLV"]
    start = datetime.now() - timedelta(days=365 * 9)
    end = datetime.now()

    puller = PullData()
    for symbol in symbols:
        df = puller.fetch_bars(symbol, start, end)

        print(f"[{symbol}] Shape:", df.shape)
        # print(df.head())
        # print(df.info())

        df.to_csv(f"data/raw/{symbol}_9Y_1min.csv")

if __name__ == "__main__":
    main()
