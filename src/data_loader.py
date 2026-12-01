import asyncio
import json
import numpy as np
import pandas as pd
import websockets


async def fetch_deriv_candles(
    app_id: str,
    symbol: str,
    granularity: int = 60,
    count: int = 2000,
) -> pd.DataFrame:
    """Fetch historical OHLC candles from Deriv WebSocket API."""
    url = f"wss://ws.derivws.com/websockets/v3?app_id={app_id}"
    request = {
        "ticks_history": symbol,
        "adjust_start_time": 1,
        "count": count,
        "end": "latest",
        "granularity": granularity,
        "style": "candles",
    }

    async with websockets.connect(url, ping_interval=20) as ws:
        await ws.send(json.dumps(request))
        raw = await ws.recv()
        payload = json.loads(raw)

    if "error" in payload:
        raise RuntimeError(f"Deriv API error: {payload['error']['message']}")

    candles = payload.get("candles", [])
    if not candles:
        raise ValueError(f"No candles returned for symbol {symbol}")

    df = pd.DataFrame(candles)
    df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
    df = df.sort_values("timestamp").drop_duplicates("epoch").reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    return df[["timestamp", "open", "high", "low", "close"]]


def generate_synthetic_gold_candles(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Fallback OHLC generator for offline testing without network access."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-11-01T00:00:00Z")
    timestamps = pd.date_range(start, periods=n, freq="1min")

    price = 2650.0
    rows = []
    for i, ts in enumerate(timestamps):
        # Simulate higher volatility during active London/NY hours (07:00-20:00 UTC)
        hour_vol = 1.6 if 7 <= ts.hour <= 20 else 0.6
        drift = 0.03 * np.sin(i / 45.0)
        ret = drift + rng.normal(0.0, hour_vol)
        open_p = price
        close_p = max(100.0, open_p + ret)
        wick_up = abs(rng.normal(0.0, hour_vol * 0.6))
        wick_dn = abs(rng.normal(0.0, hour_vol * 0.6))
        high_p = max(open_p, close_p) + wick_up
        low_p = min(open_p, close_p) - wick_dn
        rows.append((ts, open_p, high_p, low_p, close_p))
        price = close_p

    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])
