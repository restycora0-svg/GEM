from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScalpingStrategy:
    name: str
    mode: str  # "trend_pullback" or "range_reversion"
    allowed_hours_utc: tuple[int, ...]
    max_hold_bars: int
    stop_atr_mult: float
    target_atr_mult: float
    min_atr: float = 0.10


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour_utc"] = out["timestamp"].dt.hour
    out["ema_fast"] = out["close"].ewm(span=9, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=21, adjust=False).mean()

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.rolling(14).mean()

    rolling_mean = out["close"].rolling(20).mean()
    rolling_std = out["close"].rolling(20).std()
    out["bb_upper"] = rolling_mean + 1.8 * rolling_std
    out["bb_lower"] = rolling_mean - 1.8 * rolling_std
    out["bb_mid"] = rolling_mean
    return out.dropna().reset_index(drop=True)


def generate_candidate_strategies() -> list[ScalpingStrategy]:
    # Time windows: London/NY overlap & active sessions vs. quiet/mid-session windows
    active_hours = tuple(range(7, 21))
    london_open = tuple(range(7, 12))
    ny_session = tuple(range(13, 18))

    candidates: list[ScalpingStrategy] = []
    for name, hours in [
        ("active_utc_07_20", active_hours),
        ("london_07_11", london_open),
        ("ny_13_17", ny_session),
    ]:
        for max_hold in (5, 10, 15):
            candidates.append(
                ScalpingStrategy(
                    name=f"{name}_trend_h{max_hold}",
                    mode="trend_pullback",
                    allowed_hours_utc=hours,
                    max_hold_bars=max_hold,
                    stop_atr_mult=1.0,
                    target_atr_mult=1.5,
                )
            )
            candidates.append(
                ScalpingStrategy(
                    name=f"{name}_rev_h{max_hold}",
                    mode="range_reversion",
                    allowed_hours_utc=hours,
                    max_hold_bars=max_hold,
                    stop_atr_mult=1.0,
                    target_atr_mult=1.2,
                )
            )
    return candidates


def evaluate_strategy_on_slice(
    df: pd.DataFrame,
    strategy: ScalpingStrategy,
    spread_cost: float = 0.25,
) -> dict:
    """Simulate sequential scalping trades with time-exit and price stop/target exits."""
    pnls: list[float] = []
    i = 0
    n = len(df)

    while i < n - 1:
        row = df.iloc[i]
        atr = row["atr"]
        if atr < strategy.min_atr or row["hour_utc"] not in strategy.allowed_hours_utc:
            i += 1
            continue

        direction = 0  # +1 long, -1 short
        if strategy.mode == "trend_pullback":
            if row["ema_fast"] > row["ema_slow"] and row["low"] <= row["ema_fast"] <= row["high"]:
                direction = 1
            elif row["ema_fast"] < row["ema_slow"] and row["low"] <= row["ema_fast"] <= row["high"]:
                direction = -1
        elif strategy.mode == "range_reversion":
            if row["close"] <= row["bb_lower"]:
                direction = 1
            elif row["close"] >= row["bb_upper"]:
                direction = -1

        if direction == 0:
            i += 1
            continue

        entry_price = float(row["close"])
        stop_dist = atr * strategy.stop_atr_mult
        target_dist = atr * strategy.target_atr_mult

        if direction == 1:
            stop_price = entry_price - stop_dist
            target_price = entry_price + target_dist
        else:
            stop_price = entry_price + stop_dist
            target_price = entry_price - target_dist

        exit_price = None
        exit_idx = min(i + strategy.max_hold_bars, n - 1)

        for j in range(i + 1, exit_idx + 1):
            bar = df.iloc[j]
            if direction == 1:
                # Conservative check: stop if both hit inside same bar
                if bar["low"] <= stop_price:
                    exit_price = stop_price
                    exit_idx = j
                    break
                if bar["high"] >= target_price:
                    exit_price = target_price
                    exit_idx = j
                    break
            else:
                if bar["high"] >= stop_price:
                    exit_price = stop_price
                    exit_idx = j
                    break
                if bar["low"] <= target_price:
                    exit_price = target_price
                    exit_idx = j
                    break

        if exit_price is None:
            exit_price = float(df.iloc[exit_idx]["close"])

        raw_pnl = (exit_price - entry_price) * direction - spread_cost
        pnls.append(raw_pnl)
        i = exit_idx + 1

    if not pnls:
        return {
            "trades": 0,
            "net_pnl": 0.0,
            "win_rate": 0.0,
            "expectancy": 0.0,
            "max_drawdown": 0.0,
            "score": -999.0,
        }

    pnl_arr = np.array(pnls, dtype=float)
    cum = np.cumsum(pnl_arr)
    peaks = np.maximum.accumulate(cum)
    drawdowns = peaks - cum
    max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0

    trades = len(pnl_arr)
    net_pnl = float(np.sum(pnl_arr))
    win_rate = float(np.mean(pnl_arr > 0))
    expectancy = float(np.mean(pnl_arr))

    # Penalize low sample size and deep drawdowns
    sample_factor = min(1.0, trades / 15.0)
    score = (expectancy * sample_factor) - (0.25 * max_dd)

    return {
        "trades": trades,
        "net_pnl": round(net_pnl, 4),
        "win_rate": round(win_rate, 4),
        "expectancy": round(expectancy, 4),
        "max_drawdown": round(max_dd, 4),
        "score": round(score, 4),
    }
