import pandas as pd
from src.strategies import (
    ScalpingStrategy,
    evaluate_strategy_on_slice,
    generate_candidate_strategies,
)


def select_best_strategy_walk_forward(
    df: pd.DataFrame,
    train_window: int = 1200,
    test_window: int = 300,
    spread_cost: float = 0.25,
) -> tuple[ScalpingStrategy, pd.DataFrame]:
    """Select the strategy with the strongest out-of-sample performance across rolling folds."""
    candidates = generate_candidate_strategies()
    records = []

    step = max(50, test_window // 2)
    total_len = len(df)

    for strat in candidates:
        oos_pnls = []
        oos_trades = 0
        oos_wins = 0

        start = 0
        while start + train_window + test_window <= total_len:
            test_slice = df.iloc[start + train_window : start + train_window + test_window]
            res = evaluate_strategy_on_slice(test_slice, strat, spread_cost=spread_cost)
            oos_pnls.append(res["net_pnl"])
            oos_trades += res["trades"]
            oos_wins += int(round(res["win_rate"] * res["trades"]))
            start += step

        total_oos_pnl = sum(oos_pnls)
        avg_oos_pnl = total_oos_pnl / len(oos_pnls) if oos_pnls else -999.0
        oos_win_rate = (oos_wins / oos_trades) if oos_trades > 0 else 0.0

        # Require at least 8 out-of-sample trades across folds to avoid fluke picks
        trade_penalty = 0.0 if oos_trades >= 8 else -50.0
        composite_score = avg_oos_pnl + trade_penalty

        records.append(
            {
                "strategy": strat.name,
                "mode": strat.mode,
                "hours_utc": f"{min(strat.allowed_hours_utc):02d}-{max(strat.allowed_hours_utc):02d}",
                "max_hold_bars": strat.max_hold_bars,
                "oos_trades": oos_trades,
                "oos_win_rate": round(oos_win_rate, 3),
                "total_oos_pnl": round(total_oos_pnl, 4),
                "avg_fold_pnl": round(avg_oos_pnl, 4),
                "score": round(composite_score, 4),
                "_obj": strat,
            }
        )

    leaderboard = pd.DataFrame(records).sort_values("score", ascending=False).reset_index(drop=True)
    best_strategy = leaderboard.loc[0, "_obj"]
    return best_strategy, leaderboard.drop(columns=["_obj"])
