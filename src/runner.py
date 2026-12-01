import asyncio
from src.config import BotConfig
from src.data_loader import fetch_deriv_candles, generate_synthetic_gold_candles
from src.evaluator import select_best_strategy_walk_forward
from src.strategies import add_features


async def main() -> None:
    cfg = BotConfig()

    try:
        raw_df = await fetch_deriv_candles(
            app_id=cfg.app_id,
            symbol=cfg.symbol,
            granularity=cfg.granularity_sec,
            count=cfg.lookback_candles,
        )
        print(f"Loaded {len(raw_df)} live historical candles for {cfg.symbol}.")
    except Exception as exc:
        print(f"Falling back to synthetic data ({exc})")
        raw_df = generate_synthetic_gold_candles(n=cfg.lookback_candles)

    featured_df = add_features(raw_df)
    best_strategy, leaderboard = select_best_strategy_walk_forward(
        featured_df,
        train_window=cfg.train_window,
        test_window=cfg.test_window,
        spread_cost=cfg.spread_cost,
    )

    print("\nTop 5 Strategies (Out-of-Sample Walk-Forward):")
    print(leaderboard.head(5).to_string(index=False))

    print("\nSelected Strategy:")
    print(f"  Name:          {best_strategy.name}")
    print(f"  Price Mode:    {best_strategy.mode}")
    print(f"  Time Window:   UTC {min(best_strategy.allowed_hours_utc):02d}:00 - {max(best_strategy.allowed_hours_utc):02d}:00")
    print(f"  Max Hold Time: {best_strategy.max_hold_bars} bars")
    print(f"  Stop / Target: {best_strategy.stop_atr_mult}x ATR / {best_strategy.target_atr_mult}x ATR")
    print(f"  Dry Run Mode:  {cfg.dry_run}")


if __name__ == "__main__":
    asyncio.run(main())
