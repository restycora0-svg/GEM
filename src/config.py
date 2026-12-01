from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class BotConfig:
    app_id: str = os.getenv("DERIV_APP_ID", "1089")
    api_token: str = os.getenv("DERIV_API_TOKEN", "")
    symbol: str = os.getenv("SYMBOL", "frxXAUUSD")
    dry_run: bool = os.getenv("DRY_RUN", "true").lower() == "true"
    risk_per_trade: float = float(os.getenv("RISK_PER_TRADE", "0.005"))
    granularity_sec: int = 60  # 1-minute candles for scalping
    lookback_candles: int = 2000
    train_window: int = 1200
    test_window: int = 300
    spread_cost: float = 0.25  # Conservative price friction per round-trip in quote units

