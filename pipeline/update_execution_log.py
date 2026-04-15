"""
경기 후 execution_log 업데이트 스크립트.

사용법:
    python pipeline/update_execution_log.py \
        --date 2026-04-14 \
        --game_pk 823723 \
        --actual_odds 115 \
        --actual_bet 0.011 \
        --result W

    # 미베팅 경기:
    python pipeline/update_execution_log.py \
        --date 2026-04-14 \
        --game_pk 823072 \
        --result L \
        --skipped "라인 마감"
"""

import argparse
from pathlib import Path
import pandas as pd
from config import load_config
from config.logger import get_logger

log = get_logger(__name__)
cfg = load_config()

_DATA_DAILY = Path(cfg["paths"]["raw"]).parent / "daily"
_LOG_PATH   = _DATA_DAILY / "execution_log.parquet"


def update_log(
    date: str,
    game_pk: int,
    actual_odds: float | None = None,
    actual_bet: float | None = None,
    result: str | None = None,       # "W" / "L"
    reason_skipped: str | None = None,
) -> None:

    if not _LOG_PATH.exists():
        log.error("execution_log.parquet 없음")
        return

    df = pd.read_parquet(_LOG_PATH)
    mask = (df["game_pk"] == game_pk) & (df["date"].astype(str).str.startswith(date))

    if mask.sum() == 0:
        log.error(f"game_pk={game_pk} / date={date} 없음")
        return

    # 업데이트
    if actual_odds is not None:
        df.loc[mask, "actual_odds"] = actual_odds
        # CLV 자동 계산: home_ml_close - actual_odds
        # CLV > 0 = 시장보다 유리한 가격에 베팅 (sharp money 선점)
        df.loc[mask, "clv"] = df.loc[mask, "home_ml_close"] - actual_odds

    if actual_bet is not None:
        df.loc[mask, "actual_bet"] = actual_bet

    if result is not None:
        df.loc[mask, "result"] = result

    if reason_skipped is not None:
        df.loc[mask, "reason_skipped"] = reason_skipped

    df.to_parquet(_LOG_PATH, index=False)
    log.info(f"업데이트 완료: game_pk={game_pk} | "
             f"result={result} | clv={df.loc[mask, 'clv'].values}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",          required=True)
    parser.add_argument("--game_pk",       type=int, required=True)
    parser.add_argument("--actual_odds",   type=float, default=None)
    parser.add_argument("--actual_bet",    type=float, default=None)
    parser.add_argument("--result",        default=None, choices=["W", "L"])
    parser.add_argument("--skipped",       default=None)
    args = parser.parse_args()

    update_log(
        date           = args.date,
        game_pk        = args.game_pk,
        actual_odds    = args.actual_odds,
        actual_bet     = args.actual_bet,
        result         = args.result,
        reason_skipped = args.skipped,
    )
