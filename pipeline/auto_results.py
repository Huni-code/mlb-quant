"""
경기 결과 자동 업데이트 — execution_log.parquet

흐름:
    1. execution_log에서 result=null인 행 조회
    2. game_results_{year}.parquet에서 해당 game_pk 매칭
    3. status='Final' or 'Game Over' → home_score vs away_score → W/L 기록
    4. 저장 (actual_odds/clv는 수동 입력 그대로 유지)

실행:
    python -m pipeline.auto_results
    python -m pipeline.auto_results --date 2026-04-14   # 특정 날짜만
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import load_config
from config.logger import get_logger

log = get_logger(__name__)
cfg = load_config()

_DATA_DAILY   = Path(cfg["paths"]["raw"]).parent / "daily"
_EXEC_LOG     = _DATA_DAILY / "execution_log.parquet"
_FINAL_STATUS = {"Final", "Game Over"}


def run(target_date: str | None = None) -> int:
    """
    Returns:
        업데이트된 행 수
    """
    if not _EXEC_LOG.exists():
        log.info("[auto_results] execution_log 없음 → 스킵")
        return 0

    log_df = pd.read_parquet(_EXEC_LOG)

    # result가 비어있는 행만 처리
    mask_null = log_df["result"].isna()
    if target_date:
        mask_null &= pd.to_datetime(log_df["date"]).dt.strftime("%Y-%m-%d") == target_date

    pending = log_df[mask_null].copy()
    if pending.empty:
        log.info("[auto_results] 업데이트 대상 없음")
        return 0

    log.info(f"[auto_results] 결과 미입력: {len(pending)}건")

    # 연도별 game_results 로드
    years = pd.to_datetime(pending["date"]).dt.year.unique()
    results_frames = []
    for yr in years:
        path = Path(cfg["paths"]["raw"]) / f"game_results_{yr}.parquet"
        if path.exists():
            results_frames.append(pd.read_parquet(path))

    if not results_frames:
        log.warning("[auto_results] game_results 없음")
        return 0

    game_results = pd.concat(results_frames, ignore_index=True)

    # Final / Game Over 경기만
    final = game_results[game_results["status"].isin(_FINAL_STATUS)][
        ["game_pk", "home_score", "away_score", "status"]
    ].drop_duplicates("game_pk")

    matched = pending.merge(final, on="game_pk", how="inner")
    if matched.empty:
        log.info("[auto_results] 아직 완료된 경기 없음")
        return 0

    updated = 0
    for _, row in matched.iterrows():
        idx = log_df.index[log_df["game_pk"] == row["game_pk"]]
        if len(idx) == 0:
            continue

        result = "W" if row["home_score"] > row["away_score"] else "L"
        log_df.loc[idx, "result"] = result

        # CLV: actual_odds가 이미 입력된 경우에만 계산
        if pd.notna(log_df.loc[idx, "actual_odds"].values[0]):
            close = log_df.loc[idx, "home_ml_close"].values[0]
            actual = log_df.loc[idx, "actual_odds"].values[0]
            try:
                log_df.loc[idx, "clv"] = float(close) - float(actual)
            except Exception:
                pass

        log.info(
            f"  {row['game_pk']} | "
            f"{log_df.loc[idx, 'home_team'].values[0]} vs "
            f"{log_df.loc[idx, 'away_team'].values[0]} → "
            f"{result} ({int(row['home_score'])}-{int(row['away_score'])})"
        )
        updated += 1

    log_df.to_parquet(_EXEC_LOG, index=False)
    log.info(f"[auto_results] {updated}건 업데이트 완료 → {_EXEC_LOG}")
    return updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="YYYY-MM-DD (기본: 전체 미입력)")
    args = parser.parse_args()
    run(args.date)
