"""
Phase 4: 라벨링 & 데이터셋 생성.

설계 결정:
    F5 타겟 (2-class):
        f5_result = 1  홈 승 (home_score_f5 > away_score_f5)
        f5_result = 0  원정 승 (home_score_f5 < away_score_f5)
        f5_result = NaN  No Action (is_no_action=True)

    No Action 조건:
        is_push:     home_score_f5 == away_score_f5 (5이닝 동점, Push)
        is_scratch:  해당 경기에 sp_confirmed=False인 선발 투수 존재
        is_no_action: ~f5_official | is_push | is_scratch

    시계열 분리 (settings.yaml):
        train:      season in train_years AND date < val_start_date
        early_stop: season in train_years AND date >= val_start_date
                    (train.py에서 val / holdout으로 추가 분리)
        test:       season == test_year

출력: data/processed/dataset.parquet
    - features_{year}.parquet 전 시즌 통합 (1행=1경기)
    - 라벨 컬럼 추가: f5_result, is_push, is_scratch, is_no_action, split
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import load_config
from config.logger import get_logger
from pipeline.storage import load_processed, load_raw, save_processed

log = get_logger(__name__)
cfg = load_config()


# ---------------------------------------------------------------------------
# 내부: Scratch 플래그 계산
# ---------------------------------------------------------------------------

def _build_scratch_flags(years: list[int]) -> pd.Series:
    """
    pitcher_starts에서 경기별 is_scratch 계산.

    sp_confirmed=False인 SP가 한 명이라도 있는 경기 → is_scratch=True.
    기준: 히스토리컬 데이터에서 선발 투수 교체가 실제 발생한 경기.

    Args:
        years: 로딩할 시즌 목록

    Returns:
        game_pk 인덱스의 is_scratch bool Series
    """
    pitcher_starts = pd.concat(
        [load_raw("pitcher_starts", y) for y in years],
        ignore_index=True,
    )

    # .all() 내장 함수: 한 팀이라도 sp_confirmed=False → 해당 game_pk is_scratch=True
    scratch = (
        ~pitcher_starts
        .groupby("game_pk")["sp_confirmed"]
        .all()
        .rename("is_scratch")
    )

    n_scratch = scratch.sum()
    log.info(f"is_scratch=True 경기: {n_scratch}건 / {len(scratch)}경기")
    return scratch


# ---------------------------------------------------------------------------
# 공개 인터페이스
# ---------------------------------------------------------------------------

def build_dataset(save: bool = True) -> pd.DataFrame:
    """
    features_{year}.parquet을 통합하고 라벨 + 분리 컬럼을 추가한다.

    Args:
        save: True면 data/processed/dataset.parquet 저장

    Returns:
        전체 데이터셋 DataFrame

    Raises:
        RuntimeError: 필요한 processed 파일 없을 때
    """
    train_years     = cfg["split"]["train_years"]
    test_year       = cfg["split"]["test_year"]
    early_stop_date = pd.Timestamp(cfg["split"]["val_start_date"])
    all_years       = train_years + [test_year]

    log.info(
        f"데이터셋 빌드 시작 | "
        f"train={train_years} / early_stop>={cfg['split']['val_start_date']} / test={test_year}"
    )

    # --- features 로드 ---
    features = pd.concat(
        [load_processed(f"features_{y}") for y in all_years],
        ignore_index=True,
    )
    features["date"] = pd.to_datetime(features["date"])
    log.info(f"features 로드: {len(features):,}경기 ({all_years})")

    # --- Scratch 플래그 ---
    # scratch_flags: game_pk 인덱스 Series → left join 후 미매칭(=정상 경기) False 처리
    scratch_flags = _build_scratch_flags(all_years)
    features = features.join(scratch_flags, on="game_pk", how="left")
    features["is_scratch"] = features["is_scratch"].fillna(False)

    # --- 라벨 계산 ---
    features["is_push"] = (
        features["home_score_f5"] == features["away_score_f5"]
    )

    features["is_no_action"] = (
        ~features["f5_official"].astype(bool)   # nullable boolean → bool (pd.NA 전파 방지)
        | features["is_push"]
        | features["is_scratch"]
    )

    # f5_result: 1=홈승, 0=원정승, NaN=No Action
    action_mask    = ~features["is_no_action"]
    home_win_mask  = action_mask & (features["home_score_f5"] > features["away_score_f5"])
    away_win_mask  = action_mask & (features["home_score_f5"] < features["away_score_f5"])

    features["f5_result"] = pd.Series(pd.NA, index=features.index, dtype="Int8")
    features.loc[home_win_mask, "f5_result"] = 1
    features.loc[away_win_mask, "f5_result"] = 0

    # --- 시계열 분리 (np.select 벡터화 — apply(axis=1) 대비 ~100x 빠름) ---
    split_conditions = [
        features["season"] == test_year,
        features["season"].isin(train_years) & (features["date"] < early_stop_date),
        features["season"].isin(train_years) & (features["date"] >= early_stop_date),
    ]
    features["split"] = np.select(split_conditions, ["test", "train", "early_stop"],
                                  default="unknown")

    # --- 요약 로그 ---
    _log_summary(features)

    if save:
        save_processed(features, "dataset")

    return features


# ---------------------------------------------------------------------------
# 요약 출력
# ---------------------------------------------------------------------------

def _log_summary(df: pd.DataFrame) -> None:
    total  = len(df)
    action = (~df["is_no_action"]).sum()
    push   = df["is_push"].sum()
    scratch = df["is_scratch"].sum()
    no_f5  = (~df["f5_official"]).sum()

    log.info(f"=== 데이터셋 요약 ({total:,}경기) ===")
    log.info(f"  No Action 합계: {total - action} ({(total-action)/total*100:.1f}%)")
    log.info(f"    f5_official=False: {no_f5}")
    log.info(f"    is_push:           {push} ({push/total*100:.1f}%)")
    log.info(f"    is_scratch:        {scratch}")
    log.info(f"  Action 경기:         {action:,} ({action/total*100:.1f}%)")

    for split_name in ["train", "early_stop", "test"]:
        sub = df[df["split"] == split_name]
        sub_action = sub[~sub["is_no_action"]]
        if len(sub_action) == 0:
            continue
        home_win = (sub_action["f5_result"] == 1).sum()
        away_win = (sub_action["f5_result"] == 0).sum()
        log.info(
            f"  [{split_name:11s}] {len(sub):,}경기 | "
            f"action={len(sub_action):,} | "
            f"홈승={home_win}({home_win/len(sub_action)*100:.1f}%) "
            f"원정승={away_win}({away_win/len(sub_action)*100:.1f}%)"
        )
