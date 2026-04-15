"""
Phase 5: 베이스 모델 학습 — XGBoost / LightGBM / CatBoost

데이터 분할 (3-Way Split):
    Train:    2022 전체 + 2023 전반기 (< val_start_date)
    Val (ES): 2023-08-01 ~ 2023-08-31  → Early Stopping eval_set 전용
    Holdout:  2023-09-01 ~ 2023 종료   → OOF 생성 전용 (모델이 한 번도 보지 못한 데이터)
    Test:     2024 전체               → 절대 사용 안 함

CV 구조 (Expanding Window 2-fold):
    Fold 1: 2022 학습 → 2023 전반기(< val_start_date) 검증
    Fold 2: Train 전체 학습 → Val(ES)로 early stopping → Holdout에서 OOF 생성

피처 (27개):
    batting  8개: home/away × vs LHP/RHP × L15/season
    sp      16개: home/away × ERA/K9/BB9/IP × L5/season
    regime   2개: is_pitch_clock, is_shift_restricted
    park_id  1개: 구장 ID (CatBoost 범주형 / XGB·LGB label-encoded)

누출 제외: home/away_score, total, home/away_score_f5, total_f5, 팀명

출력:
    models/{xgb,lgb,cat}_fold{1,2}.json/txt/cbm  — 학습된 모델
    models/{xgb,lgb,cat}_oof.parquet             — OOF 예측 (game_pk, {model}_prob, split='holdout')
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier

from config import load_config
from config.logger import get_logger
from pipeline.storage import load_processed

log = get_logger(__name__)
cfg = load_config()

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

_FEATURE_COLS: list[str] = [
    # batting
    "home_bat_woba_vs_lhp_L15", "home_bat_woba_vs_rhp_L15",
    "home_bat_woba_vs_lhp_season", "home_bat_woba_vs_rhp_season",
    "away_bat_woba_vs_lhp_L15", "away_bat_woba_vs_rhp_L15",
    "away_bat_woba_vs_lhp_season", "away_bat_woba_vs_rhp_season",
    # SP
    "home_sp_era_L5", "home_sp_k9_L5", "home_sp_bb9_L5", "home_sp_ip_L5",
    "home_sp_era_season", "home_sp_k9_season", "home_sp_bb9_season", "home_sp_ip_season",
    "away_sp_era_L5", "away_sp_k9_L5", "away_sp_bb9_L5", "away_sp_ip_L5",
    "away_sp_era_season", "away_sp_k9_season", "away_sp_bb9_season", "away_sp_ip_season",
    # differential (상대 강도 차이 — home underdog calibration 개선)
    "sp_era_diff_L5", "sp_k9_diff_L5", "sp_bb9_diff_L5", "sp_ip_diff_L5",
    "bat_woba_vs_rhp_diff_L15", "bat_woba_vs_lhp_diff_L15",
    # regime
    "is_pitch_clock", "is_shift_restricted",
    # park
    "park_id",
]

_TARGET_COL   = "f5_result"
_PARK_ID_IDX  = _FEATURE_COLS.index("park_id")
_NUM_COLS     = [c for c in _FEATURE_COLS if c != "park_id"]


# ---------------------------------------------------------------------------
# 내부: CV 폴드 생성
# ---------------------------------------------------------------------------

def _make_folds(df: pd.DataFrame, val_start_date: pd.Timestamp) -> list[dict]:
    """
    Expanding Window 2-fold 정의.

    Fold 1:
        train_idx: season == 2022
        val_idx:   season == 2023 AND date < val_start_date
    Fold 2:
        train_idx: split == 'train' (2022 전체 + 2023 전반기)
        val_idx:   없음 — train_all에서 val_df / holdout_df로 별도 처리

    Returns:
        [{"fold": int, "train_idx": Index, "val_idx": Index | None}, ...]
    """
    fold1_train = df.index[df["season"] == 2022]
    fold1_val   = df.index[(df["season"] == 2023) & (df["date"] < val_start_date)]
    fold2_train = df.index[df["split"] == "train"]

    return [
        {"fold": 1, "train_idx": fold1_train, "val_idx": fold1_val},
        {"fold": 2, "train_idx": fold2_train, "val_idx": None},
    ]


# ---------------------------------------------------------------------------
# 내부: 평가 지표 계산
# ---------------------------------------------------------------------------

def _evaluate(y_true: np.ndarray, y_prob: np.ndarray, label: str) -> dict:
    """Log-Loss, Brier Score, AUC 계산 후 로깅."""
    ll  = log_loss(y_true, y_prob)
    bs  = brier_score_loss(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    log.info(
        f"  [{label}] Log-Loss={ll:.4f}  Brier={bs:.4f}  AUC={auc:.4f}"
        f"  (baseline LL≈0.693)"
    )
    return {"log_loss": ll, "brier": bs, "auc": auc}


# ---------------------------------------------------------------------------
# 내부: park_id 인코딩 (XGB/LGB용 label encoding)
# ---------------------------------------------------------------------------

def _encode_park_id(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    park_id를 정수로 label-encode (XGBoost/LightGBM용).
    훈련 세트 기준 매핑, 미등장 ID → NaN (트리 결측치 전용 노드 활용).
    pandas NA → np.nan 변환 후 numpy array 반환.

    Returns:
        (X_train, X_val, X_holdout, mapping_dict)  — dtype=float64 ndarray
    """
    unique_parks = train_df["park_id"].dropna().unique()
    mapping = {p: i for i, p in enumerate(sorted(unique_parks))}

    result = []
    for df in (train_df, val_df, holdout_df):
        df = df.copy()
        df["park_id"] = df["park_id"].map(mapping)   # 미등장 → NaN 자동
        result.append(df.to_numpy(dtype=float, na_value=np.nan))

    return result[0], result[1], result[2], mapping


# ---------------------------------------------------------------------------
# 내부: CatBoost용 DataFrame 준비
# ---------------------------------------------------------------------------

def _prep_cat_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    숫자형 컬럼 pandas NA → float NaN 변환.
    park_id NaN → 'UNKNOWN' 문자열 (CatBoost 범주형 결측치 처리).
    """
    out = df[_FEATURE_COLS].copy()
    out[_NUM_COLS] = out[_NUM_COLS].astype(float)
    out["park_id"] = out["park_id"].fillna("UNKNOWN").astype(str)
    return out


# ---------------------------------------------------------------------------
# 공개 인터페이스
# ---------------------------------------------------------------------------

def train_all(save: bool = True) -> dict:
    """
    XGBoost / LightGBM / CatBoost 전체 학습.

    Fold 1: 정상 CV (성능 참고용)
    Fold 2: Train 전체 → Val(ES)로 조기종료 → Holdout에서 OOF 생성

    Args:
        save: True면 모델 파일 및 OOF parquet 저장

    Returns:
        results dict — 모델별 fold별 평가 지표
    """
    val_start_date     = pd.Timestamp(cfg["split"]["val_start_date"])
    holdout_start_date = pd.Timestamp(cfg["split"]["holdout_start_date"])

    log.info("=== Phase 5 학습 시작 (3-Way Split) ===")
    log.info(
        f"  val:     {val_start_date.date()} ~ {holdout_start_date.date()} (Early Stopping)"
    )
    log.info(f"  holdout: {holdout_start_date.date()} ~ 2023 종료 (OOF 생성)")

    df = load_processed("dataset")
    df["date"] = pd.to_datetime(df["date"])

    action_df = df[~df["is_no_action"]].copy()
    log.info(
        f"Action 경기: {len(action_df):,} / 전체 {len(df):,} "
        f"(No Action {len(df)-len(action_df):,} 제외)"
    )

    # early_stop 세트를 val / holdout으로 분리
    es_mask    = action_df["split"] == "early_stop"
    val_df     = action_df[es_mask & (action_df["date"] <  holdout_start_date)].copy()
    holdout_df = action_df[es_mask & (action_df["date"] >= holdout_start_date)].copy()
    log.info(f"  val 크기: {len(val_df):,}경기  |  holdout 크기: {len(holdout_df):,}경기")

    folds = _make_folds(action_df, val_start_date)

    results: dict = {}
    oof_records: dict[str, dict] = {}   # model_name → {game_pk, oof_prob}

    for fold_info in folds:
        fold_n    = fold_info["fold"]
        fold_train = action_df.loc[fold_info["train_idx"]].copy()

        # Fold 1: val = 2023 전반기 / Fold 2: val = Aug 2023 ES셋
        fold_val = (
            action_df.loc[fold_info["val_idx"]].copy()
            if fold_n == 1
            else val_df
        )

        log.info(
            f"\n--- Fold {fold_n} | "
            f"train={len(fold_train):,}  val={len(fold_val):,}"
            + (f"  holdout={len(holdout_df):,}" if fold_n == 2 else "")
        )

        y_train = fold_train[_TARGET_COL].astype(int).values
        y_val   = fold_val[_TARGET_COL].astype(int).values

        # XGBoost / LightGBM 인코딩 (Fold 2는 holdout도 인코딩)
        holdout_source = holdout_df if fold_n == 2 else fold_val
        X_train_enc, X_val_enc, X_holdout_enc, _ = _encode_park_id(
            fold_train[_FEATURE_COLS].copy(),
            fold_val[_FEATURE_COLS].copy(),
            holdout_source[_FEATURE_COLS].copy(),
        )

        # CatBoost DataFrame 준비
        X_train_cat  = _prep_cat_df(fold_train)
        X_val_cat    = _prep_cat_df(fold_val)
        X_holdout_cat = _prep_cat_df(holdout_source)

        # ---- XGBoost ----
        log.info(f"[XGBoost] Fold {fold_n} 학습")
        xgb_p = cfg["models"]["xgboost"]
        xgb = XGBClassifier(
            objective=xgb_p["objective"],
            eval_metric=xgb_p["eval_metric"],
            max_depth=xgb_p["max_depth"],
            learning_rate=xgb_p["learning_rate"],
            subsample=xgb_p["subsample"],
            colsample_bytree=xgb_p["colsample_bytree"],
            min_child_weight=xgb_p["min_child_weight"],
            n_estimators=xgb_p["n_estimators"],
            early_stopping_rounds=xgb_p["early_stopping_rounds"],
            random_state=42,
            verbosity=0,
        )
        xgb.fit(X_train_enc, y_train, eval_set=[(X_val_enc, y_val)], verbose=False)
        log.info(f"  best_iteration={xgb.best_iteration}")

        # Fold 2: holdout 지표 리포트 (val은 ES 조건으로 사용됐으므로 holdout이 더 정직함)
        eval_X = X_holdout_enc if fold_n == 2 else X_val_enc
        eval_y = holdout_df[_TARGET_COL].astype(int).values if fold_n == 2 else y_val
        xgb_prob = xgb.predict_proba(eval_X)[:, 1]
        eval_label = f"XGB Fold{fold_n}" + (" [holdout]" if fold_n == 2 else "")
        xgb_metrics = _evaluate(eval_y, xgb_prob, eval_label)
        results.setdefault("xgb", {})[f"fold{fold_n}"] = xgb_metrics

        if save:
            p = Path(cfg["paths"]["models"]) / f"xgb_fold{fold_n}.json"
            xgb.save_model(str(p))
            log.info(f"  저장: {p}")

        if fold_n == 2:
            oof_records["xgb"] = {
                "game_pk": holdout_df["game_pk"].values,
                "oof_prob": xgb.predict_proba(X_holdout_enc)[:, 1],
            }

        # ---- LightGBM ----
        log.info(f"[LightGBM] Fold {fold_n} 학습")
        lgb_p = cfg["models"]["lightgbm"]
        lgb = LGBMClassifier(
            objective=lgb_p["objective"],
            metric=lgb_p["metric"],
            num_leaves=lgb_p["num_leaves"],
            learning_rate=lgb_p["learning_rate"],
            min_child_samples=lgb_p["min_data_in_leaf"],
            n_estimators=lgb_p["n_estimators"],
            random_state=42,
            verbosity=-1,
        )
        lgb.fit(
            X_train_enc, y_train,
            eval_set=[(X_val_enc, y_val)],
            callbacks=[
                early_stopping(lgb_p["early_stopping_rounds"], verbose=False),
                log_evaluation(period=-1),
            ],
        )
        log.info(f"  best_iteration={lgb.best_iteration_}")

        eval_X = X_holdout_enc if fold_n == 2 else X_val_enc
        lgb_prob = lgb.predict_proba(eval_X)[:, 1]
        eval_label = f"LGB Fold{fold_n}" + (" [holdout]" if fold_n == 2 else "")
        lgb_metrics = _evaluate(eval_y, lgb_prob, eval_label)
        results.setdefault("lgb", {})[f"fold{fold_n}"] = lgb_metrics

        if save:
            p = Path(cfg["paths"]["models"]) / f"lgb_fold{fold_n}.txt"
            lgb.booster_.save_model(str(p))
            log.info(f"  저장: {p}")

        if fold_n == 2:
            oof_records["lgb"] = {
                "game_pk": holdout_df["game_pk"].values,
                "oof_prob": lgb.predict_proba(X_holdout_enc)[:, 1],
            }

        # ---- CatBoost ----
        log.info(f"[CatBoost] Fold {fold_n} 학습")
        cat_p = cfg["models"]["catboost"]
        cat = CatBoostClassifier(
            loss_function=cat_p["loss_function"],
            depth=cat_p["depth"],
            learning_rate=cat_p["learning_rate"],
            iterations=cat_p["iterations"],
            early_stopping_rounds=cat_p["early_stopping_rounds"],
            cat_features=[_PARK_ID_IDX],
            random_seed=42,
            verbose=False,
        )
        train_pool = Pool(X_train_cat,  y_train, cat_features=[_PARK_ID_IDX], feature_names=_FEATURE_COLS)
        val_pool   = Pool(X_val_cat,    y_val,   cat_features=[_PARK_ID_IDX], feature_names=_FEATURE_COLS)
        cat.fit(train_pool, eval_set=val_pool, verbose=False)
        log.info(f"  best_iteration={cat.best_iteration_}")

        if fold_n == 2:
            holdout_pool = Pool(X_holdout_cat, cat_features=[_PARK_ID_IDX], feature_names=_FEATURE_COLS)
            eval_pool = holdout_pool
        else:
            eval_pool = val_pool
        cat_prob = cat.predict_proba(eval_pool)[:, 1]
        eval_label = f"CAT Fold{fold_n}" + (" [holdout]" if fold_n == 2 else "")
        cat_metrics = _evaluate(eval_y, cat_prob, eval_label)
        results.setdefault("cat", {})[f"fold{fold_n}"] = cat_metrics

        if save:
            p = Path(cfg["paths"]["models"]) / f"cat_fold{fold_n}.cbm"
            cat.save_model(str(p))
            log.info(f"  저장: {p}")

        if fold_n == 2:
            oof_records["cat"] = {
                "game_pk": holdout_df["game_pk"].values,
                "oof_prob": cat.predict_proba(holdout_pool)[:, 1],
            }

    if save:
        _save_oof(oof_records)

    _log_results(results)
    return results


# ---------------------------------------------------------------------------
# 내부: OOF 저장
# ---------------------------------------------------------------------------

def _save_oof(oof_records: dict[str, dict]) -> None:
    """OOF 예측을 game_pk 포함해 parquet으로 저장.

    컬럼명: {model_name}_prob — Phase 6 stacking join 시 충돌 방지.
    split='holdout' — val(ES셋)과 구분.
    """
    models_dir = Path(cfg["paths"]["models"])
    for model_name, rec in oof_records.items():
        oof_df = pd.DataFrame({
            "game_pk":              rec["game_pk"],
            f"{model_name}_prob":   rec["oof_prob"],
            "split":                "holdout",
        })
        path = models_dir / f"{model_name}_oof.parquet"
        oof_df.to_parquet(path, index=False)
        log.info(f"OOF 저장: {path} ({len(oof_df)}행, split=holdout)")


# ---------------------------------------------------------------------------
# 내부: 성능 요약 표
# ---------------------------------------------------------------------------

def _log_results(results: dict) -> None:
    """3개 모델 × 2 fold 성능 비교표 출력."""
    log.info("\n=== Phase 5 성능 요약 ===")
    log.info("(Fold 1: 2023 전반기 기준 / Fold 2: holdout 기준 [한 번도 안 본 데이터])")
    log.info(f"{'Model':<8} {'Fold':<6} {'Log-Loss':>9} {'Brier':>8} {'AUC':>8}")
    log.info("-" * 44)
    for model_name, folds in results.items():
        for fold_key, metrics in folds.items():
            log.info(
                f"{model_name.upper():<8} {fold_key:<6} "
                f"{metrics['log_loss']:>9.4f} "
                f"{metrics['brier']:>8.4f} "
                f"{metrics['auc']:>8.4f}"
            )
    log.info("-" * 44)
    log.info("Baseline (항상 홈팀): Log-Loss≈0.693, AUC=0.500")
