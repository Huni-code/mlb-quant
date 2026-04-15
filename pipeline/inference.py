"""
추론 파이프라인 — Toggleable Stacking & Calibration

settings.yaml model_inference 섹션으로 코드 수정 없이 제어:
    use_stacking:    true/false  — 메타 모델 적용 여부
    use_calibration: true/false  — Isotonic 교정 적용 여부
    ev_filter_threshold: float   — 베팅 진입 최소 EV

현재 활성 설정 (2026-04-14):
    use_stacking:    true   (LR 메타 모델 적용)
    use_calibration: false  (Isotonic OOT overfit 확인 → 비활성화)
    active_meta_model: logistic_regression_l2

실험 이력:
    iso_calibrator_v1_oot_overfit.pkl — holdout Brier 개선됐으나 2024 OOT에서 역효과
    meta_lr_v1_final.pkl             — 현재 실전 모델 (LR L2, C=2.7826)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from config import load_config
from config.logger import get_logger

log = get_logger(__name__)
cfg = load_config()

_INF_CFG    = cfg["model_inference"]
_MODELS_DIR = Path(cfg["paths"]["models"])


def _load_meta_model():
    path = _MODELS_DIR / "meta_lr_v1_final.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_calibrator():
    path = _MODELS_DIR / "iso_calibrator_v1_oot_overfit.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def get_final_probability(
    base_probs: np.ndarray,
    meta_model=None,
    calibrator=None,
) -> np.ndarray:
    """
    베이스 모델 확률 → 최종 확률 산출 (Soft-toggle).

    Args:
        base_probs: shape (n, 3) — [xgb_prob, lgb_prob, cat_prob] 순서
        meta_model: None이면 pkl에서 자동 로드
        calibrator: None이면 pkl에서 자동 로드 (use_calibration=True일 때만)

    Returns:
        final_prob: shape (n,)
    """
    # --- Stacking ---
    if _INF_CFG["use_stacking"]:
        if meta_model is None:
            meta_model = _load_meta_model()
        stacked_prob = meta_model.predict_proba(base_probs)[:, 1]
        log.debug(
            f"[PROCESS] Stacking 적용 ({_INF_CFG['active_meta_model']}) | "
            f"mean={stacked_prob.mean():.4f}"
        )
    else:
        # stacking 비활성 → 베이스 모델 단순 평균
        stacked_prob = base_probs.mean(axis=1)
        log.info("[SKIP] Stacking disabled — 베이스 모델 단순 평균 사용")

    # --- Calibration ---
    if _INF_CFG["use_calibration"]:
        if calibrator is None:
            calibrator = _load_calibrator()
        final_prob = calibrator.transform(stacked_prob)
        log.debug(
            f"[PROCESS] Calibration 적용 ({_INF_CFG['calibration_method']}) | "
            f"mean={final_prob.mean():.4f}"
        )
    else:
        reason = "OOT Overfit detected (2024 Log-Loss 악화)" if not _INF_CFG["use_calibration"] else ""
        log.debug(f"[SKIP] Calibration disabled — {reason}")
        final_prob = stacked_prob

    return final_prob


def apply_ev_filter(
    final_prob: np.ndarray,
    market_implied: float,
    threshold: float | None = None,
) -> np.ndarray:
    """
    EV = p_model - p_market > threshold 조건 마스크 반환.

    Args:
        final_prob:     모델 최종 확률
        market_implied: 시장 암묵 확률 (flat: 0.524, 실 오즈: Phase 8)
        threshold:      None이면 settings.yaml ev_filter_threshold 사용

    Returns:
        bool mask (True = 베팅 진입)
    """
    if threshold is None:
        threshold = _INF_CFG["ev_filter_threshold"]

    ev   = final_prob - market_implied
    mask = ev > threshold

    ev_range = f"{ev[mask].min():.3f}~{ev[mask].max():.3f}" if mask.sum() > 0 else "없음"
    log.info(
        f"EV Filter | threshold={threshold:.3f} | "
        f"진입={mask.sum()} / {len(mask)} ({mask.mean()*100:.1f}%) | "
        f"EV 범위: {ev_range}"
    )
    return mask


def predict_today(features: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """
    당일 경기 추론 → EV 계산 → 베팅 후보 반환 (daily_pipeline.py 전용).

    파이프라인:
        features + odds → base models → meta LR → devig → EV(slippage) → Kelly → 후보 필터

    Args:
        features: build_daily_features() 반환값 (game_pk 포함)
        odds:     collect_today_odds() 반환값 (consensus closing or current line)

    Returns:
        베팅 후보 DataFrame:
            game_pk, date, home_team, away_team,
            model_prob, market_fair_home, market_fair_away,
            ev_home, home_ml, kelly_f, bet_side
        조건 미달 시 빈 DataFrame
    """
    from pipeline.storage import load_processed
    from models.validate import predict_base_models
    from pipeline.backtesting import _american_to_decimal, _devigs_basic

    risk   = cfg["risk"]
    ev_thr = cfg["model_inference"]["ev_filter_threshold"]
    kf     = risk["kelly_fraction"]
    max_bet = risk["max_bet_fraction"]
    max_home_ml = risk.get("max_home_ml")
    slippage    = risk.get("slippage", 0.0)

    if features.empty or odds.empty:
        log.info("[predict] features 또는 odds 없음 → 후보 없음")
        return pd.DataFrame()

    # --- 베이스 모델 예측 ---
    ds = load_processed("dataset")
    train_df = ds[(ds["split"] == "train") & (~ds["is_no_action"])].copy()
    features_pred = features.copy()
    features_pred["is_no_action"] = False   # 추론용 임시 플래그

    base = predict_base_models(features_pred, train_df)
    base_probs = np.column_stack([base["xgb"], base["lgb"], base["cat"]])
    model_prob = get_final_probability(base_probs)

    pred_df = pd.DataFrame({
        "game_pk":    features["game_pk"].values,
        "model_prob": model_prob,
    })

    # --- odds 조인 ---
    odds_work = odds.copy()
    odds_work["date"] = pd.to_datetime(odds_work["date"])

    # closing line 우선, 없으면 draftkings fallback
    if "consensus_home_close" in odds_work.columns:
        odds_work["home_ml"] = odds_work["consensus_home_close"].fillna(
            odds_work.get("draftkings_home_close", pd.Series(dtype=float))
        )
        odds_work["away_ml"] = odds_work["consensus_away_close"].fillna(
            odds_work.get("draftkings_away_close", pd.Series(dtype=float))
        )
    else:
        log.warning("[predict] closing line 없음 — 오즈 미수집 상태일 수 있음")
        return pd.DataFrame()

    # game_results 팀명으로 조인하기 위해 features의 팀명 사용
    # odds는 covers game_id 기반이므로 date+팀명 조인
    from pipeline.backtesting import _TEAM_MAP
    odds_work["home_full"] = odds_work["home_team"].map(_TEAM_MAP)
    odds_work["away_full"] = odds_work["away_team"].map(_TEAM_MAP)
    # 2025+: Athletics 팀명 변경 (Oakland Athletics → Athletics)
    if int(str(features["date"].iloc[0])[:4]) >= 2025:
        odds_work["home_full"] = odds_work["home_full"].replace("Oakland Athletics", "Athletics")
        odds_work["away_full"] = odds_work["away_full"].replace("Oakland Athletics", "Athletics")

    # line_move 컬럼 있으면 같이 전달 (참고용)
    base_cols = ["game_pk", "date", "home_team", "away_team"]
    extra_cols = [c for c in ["line_move_prob", "line_move_american",
                               "consensus_home_open", "consensus_home_close"]
                  if c in features.columns]
    merged = features[base_cols + extra_cols].merge(
        odds_work[["home_full", "away_full", "home_ml", "away_ml"]],
        left_on=["home_team", "away_team"],
        right_on=["home_full", "away_full"],
        how="inner",
    ).merge(pred_df, on="game_pk", how="inner")

    if merged.empty:
        log.info("[predict] 오즈-피처 조인 결과 없음")
        return pd.DataFrame()

    merged = merged.dropna(subset=["home_ml", "away_ml"]).copy()

    # --- 오즈 상한 필터 ---
    if max_home_ml is not None:
        merged = merged[merged["home_ml"] <= max_home_ml].copy()

    if merged.empty:
        log.info(f"[predict] max_home_ml={max_home_ml} 필터 후 후보 없음")
        return pd.DataFrame()

    # --- De-vig ---
    home_dec = _american_to_decimal(merged["home_ml"])
    away_dec = _american_to_decimal(merged["away_ml"])
    merged["market_fair_home"], merged["market_fair_away"] = _devigs_basic(home_dec, away_dec)
    merged["home_dec"] = home_dec
    merged["away_dec"] = away_dec

    # --- EV (slippage 반영) ---
    merged["payout_home"] = merged["home_dec"] - 1
    merged["payout_away"] = merged["away_dec"] - 1
    merged["adj_payout_home"] = merged["payout_home"] * (1 - slippage)
    merged["adj_payout_away"] = merged["payout_away"] * (1 - slippage)

    merged["ev_home"] = merged["model_prob"] * merged["adj_payout_home"] - (1 - merged["model_prob"])
    merged["ev_away"] = (1 - merged["model_prob"]) * merged["adj_payout_away"] - merged["model_prob"]

    # --- 베팅 후보 필터: home_only + underdog + ev > threshold ---
    is_home_underdog = merged["market_fair_home"] < 0.5
    has_ev = merged["ev_home"] > ev_thr
    candidates = merged[is_home_underdog & has_ev].copy()

    if candidates.empty:
        log.info(f"[predict] EV≥{ev_thr} + home_only + underdog 후보 없음")
        return pd.DataFrame()

    # --- Kelly 사이징 ---
    b = candidates["adj_payout_home"]
    candidates["kelly_f"] = kf * (candidates["model_prob"] * (b + 1) - 1) / b
    candidates["kelly_f"] = candidates["kelly_f"].clip(lower=0, upper=max_bet)

    # --- Uncertainty Kelly 조정 ---
    # 베이스 모델 3개 간 불일치가 클수록 kelly 축소 (pred_std 높음 = 신뢰도 낮음)
    # 고정 스케일(0.25) 사용 — 후보 수에 무관하게 절대적 불확실성 기준으로 패널티
    # pred_std 이론 최대 ~0.236 (3모델 완전 불일치), 0.25로 나누면 최대 ~6% 축소
    cand_idx   = candidates.index
    pred_std   = np.std(base_probs[cand_idx], axis=1)
    confidence = np.clip(1 - pred_std / 0.25, 0.5, 1.0)   # 최소 50% 보존
    candidates["kelly_f"] = (candidates["kelly_f"] * confidence).clip(lower=0, upper=max_bet)

    log.info(
        f"[predict] 베팅 후보 {len(candidates)}경기 | "
        f"EV 범위: {candidates['ev_home'].min():.3f}~{candidates['ev_home'].max():.3f}"
    )

    keep = [
        "game_pk", "date", "home_team", "away_team",
        "model_prob", "market_fair_home", "ev_home",
        "home_ml", "kelly_f",
        "line_move_prob", "line_move_american",  # 참고용 (오프시즌 재학습 후 모델 편입 예정)
    ]
    return (
        candidates[[c for c in keep if c in candidates.columns]]
        .rename(columns={"ev_home": "ev", "home_ml": "home_ml_close"})
        .reset_index(drop=True)
    )
