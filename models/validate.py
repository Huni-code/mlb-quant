"""
검증 3종: Out-of-time / Calibration 비교 / Betting Simulation

TEST 1 — Out-of-time (2024)
    학습에 전혀 쓰이지 않은 2024 시즌 전체로 최종 모델 검증.
    log-loss 유지 → 진짜 신호 / 붕괴 → overfit

TEST 2 — Isotonic vs No Calibration
    Stacked (LR만) vs Stacked (LR+Isotonic) 2024에서 실제 차이 측정.
    holdout에서 좋아 보였던 Isotonic이 진짜인지 overfit인지 확인.

TEST 3 — Betting Simulation (Flat Market 가정)
    실 오즈 없음 → flat market -110/-110 사용 (implied p=0.524, 5% vig).
    EV = p_model - 0.524 > edge_threshold 구간에서 Kelly 배팅 시뮬레이션.
    Phase 8에서 실 closing line으로 교체 예정.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier

from config import load_config
from config.logger import get_logger
from pipeline.storage import load_processed
from models.train import _FEATURE_COLS, _PARK_ID_IDX, _NUM_COLS, _TARGET_COL

log = get_logger(__name__)
cfg = load_config()

_FLAT_MARKET_IMPLIED = 0.524    # -110/-110, vig ~5%
_FLAT_PAYOUT         = 100/110  # 1승당 수익 (단위 배팅 기준)


# ---------------------------------------------------------------------------
# 내부: 2024 피처 준비
# ---------------------------------------------------------------------------

def _load_test_data() -> tuple[pd.DataFrame, np.ndarray]:
    """test split (현재 2025), action 경기만 로드."""
    ds = load_processed("dataset")
    test = ds[(ds["split"] == "test") & (~ds["is_no_action"])].copy()
    test["date"] = pd.to_datetime(test["date"])
    y = test[_TARGET_COL].astype(int).values
    log.info(
        f"2024 test: {len(test):,}경기 | "
        f"홈승={y.sum()} ({y.mean()*100:.1f}%)  "
        f"원정승={(1-y).sum()} ({(1-y).mean()*100:.1f}%)"
    )
    return test, y


def _encode_park_id_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> np.ndarray:
    """train 기준 park_id 매핑으로 test 인코딩. 미등장 → NaN."""
    unique_parks = train_df["park_id"].dropna().unique()
    mapping = {p: i for i, p in enumerate(sorted(unique_parks))}
    df = test_df.copy()
    df["park_id"] = df["park_id"].map(mapping)
    return df.to_numpy(dtype=float, na_value=np.nan)


def _prep_cat_test(df: pd.DataFrame) -> pd.DataFrame:
    out = df[_FEATURE_COLS].copy()
    out[_NUM_COLS] = out[_NUM_COLS].astype(float)
    out["park_id"] = out["park_id"].fillna("UNKNOWN").astype(str)
    return out


# ---------------------------------------------------------------------------
# 내부: 베이스 모델 추론 (fold2 모델 사용)
# ---------------------------------------------------------------------------

def _predict_base_models(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """fold2 모델로 2024 예측 확률 생성."""
    models_dir = Path(cfg["paths"]["models"])

    X_test_enc = _encode_park_id_test(
        train_df[_FEATURE_COLS].copy(),
        test_df[_FEATURE_COLS].copy(),
    )
    X_test_cat = _prep_cat_test(test_df)

    # XGBoost
    xgb = XGBClassifier()
    xgb.load_model(str(models_dir / "xgb_fold2.json"))
    xgb_prob = xgb.predict_proba(X_test_enc)[:, 1]

    # LightGBM
    import lightgbm as lgb_lib
    lgb_booster = lgb_lib.Booster(model_file=str(models_dir / "lgb_fold2.txt"))
    lgb_prob = lgb_booster.predict(X_test_enc)

    # CatBoost
    cat = CatBoostClassifier()
    cat.load_model(str(models_dir / "cat_fold2.cbm"))
    cat_pool = Pool(X_test_cat, cat_features=[_PARK_ID_IDX], feature_names=_FEATURE_COLS)
    cat_prob = cat.predict_proba(cat_pool)[:, 1]

    log.info(
        f"베이스 모델 추론 완료 | "
        f"xgb={xgb_prob.mean():.3f}  lgb={lgb_prob.mean():.3f}  cat={cat_prob.mean():.3f}"
    )
    return {"xgb": xgb_prob, "lgb": lgb_prob, "cat": cat_prob}


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def predict_base_models(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """
    베이스 모델 추론 퍼블릭 인터페이스 — inference.py 등 외부에서 임포트용.

    fold2 모델(xgb/lgb/cat)로 예측 확률을 반환한다.

    Args:
        test_df:  예측할 DataFrame (_FEATURE_COLS 컬럼 포함)
        train_df: park_id 인코딩 기준 학습 데이터

    Returns:
        {"xgb": np.ndarray, "lgb": np.ndarray, "cat": np.ndarray}
    """
    return _predict_base_models(test_df, train_df)


# ---------------------------------------------------------------------------
# TEST 1: Out-of-time 검증
# ---------------------------------------------------------------------------

def test1_out_of_time() -> dict:
    """2024 전체로 최종 모델 성능 검증."""
    log.info("\n" + "="*60)
    log.info("TEST 1 — Out-of-time (2024 시즌 전체)")
    log.info("="*60)

    ds = load_processed("dataset")
    test_df, y_test = _load_test_data()
    train_df = ds[(ds["split"] == "train") & (~ds["is_no_action"])].copy()

    base = _predict_base_models(test_df, train_df)

    # 메타 모델 로드
    models_dir = Path(cfg["paths"]["models"])
    with open(models_dir / "meta_lr.pkl", "rb") as f:
        meta_lr = pickle.load(f)
    with open(models_dir / "iso_calibrator.pkl", "rb") as f:
        iso = pickle.load(f)

    X_meta   = np.column_stack([base["xgb"], base["lgb"], base["cat"]])
    lr_prob  = meta_lr.predict_proba(X_meta)[:, 1]
    iso_prob = iso.transform(lr_prob)   # TEST 2 비교용만 사용 (실전 비활성화)

    results = {}
    header = f"{'Model':<20} {'Log-Loss':>9} {'Brier':>8} {'AUC':>8}"
    sep    = "-" * 50
    log.info(f"\n{header}\n{sep}")

    compare = {
        "XGB (base)":       base["xgb"],
        "LGB (base)":       base["lgb"],
        "CAT (base)":       base["cat"],
        "Stacked (LR)":     lr_prob,
        "Stacked (LR+Iso)": iso_prob,   # 비교용, 실전=LR only
    }
    for name, probs in compare.items():
        ll  = log_loss(y_test, probs)
        bs  = brier_score_loss(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        log.info(f"{name:<20} {ll:>9.4f} {bs:>8.4f} {auc:>8.4f}")
        results[name] = {"log_loss": ll, "brier": bs, "auc": auc}
    log.info(sep)
    log.info("Baseline (항상 홈팀): Log-Loss≈0.693, AUC=0.500")

    # 실전 파이프라인: use_calibration=false → lr_prob 반환
    return results, lr_prob, y_test, test_df


# ---------------------------------------------------------------------------
# TEST 2: Isotonic vs No Calibration
# ---------------------------------------------------------------------------

def test2_calibration_comparison(
    lr_prob: np.ndarray,
    final_prob: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """2024에서 LR만 vs LR+Isotonic 실제 차이 측정."""
    log.info("\n" + "="*60)
    log.info("TEST 2 — Isotonic vs No Calibration (2024)")
    log.info("="*60)

    ll_lr    = log_loss(y_test, lr_prob)
    ll_iso   = log_loss(y_test, final_prob)
    bs_lr    = brier_score_loss(y_test, lr_prob)
    bs_iso   = brier_score_loss(y_test, final_prob)

    log.info(f"\n{'':20} {'Log-Loss':>9} {'Brier':>8}")
    log.info("-" * 40)
    log.info(f"{'LR only':20} {ll_lr:>9.4f} {bs_lr:>8.4f}")
    log.info(f"{'LR + Isotonic':20} {ll_iso:>9.4f} {bs_iso:>8.4f}")
    log.info(f"{'개선 (-)':20} {ll_iso-ll_lr:>9.4f} {bs_iso-bs_lr:>8.4f}")
    log.info("-" * 40)

    if ll_iso < ll_lr:
        log.info("✓ Isotonic 2024에서도 유효 — 진짜 교정 효과")
    else:
        log.info("△ Isotonic 2024에서 역효과 — holdout overfit 의심, LR만 사용 권장")

    return {"ll_improvement": ll_lr - ll_iso, "bs_improvement": bs_lr - bs_iso}


# ---------------------------------------------------------------------------
# TEST 3: Betting Simulation (Flat Market)
# ---------------------------------------------------------------------------

def test3_betting_simulation(
    final_prob: np.ndarray,
    y_test: np.ndarray,
    test_df: pd.DataFrame,
) -> None:
    """
    EV = p_model - p_market (flat -110/-110, implied 52.4%) 기반 시뮬레이션.
    EV > edge_threshold 구간에서 단위 배팅 누적 수익 계산.

    Phase 8에서 실 closing line으로 교체 예정.
    """
    log.info("\n" + "="*60)
    log.info("TEST 3 — Betting Simulation (Flat Market, -110/-110)")
    log.info(f"  Implied p_market={_FLAT_MARKET_IMPLIED:.3f} | Payout={_FLAT_PAYOUT:.4f} per unit")
    log.info("="*60)

    edge_threshold = cfg["model_inference"]["ev_filter_threshold"]  # 실전 기준값과 통일
    kelly_fraction = cfg["risk"]["kelly_fraction"]       # settings.yaml: 0.25

    ev = final_prob - _FLAT_MARKET_IMPLIED

    bet_mask  = ev > edge_threshold
    n_bets    = bet_mask.sum()
    n_total   = len(y_test)

    log.info(f"\n  EV > {edge_threshold:.2f} 구간: {n_bets}경기 / {n_total} ({n_bets/n_total*100:.1f}%)")

    if n_bets == 0:
        log.info("  베팅 조건 충족 경기 없음.")
        return {}

    bet_probs  = final_prob[bet_mask]
    bet_actual = y_test[bet_mask]
    bet_ev     = ev[bet_mask]
    bet_dates  = test_df["date"].values[bet_mask]

    # 단위 배팅 수익 (flat 1단위)
    flat_pnl    = np.where(bet_actual == 1, _FLAT_PAYOUT, -1.0)
    cum_flat    = np.cumsum(flat_pnl)
    total_flat  = flat_pnl.sum()
    roi_flat    = total_flat / n_bets * 100

    # Kelly 배팅 (Fractional Kelly: b=_FLAT_PAYOUT, p=bet_prob)
    b = _FLAT_PAYOUT
    kelly_f = kelly_fraction * (bet_probs * (b + 1) - 1) / b
    kelly_f = np.clip(kelly_f, 0, 0.05)   # max_bet_fraction=0.05 캡
    kelly_pnl   = np.where(bet_actual == 1, kelly_f * b, -kelly_f)
    total_kelly = kelly_pnl.sum()
    roi_kelly   = total_kelly / kelly_f.sum() * 100

    # 실제 승률 vs 모델 예측 승률
    actual_win_rate = bet_actual.mean()
    model_win_rate  = bet_probs.mean()

    log.info(f"\n  모델 예측 승률: {model_win_rate*100:.1f}%")
    log.info(f"  실제 승률:     {actual_win_rate*100:.1f}%")
    log.info(f"  Break-even:    {_FLAT_MARKET_IMPLIED*100:.1f}%")

    log.info(f"\n  [Flat 1단위 배팅]")
    log.info(f"    총 PnL:  {total_flat:+.2f} units ({n_bets}경기)")
    log.info(f"    ROI:     {roi_flat:+.2f}%")

    log.info(f"\n  [Fractional Kelly ({kelly_fraction:.2f}×)]")
    log.info(f"    총 PnL:  {total_kelly:+.4f} units")
    log.info(f"    ROI:     {roi_kelly:+.2f}%")

    # Edge 구간별 수익률 분해
    log.info(f"\n  Edge 구간별 분석:")
    bins = [(0.03, 0.05), (0.05, 0.08), (0.08, 0.12), (0.12, 1.0)]
    for lo, hi in bins:
        mask = (bet_ev >= lo) & (bet_ev < hi)
        if mask.sum() == 0:
            continue
        pnl = flat_pnl[mask]
        wr  = bet_actual[mask].mean()
        log.info(
            f"    EV [{lo:.2f},{hi:.2f}): "
            f"n={mask.sum():3d}  실제승률={wr*100:.1f}%  "
            f"PnL={pnl.sum():+.1f}  ROI={pnl.mean()*100:+.1f}%"
        )

    # 누적 수익 플롯
    _plot_cumulative_pnl(
        cum_flat=cum_flat,
        kelly_pnl=kelly_pnl,
        n_bets=n_bets,
        path=Path(cfg["paths"]["models"]) / "betting_simulation.png",
    )

    return {
        "n_bets":           int(n_bets),
        "actual_win_rate":  float(actual_win_rate),
        "model_win_rate":   float(model_win_rate),
        "roi_flat":         float(roi_flat),
        "roi_kelly":        float(roi_kelly),
    }


def _plot_cumulative_pnl(
    cum_flat: np.ndarray,
    kelly_pnl: np.ndarray,
    n_bets: int,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(cum_flat, linewidth=1.5, color="steelblue")
    axes[0].axhline(0, color="red", linestyle="--", alpha=0.5)
    axes[0].set_title(f"Flat Betting Cumulative PnL (n={n_bets})")
    axes[0].set_xlabel("Bet #")
    axes[0].set_ylabel("Units")
    axes[0].grid(True, alpha=0.3)

    cum_kelly = np.cumsum(kelly_pnl)
    axes[1].plot(cum_kelly, linewidth=1.5, color="darkorange")
    axes[1].axhline(0, color="red", linestyle="--", alpha=0.5)
    axes[1].set_title(f"Fractional Kelly Cumulative PnL (n={n_bets})")
    axes[1].set_xlabel("Bet #")
    axes[1].set_ylabel("Units")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Betting Simulation (2024, Flat Market -110/-110)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Betting simulation 플롯 저장: {path}")


# ---------------------------------------------------------------------------
# 통합 실행
# ---------------------------------------------------------------------------

def run_all_tests() -> dict:
    # Test 1: out-of-time → 반환값에 lr_prob 포함 필요하므로 직접 호출
    log.info("\n" + "="*60)
    log.info("TEST 1 — Out-of-time (2024 시즌 전체)")
    log.info("="*60)

    ds = load_processed("dataset")
    test_df, y_test = _load_test_data()
    train_df = ds[(ds["split"] == "train") & (~ds["is_no_action"])].copy()

    base = _predict_base_models(test_df, train_df)

    models_dir = Path(cfg["paths"]["models"])
    with open(models_dir / "meta_lr.pkl", "rb") as f:
        meta_lr = pickle.load(f)
    with open(models_dir / "iso_calibrator.pkl", "rb") as f:
        iso = pickle.load(f)

    X_meta   = np.column_stack([base["xgb"], base["lgb"], base["cat"]])
    lr_prob  = meta_lr.predict_proba(X_meta)[:, 1]
    iso_prob = iso.transform(lr_prob)   # TEST 2 비교용만 사용 (실전 비활성화)

    t1_results = {}
    header = f"{'Model':<20} {'Log-Loss':>9} {'Brier':>8} {'AUC':>8}"
    sep    = "-" * 50
    log.info(f"\n{header}\n{sep}")

    compare = {
        "XGB (base)":       base["xgb"],
        "LGB (base)":       base["lgb"],
        "CAT (base)":       base["cat"],
        "Stacked (LR)":     lr_prob,
        "Stacked (LR+Iso)": iso_prob,   # 비교용, 실전=LR only
    }
    for name, probs in compare.items():
        ll  = log_loss(y_test, probs)
        bs  = brier_score_loss(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        log.info(f"{name:<20} {ll:>9.4f} {bs:>8.4f} {auc:>8.4f}")
        t1_results[name] = {"log_loss": ll, "brier": bs, "auc": auc}
    log.info(sep)
    log.info("Baseline (항상 홈팀): Log-Loss≈0.693, AUC=0.500")

    # Test 2: LR vs LR+Iso 비교 (iso_prob)
    # Test 3: 실전 파이프라인 기준 (lr_prob, use_calibration=false)
    t2_results = test2_calibration_comparison(lr_prob, iso_prob, y_test)
    t3_results = test3_betting_simulation(lr_prob, y_test, test_df)

    return {"test1": t1_results, "test2": t2_results, "test3": t3_results}
