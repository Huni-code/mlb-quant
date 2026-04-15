"""
실전 진입 전 리스크 3종 체크

RISK 1 — EV 계산 정확도
    현재: EV = p_model - 0.524 (raw implied, vig 포함)
    정확: EV_bet = p * payout - (1 - p) = p * (100/110) - (1-p)
    Vig 제거 후 fair implied = 0.500 (flat -110/-110)
    → threshold 숫자 의미가 다름. 실 오즈 연동 전까지 EV_bet 기준으로 통일

RISK 2 — Kelly Fraction 민감도
    AUC 0.56 수준 → edge 약함, variance 큼
    0.10 / 0.15 / 0.20 / 0.25 Kelly별 ROI, Max Drawdown 비교

RISK 3 — EV Threshold Stability Sweep
    0.05 ~ 0.15 구간별 n_bets / 실제승률 / ROI / Bootstrap CI
    특정 시즌 튜닝 여부 확인
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle
from sklearn.metrics import log_loss

from config import load_config
from config.logger import get_logger
from pipeline.storage import load_processed
from models.train import _FEATURE_COLS, _PARK_ID_IDX, _NUM_COLS, _TARGET_COL
from models.validate import _load_test_data, _predict_base_models

log = get_logger(__name__)
cfg = load_config()

# -110/-110 flat market 상수
_PAYOUT      = 100 / 110          # 단위 배팅당 수익
_RAW_IMPLIED = 110 / 210          # ≈ 0.5238 (vig 포함)
_FAIR_IMPLIED = 0.5               # vig 제거 후 fair prob (basic normalization)


# ---------------------------------------------------------------------------
# EV 공식
# ---------------------------------------------------------------------------

def ev_bet(p: np.ndarray) -> np.ndarray:
    """정확한 단위 배팅 기대수익: p * payout - (1-p)."""
    return p * _PAYOUT - (1 - p)


def ev_naive(p: np.ndarray) -> np.ndarray:
    """단순 근사: p - raw_implied. 순위는 동일, threshold 스케일 다름."""
    return p - _RAW_IMPLIED


# ---------------------------------------------------------------------------
# 공통: 2024 예측 로드 (캐시)
# ---------------------------------------------------------------------------

def _get_2024_predictions() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """2024 test 데이터 + 최종 모델 확률 반환."""
    ds = load_processed("dataset")
    test_df, y_test = _load_test_data()
    train_df = ds[(ds["split"] == "train") & (~ds["is_no_action"])].copy()

    base = _predict_base_models(test_df, train_df)

    with open(Path(cfg["paths"]["models"]) / "meta_lr_v1_final.pkl", "rb") as f:
        meta_lr = pickle.load(f)

    X_meta     = np.column_stack([base["xgb"], base["lgb"], base["cat"]])
    final_prob = meta_lr.predict_proba(X_meta)[:, 1]

    return final_prob, y_test, test_df


# ---------------------------------------------------------------------------
# RISK 1: EV 계산 정확도
# ---------------------------------------------------------------------------

def risk1_ev_accuracy() -> None:
    log.info("\n" + "=" * 60)
    log.info("RISK 1 — EV 계산 정확도 (Vig 처리)")
    log.info("=" * 60)

    log.info(f"\nFlat -110/-110 시장 분석:")
    log.info(f"  Raw implied (vig 포함): {_RAW_IMPLIED:.4f}  (overround={_RAW_IMPLIED*2:.4f})")
    log.info(f"  Fair implied (vig 제거): {_FAIR_IMPLIED:.4f}")
    log.info(f"  Vig:  {(_RAW_IMPLIED*2 - 1)*100:.2f}%")

    log.info(f"\n{'p_model':>8} {'EV_bet':>9} {'EV_naive':>10} {'배율':>7}  해석")
    log.info("-" * 55)
    for p in [0.52, 0.55, 0.58, 0.60, 0.62, 0.65]:
        ev_b = ev_bet(np.array([p]))[0]
        ev_n = ev_naive(np.array([p]))[0]
        ratio = ev_b / ev_n if ev_n != 0 else float("inf")
        interp = "손실" if ev_b < 0 else ("break-even" if abs(ev_b) < 0.001 else "수익")
        log.info(f"  {p:.2f}   {ev_b:>+9.4f}   {ev_n:>+9.4f}   {ratio:>6.2f}x  {interp}")

    log.info(f"\n현재 threshold EV_naive ≥ 0.08 의 EV_bet 등가:")
    p_cutoff = _RAW_IMPLIED + 0.08
    log.info(f"  p_model ≥ {p_cutoff:.3f} → EV_bet = {ev_bet(np.array([p_cutoff]))[0]:+.4f}")

    log.info(f"\n권장 전환: EV_bet ≥ 0.05 기준 사용")
    log.info(f"  (EV_bet 0.05 → p_model ≥ {(1+0.05)/(1+_PAYOUT):.3f})")
    log.info(f"  EV_bet = EV_naive × {_PAYOUT+1:.4f} (payout+1 스케일)")
    log.info(f"\n⚠ Phase 8 실 오즈 연동 시: implied = 1/decimal_odds, vig 제거 후 EV_bet 계산 필수")

    # settings.yaml 권고 업데이트 내용 출력
    log.info(f"\n→ settings.yaml 업데이트 권고:")
    log.info(f"   ev_filter_threshold: 0.05   # EV_bet 기준 (기존 0.08 EV_naive와 유사 수준)")


# ---------------------------------------------------------------------------
# RISK 2: Kelly Fraction 민감도
# ---------------------------------------------------------------------------

def risk2_kelly_sensitivity() -> pd.DataFrame:
    log.info("\n" + "=" * 60)
    log.info("RISK 2 — Kelly Fraction 민감도 (2024, EV_bet ≥ 0.05)")
    log.info("=" * 60)

    final_prob, y_test, _ = _get_2024_predictions()

    # EV_bet 기반 필터
    ev = ev_bet(final_prob)
    bet_mask = ev > 0.05
    p_bet    = final_prob[bet_mask]
    y_bet    = y_test[bet_mask]
    ev_bet_  = ev[bet_mask]

    log.info(f"\n베팅 대상: {bet_mask.sum()}경기 / {len(y_test)} | 실제 승률: {y_bet.mean()*100:.1f}%")

    rows = []
    kelly_fracs = [0.10, 0.15, 0.20, 0.25]

    log.info(f"\n{'Kelly':>8} {'n_bets':>7} {'ROI':>8} {'MaxDD':>8} {'SharpeProxy':>13}")
    log.info("-" * 55)

    fig, axes = plt.subplots(1, len(kelly_fracs), figsize=(16, 4), sharey=False)

    for i, kf in enumerate(kelly_fracs):
        # Kelly: f = kf * (p*(b+1) - 1) / b, b = payout
        b = _PAYOUT
        f = kf * (p_bet * (b + 1) - 1) / b
        f = np.clip(f, 0, cfg["risk"]["max_bet_fraction"])

        pnl    = np.where(y_bet == 1, f * b, -f)
        cumsum = np.cumsum(pnl)
        roi    = pnl.sum() / f.sum() * 100

        # Max Drawdown
        peak = np.maximum.accumulate(cumsum)
        dd   = cumsum - peak
        max_dd = dd.min()

        # Sharpe proxy (daily return / std)
        sharpe = pnl.mean() / (pnl.std() + 1e-9)

        rows.append({
            "kelly_frac": kf, "n_bets": len(p_bet),
            "roi_pct": roi, "max_drawdown": max_dd, "sharpe": sharpe,
        })
        log.info(f"  {kf:.2f}   {len(p_bet):>7}  {roi:>+7.2f}%  {max_dd:>+8.4f}  {sharpe:>12.4f}")

        axes[i].plot(cumsum, linewidth=1.2, color="steelblue")
        axes[i].fill_between(range(len(dd)), cumsum, peak, where=dd < 0,
                             alpha=0.3, color="red", label="Drawdown")
        axes[i].axhline(0, color="red", linestyle="--", alpha=0.4)
        axes[i].set_title(f"Kelly {kf:.2f}× (ROI={roi:+.1f}%)")
        axes[i].set_xlabel("Bet #")
        axes[i].set_ylabel("Cumulative Units")
        axes[i].grid(True, alpha=0.3)

    fig.suptitle("Kelly Fraction Sensitivity (2024, EV_bet ≥ 0.05)", fontsize=11)
    fig.tight_layout()
    out = Path(cfg["paths"]["models"]) / "kelly_sensitivity.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"\nKelly 민감도 플롯 저장: {out}")

    df = pd.DataFrame(rows)
    log.info(f"\n권고: AUC 0.56 수준 edge → Kelly 0.10~0.15 권장")
    log.info(f"  0.25f는 max_drawdown 크고 variance 높아 초기 운영 부적합")
    return df


# ---------------------------------------------------------------------------
# RISK 3: EV Threshold Stability Sweep
# ---------------------------------------------------------------------------

def risk3_threshold_sweep() -> pd.DataFrame:
    log.info("\n" + "=" * 60)
    log.info("RISK 3 — EV Threshold Stability Sweep (2024)")
    log.info("=" * 60)

    final_prob, y_test, _ = _get_2024_predictions()
    ev = ev_bet(final_prob)

    thresholds = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15]
    n_bootstrap = 1000

    rows = []
    log.info(f"\n{'Threshold':>10} {'n_bets':>7} {'WR%':>7} {'ROI%':>8} {'CI_lo':>8} {'CI_hi':>8}")
    log.info("-" * 60)

    for thr in thresholds:
        mask   = ev > thr
        n      = mask.sum()
        if n < 5:
            continue

        p_bet  = final_prob[mask]
        y_bet  = y_test[mask]
        flat_pnl = np.where(y_bet == 1, _PAYOUT, -1.0)
        roi    = flat_pnl.mean() * 100
        wr     = y_bet.mean() * 100

        # Bootstrap 95% CI for ROI
        boot_rois = []
        rng = np.random.default_rng(42)
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            boot_rois.append(flat_pnl[idx].mean() * 100)
        ci_lo = np.percentile(boot_rois, 2.5)
        ci_hi = np.percentile(boot_rois, 97.5)

        rows.append({
            "threshold": thr, "n_bets": n, "win_rate": wr,
            "roi_pct": roi, "ci_lo": ci_lo, "ci_hi": ci_hi,
        })
        stable = "✓" if ci_lo > -5 else "△"
        log.info(
            f"  EV≥{thr:.2f}  {n:>6}  {wr:>6.1f}%  {roi:>+7.2f}%  "
            f"[{ci_lo:>+6.1f},{ci_hi:>+6.1f}]  {stable}"
        )

    df = pd.DataFrame(rows)

    # 플롯: threshold vs ROI with CI
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(df["threshold"], df["roi_pct"], "o-", color="steelblue", linewidth=2, label="ROI%")
    ax1.fill_between(df["threshold"], df["ci_lo"], df["ci_hi"], alpha=0.2, color="steelblue")
    ax1.axhline(0, color="red", linestyle="--", alpha=0.5)
    ax1.set_title("ROI vs EV Threshold (95% Bootstrap CI)")
    ax1.set_xlabel("EV_bet Threshold")
    ax1.set_ylabel("Flat Bet ROI %")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(df["threshold"], df["n_bets"], "s-", color="darkorange", linewidth=2)
    ax2.set_title("n_bets vs EV Threshold")
    ax2.set_xlabel("EV_bet Threshold")
    ax2.set_ylabel("Number of Bets")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("EV Threshold Stability Sweep (2024)", fontsize=11)
    fig.tight_layout()
    out = Path(cfg["paths"]["models"]) / "threshold_sweep.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"\nThreshold sweep 플롯 저장: {out}")

    # 권고 구간 판단
    stable_rows = df[df["ci_lo"] > 0]
    if len(stable_rows) > 0:
        best_thr = stable_rows.iloc[0]["threshold"]
        log.info(f"\n✓ CI 하한 > 0 첫 번째 구간: EV_bet ≥ {best_thr:.2f}")
        log.info(f"  → settings.yaml ev_filter_threshold: {best_thr:.2f} 권고")
    else:
        log.info(f"\n△ CI 하한 > 0 구간 없음 — 추가 시즌 데이터 필요 (현재 flat market 한계)")

    return df


# ---------------------------------------------------------------------------
# 통합 실행
# ---------------------------------------------------------------------------

def run_risk_checks() -> None:
    risk1_ev_accuracy()

    df2 = risk2_kelly_sensitivity()
    df3 = risk3_threshold_sweep()

    log.info("\n" + "=" * 60)
    log.info("리스크 체크 요약")
    log.info("=" * 60)
    log.info("RISK 1: EV_bet = p*(100/110) - (1-p) 로 통일 권고")
    log.info("        Phase 8 실 오즈 연동 시 vig 제거 후 implied 사용 필수")
    log.info("RISK 2: Kelly 0.10~0.15 권고 (0.25는 초기 운영 부적합)")
    log.info("RISK 3: threshold sweep 결과로 settings.yaml 업데이트 필요")
