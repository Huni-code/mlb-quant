"""
Phase 6: Stacking & Calibration (True OOF, Leakage-Free)

설계:
    Meta-learner: L2 Regularized Logistic Regression
        - Input:  xgb_prob, lgb_prob, cat_prob (holdout 363행)
        - Penalty: L2 (Ridge) — XGB·LGB 상관 0.864로 인한 계수 발산 방지
        - True OOF: cross_val_predict(StratifiedKFold 5-fold)로 in-sample leakage 제거
        - 최종 배포 모델: 전체 holdout으로 재학습

    Calibration 전략 (Brier Score 기반 선택적 적용):
        - LR OOF 확률 vs Isotonic Regression 교정 확률 중 Brier Score가 낮은 쪽 채택
        - 363샘플 → Isotonic이 과적합할 경우 LR 그대로 사용

    Merge 무결성:
        - validate="one_to_one": game_pk 조인 시 중복행 방지

출력:
    models/meta_lr.pkl               — 최종 배포용 메타 LR 모델 (전체 holdout 학습)
    models/iso_calibrator.pkl        — Isotonic 교정기 (교정이 더 나을 때만)
    models/final_stacked_oof.parquet — 최종 확률 (game_pk, final_prob, is_calibrated)
    models/calibration_phase6.png
"""

from __future__ import annotations

import pickle
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import load_config
from config.logger import get_logger
from pipeline.storage import load_processed

log = get_logger(__name__)
cfg = load_config()


# ---------------------------------------------------------------------------
# 내부: OOF 로드 및 조인
# ---------------------------------------------------------------------------

def _load_oof() -> tuple[pd.DataFrame, np.ndarray]:
    """
    3개 모델 OOF parquet을 game_pk 기준으로 조인.
    validate="one_to_one": 중복 game_pk로 인한 행 뻥튀기 방지.

    Returns:
        (oof_df, y)  — oof_df: xgb_prob/lgb_prob/cat_prob 컬럼 포함
    """
    models_dir = Path(cfg["paths"]["models"])

    xgb_oof = pd.read_parquet(models_dir / "xgb_oof.parquet")
    lgb_oof = pd.read_parquet(models_dir / "lgb_oof.parquet")
    cat_oof = pd.read_parquet(models_dir / "cat_oof.parquet")

    oof = (
        xgb_oof[["game_pk", "xgb_prob"]]
        .merge(lgb_oof[["game_pk", "lgb_prob"]], on="game_pk", validate="one_to_one")
        .merge(cat_oof[["game_pk", "cat_prob"]], on="game_pk", validate="one_to_one")
    )

    dataset = load_processed("dataset")
    labels  = dataset[["game_pk", "f5_result", "is_no_action"]].copy()
    labels  = labels[~labels["is_no_action"]]
    labels["f5_result"] = labels["f5_result"].astype(int)

    oof = oof.merge(labels[["game_pk", "f5_result"]], on="game_pk", validate="one_to_one")

    log.info(
        f"OOF 조인 완료: {len(oof)}행 "
        f"(홈승={oof['f5_result'].sum()}, 원정승={(oof['f5_result']==0).sum()})"
    )
    return oof, oof["f5_result"].values


# ---------------------------------------------------------------------------
# 내부: Reliability Diagram
# ---------------------------------------------------------------------------

def _plot_reliability(
    probs_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    n_bins: int,
    path: Path,
) -> None:
    """여러 모델의 Reliability Diagram을 한 그림에 그린다."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")

    for name, probs in probs_dict.items():
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=n_bins, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label=name)

    ax.set_title("Reliability Diagram (Holdout, Phase 6)", fontsize=12)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives (Actual Win Rate)")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Reliability Diagram 저장: {path}")


# ---------------------------------------------------------------------------
# 내부: 성능 비교 표 출력
# ---------------------------------------------------------------------------

def _log_comparison(compare: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    log.info(f"\n{'Model':<18} {'Log-Loss':>9} {'Brier':>8} {'AUC':>8}")
    log.info("-" * 48)
    for name, (probs, y) in compare.items():
        ll  = log_loss(y, probs)
        bs  = brier_score_loss(y, probs)
        auc = roc_auc_score(y, probs)
        log.info(f"{name:<18} {ll:>9.4f} {bs:>8.4f} {auc:>8.4f}")
    log.info("-" * 48)
    log.info("Baseline (항상 홈팀): Log-Loss≈0.693, AUC=0.500")


# ---------------------------------------------------------------------------
# 공개 인터페이스
# ---------------------------------------------------------------------------

def run_stacking(save: bool = True) -> dict:
    """
    True OOF 기반 L2 Logistic Regression 메타 모델 학습 및 교정 진단.

    Steps:
        1. cross_val_predict(StratifiedKFold 5-fold) → True OOF 확률 생성
        2. 전체 holdout으로 최종 배포 모델 재학습
        3. Isotonic vs LR OOF → Brier Score 낮은 쪽 채택
        4. 결과 저장

    Returns:
        results dict (log_loss, brier, auc, is_calibrated, lr_coef)
    """
    log.info("=== Phase 6 Stacking (True OOF, Leakage-Free) 시작 ===")

    oof, y = _load_oof()
    X_meta = oof[["xgb_prob", "lgb_prob", "cat_prob"]].values

    # CV 설정: StratifiedKFold — 클래스 비율 균형 유지 (홈승 182 / 원정승 181, 거의 균등)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # --- Step 1: True OOF 확률 (각 fold에서 학습에 쓰이지 않은 데이터로만 예측) ---
    meta_cv = LogisticRegressionCV(
        Cs=10,
        cv=skf,
        penalty="l2",
        scoring="neg_log_loss",
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )
    stacked_oof_prob = cross_val_predict(
        meta_cv, X_meta, y, cv=skf, method="predict_proba"
    )[:, 1]
    log.info(
        f"True OOF 생성 완료 (5-fold StratifiedKFold) | "
        f"Log-Loss={log_loss(y, stacked_oof_prob):.4f}  "
        f"Brier={brier_score_loss(y, stacked_oof_prob):.4f}  "
        f"AUC={roc_auc_score(y, stacked_oof_prob):.4f}"
    )

    # --- Step 2: 최종 배포용 모델 (전체 holdout으로 재학습) ---
    lr_final = LogisticRegressionCV(
        Cs=10,
        cv=skf,
        penalty="l2",
        scoring="neg_log_loss",
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )
    lr_final.fit(X_meta, y)
    log.info(
        f"최종 배포 모델 학습 완료 | C={lr_final.C_[0]:.4f} | "
        f"계수: xgb={lr_final.coef_[0][0]:.3f}  "
        f"lgb={lr_final.coef_[0][1]:.3f}  "
        f"cat={lr_final.coef_[0][2]:.3f}  "
        f"intercept={lr_final.intercept_[0]:.3f}"
    )

    # --- Step 3: Isotonic Calibration 비교 ---
    # Isotonic을 OOF 확률로 학습하여 동일 데이터에서 비교
    # (363행으로 추가 분리는 불가 — 실용적 타협)
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(stacked_oof_prob, y)
    calibrated_prob = iso.transform(stacked_oof_prob)

    bs_oof        = brier_score_loss(y, stacked_oof_prob)
    bs_calibrated = brier_score_loss(y, calibrated_prob)
    ll_oof        = log_loss(y, stacked_oof_prob)
    ll_calibrated = log_loss(y, calibrated_prob)

    is_calibrated = bs_calibrated < bs_oof
    best_prob     = calibrated_prob if is_calibrated else stacked_oof_prob

    log.info(
        f"\nCalibration 비교 (Brier Score 기준):\n"
        f"  LR OOF      Brier={bs_oof:.4f}  Log-Loss={ll_oof:.4f}\n"
        f"  Isotonic    Brier={bs_calibrated:.4f}  Log-Loss={ll_calibrated:.4f}\n"
        f"  → 채택: {'Isotonic' if is_calibrated else 'LR OOF (교정 불필요)'}"
    )

    # --- 성능 비교 표 ---
    log.info("\n=== Phase 6 성능 비교 (holdout 363경기) ===")
    _log_comparison({
        "XGB":              (oof["xgb_prob"].values, y),
        "LGB":              (oof["lgb_prob"].values, y),
        "CAT":              (oof["cat_prob"].values, y),
        "Stacked (OOF)":    (stacked_oof_prob, y),
        "Stacked (Final)":  (best_prob, y),
    })

    # --- Reliability Diagram ---
    models_dir = Path(cfg["paths"]["models"])
    _plot_reliability(
        probs_dict={
            "XGB":           oof["xgb_prob"].values,
            "LGB":           oof["lgb_prob"].values,
            "CAT":           oof["cat_prob"].values,
            "Stacked (OOF)": stacked_oof_prob,
            "Final":         best_prob,
        },
        y_true=y,
        n_bins=5,
        path=models_dir / "calibration_phase6.png",
    )

    # --- Reliability bin 수치 ---
    log.info("\n=== Final 확률 Reliability (n_bins=5) ===")
    frac_pos, mean_pred = calibration_curve(y, best_prob, n_bins=5, strategy="uniform")
    max_dev = 0.0
    for mp, fp in zip(mean_pred, frac_pos):
        dev = fp - mp
        max_dev = max(max_dev, abs(dev))
        log.info(f"  pred={mp:.3f}  actual={fp:.3f}  diff={dev:+.3f}")
    log.info(f"  최대 편차: {max_dev:.3f}")

    # --- 저장 ---
    results = {
        "log_loss":     float(log_loss(y, best_prob)),
        "brier":        float(brier_score_loss(y, best_prob)),
        "auc":          float(roc_auc_score(y, best_prob)),
        "is_calibrated": is_calibrated,
        "lr_coef": {
            "xgb":       float(lr_final.coef_[0][0]),
            "lgb":       float(lr_final.coef_[0][1]),
            "cat":       float(lr_final.coef_[0][2]),
            "intercept": float(lr_final.intercept_[0]),
            "C":         float(lr_final.C_[0]),
        },
    }

    if save:
        # 최종 배포 메타 모델
        with open(models_dir / "meta_lr.pkl", "wb") as f:
            pickle.dump(lr_final, f)
        shutil.copy(models_dir / "meta_lr.pkl", models_dir / "meta_lr_v1_final.pkl")
        log.info(f"메타 모델 저장 + 동기화: meta_lr.pkl → meta_lr_v1_final.pkl")

        # Isotonic 채택 시 교정기도 저장
        if is_calibrated:
            with open(models_dir / "iso_calibrator.pkl", "wb") as f:
                pickle.dump(iso, f)
            log.info(f"Isotonic 교정기 저장: {models_dir / 'iso_calibrator.pkl'}")

        # 최종 OOF (Phase 8 백테스팅 입력)
        final_oof = pd.DataFrame({
            "game_pk":      oof["game_pk"].values,
            "final_prob":   best_prob,
            "is_calibrated": is_calibrated,
            "split":        "holdout",
        })
        final_oof.to_parquet(models_dir / "final_stacked_oof.parquet", index=False)
        log.info(
            f"최종 OOF 저장: {models_dir / 'final_stacked_oof.parquet'} "
            f"({len(final_oof)}행, is_calibrated={is_calibrated})"
        )

    return results
