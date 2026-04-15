# notebooks/conditional_shap.py (최종본)

from __future__ import annotations
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier
import lightgbm as lgb_lib
from catboost import CatBoostClassifier, Pool

from config import load_config
from config.logger import get_logger
from models.train import _FEATURE_COLS, _PARK_ID_IDX
from models.validate import _load_test_data, _encode_park_id_test, _prep_cat_test
from pipeline.backtesting import build_backtest_df
from pipeline.storage import load_processed

log = get_logger(__name__)
cfg = load_config()
_MODELS_DIR = Path(cfg["paths"]["models"])

_THRESHOLD_RATIO   = 0.30
_THRESHOLD_ABS     = 0.002
_SIGN_FLIP_ABS_MAX = 0.005
_MODELS            = ["xgb", "lgb", "cat"]


def _compute_shap(
    model_name: str,
    X_enc: np.ndarray,
    X_cat: pd.DataFrame,
) -> np.ndarray:
    """
    단일 모델 SHAP. shape: (n_samples, n_features)
    cat은 X_cat 사용, xgb/lgb는 X_enc 사용. X_enc는 cat일 때 무시됨.
    """
    if model_name == "xgb":
        m = XGBClassifier()
        m.load_model(str(_MODELS_DIR / "xgb_fold2.json"))
        sv = shap.TreeExplainer(m).shap_values(X_enc)
        return sv[1] if isinstance(sv, list) else sv

    elif model_name == "lgb":
        booster = lgb_lib.Booster(model_file=str(_MODELS_DIR / "lgb_fold2.txt"))
        sv = shap.TreeExplainer(booster).shap_values(X_enc)
        return sv[1] if isinstance(sv, list) else sv

    elif model_name == "cat":
        # X_enc 무시 — CatBoost는 반드시 Pool 사용
        m = CatBoostClassifier()
        m.load_model(str(_MODELS_DIR / "cat_fold2.cbm"))
        pool = Pool(X_cat, cat_features=[_PARK_ID_IDX],
                    feature_names=_FEATURE_COLS)
        sv = shap.TreeExplainer(m).shap_values(pool)
        return sv[1] if isinstance(sv, list) else sv

    raise ValueError(f"Unknown model: {model_name}")


def classify(row: pd.Series) -> str:
    """
    Decision Matrix.
    - 제거: 3모델 모두 Silent Noise (consensus)
    - 제거 검토: 2모델 이상 sign_flip + 절대값 낮음
    - 유지: 1모델 이상 Hidden Gem
    - 검토: Unstable (XGB 기준)
    - 유지: Stable Signal
    """
    # 제거: 3모델 합의
    if row["n_models_silent"] == 3:
        return "Silent Noise → 제거"

    # sign_flip: 2모델 이상 + 절대값 낮음
    if row["n_models_sign_flip"] >= 2 and row["underdog_xgb"] < _SIGN_FLIP_ABS_MAX:
        return "Sign Flip → 제거 검토"

    # Hidden Gem: 1모델 이상에서 global 낮지만 underdog 높음
    is_hidden_any = any(
        row[f"global_{m}"] < _THRESHOLD_ABS and row[f"underdog_{m}"] > _THRESHOLD_ABS
        for m in _MODELS
    )
    if is_hidden_any:
        return "Hidden Gem → 유지"

    # Unstable: XGB 기준 std 과대
    if row["underdog_std_xgb"] > row["underdog_xgb"] * 2:
        return "Unstable → 검토"

    # Stable Signal: XGB 랭킹 차이 적음
    if abs(row["global_rank_xgb"] - row["underdog_rank_xgb"]) <= 3:
        return "Stable Signal → 유지"

    return "검토"


def run_conditional_shap(save: bool = True) -> pd.DataFrame:
    # ------------------------------------------------------------------
    # 1. 데이터 준비
    # ------------------------------------------------------------------
    ds = load_processed("dataset")
    test_df, y_test = _load_test_data()
    train_df = ds[(ds["split"] == "train") & (~ds["is_no_action"])].copy()

    bt = build_backtest_df(2024)
    test_merged = test_df.merge(
        bt[["game_pk", "market_fair_home"]], on="game_pk", how="left"
    )

    n_na = test_merged["market_fair_home"].isna().sum()
    log.info(f"오즈 미조인: {n_na}건 — global SHAP 포함, 마스크 제외 (의도적)")

    underdog_mask = (test_merged["market_fair_home"] < 0.5).values
    favorite_mask = (test_merged["market_fair_home"] >= 0.5).values
    log.info(f"전체: {len(test_merged)} | underdog: {underdog_mask.sum()} "
             f"| favorite: {favorite_mask.sum()} | NaN: {n_na}")

    # 인코딩
    X_enc = _encode_park_id_test(
        train_df[_FEATURE_COLS].copy(),
        test_merged[_FEATURE_COLS].copy(),
    )
    X_cat = _prep_cat_test(test_merged)

    # 컬럼 순서 검증 — SHAP 피처 인덱스 어긋나면 전체 분석 틀어짐
    assert list(X_cat.columns) == _FEATURE_COLS, \
        f"X_cat 컬럼 순서 불일치: {list(X_cat.columns)} vs {_FEATURE_COLS}"
    log.info("X_cat 컬럼 순서 검증 통과 ✓")

    # ------------------------------------------------------------------
    # 2. 3모델 SHAP 계산 (루프 단순화)
    # ------------------------------------------------------------------
    shap_dict = {}
    for name in _MODELS:
        log.info(f"SHAP 계산: {name}")
        shap_dict[name] = _compute_shap(name, X_enc, X_cat)
        log.info(f"  {name} shape: {shap_dict[name].shape}")

    # ------------------------------------------------------------------
    # 3. 통계 계산
    # ------------------------------------------------------------------
    rows = []
    for feat_idx, feat_name in enumerate(_FEATURE_COLS):
        row = {"feature": feat_name}
        n_silent    = 0
        n_sign_flip = 0

        for m in _MODELS:
            sv     = shap_dict[m]
            sv_all = sv[:, feat_idx]
            sv_ud  = sv[underdog_mask, feat_idx]
            sv_fv  = sv[favorite_mask, feat_idx]

            g_abs = np.abs(sv_all).mean()
            u_abs = np.abs(sv_ud).mean()
            f_abs = np.abs(sv_fv).mean()
            u_std = np.abs(sv_ud).std()
            ratio = u_abs / max(g_abs, 1e-9)

            row[f"global_{m}"]       = g_abs
            row[f"underdog_{m}"]     = u_abs
            row[f"favorite_{m}"]     = f_abs
            row[f"underdog_std_{m}"] = u_std
            row[f"ratio_{m}"]        = ratio

            if ratio < _THRESHOLD_RATIO:
                n_silent += 1

            # sign_flip: global vs underdog 방향 비교
            sign_g = np.sign(sv_all.mean())
            sign_u = np.sign(sv_ud.mean())
            if sign_g != sign_u:
                n_sign_flip += 1

        row["n_models_silent"]    = n_silent
        row["n_models_sign_flip"] = n_sign_flip
        row["consensus_remove"]   = n_silent == 3
        rows.append(row)

    comparison = pd.DataFrame(rows)
    comparison["global_rank_xgb"]   = comparison["global_xgb"].rank(ascending=False).astype(int)
    comparison["underdog_rank_xgb"] = comparison["underdog_xgb"].rank(ascending=False).astype(int)
    comparison["decision"]          = comparison.apply(classify, axis=1)
    comparison = comparison.sort_values("underdog_xgb", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 4. 결과 출력
    # ------------------------------------------------------------------
    cols_show = ["feature", "global_xgb", "underdog_xgb",
                 "ratio_xgb", "ratio_lgb", "ratio_cat",
                 "n_models_silent", "n_models_sign_flip", "decision"]
    log.info("\n=== Conditional SHAP (3모델 교차) ===")
    log.info(comparison[cols_show].to_string(
        float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)
    ))

    remove = comparison[comparison["decision"].str.contains("제거")]
    hidden = comparison[comparison["decision"].str.contains("Hidden")]
    review = comparison[comparison["decision"].str.contains("검토")]

    log.info(f"\n제거 후보 ({len(remove)}개):")
    if len(remove):
        log.info(remove[["feature", "ratio_xgb", "ratio_lgb", "ratio_cat", "decision"]].to_string())

    log.info(f"\nHidden Gem ({len(hidden)}개):")
    if len(hidden):
        log.info(hidden[["feature", "global_xgb", "underdog_xgb"]].to_string())

    log.info(f"\nUnstable 검토 ({len(review)}개):")
    if len(review):
        log.info(review[["feature", "underdog_xgb", "underdog_std_xgb", "decision"]].to_string())

    log.info("\n⚠️  피처 제거 후 검증은 반드시 2025 OOT로 수행 (2024 재사용 시 leakage)")

    # ------------------------------------------------------------------
    # 5. 시각화
    # ------------------------------------------------------------------
    for ctx_name, mask in [("global", np.ones(len(X_enc), dtype=bool)),
                            ("underdog", underdog_mask)]:
        shap.summary_plot(
            shap_dict["xgb"][mask], X_enc[mask],
            feature_names=_FEATURE_COLS,
            show=False, max_display=27,
        )
        plt.title(f"XGB SHAP — {ctx_name} (n={mask.sum()})")
        plt.tight_layout()
        plt.savefig(_MODELS_DIR / f"shap_{ctx_name}_summary.png",
                    dpi=150, bbox_inches="tight")
        plt.close()

    # ------------------------------------------------------------------
    # 6. 저장
    # ------------------------------------------------------------------
    if save:
        out = _MODELS_DIR / "conditional_shap_results.parquet"
        comparison.to_parquet(out, index=False)
        log.info(f"저장: {out}")

    return comparison


if __name__ == "__main__":
    run_conditional_shap(save=True)
