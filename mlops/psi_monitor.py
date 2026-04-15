"""
PSI (Population Stability Index) 드리프트 모니터링

기준 분포: dataset.parquet train 셋 (2022~2023)
비교 분포: features_{year}.parquet (실전 누적)
체크 주기: settings.yaml mlops.psi_check_interval_days (7일)

PSI 해석:
    < 0.10        안정
    0.10~0.20     경고
    > 0.20        재학습 트리거
    known_exception: 구조적 변화 (is_pitch_clock 등), 트리거 제외

피처 처리:
    수치형 (25개): train 10-bin 고정 경계 + NaN 별도 bin
    이진형 (2개):  is_pitch_clock, is_shift_restricted → 0/1 비율
    범주형 (1개):  park_id → 카테고리 비율 비교
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from config import load_config
from config.logger import get_logger
from models.train import _FEATURE_COLS
from pipeline.storage import load_processed

log = get_logger(__name__)
cfg = load_config()

_MODELS_DIR = Path(cfg["paths"]["models"])
_PSI_CFG    = cfg["mlops"]

_PSI_WARNING = _PSI_CFG["psi_threshold_warning"]    # 0.10
_PSI_RETRAIN = _PSI_CFG["psi_threshold_retrain"]    # 0.20
_INTERVAL    = _PSI_CFG["psi_check_interval_days"]  # 7

_N_BINS     = 10
_N_LOW_CONF = 200
_MIN_VALID  = 10   # 유효 샘플 이 미만 → degenerate

_BINARY_FEATS = ["is_pitch_clock", "is_shift_restricted"]
_CAT_FEATS    = ["park_id"]
_NUM_FEATS    = [f for f in _FEATURE_COLS
                 if f not in _BINARY_FEATS + _CAT_FEATS]


# ---------------------------------------------------------------------------
# PSI 계산 유틸
# ---------------------------------------------------------------------------

def _psi_numeric(
    train_col: pd.Series,
    live_col: pd.Series,
) -> tuple[float, dict]:
    """
    수치형 PSI.
    - train 기준 10-bin 경계 고정
    - NaN 별도 bin (NaN 비율 변화 자체가 drift 신호)
    - degenerate 방어: 유효 샘플 < _MIN_VALID → psi=0
    """
    train_valid = train_col.dropna()
    live_valid  = live_col.dropna()

    base_detail = {
        "train_nan_pct": float(train_col.isna().mean()),
        "live_nan_pct":  float(live_col.isna().mean()),
        "nan_drift":     float(live_col.isna().mean() - train_col.isna().mean()),
    }

    # degenerate: 유효 샘플 부족
    if len(live_valid) < _MIN_VALID:
        return 0.0, {"degenerate": True, **base_detail}

    # train 기준 bin 경계 고정
    quantiles = np.arange(_N_BINS + 1) * (100 / _N_BINS)
    edges     = np.percentile(train_valid, quantiles)
    edges     = np.unique(edges)

    # degenerate: 단일값 피처
    if len(edges) < 2:
        return 0.0, {"degenerate": True, **base_detail}

    def _bin_pct(series: pd.Series) -> np.ndarray:
        n_total = len(series)
        n_nan   = series.isna().sum()
        counts  = np.histogram(series.dropna(), bins=edges)[0]
        counts  = np.append(counts, n_nan)
        return counts / max(n_total, 1)

    train_pct = _bin_pct(train_col)
    live_pct  = _bin_pct(live_col)

    eps      = 1e-6
    psi_bins = (live_pct - train_pct) * np.log(
        (live_pct + eps) / (train_pct + eps)
    )

    return float(psi_bins.sum()), {"degenerate": False, **base_detail}


def _psi_binary(
    train_col: pd.Series,
    live_col: pd.Series,
) -> tuple[float, dict]:
    """이진형 PSI (0/1 비율 비교)."""
    t = float(train_col.mean())
    l = float(live_col.mean())
    eps = 1e-6
    psi = sum(
        (lv - tv) * np.log((lv + eps) / (tv + eps))
        for tv, lv in [(t, l), (1 - t, 1 - l)]
    )
    return float(psi), {
        "train_rate":    t,
        "live_rate":     l,
        "rate_diff":     l - t,
        "nan_drift":     0.0,
        "train_nan_pct": float(train_col.isna().mean()),
        "live_nan_pct":  float(live_col.isna().mean()),
    }


def _psi_categorical(
    train_col: pd.Series,
    live_col: pd.Series,
) -> tuple[float, dict]:
    """범주형 PSI (카테고리 비율 비교)."""
    all_cats  = set(train_col.dropna().unique())
    live_cats = set(live_col.dropna().unique())
    new_cats  = live_cats - all_cats

    train_dist = train_col.value_counts(normalize=True, dropna=False)
    live_dist  = live_col.value_counts(normalize=True, dropna=False)

    eps = 1e-6
    psi = sum(
        (float(live_dist.get(c, 0)) - float(train_dist.get(c, 0)))
        * np.log(
            (float(live_dist.get(c, 0)) + eps)
            / (float(train_dist.get(c, 0)) + eps)
        )
        for c in all_cats
    )
    return float(psi), {
        "n_train_cats":  len(all_cats),
        "n_live_cats":   len(live_cats),
        "new_cats":      len(new_cats),
        "new_cat_pct":   float(live_col.isin(new_cats).mean()) if new_cats else 0.0,
        "nan_drift":     0.0,
        "train_nan_pct": float(train_col.isna().mean()),
        "live_nan_pct":  float(live_col.isna().mean()),
    }


# ---------------------------------------------------------------------------
# 메인 PSI 실행
# ---------------------------------------------------------------------------

def run_psi_check(year: int = 2026, save: bool = True) -> pd.DataFrame:
    """
    전체 피처 PSI 계산 및 드리프트 감지.

    known_exceptions: settings.yaml 매 실행마다 재로드
    (상시 프로세스로 전환 시 yaml 수정 즉시 반영)

    Returns:
        피처별 PSI 결과 DataFrame
    """
    today = date.today().isoformat()

    # settings 매 실행마다 재로드 (상시 프로세스 대비)
    known_exceptions = set(
        cfg["mlops"].get("psi_known_exceptions", [])
    )

    log.info(f"=== PSI 체크 | {today} | 비교 연도: {year} ===")
    log.info(f"Known exceptions: {known_exceptions}")

    # ------------------------------------------------------------------
    # 1. 기준 분포 (train)
    # ------------------------------------------------------------------
    ds    = load_processed("dataset")
    train = ds[(ds["split"] == "train") & (~ds["is_no_action"])].copy()
    log.info(f"기준: train {len(train)}경기")

    # ------------------------------------------------------------------
    # 2. 비교 분포 (실전)
    # ------------------------------------------------------------------
    try:
        live = load_processed(f"features_{year}")
    except FileNotFoundError:
        log.error(f"features_{year}.parquet 없음 — build_features({year}) 먼저 실행")
        raise

    n_live         = len(live)
    low_confidence = n_live < _N_LOW_CONF
    log.info(
        f"비교: {year} {n_live}경기"
        + (" [LOW CONFIDENCE]" if low_confidence else "")
    )

    # ------------------------------------------------------------------
    # 3. PSI 계산
    # ------------------------------------------------------------------
    rows = []
    for feat in _FEATURE_COLS:
        if feat not in train.columns or feat not in live.columns:
            log.warning(f"피처 없음: {feat} — 스킵")
            continue

        train_col = train[feat]
        live_col  = live[feat]

        if feat in _BINARY_FEATS:
            psi, detail = _psi_binary(
                train_col.fillna(0).astype(float),
                live_col.fillna(0).astype(float),
            )
            feat_type = "binary"

        elif feat in _CAT_FEATS:
            psi, detail = _psi_categorical(train_col, live_col)
            feat_type = "categorical"

        else:
            psi, detail = _psi_numeric(train_col, live_col)
            feat_type = "numeric"

        # 상태 판정
        if detail.get("degenerate"):
            status = "degenerate"
        elif feat in known_exceptions:
            status = "known_exception"   # 구조적 변화, retrain 트리거 제외
        elif psi >= _PSI_RETRAIN:
            status = "retrain"
        elif psi >= _PSI_WARNING:
            status = "warning"
        else:
            status = "stable"

        # NaN drift 플래그:
        # live NaN이 train 대비 2배 이상 AND 절대 차이 10%p 이상
        train_nan      = detail.get("train_nan_pct", 0.0)
        nan_drift      = detail.get("nan_drift", 0.0)
        nan_drift_flag = (
            nan_drift > 0
            and live_col.isna().mean() > train_nan * 2.0
            and nan_drift > 0.10
        )

        rows.append({
            "feature":         feat,
            "feat_type":       feat_type,
            "psi":             round(psi, 6),
            "status":          status,
            "nan_drift_flag":  nan_drift_flag,
            "low_confidence":  low_confidence,
            "n_train":         int(train_col.notna().sum()),
            "n_live":          int(live_col.notna().sum()),
            "check_date":      today,
            **{f"detail_{k}": v for k, v in detail.items()},
        })

    result = (
        pd.DataFrame(rows)
        .sort_values("psi", ascending=False)
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------------
    # 4. 결과 출력
    # ------------------------------------------------------------------
    n_stable    = (result["status"] == "stable").sum()
    n_warning   = (result["status"] == "warning").sum()
    n_retrain   = (result["status"] == "retrain").sum()
    n_degen     = (result["status"] == "degenerate").sum()
    n_exception = (result["status"] == "known_exception").sum()
    n_nan_drift = result["nan_drift_flag"].sum()

    log.info(f"\n{'='*65}")
    log.info(f"PSI 결과 | {today} | {year}시즌 {n_live}경기")
    log.info(f"{'='*65}")
    log.info(f"  안정:            {n_stable}개")
    log.info(f"  경고:            {n_warning}개  (PSI 0.10~0.20)")
    log.info(f"  재학습:          {n_retrain}개  (PSI > 0.20)")
    log.info(f"  Known exception: {n_exception}개  (구조적 변화, 무시)")
    log.info(f"  Degenerate:      {n_degen}개")
    log.info(f"  NaN drift:       {n_nan_drift}개")
    if low_confidence:
        log.info(f"  ⚠️  LOW CONFIDENCE: {n_live}경기 < {_N_LOW_CONF}")

    log.info(f"\n{'피처':<35} {'PSI':>8} {'상태':>16} {'타입':>12}")
    log.info("-" * 75)
    for _, row in result.iterrows():
        flag = ""
        if row["status"] == "retrain":           flag += " 🚨"
        elif row["status"] == "warning":         flag += " ⚠️"
        elif row["status"] == "known_exception": flag += " (known)"
        if row["nan_drift_flag"]:                flag += " (NaN drift)"
        log.info(
            f"{row['feature']:<35} {row['psi']:>8.4f} "
            f"{row['status']:>16} {row['feat_type']:>12}{flag}"
        )

    if n_retrain > 0:
        log.warning(f"\n🚨 재학습 트리거 {n_retrain}개 — 수동 확인 필요")
    elif n_warning > 0:
        log.warning(f"\n⚠️  경고 {n_warning}개 — 모니터링 강화")
    else:
        log.info("\n✅ 전 피처 안정 (known exception 제외)")

    # ------------------------------------------------------------------
    # 5. 저장
    # ------------------------------------------------------------------
    if save:
        out = _MODELS_DIR / f"psi_report_{today}.parquet"
        result.to_parquet(out, index=False)
        log.info(f"\n저장: {out}")

    return result


# ---------------------------------------------------------------------------
# 주간 스케줄러 진입점
# ---------------------------------------------------------------------------

def should_run_today(interval_days: int | None = None) -> bool:
    """
    마지막 PSI 체크로부터 interval_days 이상 지났으면 True.
    daily_pipeline.py에서 호출용.
    """
    interval = interval_days or _INTERVAL
    reports  = sorted(_MODELS_DIR.glob("psi_report_*.parquet"))

    if not reports:
        return True  # 한 번도 안 했으면 실행

    # ISO 날짜 형식 → 문자열 정렬 = 시간순
    last_date  = pd.Timestamp(reports[-1].stem.replace("psi_report_", ""))
    days_since = (pd.Timestamp(date.today()) - last_date).days

    log.info(f"마지막 PSI: {last_date.date()} ({days_since}일 전)")
    return days_since >= interval


if __name__ == "__main__":
    run_psi_check(year=2026, save=True)
