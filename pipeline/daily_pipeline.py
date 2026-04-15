"""
Phase 10: MLB Quant 일일 예측 파이프라인

실행:
    python pipeline/daily_pipeline.py               # 오늘 날짜
    python pipeline/daily_pipeline.py --date 2026-04-13  # 특정 날짜 (dry run)

흐름:
    1. 원시 데이터 수집 (game_results / pitcher / batter / lineup)
    2. 오즈 수집 (covers.com, 단일 날짜)
    3. 피처 빌드 (target_date_filter - leakage-free)
    4. 추론 + EV 계산 (slippage 반영)
    5. 베팅 후보 출력 + 저장

설정:
    config/settings.yaml risk 섹션 (ev_filter_threshold, kelly_fraction,
    max_bet_fraction, max_home_ml, slippage)
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from config import load_config
from config.logger import get_logger

log = get_logger(__name__)
cfg = load_config()

_DATA_DAILY = Path(cfg["paths"]["raw"]).parent / "daily"


def _append_features(features: pd.DataFrame, year: int) -> None:
    """
    PSI 모니터링용 실전 피처 누적 저장.
    features_{year}.parquet에 오늘 행을 append (game_pk 중복 방지).
    """
    from pipeline.storage import _PROCESSED_DIR, _ensure_dir
    _ensure_dir(_PROCESSED_DIR)
    path = _PROCESSED_DIR / f"features_{year}.parquet"

    if features.empty:
        return

    if path.exists():
        existing = pd.read_parquet(path)
        new_rows = features[~features["game_pk"].isin(existing["game_pk"])]
        if new_rows.empty:
            return
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = features.copy()

    combined.to_parquet(path, engine="pyarrow", index=False)
    log.info(f"[features_{year}] 누적 저장: {len(combined)}행 ({path.name})")


def _sanity_check(features: pd.DataFrame, odds: pd.DataFrame) -> None:
    """데이터 무결성 검증 — 이상 감지 시 파이프라인 강제 중단."""
    alerts = []
    cb_cfg = cfg["risk"]

    nan_threshold  = cb_cfg.get("circuit_breaker_nan_threshold", 0.40)
    join_threshold = cb_cfg.get("circuit_breaker_join_rate", 0.80)

    # [1] 피처 0경기
    if len(features) == 0:
        alerts.append("피처 0경기 — 데이터 수집 실패 의심")

    # [2] 오즈 조인율 이상
    join_rate = len(odds) / max(len(features), 1)
    if join_rate < join_threshold:
        alerts.append(f"오즈 조인율 {join_rate:.1%} — {join_threshold:.0%} 미달")

    # [3] 피처 NaN 비율
    nan_rate = features.isnull().mean().mean()
    if nan_rate > nan_threshold:
        alerts.append(f"피처 NaN {nan_rate:.1%} — 임계값 {nan_threshold:.0%} 초과")

    # [4] SP 피처 0값 이상 (구속 추가 후 활성화)
    # velo_cols = [c for c in features.columns if 'velo' in c]
    # if velo_cols and (features[velo_cols] == 0).any().any():
    #     alerts.append("SP 구속 0 감지 — API 누락 의심")

    if alerts:
        for a in alerts:
            log.warning(f"[CIRCUIT BREAKER] {a}")
        raise RuntimeError(
            f"Circuit Breaker 발동 ({len(alerts)}개) — 베팅 중단"
        )
    log.info(f"[CIRCUIT BREAKER] 통과 ✓ (NaN={nan_rate:.1%}, 조인율={join_rate:.1%})")


def run(target_date: str | None = None) -> pd.DataFrame:
    """
    일일 파이프라인 실행.

    Args:
        target_date: 'YYYY-MM-DD'. None이면 오늘 날짜 사용.

    Returns:
        베팅 후보 DataFrame (후보 없으면 빈 DataFrame)
    """
    d    = target_date or str(date.today())
    year = int(d[:4])

    print(f"\n{'='*55}")
    print(f"  MLB Quant Daily Pipeline - {d}")
    print(f"{'='*55}")

    # ------------------------------------------------------------------
    # Step 1: 원시 데이터 수집 (overwrite=False → 이미 있으면 스킵)
    # ------------------------------------------------------------------
    from datetime import date as _date, timedelta
    from pipeline.game_collector    import collect_game_results
    from pipeline.pitcher_collector import collect_pitcher_starts
    from pipeline.batter_collector  import collect_batter_stats_incremental
    from pipeline.lineup_collector  import collect_lineup

    log.info("[1/5] 원시 데이터 수집")
    # game_results, pitcher, lineup: overwrite=False (오늘 경기는 아직 Final 아님 → 덮어쓰지 않음)
    collect_game_results(year,    overwrite=False)
    collect_pitcher_starts(year,  overwrite=False)
    collect_lineup(year,          overwrite=False)
    # batter_stats: 마지막 수집 날짜 이후 신규 경기만 증분 업데이트 (rolling 피처 stale 방지)
    collect_batter_stats_incremental(year, through_date=_date.fromisoformat(d) - timedelta(days=1))

    # ------------------------------------------------------------------
    # Step 2: 오즈 수집 (단일 날짜)
    # ------------------------------------------------------------------
    from pipeline.odds_collector import collect_today_odds

    log.info("[2/5] 오즈 수집")
    odds = collect_today_odds(d)

    if odds.empty:
        print(f"\n  [결과] {d} 오즈 없음 → 베팅 후보 없음\n")
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # Step 3: 피처 빌드 (target_date만 반환)
    # ------------------------------------------------------------------
    from pipeline.features import build_daily_features

    log.info("[3/5] 피처 빌드")
    features = build_daily_features(d, year)

    # PSI 모니터링용 실전 피처 누적 저장 (append)
    _append_features(features, year)

    # line_move 조인 (참고용 — 모델 피처 아님, 오프시즌 재학습 후 편입 예정)
    # 조인 키: home_team(full) + date — game_id(covers) ≠ game_pk(MLB API)
    if not features.empty and not odds.empty:
        move_cols = ["line_move_prob", "line_move_american",
                     "consensus_home_open", "consensus_home_close"]
        available = [c for c in move_cols if c in odds.columns]
        if available:
            from pipeline.backtesting import _TEAM_MAP
            odds_move = odds[["home_team", "date"] + available].copy()
            odds_move["home_team"] = odds_move["home_team"].map(_TEAM_MAP)
            odds_move["home_team"] = odds_move["home_team"].replace("Oakland Athletics", "Athletics")
            odds_move["date"] = pd.to_datetime(odds_move["date"]).dt.date
            features["_date_key"] = pd.to_datetime(features["date"]).dt.date
            features = features.merge(
                odds_move.rename(columns={"date": "_date_key"}),
                left_on=["home_team", "_date_key"],
                right_on=["home_team", "_date_key"],
                how="left",
            ).drop(columns="_date_key")
            # odds_move 중복 시 features 행 증가 방지 — game_pk 기준 dedup
            features = features.drop_duplicates(subset="game_pk", keep="first").reset_index(drop=True)
            n_joined = features["line_move_prob"].notna().sum() if "line_move_prob" in features.columns else 0
            log.info(f"[line_move] 조인 완료: {n_joined}/{len(features)}경기")

    if features.empty:
        print(f"\n  [결과] {d} 피처 없음 → 베팅 후보 없음\n")
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # Step 3.5: Circuit Breaker — 데이터 무결성 검증
    # ------------------------------------------------------------------
    _sanity_check(features, odds)

    # ------------------------------------------------------------------
    # Step 4: 추론 + EV 계산
    # ------------------------------------------------------------------
    from pipeline.inference import predict_today

    log.info("[4/5] 추론 + EV 계산")
    candidates = predict_today(features, odds)

    # ------------------------------------------------------------------
    # Step 5: 출력 + 저장
    # ------------------------------------------------------------------
    log.info("[5/5] 결과 출력")

    if candidates.empty:
        print(f"\n{'='*55}")
        print(f"  베팅 후보: 0경기")
        print(f"{'='*55}")
        print("  후보 없음 (EV 기준 미달 또는 필터 탈락)\n")
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # 일일 총 베팅 비율 캡 (max_daily_loss)
    # 파이프라인은 하루 1회 사전 실행 → 실현 손실 실시간 추적 불가.
    # sum(kelly_f) > max_daily_loss 시 EV 상위부터 greedy 선택으로 노출 제한.
    # ------------------------------------------------------------------
    max_daily_loss = cfg["risk"].get("max_daily_loss", 0.10)
    total_exposure = candidates["kelly_f"].sum()
    if total_exposure > max_daily_loss:
        log.warning(
            f"[리스크] 일일 총 베팅 비율 {total_exposure:.3f} > "
            f"max_daily_loss {max_daily_loss:.3f} → EV 상위 경기만 선택"
        )
        candidates = candidates.sort_values("ev", ascending=False).reset_index(drop=True)
        mask = candidates["kelly_f"].cumsum() <= max_daily_loss
        candidates = candidates[mask].copy()
        log.info(f"[리스크] 캡 후 후보: {len(candidates)}경기 (총 kelly_f={candidates['kelly_f'].sum():.3f})")

    # Portfolio Heat Filter — 당일 systematic 리스크 집중 방지
    max_pk  = cfg["risk"].get("max_portfolio_kelly", 0.15)
    total_k = candidates["kelly_f"].sum()
    if total_k > max_pk:
        candidates = candidates.sort_values("ev", ascending=False).copy()
        candidates["_cumk"] = candidates["kelly_f"].cumsum()
        candidates = candidates[candidates["_cumk"] <= max_pk].drop(columns=["_cumk"])
        log.warning(f"[PORTFOLIO HEAT] 총 Kelly {total_k:.3f} > {max_pk} → {len(candidates)}경기로 축소")

    print(f"\n{'='*55}")
    print(f"  베팅 후보: {len(candidates)}경기  (일일 노출: {candidates['kelly_f'].sum():.3f} / {max_daily_loss:.2f})")
    print(f"{'='*55}")

    # 출력 포맷
    display = candidates.copy()
    display["model_prob"]      = display["model_prob"].map("{:.3f}".format)
    display["market_fair_home"] = display["market_fair_home"].map("{:.3f}".format)
    display["ev"]              = display["ev"].map("{:+.3f}".format)
    display["home_ml_close"]   = display["home_ml_close"].map("{:+.0f}".format)
    display["kelly_f"]         = display["kelly_f"].map("{:.3f}".format)
    print(display.to_string(index=False))

    # 저장
    _DATA_DAILY.mkdir(parents=True, exist_ok=True)
    out = _DATA_DAILY / f"{d}_candidates.parquet"
    candidates.to_parquet(out, index=False)
    log.info(f"\n저장: {out}")
    print(f"\n저장: {out}\n")

    # ------------------------------------------------------------------
    # Execution Log — 실제 베팅 기록 (수동 입력 컬럼 NaN 초기화)
    # ------------------------------------------------------------------
    from datetime import datetime

    exec_log_path = _DATA_DAILY / "execution_log.parquet"

    # game_pk 중복 방지 (odds 조인 잔여 중복 제거)
    candidates = candidates.drop_duplicates(subset="game_pk", keep="first")

    exec_entry = candidates[[
        "game_pk", "date", "home_team", "away_team",
        "model_prob", "market_fair_home", "ev",
        "home_ml_close", "kelly_f",
    ]].copy()

    exec_entry["actual_odds"]     = pd.NA   # 실제 체결 오즈 (수동)
    exec_entry["actual_bet"]      = pd.NA   # 실제 베팅 비율 (수동)
    exec_entry["result"]          = pd.NA   # W / L (경기 후 수동)
    exec_entry["clv"]             = pd.NA   # home_ml_close - actual_odds
    exec_entry["reason_skipped"]  = pd.NA   # 미베팅 이유 (수동)
    exec_entry["pipeline_run_ts"] = datetime.now().isoformat()

    if exec_log_path.exists():
        existing = pd.read_parquet(exec_log_path)
        existing = existing[~existing["game_pk"].isin(exec_entry["game_pk"])]
        exec_log = pd.concat([existing, exec_entry], ignore_index=True)
    else:
        exec_log = exec_entry

    exec_log.to_parquet(exec_log_path, index=False)
    log.info(f"Execution log 저장: {exec_log_path} ({len(exec_log)}행 누적)")

    return candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLB Quant Daily Pipeline")
    parser.add_argument(
        "--date",
        default=None,
        help="대상 날짜 YYYY-MM-DD (기본: 오늘)",
    )
    args = parser.parse_args()
    run(args.date)
