"""
Phase 8: 백테스팅 엔진 — 실 closing line 기반 EV/Kelly 시뮬레이션

covers.com에서 수집한 moneyline closing odds 사용.
De-vig: multiplicative normalization (basic).
EV = model_prob - market_fair_prob

핵심 함수:
    build_backtest_df(year)     → 모델 예측 + 실 오즈 조인 DataFrame
    run_backtest(df, params)    → 단일 파라미터 셋 백테스트
    grid_search(df, param_grid) → 파라미터 그리드 탐색
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pickle

from config import load_config
from config.logger import get_logger
from pipeline.storage import load_raw, load_processed

log = get_logger(__name__)
cfg = load_config()

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

_MODELS_DIR = Path(cfg["paths"]["models"])

# covers abbreviation → MLB full name
_TEAM_MAP: dict[str, str] = {
    "ARI": "Arizona Diamondbacks",  "AZ":  "Arizona Diamondbacks",
    "ATL": "Atlanta Braves",
    "BAL": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "CHC": "Chicago Cubs",
    "CHW": "Chicago White Sox",     "CWS": "Chicago White Sox",
    "CIN": "Cincinnati Reds",
    "CLE": "Cleveland Guardians",
    "COL": "Colorado Rockies",
    "DET": "Detroit Tigers",
    "HOU": "Houston Astros",
    "KC":  "Kansas City Royals",
    "LAA": "Los Angeles Angels",
    "LAD": "Los Angeles Dodgers",
    "MIA": "Miami Marlins",
    "MIL": "Milwaukee Brewers",
    "MIN": "Minnesota Twins",
    "NYM": "New York Mets",
    "NYY": "New York Yankees",
    "OAK": "Oakland Athletics",     "ATH": "Oakland Athletics",
    "PHI": "Philadelphia Phillies",
    "PIT": "Pittsburgh Pirates",
    "SD":  "San Diego Padres",
    "SEA": "Seattle Mariners",
    "SF":  "San Francisco Giants",
    "STL": "St. Louis Cardinals",
    "TB":  "Tampa Bay Rays",
    "TEX": "Texas Rangers",
    "TOR": "Toronto Blue Jays",
    "WAS": "Washington Nationals",
}


# ---------------------------------------------------------------------------
# 내부 유틸리티
# ---------------------------------------------------------------------------

def _american_to_decimal(ml: pd.Series) -> pd.Series:
    """American moneyline → decimal odds 변환."""
    dec = np.where(ml > 0, 1 + ml / 100, 1 + 100 / ml.abs())
    return pd.Series(dec, index=ml.index)


def _decimal_to_american(dec: pd.Series) -> pd.Series:
    """Decimal odds → American moneyline 변환 (소수점 1자리)."""
    am = np.where(dec >= 2.0, (dec - 1) * 100, -100 / (dec - 1))
    return pd.Series(np.round(am, 1), index=dec.index)


def _recompute_consensus(odds: pd.DataFrame) -> pd.DataFrame:
    """
    저장된 북메이커별 closing line에서 컨센서스를 decimal 평균으로 재계산.

    기존 consensus_home/away_close는 American odds 단순 평균 (수학적 오류):
        -150, +130 → 평균 -10  ← 의미없음
    decimal 변환 후 평균 → american 역변환이 정확함:
        1.667, 2.300 → 평균 1.983 → american -107.2  ← 올바름

    parquet 파일에 이미 저장된 wrong consensus를 backtest 시점에 교정.
    """
    _BOOKS = ["bet365", "draftkings", "fanduel", "caesars", "betmgm"]
    odds = odds.copy()

    for side in ("home", "away"):
        dec_series = []
        for book in _BOOKS:
            col = f"{book}_{side}_close"
            if col not in odds.columns:
                continue
            ml = pd.to_numeric(odds[col], errors="coerce")
            valid = ml.notna() & (ml != 0)
            dec = np.where(
                valid,
                np.where(ml > 0, 1 + ml / 100, 1 + 100 / ml.abs()),
                np.nan,
            )
            dec_series.append(pd.Series(dec, index=odds.index, dtype=float))

        if not dec_series:
            continue

        avg_dec = pd.concat(dec_series, axis=1).mean(axis=1, skipna=True)
        odds[f"consensus_{side}_close"] = np.where(
            avg_dec.notna(),
            np.where(avg_dec >= 2.0, (avg_dec - 1) * 100, -100 / (avg_dec - 1)),
            np.nan,
        )

    return odds


def _devigs_basic(dec_home: pd.Series, dec_away: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Multiplicative normalization de-vig.
    fair_p = implied / overround
    """
    p_h = 1 / dec_home
    p_a = 1 / dec_away
    overround = p_h + p_a
    return p_h / overround, p_a / overround


def _generate_test_predictions(year: int) -> tuple[np.ndarray, np.ndarray]:
    """
    해당 연도 모델 예측값 생성.
    Returns: (game_pk_array, final_prob_array)
    """
    from models.validate import _load_test_data, _predict_base_models

    ds = load_processed("dataset")

    if year == 2024:
        test_df, _ = _load_test_data()
        train_df = ds[(ds["split"] == "train") & (~ds["is_no_action"])].copy()
        base = _predict_base_models(test_df, train_df)

        with open(_MODELS_DIR / "meta_lr_v1_final.pkl", "rb") as f:
            meta = pickle.load(f)

        X_meta = np.column_stack([base["xgb"], base["lgb"], base["cat"]])
        final_prob = meta.predict_proba(X_meta)[:, 1]
        game_pks = test_df["game_pk"].values

    elif year >= 2025:
        # 2025+ — 사전 생성된 predictions_{year}.parquet 사용
        pred_path = _MODELS_DIR / f"predictions_{year}.parquet"
        pred = pd.read_parquet(pred_path)
        game_pks = pred["game_pk"].values
        final_prob = pred["model_prob"].values

    else:
        # holdout (2023 Sep+) — OOF 저장값 사용
        oof = pd.read_parquet(_MODELS_DIR / "final_stacked_oof.parquet")
        subset = oof[oof["split"] == "holdout"]
        game_pks = subset["game_pk"].values
        final_prob = subset["final_prob"].values

    return game_pks, final_prob


def _join_odds_3pass(
    game_pks: np.ndarray,
    year: int,
) -> pd.DataFrame:
    """
    game_pk → game_results → odds 3-pass 날짜 조인.
    covers 날짜가 statsapi보다 1일 앞서 기록되는 경우 처리.

    Returns:
        DataFrame with game_pk + odds columns (only matched rows)
    """
    gr = load_raw("game_results", year)
    gr["date"] = pd.to_datetime(gr["date"])
    gr["game_number"] = gr["game_number"].fillna(1).astype(int)

    # game_pk 기준으로 game_results 서브셋
    gr_sub = gr[gr["game_pk"].isin(game_pks)][
        ["game_pk", "date", "home_team", "away_team", "game_number",
         "home_score", "away_score", "home_score_f5", "away_score_f5", "f5_official"]
    ].copy()

    # odds 로드 + 컨센서스 재계산 (decimal 평균 방식) + 팀명 매핑
    odds = pd.read_parquet(
        Path(cfg["paths"]["raw"]) / f"odds_{year}.parquet"
    )
    odds = _recompute_consensus(odds)   # parquet에 저장된 american 단순평균 교정
    odds["home_full"] = odds["home_team"].map(_TEAM_MAP)
    odds["away_full"] = odds["away_team"].map(_TEAM_MAP)
    # 2025+: Athletics 팀명 변경 (Oakland → Athletics)
    if year >= 2025:
        odds["home_full"] = odds["home_full"].replace("Oakland Athletics", "Athletics")
        odds["away_full"] = odds["away_full"].replace("Oakland Athletics", "Athletics")
    odds["date"] = pd.to_datetime(odds["date"])
    odds["game_number"] = (
        odds.groupby(["date", "home_full", "away_full"])["game_id"]
        .rank(method="first")
        .astype(int)
    )

    odds_cols = [
        "date", "home_full", "away_full", "game_number",
        "consensus_home_close", "consensus_away_close",
        "draftkings_home_close", "draftkings_away_close",
        "bet365_home_close", "bet365_away_close",
    ]
    odds_key = odds[[c for c in odds_cols if c in odds.columns]]

    def _merge_pass(left: pd.DataFrame, join_date: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
        """left에 임시 join_date 컬럼을 붙여 odds_key와 조인."""
        tmp = left.copy()
        tmp["_join_date"] = join_date.values
        merged = tmp.merge(
            odds_key,
            left_on=["_join_date", "home_team", "away_team", "game_number"],
            right_on=["date", "home_full", "away_full", "game_number"],
            how="inner",
        ).drop(columns=["_join_date"])
        matched_pks = set(merged["game_pk"])
        remaining = left[~left["game_pk"].isin(matched_pks)].copy()
        return merged, remaining

    # 1차: 정확 날짜
    m1, unmatched = _merge_pass(gr_sub, gr_sub["date"])

    # 2차: gr_date + 1 (covers가 1일 앞서 기록)
    m2, unmatched2 = _merge_pass(unmatched, unmatched["date"] + pd.Timedelta("1d"))

    # 3차: gr_date - 1
    m3, _ = _merge_pass(unmatched2, unmatched2["date"] - pd.Timedelta("1d"))

    result = pd.concat([m1, m2, m3], ignore_index=True)

    log.info(
        f"odds 조인 완료 | {year} | "
        f"전체={len(gr_sub)} | 매칭={len(result)} ({len(result)/len(gr_sub)*100:.1f}%) | "
        f"(정확={len(m1)}, +1일={len(m2)}, -1일={len(m3)})"
    )
    return result


# ---------------------------------------------------------------------------
# 1. 데이터 준비
# ---------------------------------------------------------------------------

def build_backtest_df(year: int = 2024, vig_method: str = "basic") -> pd.DataFrame:
    """
    모델 예측 + 실 closing line 조인 DataFrame 구성.

    Args:
        year:       백테스트 연도 (2024=test, 기타=holdout OOF)
        vig_method: "basic" (multiplicative normalization)

    Returns:
        DataFrame 컬럼:
            game_pk, date, home_team, away_team, season
            model_prob          홈팀 승리 모델 확률
            y_home              홈팀 실제 승리 (1/0)
            home_ml_close       홈팀 closing american odds
            away_ml_close       원정팀 closing american odds
            home_dec / away_dec decimal odds
            market_fair_home / market_fair_away   de-vigged fair prob
            ev_home / ev_away   EV (model - market_fair)
            payout_home / payout_away  net 수익 (decimal - 1)
            f5_home_win         F5 홈 승리 여부 (f5_official인 경우만)
    """
    log.info(f"=== build_backtest_df | year={year} | vig={vig_method} ===")

    # 모델 예측
    game_pks, final_prob = _generate_test_predictions(year)

    # 예측값 DataFrame
    pred_df = pd.DataFrame({"game_pk": game_pks, "model_prob": final_prob})

    # game_results + odds 조인
    joined = _join_odds_3pass(game_pks, year)

    # date_x (game_results 날짜) → date 로 정리
    if "date_x" in joined.columns:
        joined = joined.rename(columns={"date_x": "date"}).drop(
            columns=[c for c in ["date_y", "home_full", "away_full"] if c in joined.columns]
        )

    # 예측값 합치기
    df = joined.merge(pred_df, on="game_pk", how="inner")

    # 실제 결과: 9이닝 최종 결과 (full-game ML 베팅 정산 기준)
    # 주의: 모델은 F5 예측이지만 full-game odds로 베팅 → y_home(9이닝) 사용이 올바름
    #       F5↔9이닝 상관 ~0.77, 3시즌 OOT 양수 ROI로 신호 유효성 확인
    df["y_home"] = (df["home_score"] > df["away_score"]).astype(int)

    # F5 결과 (f5_official=True인 경기만)
    df["f5_home_win"] = np.where(
        df["f5_official"],
        (df["home_score_f5"] > df["away_score_f5"]).astype(float),
        np.nan,
    )

    # Closing line: consensus 우선, draftkings fallback
    df["home_ml_close"] = df["consensus_home_close"].fillna(df.get("draftkings_home_close"))
    df["away_ml_close"] = df["consensus_away_close"].fillna(df.get("draftkings_away_close"))

    # 유효한 odds 있는 행만
    df = df.dropna(subset=["home_ml_close", "away_ml_close"]).copy()

    # American → Decimal
    df["home_dec"] = _american_to_decimal(df["home_ml_close"])
    df["away_dec"] = _american_to_decimal(df["away_ml_close"])

    # De-vig
    df["market_fair_home"], df["market_fair_away"] = _devigs_basic(df["home_dec"], df["away_dec"])

    # EV
    df["ev_home"] = df["model_prob"] - df["market_fair_home"]
    df["ev_away"] = (1 - df["model_prob"]) - df["market_fair_away"]

    # Payout
    df["payout_home"] = df["home_dec"] - 1
    df["payout_away"] = df["away_dec"] - 1

    # 정리
    keep_cols = [
        "game_pk", "date", "home_team", "away_team",
        "model_prob", "y_home", "f5_home_win",
        "home_ml_close", "away_ml_close",
        "home_dec", "away_dec",
        "market_fair_home", "market_fair_away",
        "ev_home", "ev_away",
        "payout_home", "payout_away",
    ]
    df = df[[c for c in keep_cols if c in df.columns]].copy()
    df["season"] = year

    log.info(
        f"build_backtest_df 완료 | {len(df)}경기 | "
        f"ev_home 범위: {df['ev_home'].min():.3f}~{df['ev_home'].max():.3f}"
    )
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. 단일 전략 백테스트
# ---------------------------------------------------------------------------

def run_backtest(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """
    단일 파라미터 셋 백테스트.

    전략 정의:
        모델: F5 홈팀 승리 확률 예측 (P(F5 home win))
        오즈: Full-game moneyline (covers.com closing line)
        결과: 9이닝 최종 결과 (y_home) — F5↔9이닝 상관 ~0.77
        → F5 모델을 full-game ML 마켓 handicapper로 사용.
          3시즌 OOT(2023/2024/2025) 모두 양수 ROI로 신호 유효성 확인.
        참고: f5_home_win 컬럼은 정보용으로 보존 (베팅 P&L 계산에 미사용)

    Args:
        df:     build_backtest_df() 반환값
        params: 전략 파라미터 dict
            ev_threshold    : float (default 0.05)
            kelly_fraction  : float (default 0.15)
            bet_side        : 'best' | 'home_only' | 'away_only' (default 'best')
            market_filter   : 'all' | 'favorite' | 'underdog' (default 'all')
            max_bet_frac    : float (default 0.05)
            initial_bankroll: float (default 1.0)

    Returns:
        history DataFrame (베팅 건별):
            date, game_pk, bet_side, model_prob, market_fair, ev,
            kelly_f, bet_size, payout, pnl, bankroll, cumulative_roi
        + summary dict는 반환값 df.attrs['summary']
    """
    if params is None:
        params = {}

    ev_thr       = params.get("ev_threshold",    cfg["model_inference"]["ev_filter_threshold"])
    kf           = params.get("kelly_fraction",  cfg["risk"]["kelly_fraction"])
    bet_side     = params.get("bet_side",        "best")
    mkt_filter   = params.get("market_filter",   "all")
    max_bet      = params.get("max_bet_frac",    cfg["risk"]["max_bet_fraction"])
    bankroll0    = params.get("initial_bankroll", 1.0)
    max_home_ml  = params.get("max_home_ml",     cfg["risk"].get("max_home_ml"))
    slippage     = params.get("slippage",        cfg["risk"].get("slippage", 0.0))

    # ── 오즈 상한 필터 (EV 계산 전) ──────────────────────────
    d = df[df["home_ml_close"] <= max_home_ml].copy() if max_home_ml is not None else df
    # ─────────────────────────────────────────────────────────

    rows = []

    for _, g in d.iterrows():
        # 베팅 방향 결정
        if bet_side == "home_only":
            candidates = [("home", g["ev_home"], g["model_prob"],      g["market_fair_home"], g["payout_home"])]
        elif bet_side == "away_only":
            candidates = [("away", g["ev_away"], 1 - g["model_prob"],  g["market_fair_away"], g["payout_away"])]
        else:  # best
            candidates = [
                ("home", g["ev_home"], g["model_prob"],     g["market_fair_home"], g["payout_home"]),
                ("away", g["ev_away"], 1-g["model_prob"],   g["market_fair_away"], g["payout_away"]),
            ]
            # EV 높은 쪽 선택
            candidates = [max(candidates, key=lambda x: x[1])]

        for side, ev, p_model, p_fair, payout in candidates:
            # slippage: closing line 대비 실제 체결 배당 하락 반영
            adj_payout = payout * (1 - slippage)
            adj_ev = p_model * adj_payout - (1 - p_model)
            if adj_ev <= ev_thr:
                continue
            ev, payout = adj_ev, adj_payout   # 이후 로직에 조정값 사용

            # market_filter
            is_fav = p_fair > 0.5
            if mkt_filter == "favorite" and not is_fav:
                continue
            if mkt_filter == "underdog" and is_fav:
                continue

            rows.append({
                "date":        g["date"],
                "game_pk":     g["game_pk"],
                "home_team":   g.get("home_team", ""),
                "away_team":   g.get("away_team", ""),
                "bet_side":    side,
                "model_prob":  p_model,
                "market_fair": p_fair,
                "ev":          ev,
                "payout":      payout,
                "y":           g["y_home"] if side == "home" else 1 - g["y_home"],
            })

    if not rows:
        empty = pd.DataFrame(columns=[
            "date","game_pk","bet_side","model_prob","market_fair","ev",
            "kelly_f","bet_size","payout","pnl","bankroll","cumulative_roi"
        ])
        empty.attrs["summary"] = {"n_bets": 0, "roi": 0.0, "max_drawdown": 0.0}
        return empty

    hist = pd.DataFrame(rows)
    hist = hist.sort_values("date").reset_index(drop=True)

    # Kelly sizing
    b = hist["payout"]
    hist["kelly_f"] = kf * (hist["model_prob"] * (b + 1) - 1) / b
    hist["kelly_f"] = hist["kelly_f"].clip(lower=0, upper=max_bet)

    # 뱅크롤 시뮬레이션
    bankroll = bankroll0
    bankrolls = []
    pnls = []
    for _, row in hist.iterrows():
        bet_size = row["kelly_f"] * bankroll
        won = row["y"] == 1
        pnl = bet_size * row["payout"] if won else -bet_size
        bankroll += pnl
        bankrolls.append(bankroll)
        pnls.append(pnl)

    hist["bet_size"]      = hist["kelly_f"] * bankroll0   # 초기 뱅크롤 기준 단순화 표시
    hist["pnl"]           = pnls
    hist["bankroll"]      = bankrolls
    hist["cumulative_roi"] = (np.array(bankrolls) / bankroll0 - 1) * 100

    # 요약
    wr       = hist["y"].mean() * 100
    # 뱅크롤 ROI: (최종 / 초기 - 1) × 100
    roi      = (bankroll / bankroll0 - 1) * 100
    # Flat-bet ROI: 단위 베팅 기준 (참고용)
    flat_pnl = np.where(hist["y"] == 1, hist["payout"], -1.0)
    flat_roi = float(flat_pnl.mean() * 100)

    # Max Drawdown (뱅크롤 비율)
    br_arr = np.array(bankrolls)
    peak   = np.maximum.accumulate(br_arr)
    dd_pct = (br_arr - peak) / peak * 100
    max_dd = float(dd_pct.min())

    hist.attrs["summary"] = {
        "n_bets":         len(hist),
        "win_rate":       wr,
        "roi":            roi,        # Kelly 복리 ROI%
        "flat_roi":       flat_roi,   # 단위 베팅 ROI%
        "max_drawdown":   max_dd,     # 뱅크롤 피크 대비 %
        "final_bankroll": bankroll,
    }
    return hist


# ---------------------------------------------------------------------------
# 3. Grid Search
# ---------------------------------------------------------------------------

def grid_search(
    df: pd.DataFrame,
    param_grid: dict | None = None,
    min_bets: int = 30,
    max_drawdown_limit: float = -50.0,   # 뱅크롤 피크 대비 % 기준
) -> pd.DataFrame:
    """
    파라미터 그리드 탐색.

    Args:
        df:                  build_backtest_df() 반환값
        param_grid:          None이면 기본 그리드 사용
        min_bets:            최소 베팅 수 필터
        max_drawdown_limit:  최대 허용 드로다운 (units)

    기본 param_grid (432조합):
        ev_threshold:   [0.03, 0.05, 0.07, 0.10]
        kelly_fraction: [0.10, 0.15, 0.20, 0.25]
        bet_side:       ['best', 'home_only', 'away_only']
        market_filter:  ['all', 'favorite', 'underdog']

    Returns:
        결과 DataFrame, ROI 내림차순 정렬
    """
    if param_grid is None:
        param_grid = {
            "ev_threshold":   [0.03, 0.05, 0.07, 0.10],
            "kelly_fraction": [0.10, 0.15, 0.20, 0.25],
            "bet_side":       ["best", "home_only", "away_only"],
            "market_filter":  ["all", "favorite", "underdog"],
            "max_home_ml":    [None, 150, 200, 250],  # None = 상한 없음
        }

    keys   = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))
    log.info(f"Grid Search 시작 | {len(combos)}조합")

    results = []
    for combo in combos:
        params = dict(zip(keys, combo))
        hist   = run_backtest(df, params)
        summary = hist.attrs.get("summary", {})

        n = summary.get("n_bets", 0)
        dd = summary.get("max_drawdown", -999)
        if n < min_bets:
            continue
        if dd < max_drawdown_limit:
            continue

        row = {**params, **summary}
        results.append(row)

    if not results:
        log.warning("Grid Search: 조건 통과 결과 없음")
        return pd.DataFrame()

    res_df = pd.DataFrame(results).sort_values("flat_roi", ascending=False).reset_index(drop=True)
    log.info(
        f"Grid Search 완료 | 통과={len(res_df)}/{len(combos)} | "
        f"최고 FlatROI={res_df['flat_roi'].iloc[0]:.2f}% "
        f"(ev≥{res_df['ev_threshold'].iloc[0]}, "
        f"kelly={res_df['kelly_fraction'].iloc[0]}, "
        f"side={res_df['bet_side'].iloc[0]}, "
        f"max_ml={res_df['max_home_ml'].iloc[0]})"
    )
    return res_df


# ---------------------------------------------------------------------------
# 편의 실행: 2024 전체 요약
# ---------------------------------------------------------------------------

def run_phase8(save: bool = True) -> dict:
    """Phase 8 전체 실행: build → run_backtest → grid_search."""
    df = build_backtest_df(year=2024)

    # 기본 전략 (settings.yaml 값 사용)
    default_hist = run_backtest(df)
    s = default_hist.attrs["summary"]
    log.info("\n=== 기본 전략 (settings.yaml 기준) ===")
    log.info(
        f"  ev≥{cfg['model_inference']['ev_filter_threshold']} | "
        f"kelly={cfg['risk']['kelly_fraction']} | side=best"
    )
    log.info(
        f"  n_bets={s['n_bets']} | WR={s['win_rate']:.1f}% | "
        f"ROI={s['roi']:+.2f}% | MaxDD={s['max_drawdown']:+.4f}"
    )

    # Grid Search
    grid_df = grid_search(df)
    log.info(f"\n=== Grid Search Top 10 ===")
    log.info(
        grid_df.head(10).to_string(
            columns=["ev_threshold","kelly_fraction","bet_side","market_filter",
                     "n_bets","win_rate","roi","max_drawdown"],
            float_format=lambda x: f"{x:.3f}"
        )
    )

    if save and len(grid_df):
        out = _MODELS_DIR / "grid_search_results.parquet"
        grid_df.to_parquet(out, index=False)
        log.info(f"\n저장: {out}")

    return {"backtest_df": df, "default_hist": default_hist, "grid_results": grid_df}
