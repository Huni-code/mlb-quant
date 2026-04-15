"""
MLB Quant Dashboard
실행: cd C:/Users/aa/cs212/mlb_quant && .venv/Scripts/streamlit run scripts/dashboard.py
"""

from __future__ import annotations

import glob
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# ── 설정 ──────────────────────────────────────────────────────────────────────
BASE  = Path("C:/Users/aa/cs212/mlb_quant")
DAILY = BASE / "data" / "daily"
MODELS = BASE / "models"

PSI_KNOWN = {"is_pitch_clock", "is_shift_restricted"}

st.set_page_config(
    page_title="MLB Quant",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 5분마다 자동 갱신
st_autorefresh(interval=5 * 60 * 1000, key="auto_refresh")

# ── 유틸 ──────────────────────────────────────────────────────────────────────
def _fmt_ml(v):
    try:
        v = float(v)
        return f"+{int(v)}" if v > 0 else str(int(v))
    except Exception:
        return str(v)


def _to_decimal(v) -> float | None:
    """American odds → Decimal odds 변환"""
    try:
        v = float(v)
        return round(1 + v / 100, 2) if v > 0 else round(1 + 100 / abs(v), 2)
    except Exception:
        return None


def _fmt_decimal(v) -> str:
    d = _to_decimal(v)
    return f"{d:.2f}" if d is not None else "-"


def _color_ev(v):
    try:
        return "color: #4ade80" if float(v) >= 0.10 else "color: #facc15"
    except Exception:
        return ""


def _color_result(v):
    if v == "W":
        return "color: #4ade80; font-weight:bold"
    elif v == "L":
        return "color: #f87171; font-weight:bold"
    return ""


def _psi_badge(status: str, feature: str) -> str:
    if feature in PSI_KNOWN:
        return "🔵 known"
    mapping = {
        "stable":    "🟢 stable",
        "warning":   "🟡 warning",
        "retrain":   "🔴 retrain",
        "degenerate": "⚫ skip",
    }
    return mapping.get(status, status)


# ── 데이터 로더 ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_today_candidates(today: str) -> pd.DataFrame:
    path = DAILY / f"{today}_candidates.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(ttl=300)
def load_execution_log() -> pd.DataFrame:
    path = DAILY / "execution_log.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=300)
def load_latest_psi() -> pd.DataFrame:
    files = sorted(glob.glob(str(MODELS / "psi_report_*.parquet")))
    if not files:
        return pd.DataFrame()
    return pd.read_parquet(files[-1])


# ── 헤더 ──────────────────────────────────────────────────────────────────────
today = str(date.today())

st.markdown(
    f"""
    <h1 style='margin-bottom:0'>⚾ MLB Quant</h1>
    <p style='color:#94a3b8; margin-top:4px'>
        {today} &nbsp;|&nbsp; AUC 0.610 &nbsp;|&nbsp;
        OOT ROI: 2022 +18.8% / 2023 +21.7% / 2024 +67.2%
    </p>
    """,
    unsafe_allow_html=True,
)
st.divider()

# ── 1. 오늘의 픽 ──────────────────────────────────────────────────────────────
st.subheader("오늘의 픽")
cands = load_today_candidates(today)

if cands.empty:
    st.info("파이프라인 미실행 또는 후보 없음 (매일 12:30 PM ET 자동 갱신)")
else:
    display = cands.copy()

    # 포맷
    display["model_prob"]       = display["model_prob"].map("{:.1%}".format)
    display["market_fair_home"] = display["market_fair_home"].map("{:.1%}".format)
    display["ev"]               = display["ev"].map("{:+.3f}".format)
    display["kelly_f"]          = display["kelly_f"].map("{:.2%}".format)
    display["home_ml_close"]    = display["home_ml_close"].apply(_fmt_ml)

    display["추천픽"] = display["home_team"].apply(lambda t: f"{t} 승")
    display["배당"]  = display["home_ml_close"].apply(_fmt_decimal)
    display["home_ml_close"] = display["home_ml_close"].apply(_fmt_ml)
    rename = {
        "추천픽":           "추천픽",
        "home_team":        "홈",
        "away_team":        "어웨이",
        "model_prob":       "모델 확률",
        "market_fair_home": "시장 확률",
        "ev":               "초과승률",
        "배당":             "배당",
        "home_ml_close":    "ML",
        "kelly_f":          "Kelly",
    }

    cols = [c for c in rename if c in display.columns]
    if "line_move_prob" in display.columns:
        display["line_move_prob"] = display["line_move_prob"].map(
            lambda x: f"{x:+.1%}" if pd.notna(x) else "-"
        )
        cols.append("line_move_prob")
        rename["line_move_prob"] = "라인무브"

    st.dataframe(
        display[cols].rename(columns=rename),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(f"총 Kelly 노출: {cands['kelly_f'].sum():.2%} | EV 기준: ≥0.07")

# ── 2. 시즌 성과 ──────────────────────────────────────────────────────────────
st.divider()
st.subheader("2026 시즌 성과")
log = load_execution_log()
log_w_result = log[log["result"].notna()] if not log.empty else pd.DataFrame()

col1, col2, col3, col4 = st.columns(4)

if log_w_result.empty:
    col1.metric("총 베팅", len(log) if not log.empty else 0)
    col2.metric("결과 입력", "0건")
    col3.metric("승률", "-")
    col4.metric("CLV 평균", "-")
    st.caption("경기 후 `update_execution_log.py`로 결과 입력 시 성과 집계 시작")
else:
    n_total = len(log_w_result)
    n_win   = (log_w_result["result"] == "W").sum()
    winrate = n_win / n_total if n_total > 0 else 0

    clv_mean = (
        log_w_result["clv"].dropna().mean()
        if "clv" in log_w_result.columns else None
    )

    col1.metric("총 베팅", n_total)
    col2.metric("승/패", f"{n_win}W / {n_total - n_win}L")
    col3.metric("승률", f"{winrate:.1%}")
    col4.metric("CLV 평균", f"{clv_mean:+.1f}" if clv_mean is not None else "-")

    # 누적 손익 차트
    log_w_result = log_w_result.sort_values("date").copy()
    log_w_result["pnl"] = log_w_result.apply(
        lambda r: float(r["kelly_f"]) * (
            float(r["actual_odds"]) - 1 if r["result"] == "W"
            else -1
        ) if pd.notna(r.get("actual_odds")) else (
            float(r["kelly_f"]) if r["result"] == "W" else -float(r["kelly_f"])
        ),
        axis=1,
    )
    log_w_result["cumulative_pnl"] = log_w_result["pnl"].cumsum()

    st.line_chart(
        log_w_result.set_index("date")["cumulative_pnl"],
        use_container_width=True,
        color="#4ade80",
    )

# ── 3. 베팅 히스토리 ──────────────────────────────────────────────────────────
st.divider()
st.subheader("베팅 히스토리")

if log.empty:
    st.info("베팅 기록 없음")
else:
    ROWS_PER_PAGE = 15

    hist = log.copy()
    hist["배당"] = hist["home_ml_close"].apply(_fmt_decimal)
    hist["추천픽"] = hist["home_team"].apply(lambda t: f"{t} 승")

    # 누적수익률 계산 (날짜 오름차순 기준으로 계산 후 내림차순 표시)
    def _pnl_row(r):
        try:
            kf = float(r["kelly_f"])
            odds_src = r.get("actual_odds")
            dec = _to_decimal(odds_src) if pd.notna(odds_src) else _to_decimal(r["home_ml_close"])
            if dec is None:
                return 0.0
            return kf * (dec - 1) if r["result"] == "W" else -kf
        except Exception:
            return 0.0

    hist_asc = hist.sort_values("date").copy()
    hist_asc["_pnl"] = hist_asc.apply(_pnl_row, axis=1)
    hist_asc["누적수익률"] = hist_asc["_pnl"].cumsum().map(lambda x: f"{x:+.2%}")
    hist_asc.loc[hist_asc["result"].isna(), "누적수익률"] = "-"
    hist_asc["result"] = hist_asc["result"].map({"W": "적중", "L": "미적중"}).fillna("-")
    hist = hist_asc.drop(columns="_pnl")

    # 포맷
    hist["date"]           = hist["date"].dt.strftime("%Y-%m-%d")
    hist["kelly_f"]        = hist["kelly_f"].map(lambda x: f"{float(x):.2%}" if pd.notna(x) else "-")
    hist["ev"]             = hist["ev"].map(lambda x: f"{float(x):+.1%}" if pd.notna(x) else "-")
    hist["home_ml_close"]  = hist["home_ml_close"].apply(lambda x: _fmt_ml(x) if pd.notna(x) else "-")
    hist["model_prob"]     = hist["model_prob"].map(lambda x: f"{float(x):.1%}" if pd.notna(x) else "-")
    hist["market_fair_home"] = hist["market_fair_home"].map(lambda x: f"{float(x):.1%}" if pd.notna(x) else "-")

    rename_h = {
        "date":             "날짜",
        "추천픽":           "추천픽",
        "home_team":        "홈",
        "away_team":        "어웨이",
        "model_prob":       "모델 승리예측확률",
        "market_fair_home": "시장 승리예측확률",
        "ev":               "초과승률",
        "배당":             "배당",
        "home_ml_close":    "ML",
        "kelly_f":          "Kelly",
        "result":           "적중여부",
        "누적수익률":       "누적수익률",
        "clv":              "CLV",
    }
    cols_h = [c for c in rename_h if c in hist.columns]
    hist_display = hist[cols_h].rename(columns=rename_h)

    # 최신순 정렬
    hist_display = hist_display.sort_values("날짜", ascending=False).reset_index(drop=True)

    # 페이지네이션
    total = len(hist_display)
    total_pages = max(1, -(-total // ROWS_PER_PAGE))  # ceiling division

    if "hist_page" not in st.session_state:
        st.session_state.hist_page = 0

    start = st.session_state.hist_page * ROWS_PER_PAGE
    end   = start + ROWS_PER_PAGE

    st.dataframe(hist_display.iloc[start:end], use_container_width=True, hide_index=True)

    # 페이지 이동 버튼
    c_prev, c_info, c_next = st.columns([1, 3, 1])
    with c_prev:
        if st.button("◀ 이전", disabled=st.session_state.hist_page == 0):
            st.session_state.hist_page -= 1
            st.rerun()
    with c_info:
        st.caption(f"페이지 {st.session_state.hist_page + 1} / {total_pages}  ({total}건)")
    with c_next:
        if st.button("다음 ▶", disabled=st.session_state.hist_page >= total_pages - 1):
            st.session_state.hist_page += 1
            st.rerun()

# ── 4. 모델 상태 (PSI) ────────────────────────────────────────────────────────
st.divider()
st.subheader("모델 상태 (PSI)")
psi = load_latest_psi()

if psi.empty:
    st.info("PSI 리포트 없음 (매주 월요일 12:35 PM ET 자동 갱신)")
else:
    psi_files = sorted(glob.glob(str(MODELS / "psi_report_*.parquet")))
    report_date = Path(psi_files[-1]).stem.replace("psi_report_", "")
    st.caption(f"최근 리포트: {report_date}")

    psi["badge"] = psi.apply(
        lambda r: _psi_badge(r["status"], r["feature"]), axis=1
    )

    c1, c2, c3 = st.columns(3)
    n_stable  = ((psi["status"] == "stable")).sum()
    n_retrain = (
        (psi["status"].isin(["retrain", "warning"])) &
        (~psi["feature"].isin(PSI_KNOWN))
    ).sum()
    n_known   = psi["feature"].isin(PSI_KNOWN).sum()

    c1.metric("Stable", f"{n_stable}개")
    c2.metric("경고/재학습", f"{n_retrain}개")
    c3.metric("Known Exception", f"{n_known}개")

    psi_disp = psi[["feature", "psi", "badge"]].copy()
    psi_disp["psi"] = psi_disp["psi"].map("{:.3f}".format)
    psi_disp.columns = ["피처", "PSI", "상태"]
    st.dataframe(psi_disp, use_container_width=True, hide_index=True)

# ── 푸터 ──────────────────────────────────────────────────────────────────────
st.divider()
st.caption("자동 갱신: 5분 | 파이프라인: 매일 12:30 PM ET | PSI: 매주 월요일 12:35 PM ET")
