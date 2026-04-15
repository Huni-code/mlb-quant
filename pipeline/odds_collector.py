"""
Phase 8: Covers.com MLB Moneyline Odds 수집기

발견된 API:
    날짜별 경기 목록: GET /sports/mlb/matchups?selectedDate={YYYY-MM-DD}
        → HTML 파싱, class='gamebox', id='mlb-{gameId}'
    경기별 오즈 이력: GET /sport/matchupodds/linehistoryjson
        → JSON: game info + sportsbooks (bet365/betmgm/caesars/draftkings/fanduel)
        → betType: moneyline | spread | total

수집 대상:
    시즌 2022~2024, 정규시즌 경기 (4월 초 ~ 10월 초)
    Opening line + Closing line (마지막 라인 변동)

출력:
    data/raw/odds_{year}.parquet
    컬럼: game_id, date, season, away_team, home_team,
           {book}_home_open, {book}_home_close,
           {book}_away_open, {book}_away_close,
           consensus_home_close, consensus_away_close  (북메이커 평균)

사용 오즈 우선순위:
    closing line 기준 bet365 > draftkings > fanduel > caesars > betmgm
    consensus_close = 가용 북메이커 closing homeOdds 평균 (american)
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from config import load_config
from config.logger import get_logger

log = get_logger(__name__)
cfg = load_config()

_BASE   = "https://www.covers.com"
_BOOKS  = ["bet365", "draftkings", "fanduel", "caesars", "betmgm"]   # 우선순위 순
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.covers.com/sports/mlb/matchups",
}
_SESSION = requests.Session()
_SESSION.headers.update(_HEADERS)

# MLB 정규시즌 날짜 범위 (근사값, 실제 경기 없는 날은 자동 스킵)
_SEASON_START = {2022: date(2022, 4, 7),  2023: date(2023, 3, 30), 2024: date(2024, 3, 20), 2025: date(2025, 3, 27), 2026: date(2026, 3, 26)}
_SEASON_END   = {2022: date(2022, 10, 5), 2023: date(2023, 10, 1), 2024: date(2024, 9, 29), 2025: date(2025, 9, 28), 2026: date(2026, 9, 27)}


# ---------------------------------------------------------------------------
# 내부: American ↔ Decimal 변환
# ---------------------------------------------------------------------------

def _to_decimal(american: int | float) -> float:
    """American odds → Decimal odds 변환."""
    if american > 0:
        return 1 + american / 100
    else:
        return 1 - 100 / american


def _to_american(decimal: float) -> float:
    """Decimal odds → American odds 변환 (소수점 1자리 반올림)."""
    if decimal >= 2.0:
        return round((decimal - 1) * 100, 1)
    else:
        return round(-100 / (decimal - 1), 1)


# ---------------------------------------------------------------------------
# 내부: 날짜별 경기 목록
# ---------------------------------------------------------------------------

def _get_game_ids(target_date: date) -> list[dict]:
    """
    selectedDate 파라미터로 해당 날짜 MLB 경기 목록 반환.

    Returns:
        [{"game_id": int, "away": str, "home": str}, ...]
    """
    url = f"{_BASE}/sports/mlb/matchups?selectedDate={target_date.isoformat()}"
    r = _SESSION.get(url, timeout=15)
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")
    games = []
    for box in soup.find_all(class_="gamebox"):
        raw_id = box.get("id", "")
        if not raw_id.startswith("mlb-"):
            continue
        game_id = int(raw_id.replace("mlb-", ""))
        away = box.get("data-away-team-shortname", "").upper()
        home = box.get("data-home-team-shortname", "").upper()
        games.append({"game_id": game_id, "away": away, "home": home})

    return games


# ---------------------------------------------------------------------------
# 내부: 경기별 오즈
# ---------------------------------------------------------------------------

def _get_game_odds(game_id: int) -> tuple[dict | None, list[dict]]:
    """
    linehistoryjson API로 moneyline 오즈 반환.

    Returns:
        (summary_dict, history_rows)
        summary_dict: open/close + consensus_open + line_move  ← A
        history_rows: 전체 스냅샷 이력 (B), 빈 리스트 가능
    """
    url = (
        f"{_BASE}/sport/matchupodds/linehistoryjson"
        f"?gameId={game_id}&countryCode=US&oddsFormat=american&betType=moneyline"
    )
    r = _SESSION.get(
        url,
        headers={**_HEADERS, "Accept": "application/json"},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()

    game_info = data.get("game", {})
    odds_list = data.get("odds", [])

    if not odds_list:
        return None, []

    record: dict = {
        "game_id":   game_id,
        "date":      game_info.get("startDate", "")[:10],
        "away_team": game_info.get("awayTeam", {}).get("shortName", ""),
        "home_team": game_info.get("homeTeam", {}).get("shortName", ""),
        "status":    game_info.get("status", ""),
    }

    close_home_dec: list[float] = []
    close_away_dec: list[float] = []
    open_home_dec:  list[float] = []
    open_away_dec:  list[float] = []

    # B: 전체 스냅샷 이력
    history_rows: list[dict] = []
    collected_at = pd.Timestamp.now(tz="UTC")

    for book_data in odds_list:
        book = book_data.get("sportsbookName", "").lower().replace(" ", "")
        ml   = book_data.get("moneylineHistory", [])
        if not ml:
            continue

        open_rec  = ml[0]
        close_rec = ml[-1]

        # A: open/close 저장 (기존 스키마 유지)
        record[f"{book}_home_open"]  = open_rec.get("homeOdds")
        record[f"{book}_away_open"]  = open_rec.get("awayOdds")
        record[f"{book}_home_close"] = close_rec.get("homeOdds")
        record[f"{book}_away_close"] = close_rec.get("awayOdds")

        # closing consensus용 decimal 누적
        h = close_rec.get("homeOdds")
        a = close_rec.get("awayOdds")
        if h:
            close_home_dec.append(_to_decimal(h))
        if a:
            close_away_dec.append(_to_decimal(a))

        # opening consensus용 decimal 누적
        oh = open_rec.get("homeOdds")
        oa = open_rec.get("awayOdds")
        if oh:
            open_home_dec.append(_to_decimal(oh))
        if oa:
            open_away_dec.append(_to_decimal(oa))

        # B: 전체 스냅샷 flatten
        for entry in ml:
            h_odds = entry.get("homeOdds")
            a_odds = entry.get("awayOdds")
            history_rows.append({
                "game_id":      game_id,
                "book":         book,
                "snapshot_ts":  pd.to_datetime(entry.get("oddsDate"), utc=True),
                "home_odds":    h_odds,
                "away_odds":    a_odds,
                "home_decimal": entry.get("homeDecimal") or (
                                    _to_decimal(h_odds) if h_odds else None
                                ),
                "away_decimal": entry.get("awayDecimal") or (
                                    _to_decimal(a_odds) if a_odds else None
                                ),
                "collected_at": collected_at,
            })

    # A: consensus closing (decimal 평균 → american 역변환)
    if close_home_dec:
        record["consensus_home_close"] = _to_american(
            sum(close_home_dec) / len(close_home_dec)
        )
    if close_away_dec:
        record["consensus_away_close"] = _to_american(
            sum(close_away_dec) / len(close_away_dec)
        )

    # A: consensus opening
    if open_home_dec:
        record["consensus_home_open"] = _to_american(
            sum(open_home_dec) / len(open_home_dec)
        )
    if open_away_dec:
        record["consensus_away_open"] = _to_american(
            sum(open_away_dec) / len(open_away_dec)
        )

    # A: line_move (implied prob 기준)
    if open_home_dec and close_home_dec:
        open_implied  = 1 / (sum(open_home_dec)  / len(open_home_dec))
        close_implied = 1 / (sum(close_home_dec) / len(close_home_dec))
        record["line_move_prob"]     = round(close_implied - open_implied, 6)
        record["line_move_american"] = round(
            record.get("consensus_home_close", 0)
            - record.get("consensus_home_open", 0), 1
        )

    return record, history_rows


# ---------------------------------------------------------------------------
# 내부: history 누적 저장
# ---------------------------------------------------------------------------

def _append_odds_history(history_rows: list[dict], year: int) -> None:
    """
    전체 스냅샷 이력을 odds_history_{year}.parquet에 누적 저장.
    중복 방지: (game_id, book, snapshot_ts) anti-join.
    """
    if not history_rows:
        return

    new_df = pd.DataFrame(history_rows)
    out    = Path(cfg["paths"]["raw"]) / f"odds_history_{year}.parquet"

    if out.exists():
        existing = pd.read_parquet(out)
        key      = ["game_id", "book", "snapshot_ts"]
        merged   = new_df.merge(existing[key], on=key, how="left", indicator=True)
        new_only = merged[merged["_merge"] == "left_only"].drop(columns="_merge")
        combined = pd.concat([existing, new_only], ignore_index=True)
    else:
        combined = new_df

    combined = combined.sort_values(
        ["game_id", "book", "snapshot_ts"]
    ).reset_index(drop=True)

    combined.to_parquet(out, index=False)
    log.info(f"[history] {out.name}: {len(combined)}행 누적")


# ---------------------------------------------------------------------------
# 공개 인터페이스
# ---------------------------------------------------------------------------

def collect_season(year: int, delay: float = 0.8, save: bool = True) -> pd.DataFrame:
    """
    특정 시즌 전체 moneyline 오즈 수집.

    Args:
        year:  수집 시즌 (2022~2024)
        delay: 요청 간 대기 시간 (초) — 서버 부하 방지
        save:  True면 data/raw/odds_{year}.parquet 저장

    Returns:
        수집된 오즈 DataFrame
    """
    start_date = _SEASON_START[year]
    end_date   = _SEASON_END[year]
    total_days = (end_date - start_date).days + 1

    log.info(f"=== {year}시즌 오즈 수집 시작 ({start_date} ~ {end_date}, {total_days}일) ===")

    records: list[dict] = []
    n_dates_ok = 0
    n_dates_empty = 0
    n_errors = 0

    current = start_date
    while current <= end_date:
        try:
            games = _get_game_ids(current)
            if not games:
                n_dates_empty += 1
                current += timedelta(days=1)
                time.sleep(delay * 0.3)
                continue

            date_records = 0
            all_history: list[dict] = []
            for g in games:
                try:
                    rec, hist = _get_game_odds(g["game_id"])
                    if rec:
                        rec["season"] = year
                        records.append(rec)
                        date_records += 1
                    all_history.extend(hist)
                    time.sleep(delay * 0.5)
                except Exception as e:
                    log.warning(f"  gameId={g['game_id']} 오즈 오류: {e}")
                    n_errors += 1
            if save and all_history:
                _append_odds_history(all_history, year)

            log.info(
                f"  {current.isoformat()} | {len(games)}경기 → {date_records}개 오즈 수집"
            )
            n_dates_ok += 1

        except Exception as e:
            log.warning(f"  {current.isoformat()} 날짜 오류: {e}")
            n_errors += 1

        current += timedelta(days=1)
        time.sleep(delay)

    df = pd.DataFrame(records)
    if df.empty:
        log.warning(f"{year}시즌: 수집된 데이터 없음")
        return df

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    log.info(
        f"{year}시즌 완료: {len(df)}경기 | "
        f"날짜={n_dates_ok}일 | 빈날짜={n_dates_empty}일 | 오류={n_errors}"
    )
    log.info(f"  북메이커 컬럼: {[c for c in df.columns if any(b in c for b in _BOOKS)][:8]}")

    if save:
        out = Path(cfg["paths"]["raw"]) / f"odds_{year}.parquet"
        df.to_parquet(out, index=False)
        log.info(f"저장: {out} ({len(df)}행 × {len(df.columns)}컬럼)")

    return df


def collect_all(years: list[int] | None = None, delay: float = 0.8) -> dict[int, pd.DataFrame]:
    """2022~2024 전체 수집."""
    if years is None:
        years = [2022, 2023, 2024]
    return {year: collect_season(year, delay=delay) for year in years}


# ---------------------------------------------------------------------------
# 샘플 테스트 (단일 날짜)
# ---------------------------------------------------------------------------

def collect_today_odds(target_date: str, delay: float = 0.5) -> pd.DataFrame:
    """
    단일 날짜 오즈 수집 — 일일 파이프라인 전용.

    Args:
        target_date: 'YYYY-MM-DD'
        delay:       요청 간 대기 시간 (초)

    Returns:
        수집된 오즈 DataFrame (경기 없으면 빈 DataFrame)
    """
    d = date.fromisoformat(target_date)
    log.info(f"[odds] 단일 날짜 수집: {target_date}")

    games = _get_game_ids(d)
    if not games:
        log.info(f"[odds] {target_date} 경기 없음")
        return pd.DataFrame()

    records: list[dict] = []
    all_history: list[dict] = []
    for g in games:
        try:
            rec, hist = _get_game_odds(g["game_id"])
            if rec:
                rec["season"] = d.year
                records.append(rec)
            all_history.extend(hist)
            time.sleep(delay)
        except Exception as e:
            log.warning(f"  gameId={g['game_id']} 오류: {e}")

    if all_history:
        _append_odds_history(all_history, d.year)

    df = pd.DataFrame(records)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    log.info(f"[odds] {target_date}: {len(df)}경기 수집 / {len(games)}경기 시도")
    return df


def sample_test(target_date: str = "2022-04-07") -> pd.DataFrame:
    """단일 날짜 수집 테스트 — 전체 수집 전 구조 확인용."""
    d = date.fromisoformat(target_date)
    log.info(f"샘플 테스트: {target_date}")

    games = _get_game_ids(d)
    log.info(f"  경기 수: {len(games)} | {games[:3]}")

    records = []
    for g in games[:3]:   # 처음 3경기만
        rec, _ = _get_game_odds(g["game_id"])
        if rec:
            rec["season"] = d.year
            records.append(rec)
            log.info(
                f"  gameId={g['game_id']} | {rec.get('away_team')}@{rec.get('home_team')} | "
                f"consensus_close: home={rec.get('consensus_home_close')} "
                f"away={rec.get('consensus_away_close')} | "
                f"line_move_prob={rec.get('line_move_prob')}"
            )
        time.sleep(0.5)

    df = pd.DataFrame(records)
    return df
