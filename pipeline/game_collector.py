"""
Phase 2-2: 경기 결과 수집기.

데이터 소스: MLB Stats API (무료, 인증 불필요)
    https://statsapi.mlb.com/api/v1/schedule

수집 전략:
    - 시즌 전체를 단 1회 API 호출로 수집 (startDate~endDate 전체 범위)
    - linescore hydrate로 이닝별 득점 포함
    - 선발 투수 정보는 Phase 2-3 (pitcher_collector.py)에서 별도 수집

출력 스키마 (data/raw/game_results_{year}.parquet):
    game_pk:         int   MLB 공식 경기 ID (고유키)
    game_id:         str   {YYYYMMDD}_{away}_{home}_{game_num}
    date:            date
    season:          int
    home_team:       str   팀 풀네임 (예: "Houston Astros")
    home_team_id:    int   MLB 팀 ID
    away_team:       str
    away_team_id:    int
    home_score:      int   최종 득점
    away_score:      int
    home_score_f5:   int   F5 이닝 (1~5) 합산
    away_score_f5:   int
    total:           int   home + away 최종
    total_f5:        int   F5 합산
    venue_id:        int
    venue_name:      str
    is_doubleheader: bool
    game_number:     int   더블헤더 차전 (1 또는 2, 단일경기도 1)
    status:          str   경기 상태 (Final / Postponed 등)
    innings_count:   int   실제 이닝 수 (연장 여부 감지용)
    f5_official:     bool  F5 베팅 공식 판정 (5회 말까지 완료됐는지)
                           False인 경기는 Phase 4에서 No Action 처리
    is_resumed:      bool  서스펜디드 후 재개된 경기 여부
                           True면 officialDate가 재개일 기준 → 피처 조인 시 주의
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import load_config
from config.logger import get_logger
from pipeline.storage import save_raw, raw_exists, load_raw

log = get_logger(__name__)
cfg = load_config()

_MLB_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"

# 시즌 일정 날짜 범위 (여유 있게 설정)
_SEASON_DATES: dict[int, tuple[str, str]] = {
    2021: ("2021-04-01", "2021-10-03"),
    2022: ("2022-04-07", "2022-10-05"),
    2023: ("2023-03-30", "2023-10-02"),
    2024: ("2024-03-20", "2024-09-29"),
    2025: ("2025-03-27", "2025-09-28"),
    2026: ("2026-03-26", "2026-09-27"),   # 2026 시즌 (근사값)
}

# DataFrame 저장 시 dtype 명시적 고정
# NaN이 한 번이라도 섞이면 Parquet에서 float64로 승격되는 것 방지
_DTYPE_MAP: dict[str, str] = {
    "game_pk":         "int64",
    "season":          "int16",
    "home_team_id":    "int32",
    "away_team_id":    "int32",
    "home_score":      "int16",
    "away_score":      "int16",
    "home_score_f5":   "Int16",   # nullable — f5_official=False 시 NaN 가능
    "away_score_f5":   "Int16",
    "total":           "int16",
    "total_f5":        "Int16",   # nullable — f5_official=False 시 NaN 가능
    "game_number":     "int8",
    "innings_count":   "int8",
    "is_doubleheader": "bool",
    "f5_official":     "bool",
    "is_resumed":      "bool",
    # venue_id: Int32 (pandas nullable) — venue 없는 경기 대비
    "venue_id":        "Int32",
}


# ---------------------------------------------------------------------------
# 내부 유틸 — 이닝 파싱
# ---------------------------------------------------------------------------

def _sum_innings(innings: list[dict], side: str, max_inn: int = 5) -> int:
    """
    linescore.innings 리스트에서 지정 side의 max_inn 이닝까지 합산.

    Args:
        innings: API 응답의 linescore.innings 리스트
        side:    "home" 또는 "away"
        max_inn: 합산 이닝 수 (기본 5 → F5)

    Returns:
        합산 득점. 이닝 데이터 없으면 0.
    """
    total = 0
    for inn in innings[:max_inn]:
        runs = inn.get(side, {}).get("runs")
        if runs is not None:
            total += int(runs)
    return total


# ---------------------------------------------------------------------------
# 내부 유틸 — 단일 경기 파싱
# ---------------------------------------------------------------------------

def _parse_game(game: dict[str, Any], season: int) -> dict | None:
    """
    MLB API의 단일 게임 dict → 표준 스키마 dict로 변환.

    Args:
        game:   API 응답의 dates[i].games[j]
        season: 시즌 연도

    Returns:
        표준화된 경기 dict. 완료되지 않은 경기(Postponed 등)는 None.
    """
    status = game.get("status", {}).get("abstractGameState", "")
    detailed_status = game.get("status", {}).get("detailedState", "")

    # 완료된 경기만 수집 (Final, Completed Early 포함)
    # Postponed, Cancelled, In Progress 등 제외
    if status not in ("Final",):
        return None

    teams = game["teams"]
    home = teams["home"]
    away = teams["away"]

    # 최종 스코어
    home_score = home.get("score")
    away_score = away.get("score")
    if home_score is None or away_score is None:
        return None

    # 이닝별 득점 (F5)
    innings = game.get("linescore", {}).get("innings", [])
    home_f5 = _sum_innings(innings, "home", max_inn=5)
    away_f5 = _sum_innings(innings, "away", max_inn=5)

    # F5 공식 판정: 원정팀 5회초 완료 여부로 판정
    # 홈팀은 5회 리드 중이면 5회말을 안 치므로 home.runs=None이어도 F5 official
    # 원정팀 5회초는 무조건 완료되어야 베팅 마켓 action → away.runs만 체크
    # Phase 4에서 f5_official=False인 경기는 No Action 처리
    f5_official = (
        len(innings) >= 5
        and innings[4].get("away", {}).get("runs") is not None
    )

    # 서스펜디드 후 재개 여부
    # True면 officialDate가 재개일 기준 → 날씨/피로도 피처 조인 시 주의 필요
    is_resumed = (
        game.get("resumeDate") is not None
        or game.get("resumedFrom") is not None
    )

    # 더블헤더
    game_number = game.get("gameNumber", 1)
    dh = game.get("doubleHeader", "N")
    is_doubleheader = dh in ("Y", "S")  # Y=전통적 DH, S=분리 DH

    # 날짜 파싱
    official_date = game.get("officialDate", "")[:10]
    try:
        game_date = date.fromisoformat(official_date)
    except ValueError:
        return None

    # game_id (사람이 읽을 수 있는 고유 키)
    away_abbr = away["team"].get("abbreviation", away["team"]["name"][:3].upper())
    home_abbr = home["team"].get("abbreviation", home["team"]["name"][:3].upper())
    game_id = f"{official_date.replace('-', '')}_{away_abbr}_{home_abbr}_{game_number}"

    return {
        "game_pk":         game["gamePk"],
        "game_id":         game_id,
        "date":            game_date,
        "season":          season,
        "home_team":       home["team"]["name"],
        "home_team_id":    home["team"]["id"],
        "away_team":       away["team"]["name"],
        "away_team_id":    away["team"]["id"],
        "home_score":      int(home_score),
        "away_score":      int(away_score),
        "home_score_f5":   home_f5,
        "away_score_f5":   away_f5,
        "total":           int(home_score) + int(away_score),
        "total_f5":        home_f5 + away_f5,
        "venue_id":        game.get("venue", {}).get("id"),
        "venue_name":      game.get("venue", {}).get("name", ""),
        "is_doubleheader": is_doubleheader,
        "game_number":     game_number,
        "status":          detailed_status,
        "innings_count":   len(innings),
        "f5_official":     f5_official,
        "is_resumed":      is_resumed,
    }


# ---------------------------------------------------------------------------
# 내부 유틸 — API 호출
# ---------------------------------------------------------------------------

def _fetch_season(year: int) -> list[dict]:
    """
    MLB Stats API에서 단일 시즌 전체 경기를 가져온다.
    시즌 전체를 1회 API 호출로 수집.
    """
    if year not in _SEASON_DATES:
        raise ValueError(
            f"지원하지 않는 연도: {year}. "
            f"지원 범위: {sorted(_SEASON_DATES.keys())}"
        )

    start_dt, end_dt = _SEASON_DATES[year]
    params = {
        "sportId":    1,
        "season":     year,
        "gameType":   "R",          # R = 정규시즌만
        "hydrate":    "linescore",
        "startDate":  start_dt,
        "endDate":    end_dt,
    }

    # 일시적 5xx 오류 대비 Retry (총 3회, backoff: 1s → 2s → 4s)
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=2, status_forcelist=[500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))

    log.info(f"{year}시즌 MLB API 요청 ({start_dt} ~ {end_dt})")
    resp = session.get(_MLB_SCHEDULE_URL, params=params, timeout=60)
    resp.raise_for_status()

    data = resp.json()
    games = []
    for day in data.get("dates", []):
        games.extend(day.get("games", []))

    log.info(f"{year}시즌 raw 경기 수: {len(games)}")
    return games


# ---------------------------------------------------------------------------
# 공개 인터페이스
# ---------------------------------------------------------------------------

def collect_game_results(year: int, overwrite: bool = False) -> pd.DataFrame:
    """
    단일 시즌의 경기 결과(F5 포함)를 수집하고 Parquet으로 저장한다.

    Args:
        year:      수집할 시즌 연도
        overwrite: True면 기존 파일 덮어씀. False면 있으면 로드만.

    Returns:
        표준화된 경기 결과 DataFrame

    Raises:
        RuntimeError: API 호출 실패 시
        ValueError:   지원하지 않는 연도
    """
    if not overwrite and raw_exists("game_results", year):
        log.info(f"{year}시즌 game_results 이미 존재 → 로드")
        return load_raw("game_results", year)

    try:
        raw_games = _fetch_season(year)
    except Exception as e:
        raise RuntimeError(f"MLB API 수집 실패 ({year}): {e}") from e

    # 파싱 (완료된 경기만)
    records = []
    skipped = 0
    for g in raw_games:
        parsed = _parse_game(g, year)
        if parsed:
            records.append(parsed)
        else:
            skipped += 1

    if not records:
        raise RuntimeError(f"{year}시즌 파싱 결과 0건. API 응답 구조를 확인하세요.")

    df = pd.DataFrame(records)

    # dtype 명시적 고정 (NaN 유입 시 float64 승격 방지)
    df = df.astype(_DTYPE_MAP)

    # game_pk 기준 중복 제거 (재배포 경기 등)
    before = len(df)
    df = df.drop_duplicates(subset="game_pk").reset_index(drop=True)
    if before != len(df):
        log.warning(f"{year}시즌: game_pk 중복 {before - len(df)}건 제거")

    log.info(
        f"{year}시즌 수집 완료: {len(df):,}경기 | "
        f"스킵(미완료): {skipped} | "
        f"더블헤더: {df['is_doubleheader'].sum()}"
    )

    save_raw(df, "game_results", year)
    return df


def fetch_today_schedule(target_date: str) -> pd.DataFrame:
    """
    당일 예정 경기 스케줄 반환 (Final 제외 — Scheduled/Preview/In Progress 포함).

    daily_pipeline 전용: game_results에 아직 없는 오늘 경기를 피처 빌드에 주입하기 위해 사용.
    점수/이닝 정보 없이 game_pk + 팀명 + venue만 반환. 피처 rolling은 과거 데이터만 사용.

    Args:
        target_date: 'YYYY-MM-DD'

    Returns:
        game_results 호환 스키마의 DataFrame (score 컬럼은 0/NaN 플레이스홀더)
    """
    d = date.fromisoformat(target_date)
    year = d.year

    params = {
        "sportId":   1,
        "date":      target_date,
        "gameType":  "R",
        "hydrate":   "linescore",
    }

    session = requests.Session()
    retry = Retry(total=3, backoff_factor=2, status_forcelist=[500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))

    log.info(f"[schedule] {target_date} 예정 경기 조회")
    resp = session.get(_MLB_SCHEDULE_URL, params=params, timeout=30)
    resp.raise_for_status()

    records = []
    for day in resp.json().get("dates", []):
        for game in day.get("games", []):
            status = game.get("status", {}).get("abstractGameState", "")
            # Final은 이미 game_results에 있으므로 제외
            if status == "Final":
                continue

            teams = game["teams"]
            home  = teams["home"]
            away  = teams["away"]

            try:
                game_date = date.fromisoformat(
                    game.get("officialDate", "")[:10]
                )
            except ValueError:
                continue

            game_number = game.get("gameNumber", 1)
            dh = game.get("doubleHeader", "N")

            records.append({
                "game_pk":         game["gamePk"],
                "game_id":         "",
                "date":            game_date,
                "season":          year,
                "home_team":       home["team"]["name"],
                "home_team_id":    home["team"]["id"],
                "away_team":       away["team"]["name"],
                "away_team_id":    away["team"]["id"],
                "home_score":      0,
                "away_score":      0,
                "home_score_f5":   0,
                "away_score_f5":   0,
                "total":           0,
                "total_f5":        0,
                "venue_id":        game.get("venue", {}).get("id"),
                "venue_name":      game.get("venue", {}).get("name", ""),
                "is_doubleheader": dh in ("Y", "S"),
                "game_number":     game_number,
                "status":          game.get("status", {}).get("detailedState", ""),
                "innings_count":   0,
                "f5_official":     False,
                "is_resumed":      False,
            })

    if not records:
        log.info(f"[schedule] {target_date}: 예정 경기 없음 (또는 모두 Final)")
        return pd.DataFrame()

    df = pd.DataFrame(records)
    log.info(f"[schedule] {target_date}: {len(df)}경기 예정")
    return df


def collect_seasons(
    start: int | None = None,
    end: int | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    """
    여러 시즌을 수집하여 하나의 DataFrame으로 반환한다.

    Args:
        start:     시작 연도 (기본: settings.yaml)
        end:       종료 연도 포함 (기본: settings.yaml)
        overwrite: 기존 파일 덮어쓰기

    Returns:
        전 시즌 합산 DataFrame
    """
    start = start or cfg["data"]["season_start"]
    end   = end   or cfg["data"]["season_end"]

    frames = []
    for year in range(start, end + 1):
        df = collect_game_results(year, overwrite=overwrite)
        frames.append(df)
        log.info(f"  {year}: {len(df):,}경기")

    combined = pd.concat(frames, ignore_index=True)
    log.info(f"전 시즌 합산: {len(combined):,}경기 ({start}~{end})")
    return combined
