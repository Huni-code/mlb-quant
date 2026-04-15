"""
Phase 2-4a: 타자 라인업 수집기 (boxscore 기반).

데이터 소스:
    - MLB Stats API /api/v1/game/{gamePk}/boxscore  (경기당 1회)
    - MLB Stats API /api/v1/people?personIds=...    (타자 이름 + batSide 배치 조회)

수집 전략:
    - game_results의 game_pk 리스트로 순차 수집 (pitcher_collector와 동일 API)
    - battingOrder 100~900 → 선발 타자 (batting_order = battingOrder // 100)
    - battingOrder 1000+, None, 0 → 제외 (대타·대주자·수비 교체 등)
    - long format: 경기당 최대 18행 (away 9명 + home 9명)

출력 스키마 (data/raw/lineup_{year}.parquet):
    game_pk:       int    MLB 경기 ID (game_results 조인용)
    game_id:       str    {YYYYMMDD}_{away}_{home}_{game_num}
    date:          date   경기 날짜
    season:        int
    side:          str    "home" / "away"
    batting_order: int    1~9
    batter_id:     int    타자 MLB player ID
    batter_name:   str    타자 성명 (people API)
    stand:         str    타자 타석 방향 "L"/"R"/"S" — people API batSide.code
                          (Phase 3 handedness split 피처용)

Phase 3 사용 방법:
    - 이 테이블로 "오늘 선발 타자 9명" 식별
    - batter_stats (game_pk + batter_id)와 조인 → 선발 타자 rolling wOBA 계산
    - batting_order 1-4 vs 5-9 가중치 피처 가능
"""

from __future__ import annotations

import time
from datetime import date

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import load_config
from config.logger import get_logger
from pipeline.storage import save_raw, raw_exists, load_raw

log = get_logger(__name__)
cfg = load_config()

_BOXSCORE_URL = "https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore"
_PEOPLE_URL   = "https://statsapi.mlb.com/api/v1/people"

_PEOPLE_BATCH  = 100
_REQUEST_DELAY = 0.05   # seconds — MLB API 폴라이트 사용
_LOG_INTERVAL  = 200

_DTYPE_MAP: dict[str, str] = {
    "game_pk":       "int64",
    "season":        "int16",
    "batting_order": "int8",
    "batter_id":     "int32",
}


# ---------------------------------------------------------------------------
# HTTP 세션
# ---------------------------------------------------------------------------

def _make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=2, status_forcelist=[500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


# ---------------------------------------------------------------------------
# 단일 경기 boxscore 파싱
# ---------------------------------------------------------------------------

def _parse_batters(
    players: dict,
    batters_list: list[int],
    side: str,
    game_pk: int,
    game_id: str,
    game_date: date,
    season: int,
) -> list[dict]:
    """
    한쪽 팀(side)의 선발 타자 리스트를 boxscore players dict에서 추출.

    battingOrder 판정 기준:
        100의 배수 (100,200,...,900) → 선발 타자 (batting_order = battingOrder // 100)
        100의 배수가 아닌 값 (801 등) → 교체 선수 → 제외
        None/0 → 수비 전용·주루 교체 → 제외

    주의: "100 <= battingOrder < 1000" 조건은 부족 — 801 같은 교체 선수도 통과됨.
          API 규칙: 선발=정확히 100의 배수, 교체=non-multiple (isSubstitute=True).

    Args:
        players:      teams.{side}.players dict  (키: "ID{id}")
        batters_list: teams.{side}.batters list  (player ID 정수 리스트)
        side:         "home" 또는 "away"
        game_pk:      MLB 경기 ID
        game_id:      human-readable 경기 ID
        game_date:    경기 날짜
        season:       시즌 연도

    Returns:
        선발 타자 dict 리스트. batter_name/stand는 "" (people API 배치 조회 후 채움).
    """
    records: list[dict] = []

    for batter_id in batters_list:
        player_info = players.get(f"ID{batter_id}")
        if player_info is None:
            continue

        batting_order_raw = player_info.get("battingOrder")
        if batting_order_raw is None:
            continue

        try:
            batting_order_int = int(batting_order_raw)
        except (ValueError, TypeError):
            continue

        # 선발 타자: 정확히 100의 배수만 포함 (100, 200, ..., 900)
        # 801 같은 non-multiple은 교체 선수 (isSubstitute=True) → 제외
        if batting_order_int % 100 != 0 or batting_order_int < 100 or batting_order_int > 900:
            continue

        batting_order = batting_order_int // 100  # 100→1, 200→2, ..., 900→9

        records.append({
            "game_pk":       game_pk,
            "game_id":       game_id,
            "date":          game_date,
            "season":        season,
            "side":          side,
            "batting_order": batting_order,
            "batter_id":     batter_id,
            "batter_name":   "",   # people API 배치 조회 후 채움
            "stand":         "",   # people API 배치 조회 후 채움
        })

    return records


# ---------------------------------------------------------------------------
# 타자 이름 + batSide 배치 조회
# ---------------------------------------------------------------------------

def _fetch_batter_info(
    batter_ids: list[int],
    session: requests.Session,
) -> dict[int, dict[str, str]]:
    """
    고유 타자 ID 리스트 → {batter_id: {"name": ..., "stand": ...}} 딕셔너리.

    pitcher_collector._fetch_pitch_hands와 동일 패턴.
    people API에서 fullName + batSide.code를 한 번에 조회.

    Returns:
        {player_id: {"name": str, "stand": "L"/"R"/"S"/"U"}}
        조회 실패 시 stand="U" (Unknown).
    """
    info_map: dict[int, dict[str, str]] = {}
    batches = [batter_ids[i:i + _PEOPLE_BATCH] for i in range(0, len(batter_ids), _PEOPLE_BATCH)]

    log.info(f"타자 정보 배치 조회: {len(batter_ids)}명 ({len(batches)}배치)")
    for batch in batches:
        ids_str = ",".join(str(i) for i in batch)
        try:
            resp = session.get(_PEOPLE_URL, params={"personIds": ids_str}, timeout=30)
            resp.raise_for_status()
            for person in resp.json().get("people", []):
                pid = person["id"]
                info_map[pid] = {
                    "name":  person.get("fullName", ""),
                    "stand": person.get("batSide", {}).get("code", "U"),
                }
        except Exception as e:
            log.warning(f"타자 정보 조회 실패 (배치 {batch[:3]}...): {e}")
            for pid in batch:
                info_map.setdefault(pid, {"name": "", "stand": "U"})

    # 조회 누락된 ID 처리
    for pid in batter_ids:
        info_map.setdefault(pid, {"name": "", "stand": "U"})

    unknown_stand = sum(1 for v in info_map.values() if v["stand"] == "U")
    missing_name  = sum(1 for v in info_map.values() if not v["name"])
    if unknown_stand:
        log.warning(f"stand 미확인: {unknown_stand}명")
    if missing_name:
        log.warning(f"타자 이름 미확인: {missing_name}명")

    return info_map


# ---------------------------------------------------------------------------
# 시즌 수집
# ---------------------------------------------------------------------------

def collect_lineup(year: int, overwrite: bool = False) -> pd.DataFrame:
    """
    단일 시즌의 선발 타자 라인업을 수집하고 Parquet으로 저장한다.

    Args:
        year:      수집할 시즌 연도
        overwrite: True면 기존 파일 덮어씀

    Returns:
        선발 타자 DataFrame (경기당 최대 18행: away 9명 + home 9명)

    Raises:
        RuntimeError: game_results 파일이 없을 때
    """
    if not overwrite and raw_exists("lineup", year):
        log.info(f"{year}시즌 lineup 이미 존재 → 로드")
        return load_raw("lineup", year)

    if not raw_exists("game_results", year):
        raise RuntimeError(
            f"game_results_{year}.parquet 없음. "
            "먼저 collect_game_results()를 실행하세요."
        )

    games = load_raw("game_results", year)[["game_pk", "game_id", "date", "season"]]
    game_pks   = games["game_pk"].tolist()
    game_meta  = games.set_index("game_pk").to_dict("index")

    log.info(f"{year}시즌 라인업 수집 시작: {len(game_pks):,}경기")

    session = _make_session()
    records: list[dict] = []
    errors  = 0

    for idx, game_pk in enumerate(game_pks, 1):
        meta = game_meta[game_pk]
        url  = _BOXSCORE_URL.format(game_pk=game_pk)

        try:
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            log.warning(f"boxscore 실패 game_pk={game_pk}: {e}")
            errors += 1
            time.sleep(_REQUEST_DELAY)
            continue

        for side in ("away", "home"):
            team = data.get("teams", {}).get(side, {})
            recs = _parse_batters(
                players=team.get("players", {}),
                batters_list=team.get("batters", []),
                side=side,
                game_pk=game_pk,
                game_id=meta["game_id"],
                game_date=meta["date"],
                season=meta["season"],
            )
            records.extend(recs)

        if idx % _LOG_INTERVAL == 0:
            log.info(f"  진행: {idx:,}/{len(game_pks):,} ({idx/len(game_pks)*100:.1f}%)")

        time.sleep(_REQUEST_DELAY)

    if not records:
        raise RuntimeError(f"{year}시즌 라인업 파싱 결과 0건.")

    df = pd.DataFrame(records)

    # 타자 이름 + stand 배치 조회
    unique_ids = df["batter_id"].unique().tolist()
    info_map   = _fetch_batter_info(unique_ids, session)
    df["batter_name"] = df["batter_id"].map(lambda pid: info_map[pid]["name"])
    df["stand"]       = df["batter_id"].map(lambda pid: info_map[pid]["stand"])

    # dtype 고정
    df = df.astype(_DTYPE_MAP)

    games_covered = df["game_pk"].nunique()
    log.info(
        f"{year}시즌 라인업 수집 완료: {len(df):,}행 | "
        f"경기: {games_covered:,} | "
        f"경기당 평균 타자: {len(df)/games_covered:.1f} | "
        f"API 실패: {errors}"
    )

    save_raw(df, "lineup", year)
    return df


def collect_lineup_seasons(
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
    """
    start = start or cfg["data"]["season_start"]
    end   = end   or cfg["data"]["season_end"]

    frames = []
    for year in range(start, end + 1):
        df = collect_lineup(year, overwrite=overwrite)
        frames.append(df)
        log.info(f"  {year}: {len(df):,}행")

    combined = pd.concat(frames, ignore_index=True)
    log.info(f"전 시즌 합산: {len(combined):,}행 ({start}~{end})")
    return combined
