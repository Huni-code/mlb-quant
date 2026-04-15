"""
Phase 2-3a: 선발 투수 수집기 (boxscore 기반).

데이터 소스:
    - MLB Stats API /api/v1/game/{gamePk}/boxscore  (경기당 1회)
    - MLB Stats API /api/v1/people?personIds=...    (투수 pitchHand 배치 조회)

수집 전략:
    - game_results의 game_pk 리스트로 순차 수집 (시즌당 ~2,430회 API 호출)
    - pitchers[0] = 선발 투수 (gamesStarted==1로 검증)
    - pitchHand(L/R)는 boxscore에 미포함 → people API 배치 조회로 별도 취득
    - long format: 경기당 2행 (away SP, home SP)

출력 스키마 (data/raw/pitcher_starts_{year}.parquet):
    game_pk:        int    MLB 경기 ID (game_results와 조인 키)
    game_id:        str    {YYYYMMDD}_{away}_{home}_{game_num}
    date:           date
    season:         int
    side:           str    "home" 또는 "away"
    sp_id:          int    투수 player ID
    sp_name:        str    투수 성명
    pitch_hand:     str    "L" / "R" / "S"(양손) — people API
    outs_recorded:  int    아웃 수 (IP×3). 예: 3.1이닝 → 10
    er:             int    자책점
    k:              int    탈삼진
    bb:             int    볼넷
    h:              int    피안타
    hr:             int    피홈런
    pitches:        int    총 투구 수
    strikes:        int    스트라이크 수
    bf:             int    상대 타자 수
    sp_confirmed:   bool   pitchers[0].gamesStarted==1 검증 통과 여부
                           False = 선발 교체 의심 경기 (Phase 4에서 주의)

Phase 2-3b (미구현):
    선발 투수별 Statcast 집계 (평균 구속, spin, GB% 등)
    pybaseball.statcast()로 별도 수집 예정
"""

from __future__ import annotations

import time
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

_BOXSCORE_URL = "https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore"
_PEOPLE_URL   = "https://statsapi.mlb.com/api/v1/people"

# people API 배치 조회 단위 (URL 길이 제한 고려)
_PEOPLE_BATCH = 100

# boxscore 호출 간 딜레이 (MLB API 폴라이트 사용)
_REQUEST_DELAY = 0.05  # seconds

# 진행 상황 로깅 간격
_LOG_INTERVAL = 200

_DTYPE_MAP: dict[str, str] = {
    "game_pk":       "int64",
    "season":        "int16",
    "sp_id":         "int32",
    "outs_recorded": "int8",
    "er":            "int8",
    "k":             "int8",
    "bb":            "int8",
    "h":             "int8",
    "hr":            "int8",
    "pitches":       "int16",
    "strikes":       "int16",
    "bf":            "int8",
    "sp_confirmed":  "bool",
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

def _parse_sp(
    players: dict,
    pitchers: list[int],
    side: str,
    game_pk: int,
    game_id: str,
    game_date: date,
    season: int,
) -> dict | None:
    """
    한쪽 팀(side)의 선발 투수 정보를 boxscore players dict에서 추출.

    Args:
        players:   teams.{side}.players dict  (키: "ID{id}")
        pitchers:  teams.{side}.pitchers list (첫 번째 = 선발)
        side:      "home" 또는 "away"
        game_pk:   MLB 경기 ID
        game_id:   human-readable 경기 ID
        game_date: 경기 날짜
        season:    시즌 연도

    Returns:
        선발 투수 dict. 투수 데이터 없으면 None.
    """
    if not pitchers:
        log.warning(f"game_pk={game_pk} {side} 투수 리스트 비어있음")
        return None

    sp_id = pitchers[0]
    sp_info = players.get(f"ID{sp_id}")
    if sp_info is None:
        log.warning(f"game_pk={game_pk} {side} sp_id={sp_id} players에서 찾을 수 없음")
        return None

    stats = sp_info.get("stats", {}).get("pitching", {})
    if not stats:
        log.warning(f"game_pk={game_pk} {side} sp_id={sp_id} pitching stats 없음")
        return None

    # gamesStarted==1 검증 (선발 교체 감지)
    sp_confirmed = stats.get("gamesStarted", 0) == 1

    return {
        "game_pk":       game_pk,
        "game_id":       game_id,
        "date":          game_date,
        "season":        season,
        "side":          side,
        "sp_id":         sp_id,
        "sp_name":       sp_info.get("person", {}).get("fullName", ""),
        "pitch_hand":    "",          # people API 배치 조회 후 채움
        "outs_recorded": int(stats.get("outs", 0)),
        "er":            int(stats.get("earnedRuns", 0)),
        "k":             int(stats.get("strikeOuts", 0)),
        "bb":            int(stats.get("baseOnBalls", 0)),
        "h":             int(stats.get("hits", 0)),
        "hr":            int(stats.get("homeRuns", 0)),
        "pitches":       int(stats.get("pitchesThrown", 0)),
        "strikes":       int(stats.get("strikes", 0)),
        "bf":            int(stats.get("battersFaced", 0)),
        "sp_confirmed":  sp_confirmed,
    }


# ---------------------------------------------------------------------------
# pitchHand 배치 조회
# ---------------------------------------------------------------------------

def _fetch_pitch_hands(
    sp_ids: list[int],
    session: requests.Session,
) -> dict[int, str]:
    """
    고유 투수 ID 리스트 → {sp_id: pitch_hand} 딕셔너리.
    _PEOPLE_BATCH 단위로 나눠서 people API 호출.

    Returns:
        {player_id: "L"/"R"/"S"}. 조회 실패 시 "U"(Unknown).
    """
    hand_map: dict[int, str] = {}
    batches = [sp_ids[i:i + _PEOPLE_BATCH] for i in range(0, len(sp_ids), _PEOPLE_BATCH)]

    log.info(f"pitchHand 배치 조회: {len(sp_ids)}명 ({len(batches)}배치)")
    for batch in batches:
        ids_str = ",".join(str(i) for i in batch)
        try:
            resp = session.get(_PEOPLE_URL, params={"personIds": ids_str}, timeout=30)
            resp.raise_for_status()
            for person in resp.json().get("people", []):
                pid = person["id"]
                code = person.get("pitchHand", {}).get("code", "U")
                hand_map[pid] = code
        except Exception as e:
            log.warning(f"pitchHand 배치 조회 실패 (배치 {batch[:3]}...): {e}")
            for pid in batch:
                hand_map.setdefault(pid, "U")

    # 조회 누락된 ID 처리
    for pid in sp_ids:
        hand_map.setdefault(pid, "U")

    unknown = sum(1 for v in hand_map.values() if v == "U")
    if unknown:
        log.warning(f"pitchHand 미확인: {unknown}명")

    return hand_map


# ---------------------------------------------------------------------------
# 시즌 수집
# ---------------------------------------------------------------------------

def collect_pitcher_starts(year: int, overwrite: bool = False) -> pd.DataFrame:
    """
    단일 시즌의 선발 투수 데이터를 수집하고 Parquet으로 저장한다.

    Args:
        year:      수집할 시즌 연도
        overwrite: True면 기존 파일 덮어씀

    Returns:
        선발 투수 DataFrame (경기당 2행: away SP + home SP)

    Raises:
        RuntimeError: game_results 파일이 없을 때
    """
    if not overwrite and raw_exists("pitcher_starts", year):
        log.info(f"{year}시즌 pitcher_starts 이미 존재 → 로드")
        return load_raw("pitcher_starts", year)

    # game_results에서 game_pk, game_id, date 가져오기
    if not raw_exists("game_results", year):
        raise RuntimeError(
            f"game_results_{year}.parquet 없음. "
            "먼저 collect_game_results()를 실행하세요."
        )
    games = load_raw("game_results", year)[["game_pk", "game_id", "date", "season"]]
    game_pks = games["game_pk"].tolist()
    game_meta = games.set_index("game_pk").to_dict("index")

    log.info(f"{year}시즌 boxscore 수집 시작: {len(game_pks):,}경기")

    session = _make_session()
    records: list[dict] = []
    errors = 0

    for idx, game_pk in enumerate(game_pks, 1):
        meta = game_meta[game_pk]
        url = _BOXSCORE_URL.format(game_pk=game_pk)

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
            rec = _parse_sp(
                players=team.get("players", {}),
                pitchers=team.get("pitchers", []),
                side=side,
                game_pk=game_pk,
                game_id=meta["game_id"],
                game_date=meta["date"],
                season=meta["season"],
            )
            if rec:
                records.append(rec)

        if idx % _LOG_INTERVAL == 0:
            log.info(f"  진행: {idx:,}/{len(game_pks):,} ({idx/len(game_pks)*100:.1f}%)")

        time.sleep(_REQUEST_DELAY)

    if not records:
        raise RuntimeError(f"{year}시즌 선발 투수 파싱 결과 0건.")

    df = pd.DataFrame(records)

    # pitchHand 배치 조회 후 컬럼 채우기
    unique_ids = df["sp_id"].unique().tolist()
    hand_map = _fetch_pitch_hands(unique_ids, session)
    df["pitch_hand"] = df["sp_id"].map(hand_map).fillna("U")

    # dtype 고정
    df = df.astype(_DTYPE_MAP)

    sp_unconfirmed = (~df["sp_confirmed"]).sum()
    log.info(
        f"{year}시즌 선발 투수 수집 완료: {len(df):,}행 "
        f"({len(df)//2:,}경기) | "
        f"API 실패: {errors} | "
        f"sp_confirmed=False: {sp_unconfirmed}"
    )

    save_raw(df, "pitcher_starts", year)
    return df


def collect_pitcher_seasons(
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
        df = collect_pitcher_starts(year, overwrite=overwrite)
        frames.append(df)
        log.info(f"  {year}: {len(df):,}행")

    combined = pd.concat(frames, ignore_index=True)
    log.info(f"전 시즌 합산: {len(combined):,}행 ({start}~{end})")
    return combined
