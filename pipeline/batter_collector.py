"""
Phase 2-4b: 타자 스탯 수집기 (Statcast 기반, game-batter-hand level 집계).

데이터 소스:
    - pybaseball.statcast(start_dt, end_dt) — 시즌 전체 pitch-level
      (pybaseball이 내부적으로 월 단위 청크로 분할 요청)
    - MLB Stats API /api/v1/people?personIds=... — 타자 이름 배치 조회
      (statcast의 player_name은 투수 이름이라 별도 조회 필요)

수집 전략:
    - pitch-level raw (~85만행/시즌)를 다운로드 즉시 집계 → 저장 안 함
    - game-batter-hand level로 압축 (~15만행/시즌) → Parquet 저장
    - 집계 키: [batter_id, game_date, p_throws]
    - Phase 3에서 rolling wOBA = woba_sum / pa 로 계산

출력 스키마 (data/raw/batter_stats_{year}.parquet):
    game_pk:      int    MLB 경기 ID (game_results 조인용)
    game_date:    date   경기 날짜
    season:       int
    batter_id:    int    타자 MLB player ID
    batter_name:  str    타자 성명 (people API)
    stand:        str    타자 실제 타석 방향 "L"/"R" (vs 투수 handedness)
    p_throws:     str    상대 투수 투구 방향 "L"/"R"
    pa:           int    타석 수 (events notna 기준)
    woba_sum:     float  wOBA 합계 (Phase 3에서 /pa 로 평균 계산)
    k:            int    삼진
    bb:           int    볼넷 (walk + intent_walk)
    hbp:          int    사구

Phase 2-4a (미구현):
    boxscore에서 타자 라인업 (타순, 선수 ID) 수집
    경기별 선발 타자 확인용 — pitcher_collector 구조 재사용 예정
"""

from __future__ import annotations

import warnings
from datetime import date, timedelta

import pandas as pd
import pybaseball
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import load_config
from config.logger import get_logger
from pipeline.storage import save_raw, raw_exists, load_raw

# pybaseball FutureWarning 억제 (내부 pd.to_datetime errors='ignore' 경고)
warnings.filterwarnings("ignore", category=FutureWarning, module="pybaseball")

log = get_logger(__name__)
cfg = load_config()

_PEOPLE_URL  = "https://statsapi.mlb.com/api/v1/people"
_PEOPLE_BATCH = 100

# 시즌별 statcast 요청 날짜 범위 (game_collector와 동일 기준)
_SEASON_DATES: dict[int, tuple[str, str]] = {
    2021: ("2021-04-01", "2021-10-03"),
    2022: ("2022-04-07", "2022-10-05"),
    2023: ("2023-03-30", "2023-10-02"),
    2024: ("2024-03-20", "2024-09-29"),
    2025: ("2025-03-27", "2025-09-28"),
    2026: ("2026-03-26", "2026-09-27"),
}

_DTYPE_MAP: dict[str, str] = {
    "game_pk":    "int64",
    "season":     "int16",
    "batter_id":  "int32",
    "pa":         "int16",
    "k":          "int16",
    "bb":         "int16",
    "hbp":        "int16",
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
# 타자 이름 배치 조회
# ---------------------------------------------------------------------------

def _fetch_batter_names(
    batter_ids: list[int],
    session: requests.Session,
) -> dict[int, str]:
    """
    고유 타자 ID 리스트 → {batter_id: fullName} 딕셔너리.
    statcast의 player_name은 투수 이름이므로 people API 별도 조회.
    """
    name_map: dict[int, str] = {}
    batches = [batter_ids[i:i + _PEOPLE_BATCH] for i in range(0, len(batter_ids), _PEOPLE_BATCH)]

    log.info(f"타자 이름 배치 조회: {len(batter_ids)}명 ({len(batches)}배치)")
    for batch in batches:
        ids_str = ",".join(str(i) for i in batch)
        try:
            resp = session.get(_PEOPLE_URL, params={"personIds": ids_str}, timeout=30)
            resp.raise_for_status()
            for person in resp.json().get("people", []):
                name_map[person["id"]] = person.get("fullName", "")
        except Exception as e:
            log.warning(f"타자 이름 조회 실패 (배치 {batch[:3]}...): {e}")
            for pid in batch:
                name_map.setdefault(pid, "")

    for pid in batter_ids:
        name_map.setdefault(pid, "")

    missing = sum(1 for v in name_map.values() if not v)
    if missing:
        log.warning(f"타자 이름 미확인: {missing}명")

    return name_map


# ---------------------------------------------------------------------------
# pitch-level → game-batter-hand 집계
# ---------------------------------------------------------------------------

def _aggregate(df_raw: pd.DataFrame, season: int) -> pd.DataFrame:
    """
    Statcast pitch-level DataFrame을 game-batter-hand level로 집계.

    PA 판정: events.notna() 기준 (타석 마지막 공에만 events 값 존재)
    woba_sum: NaN은 sum에서 자동 0 처리 (woba_value는 events 있는 행에만 값)

    Args:
        df_raw: statcast() 반환 DataFrame
        season: 시즌 연도 (컬럼 추가용)

    Returns:
        집계된 DataFrame
    """
    df_raw = df_raw.copy()
    df_raw["is_pa"] = df_raw["events"].notna()

    df_agg = (
        df_raw
        .groupby(["game_pk", "game_date", "batter", "stand", "p_throws"])
        .agg(
            pa       = ("is_pa",      "sum"),
            woba_sum = ("woba_value", "sum"),   # NaN → 0 자동 처리
            k        = ("events",     lambda x: (x == "strikeout").sum()),
            bb       = ("events",     lambda x: x.isin(["walk", "intent_walk"]).sum()),
            hbp      = ("events",     lambda x: (x == "hit_by_pitch").sum()),
        )
        .reset_index()
    )

    df_agg["season"] = season
    df_agg = df_agg.rename(columns={"batter": "batter_id", "game_date": "game_date"})

    # pa=0 행 제거 (경기에 나왔으나 타석 없는 케이스 — 주루만 기록된 경우 등)
    df_agg = df_agg[df_agg["pa"] > 0].reset_index(drop=True)

    return df_agg


# ---------------------------------------------------------------------------
# 시즌 수집
# ---------------------------------------------------------------------------

def collect_batter_stats(year: int, overwrite: bool = False) -> pd.DataFrame:
    """
    단일 시즌의 타자별 vs LHP/RHP 스탯을 수집하고 Parquet으로 저장한다.

    전체 시즌 pitch-level 데이터를 pull한 뒤 즉시 집계. pitch-level은 저장 안 함.
    시즌당 pybaseball 내부 청크 약 10-15회 API 요청.

    Args:
        year:      수집할 시즌 연도
        overwrite: True면 기존 파일 덮어씀

    Returns:
        집계된 타자 스탯 DataFrame

    Raises:
        ValueError: 지원하지 않는 연도
        RuntimeError: 데이터 수집 실패
    """
    if not overwrite and raw_exists("batter_stats", year):
        log.info(f"{year}시즌 batter_stats 이미 존재 → 로드")
        return load_raw("batter_stats", year)

    if year not in _SEASON_DATES:
        raise ValueError(
            f"지원하지 않는 연도: {year}. "
            f"지원 범위: {sorted(_SEASON_DATES.keys())}"
        )

    start_dt, end_dt = _SEASON_DATES[year]
    log.info(f"{year}시즌 Statcast 수집 시작 ({start_dt} ~ {end_dt})")

    # pybaseball 캐시 활성화 (재실행 시 네트워크 절약)
    pybaseball.cache.enable()

    try:
        df_raw = pybaseball.statcast(start_dt, end_dt)
    except Exception as e:
        raise RuntimeError(f"Statcast 수집 실패 ({year}): {e}") from e

    log.info(f"{year}시즌 pitch-level 수집 완료: {len(df_raw):,}행 → 집계 시작")

    # 정규시즌만 사용 (S=스프링트레이닝, P=포스트시즌, E=전시경기 제외)
    # 2024는 3/20 시작으로 스프링트레이닝 포함됨 — 필터 필수
    if "game_type" in df_raw.columns:
        before = len(df_raw)
        df_raw = df_raw[df_raw["game_type"] == "R"]
        dropped = before - len(df_raw)
        if dropped:
            log.info(f"  game_type 필터: {dropped:,}행 제거 (비정규시즌) → {len(df_raw):,}행")

    df = _aggregate(df_raw, season=year)

    # 타자 이름 조회
    unique_ids = df["batter_id"].unique().tolist()
    session = _make_session()
    name_map = _fetch_batter_names(unique_ids, session)
    df.insert(3, "batter_name", df["batter_id"].map(name_map).fillna(""))

    # dtype 고정
    df = df.astype(_DTYPE_MAP)

    log.info(
        f"{year}시즌 타자 스탯 집계 완료: {len(df):,}행 | "
        f"unique 타자: {df['batter_id'].nunique()} | "
        f"pitch-level 원본 {len(df_raw):,}행 → {len(df):,}행 ({len(df)/len(df_raw)*100:.1f}%)"
    )

    save_raw(df, "batter_stats", year)
    return df


def collect_batter_stats_incremental(
    year: int,
    through_date: date | None = None,
) -> pd.DataFrame:
    """
    기존 batter_stats_{year}.parquet를 through_date까지 증분 업데이트.

    파일이 없으면 전체 시즌을 수집한다.
    daily_pipeline에서 호출 — 마지막 수집 날짜 다음 날부터 through_date까지만 pull.

    Args:
        year:         시즌 연도
        through_date: 수집 종료 날짜 (포함). None이면 어제 날짜.

    Returns:
        업데이트된 batter_stats DataFrame
    """
    if through_date is None:
        through_date = date.today() - timedelta(days=1)

    if not raw_exists("batter_stats", year):
        log.info(f"[batter] {year}시즌 파일 없음 → 전체 수집")
        return collect_batter_stats(year, overwrite=True)

    existing = load_raw("batter_stats", year)
    existing["game_date"] = pd.to_datetime(existing["game_date"]).dt.date

    last_date = existing["game_date"].max()
    next_date = last_date + timedelta(days=1)

    if next_date > through_date:
        log.info(
            f"[batter] {year}시즌 이미 최신 "
            f"(last={last_date}, through={through_date}) — 스킵"
        )
        return existing

    start_str = next_date.isoformat()
    end_str   = through_date.isoformat()
    log.info(f"[batter] {year}시즌 증분 수집: {start_str} ~ {end_str}")

    pybaseball.cache.enable()
    try:
        df_raw = pybaseball.statcast(start_str, end_str)
    except Exception as e:
        log.warning(f"[batter] 증분 수집 실패: {e} — 기존 데이터 사용")
        return existing

    if df_raw is None or df_raw.empty:
        log.info("[batter] 증분: 신규 pitch 데이터 없음")
        return existing

    if "game_type" in df_raw.columns:
        df_raw = df_raw[df_raw["game_type"] == "R"]

    if df_raw.empty:
        log.info("[batter] 증분: 정규시즌 경기 없음")
        return existing

    df_new = _aggregate(df_raw, season=year)

    # 신규 타자 ID만 이름 조회 (기존 ID는 재조회 불필요)
    existing_ids = set(existing["batter_id"].unique())
    new_ids = [i for i in df_new["batter_id"].unique() if i not in existing_ids]

    session = _make_session()
    if new_ids:
        new_name_map = _fetch_batter_names(new_ids, session)
    else:
        new_name_map = {}

    existing_name_map = dict(zip(existing["batter_id"], existing["batter_name"]))
    combined_name_map = {**existing_name_map, **new_name_map}

    df_new.insert(3, "batter_name", df_new["batter_id"].map(combined_name_map).fillna(""))
    df_new = df_new.astype({k: v for k, v in _DTYPE_MAP.items() if k in df_new.columns})

    # 병합 — game_pk+batter_id+p_throws 키 기준 중복 제거
    combined = pd.concat([existing, df_new], ignore_index=True)
    combined = (
        combined
        .drop_duplicates(subset=["game_pk", "batter_id", "p_throws"])
        .reset_index(drop=True)
    )

    log.info(
        f"[batter] {year}시즌 증분 완료: +{len(df_new):,}행 → 총 {len(combined):,}행"
    )

    save_raw(combined, "batter_stats", year)
    return combined


def collect_batter_seasons(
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

    Raises:
        ValueError: 지원하지 않는 연도 포함 시
        RuntimeError: 수집 실패 시
    """
    start = start or cfg["data"]["season_start"]
    end   = end   or cfg["data"]["season_end"]

    frames = []
    for year in range(start, end + 1):
        df = collect_batter_stats(year, overwrite=overwrite)
        frames.append(df)
        log.info(f"  {year}: {len(df):,}행")

    combined = pd.concat(frames, ignore_index=True)
    log.info(f"전 시즌 합산: {len(combined):,}행 ({start}~{end})")
    return combined
