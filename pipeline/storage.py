"""
Parquet 저장/로드 표준화 레이어.

모든 수집기/피처 엔지니어링 모듈은 이 함수를 통해서만 파일을 읽고 쓴다.
직접 pd.to_parquet / pd.read_parquet 을 사용하지 말 것.

파일명 규칙:
    data/raw/{category}_{year}.parquet
    data/snapshots/{game_id}_{timestamp}.parquet
    data/processed/{dataset_name}.parquet
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import load_config
from config.logger import get_logger

log = get_logger(__name__)
cfg = load_config()

# 프로젝트 루트 기준 경로
_PROJECT_ROOT = Path(__file__).parent.parent
_RAW_DIR       = _PROJECT_ROOT / cfg["paths"]["raw"]
_SNAPSHOTS_DIR = _PROJECT_ROOT / cfg["paths"]["snapshots"]
_PROCESSED_DIR = _PROJECT_ROOT / cfg["paths"]["processed"]


# ---------------------------------------------------------------------------
# 내부 헬퍼
# ---------------------------------------------------------------------------

def _ensure_dir(path: Path) -> None:
    """디렉토리가 없으면 생성한다."""
    path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 공개 인터페이스
# ---------------------------------------------------------------------------

def save_raw(df: pd.DataFrame, category: str, year: int) -> Path:
    """
    raw 데이터를 Parquet으로 저장한다.

    Args:
        df:       저장할 DataFrame
        category: 데이터 종류 (예: "game_results", "pitcher_logs", "batter_logs")
        year:     시즌 연도

    Returns:
        저장된 파일의 절대 경로

    Raises:
        ValueError: df가 비어 있을 때
    """
    if df.empty:
        raise ValueError(f"저장할 데이터 없음: {category} {year}")

    _ensure_dir(_RAW_DIR)
    path = _RAW_DIR / f"{category}_{year}.parquet"
    df.to_parquet(path, engine="pyarrow", index=False)
    log.info(f"저장 완료 | {path.name} | {len(df):,}행 × {len(df.columns)}열")
    return path


def load_raw(category: str, year: int) -> pd.DataFrame:
    """
    raw Parquet 파일을 DataFrame으로 로드한다.

    Args:
        category: 데이터 종류 (예: "game_results")
        year:     시즌 연도

    Returns:
        로드된 DataFrame

    Raises:
        FileNotFoundError: 파일이 존재하지 않을 때
    """
    path = _RAW_DIR / f"{category}_{year}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"raw 파일 없음: {path}\n"
            f"  → pipeline/game_collector.py 를 먼저 실행하세요."
        )
    df = pd.read_parquet(path, engine="pyarrow")
    log.info(f"로드 완료 | {path.name} | {len(df):,}행 × {len(df.columns)}열")
    return df


def save_processed(df: pd.DataFrame, name: str) -> Path:
    """
    피처 엔지니어링 완료된 데이터셋을 저장한다.

    Args:
        df:   저장할 DataFrame
        name: 데이터셋 이름 (예: "features_f5", "features_ou")

    Returns:
        저장된 파일 경로
    """
    if df.empty:
        raise ValueError(f"저장할 데이터 없음: {name}")

    _ensure_dir(_PROCESSED_DIR)
    path = _PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(path, engine="pyarrow", index=False)
    log.info(f"저장 완료 | {path.name} | {len(df):,}행 × {len(df.columns)}열")
    return path


def load_processed(name: str) -> pd.DataFrame:
    """
    processed 데이터셋을 로드한다.

    Args:
        name: 데이터셋 이름 (예: "features_f5")

    Returns:
        로드된 DataFrame
    """
    path = _PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"processed 파일 없음: {path}\n"
            f"  → 피처 엔지니어링 파이프라인을 먼저 실행하세요."
        )
    df = pd.read_parquet(path, engine="pyarrow")
    log.info(f"로드 완료 | {path.name} | {len(df):,}행 × {len(df.columns)}열")
    return df


def raw_exists(category: str, year: int) -> bool:
    """raw 파일이 이미 존재하는지 확인한다 (중복 수집 방지용)."""
    return (_RAW_DIR / f"{category}_{year}.parquet").exists()


def list_raw(category: str) -> list[int]:
    """
    특정 카테고리의 수집된 연도 목록을 반환한다.

    Returns:
        수집 완료된 연도 리스트 (정렬됨). 예: [2022, 2023, 2024]
    """
    if not _RAW_DIR.exists():
        return []
    years = []
    for p in _RAW_DIR.glob(f"{category}_*.parquet"):
        try:
            year = int(p.stem.split("_")[-1])
            years.append(year)
        except ValueError:
            pass
    return sorted(years)
