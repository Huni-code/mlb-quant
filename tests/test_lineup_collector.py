"""
tests/test_lineup_collector.py

_parse_batters() 단위 테스트.

핵심 검증:
    - battingOrder % 100 == 0 AND 100~900 → 선발 타자만 통과
    - 801 같은 교체 선수(non-multiple) → 제외  ← 실제 버그 원인
    - None / 0 / 1000+ → 제외
    - batting_order = battingOrder // 100 로 정규화
"""

from datetime import date

import pytest

from pipeline.lineup_collector import _parse_batters


# ---------------------------------------------------------------------------
# 헬퍼
# ---------------------------------------------------------------------------

def _players(bids_and_orders: list[tuple[int, object]]) -> dict:
    """[(batter_id, battingOrder), ...] → players dict"""
    return {f"ID{pid}": {"battingOrder": order} for pid, order in bids_and_orders}


def _call(batter_id: int, batting_order_raw: object) -> list[dict]:
    """선수 1명짜리 호출 헬퍼"""
    return _parse_batters(
        players=_players([(batter_id, batting_order_raw)]),
        batters_list=[batter_id],
        side="home",
        game_pk=1,
        game_id="test_game",
        game_date=date(2023, 4, 1),
        season=2023,
    )


# ---------------------------------------------------------------------------
# 선발 타자 통과
# ---------------------------------------------------------------------------

class TestValidStarters:

    @pytest.mark.parametrize("raw_order, expected_order", [
        (100, 1),
        (200, 2),
        (300, 3),
        (400, 4),
        (500, 5),
        (600, 6),
        (700, 7),
        (800, 8),
        (900, 9),
    ])
    def test_all_nine_batting_slots(self, raw_order, expected_order):
        """100, 200, ..., 900 → batting_order 1~9"""
        result = _call(1, raw_order)
        assert len(result) == 1
        assert result[0]["batting_order"] == expected_order

    def test_metadata_stored_correctly(self):
        """game_pk, side, date, season 등 메타데이터 정확히 저장"""
        result = _parse_batters(
            players=_players([(42, 300)]),
            batters_list=[42],
            side="away",
            game_pk=777,
            game_id="20230401_NYY_BOS_1",
            game_date=date(2023, 4, 1),
            season=2023,
        )
        assert len(result) == 1
        r = result[0]
        assert r["game_pk"] == 777
        assert r["side"] == "away"
        assert r["batter_id"] == 42
        assert r["batting_order"] == 3
        assert r["date"] == date(2023, 4, 1)
        assert r["season"] == 2023


# ---------------------------------------------------------------------------
# 교체 선수 / 범위 외 제외
# ---------------------------------------------------------------------------

class TestSubstitutesExcluded:

    @pytest.mark.parametrize("batting_order_raw", [
        801,    # 대표 교체 케이스 — 실제 버그 원인
        901,    # 동일 패턴
        101,    # non-multiple
        150,
        250,
        999,
        1000,   # 범위 초과
        1100,
        0,
        None,   # 수비 전용 / 주루 교체
    ])
    def test_non_starters_excluded(self, batting_order_raw):
        result = _call(1, batting_order_raw)
        assert result == [], f"battingOrder={batting_order_raw!r}은 제외되어야 함"


# ---------------------------------------------------------------------------
# 혼합 라인업
# ---------------------------------------------------------------------------

class TestMixedLineup:

    def test_9_starters_plus_2_substitutes(self):
        """선발 9명 + 교체 2명 혼합 → 정확히 9명만 추출"""
        bids_and_orders = [(i, i * 100) for i in range(1, 10)]   # 선발: 100..900
        bids_and_orders += [(10, 801), (11, 901)]                 # 교체: non-multiple

        result = _parse_batters(
            players=_players(bids_and_orders),
            batters_list=[pid for pid, _ in bids_and_orders],
            side="home",
            game_pk=1,
            game_id="test",
            game_date=date(2023, 4, 1),
            season=2023,
        )

        assert len(result) == 9
        orders = sorted(r["batting_order"] for r in result)
        assert orders == list(range(1, 10))

    def test_player_missing_from_players_dict_skipped(self):
        """batters_list에 있지만 players dict에 없는 ID → 건너뜀"""
        result = _parse_batters(
            players={},
            batters_list=[999],
            side="home",
            game_pk=1,
            game_id="test",
            game_date=date(2023, 4, 1),
            season=2023,
        )
        assert result == []

    def test_empty_batters_list(self):
        result = _parse_batters(
            players=_players([(1, 100)]),
            batters_list=[],
            side="home",
            game_pk=1,
            game_id="test",
            game_date=date(2023, 4, 1),
            season=2023,
        )
        assert result == []
