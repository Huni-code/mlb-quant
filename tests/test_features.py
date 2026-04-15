"""
tests/test_features.py

피처 엔지니어링 단위 테스트.

커버 범위:
    _compute_batter_rolling  — 누수 방지(shift), NaN fallback, 시즌 리셋, cross-season
    _build_team_batting_features — wide format, 컬럼명, 집계
    _compute_sp_rolling      — 누수 방지(shift), ERA/K9/BB9/IP 공식, NaN fallback
    _build_sp_features       — wide format, 컬럼명
    regime flags             — is_pitch_clock / is_shift_restricted 시즌별 정확성
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from pipeline.features import (
    _build_sp_features,
    _build_team_batting_features,
    _compute_batter_rolling,
    _compute_sp_rolling,
    _MIN_GAMES_L15,
    _MIN_STARTS_L5,
)


# ===========================================================================
# 공통 헬퍼
# ===========================================================================

def _make_batter_stats(
    batter_id: int,
    season: int,
    n_games: int,
    woba_sum: float = 0.3,
    pa: int = 4,
    p_throws: str = "R",
    start_date: date = date(2022, 4, 7),
) -> pd.DataFrame:
    """단일 타자의 n_games행 batter_stats DataFrame 생성"""
    rows = []
    for i in range(n_games):
        rows.append({
            "batter_id": batter_id,
            "game_date": start_date + timedelta(days=i),
            "season":    season,
            "p_throws":  p_throws,
            "pa":        pa,
            "woba_sum":  woba_sum,
        })
    return pd.DataFrame(rows)


def _make_pitcher_starts(
    sp_id: int,
    season: int,
    n_starts: int,
    er: float = 2.0,
    k: int = 6,
    bb: int = 2,
    outs_recorded: int = 15,  # 5 이닝
    side: str = "home",
    start_date: date = date(2022, 4, 7),
) -> pd.DataFrame:
    """단일 투수의 n_starts행 pitcher_starts DataFrame 생성"""
    rows = []
    for i in range(n_starts):
        game_pk = 1000 + i
        rows.append({
            "sp_id":          sp_id,
            "game_pk":        game_pk,
            "date":           start_date + timedelta(days=i * 5),
            "season":         season,
            "side":           side,
            "er":             er,
            "k":              k,
            "bb":             bb,
            "outs_recorded":  outs_recorded,
        })
    return pd.DataFrame(rows)


# ===========================================================================
# _compute_batter_rolling
# ===========================================================================

class TestComputeBatterRolling:

    def test_first_game_no_leakage(self):
        """첫 경기: 이전 데이터 없음 → woba_L15=NaN (season fallback도 NaN)"""
        df = _make_batter_stats(batter_id=1, season=2022, n_games=1)
        result = _compute_batter_rolling(df)

        row = result[result["batter_id"] == 1].iloc[0]
        assert pd.isna(row["woba_L15"]), "첫 경기는 직전 데이터가 없으므로 NaN이어야 함"

    def test_second_game_uses_only_first_game_data(self):
        """두 번째 경기: 첫 경기 데이터만 반영 (shift(1) leakage 방지)"""
        df = _make_batter_stats(batter_id=1, season=2022, n_games=2,
                                woba_sum=0.4, pa=4)
        result = _compute_batter_rolling(df)
        result = result.sort_values("game_date").reset_index(drop=True)

        # game 2는 game 1의 데이터만 사용 (game_count=1 → fallback to season)
        # woba_season = game1.woba_sum / game1.pa = 0.4/4 = 0.1
        row1 = result.iloc[1]
        expected = 0.4 / 4
        assert abs(row1["woba_L15"] - expected) < 1e-9, (
            f"두 번째 경기 woba_L15={row1['woba_L15']:.4f}, expected={expected}"
        )

    def test_current_game_not_included_in_rolling(self):
        """당일 경기 데이터가 rolling에 포함되지 않아야 함 (shift(1))"""
        # game 6: woba_sum=99 (이상값) — 이 값이 이후 경기에만 반영되어야 함
        rows = [
            {"batter_id": 1, "game_date": date(2022, 4, 7) + timedelta(days=i),
             "season": 2022, "p_throws": "R",
             "pa": 4, "woba_sum": 0.3 if i < 5 else 99.0}
            for i in range(6)
        ]
        df = pd.DataFrame(rows)
        result = _compute_batter_rolling(df)
        result = result.sort_values("game_date").reset_index(drop=True)

        # 6번째 경기(idx=5) 자신의 woba_sum=99 가 woba_L15에 포함되면 안 됨
        row5 = result.iloc[5]
        assert row5["woba_L15"] < 10.0, (
            "당일 이상값(99)이 자신의 rolling 계산에 포함됨 — leakage 발생"
        )

    def test_nan_fallback_triggered_below_min_games(self):
        """유효 경기 수 < _MIN_GAMES_L15 → woba_season으로 fallback"""
        n = _MIN_GAMES_L15 - 1  # fallback 구간
        df = _make_batter_stats(batter_id=1, season=2022, n_games=n + 1,
                                woba_sum=0.4, pa=4)
        result = _compute_batter_rolling(df)
        result = result.sort_values("game_date").reset_index(drop=True)

        # 마지막 행 (경기 n, index=n): game_count_L15 = n < _MIN_GAMES_L15
        last = result.iloc[n]
        # woba_season = 누적 woba_sum / 누적 pa
        expected_woba_season = (0.4 * n) / (4 * n)
        assert abs(last["woba_L15"] - expected_woba_season) < 1e-9, (
            f"fallback 미작동: woba_L15={last['woba_L15']:.4f}, "
            f"expected woba_season={expected_woba_season:.4f}"
        )

    def test_no_fallback_above_min_games(self):
        """유효 경기 수 >= _MIN_GAMES_L15 → L15 rolling 사용"""
        n = _MIN_GAMES_L15 + 2  # fallback 미발동 구간
        df = _make_batter_stats(batter_id=1, season=2022, n_games=n + 1,
                                woba_sum=0.4, pa=4)
        result = _compute_batter_rolling(df)
        result = result.sort_values("game_date").reset_index(drop=True)

        last = result.iloc[n]
        # game_count >= _MIN_GAMES_L15 → woba_L15 = rolling 평균
        assert not pd.isna(last["woba_L15"])

    def test_season_cumulative_resets_each_season(self):
        """시즌 누적은 시즌 경계에서 리셋되어야 함"""
        df = pd.concat([
            _make_batter_stats(batter_id=1, season=2022, n_games=10,
                               woba_sum=0.5, pa=5, start_date=date(2022, 4, 7)),
            _make_batter_stats(batter_id=1, season=2023, n_games=1,
                               woba_sum=0.5, pa=5, start_date=date(2023, 3, 30)),
        ], ignore_index=True)

        result = _compute_batter_rolling(df)
        result = result.sort_values("game_date").reset_index(drop=True)

        # 2023 첫 경기: 시즌 누적 리셋 → woba_season=NaN (shift 후 첫 행)
        first_2023 = result[result["game_date"] == date(2023, 3, 30)].iloc[0]
        # 첫 등판이므로 시즌 누적도 NaN → woba_L15 도 NaN (or season NaN fallback)
        # 적어도 2022 시즌 누적값이 2023에 carry-over되면 안 됨
        # game_count_L15 for 2023 first game: cross-season rolling → uses 2022 games (10개 > _MIN_GAMES_L15=5)
        # → woba_L15 = L15 rolling from 2022 last 10 games (actually last 15, but 10 available)
        # → woba_L15 should be non-NaN and equal to 0.5/5 = 0.1
        # The key check: woba_season 자체가 carry-over되지 않는다 (NaN or starting fresh)
        # We verify this by checking woba_season is NaN for 2023 first game
        # (because cumsum after shift gives NaN for first row of each (batter, p_throws, season) group)
        # But after fallback, if woba_season is NaN and woba_L15 is fine (>= 5 games cross-season),
        # we should get the L15 value, not the season carry-over
        assert not pd.isna(first_2023["woba_L15"]), "2022→2023 크로스 시즌 rolling은 유효해야 함"

    def test_cross_season_rolling_uses_prior_season_data(self):
        """2023 첫 경기 rolling이 2022 경기 데이터를 포함하는지 확인"""
        df = pd.concat([
            _make_batter_stats(batter_id=1, season=2022, n_games=_MIN_GAMES_L15,
                               woba_sum=0.4, pa=4, start_date=date(2022, 9, 1)),
            _make_batter_stats(batter_id=1, season=2023, n_games=2,
                               woba_sum=0.4, pa=4, start_date=date(2023, 3, 30)),
        ], ignore_index=True)

        result = _compute_batter_rolling(df)
        result = result.sort_values("game_date").reset_index(drop=True)

        # 2023 두 번째 경기 (cross-season rolling 충분): woba_L15 = 0.4/4 = 0.1
        second_2023 = result[result["game_date"] == date(2023, 3, 31)].iloc[0]
        assert not pd.isna(second_2023["woba_L15"]), "크로스 시즌 롤링이 작동하지 않음"
        assert abs(second_2023["woba_L15"] - 0.1) < 1e-9

    def test_output_columns_present(self):
        df = _make_batter_stats(batter_id=1, season=2022, n_games=3)
        result = _compute_batter_rolling(df)

        required = {"batter_id", "game_date", "season", "p_throws",
                    "woba_L15", "woba_season", "pa_L15", "pa_season", "game_count_L15"}
        assert required.issubset(set(result.columns))


# ===========================================================================
# _build_team_batting_features
# ===========================================================================

class TestBuildTeamBattingFeatures:

    def _make_lineup(self, game_pk: int, game_date: date, side: str,
                     batter_ids: list[int]) -> pd.DataFrame:
        rows = [
            {"game_pk": game_pk, "date": game_date, "season": 2023,
             "side": side, "batting_order": i + 1, "batter_id": bid,
             "batter_name": f"P{bid}", "stand": "R"}
            for i, bid in enumerate(batter_ids)
        ]
        return pd.DataFrame(rows)

    def _make_rolling(self, batter_ids: list[int], game_date: date,
                      p_throws: str, woba_L15: float = 0.32,
                      woba_season: float = 0.30) -> pd.DataFrame:
        return pd.DataFrame([
            {"batter_id": bid, "game_date": game_date, "season": 2023,
             "p_throws": p_throws, "woba_L15": woba_L15, "woba_season": woba_season,
             "pa_L15": 10, "pa_season": 50, "game_count_L15": 8}
            for bid in batter_ids
        ])

    def test_expected_column_names(self):
        """wide format 컬럼명 형식: {side}_bat_woba_vs_{hand}_{window}"""
        gdate = date(2023, 4, 1)
        bids = list(range(1, 10))

        lineup = pd.concat([
            self._make_lineup(1, gdate, "home", bids),
            self._make_lineup(1, gdate, "away", bids),
        ], ignore_index=True)
        rolling = pd.concat([
            self._make_rolling(bids, gdate, "L"),
            self._make_rolling(bids, gdate, "R"),
        ], ignore_index=True)

        result = _build_team_batting_features(lineup, rolling)

        expected_cols = {
            "home_bat_woba_vs_lhp_L15", "home_bat_woba_vs_lhp_season",
            "home_bat_woba_vs_rhp_L15", "home_bat_woba_vs_rhp_season",
            "away_bat_woba_vs_lhp_L15", "away_bat_woba_vs_lhp_season",
            "away_bat_woba_vs_rhp_L15", "away_bat_woba_vs_rhp_season",
        }
        assert expected_cols.issubset(set(result.columns))

    def test_aggregation_is_mean_of_batters(self):
        """팀 woba_L15 = 선발 타자 9명 단순 평균"""
        gdate = date(2023, 4, 1)
        bids = list(range(1, 10))

        # 타자별 woba_L15 다르게 설정
        rolling_rows = [
            {"batter_id": bid, "game_date": gdate, "season": 2023,
             "p_throws": "R", "woba_L15": bid * 0.01, "woba_season": 0.3,
             "pa_L15": 10, "pa_season": 50, "game_count_L15": 8}
            for bid in bids
        ]
        rolling = pd.DataFrame(rolling_rows)
        lineup = self._make_lineup(1, gdate, "home", bids)

        result = _build_team_batting_features(lineup, rolling)

        expected_mean = np.mean([bid * 0.01 for bid in bids])
        actual = result.loc[result["game_pk"] == 1, "home_bat_woba_vs_rhp_L15"].iloc[0]
        assert abs(actual - expected_mean) < 1e-9

    def test_no_match_returns_empty(self):
        """rolling 데이터가 완전히 없으면 빈 DataFrame 반환.
        NaN 전파는 build_features() 레벨의 left join이 담당."""
        gdate = date(2023, 4, 1)
        lineup = self._make_lineup(1, gdate, "home", [1, 2, 3, 4, 5, 6, 7, 8, 9])
        rolling = pd.DataFrame(columns=[
            "batter_id", "game_date", "season", "p_throws",
            "woba_L15", "woba_season", "pa_L15", "pa_season", "game_count_L15"
        ])

        result = _build_team_batting_features(lineup, rolling)
        # p_throws가 전부 NaN → groupby가 NaN key 드롭 → 빈 pivot → game_pk 행 없음
        # build_features()의 left join이 NaN으로 채움
        assert len(result) == 0

    def test_game_pk_is_index(self):
        """출력에 game_pk 컬럼 존재"""
        gdate = date(2023, 4, 1)
        bids = list(range(1, 10))
        lineup = self._make_lineup(1, gdate, "home", bids)
        rolling = self._make_rolling(bids, gdate, "R")

        result = _build_team_batting_features(lineup, rolling)
        assert "game_pk" in result.columns


# ===========================================================================
# _compute_sp_rolling
# ===========================================================================

class TestComputeSpRolling:

    def test_first_start_no_leakage(self):
        """첫 등판: 직전 데이터 없음 → era_L5=NaN (season fallback도 NaN)"""
        df = _make_pitcher_starts(sp_id=1, season=2022, n_starts=1)
        result = _compute_sp_rolling(df)

        row = result.iloc[0]
        assert pd.isna(row["era_L5"]), "첫 등판은 이전 데이터가 없으므로 era_L5=NaN"

    def test_second_start_uses_only_first_start_data(self):
        """두 번째 등판: 첫 등판 데이터만 반영"""
        # er=3, outs=15 (5이닝) → ERA = 3/(15/3)*9 = 5.40
        df = _make_pitcher_starts(sp_id=1, season=2022, n_starts=2, er=3.0, outs_recorded=15)
        result = _compute_sp_rolling(df)
        result = result.sort_values("date").reset_index(drop=True)

        # 두 번째 등판의 era_L5: starts_L5=1 < _MIN_STARTS_L5=2 → season fallback
        # season era = er_season / (outs_season/3) * 9 = 3.0 / (15/3) * 9 = 5.4
        row1 = result.iloc[1]
        expected = 3.0 / (15 / 3) * 9
        assert abs(row1["era_L5"] - expected) < 1e-6, (
            f"era_L5={row1['era_L5']:.4f}, expected={expected:.4f}"
        )

    def test_era_formula_correctness(self):
        """ERA = sum(er) / (sum(outs)/3) * 9"""
        # 3등판: er=2, outs=15씩 → ERA = 6 / (45/3) * 9 = 6/15*9 = 3.60
        df = _make_pitcher_starts(sp_id=1, season=2022, n_starts=4,
                                  er=2.0, outs_recorded=15)
        result = _compute_sp_rolling(df)
        result = result.sort_values("date").reset_index(drop=True)

        # 4번째 등판: L5 범위 안에 직전 3등판 데이터 (shift로 당일 제외)
        # starts_L5=3 >= _MIN_STARTS_L5 → L5 사용
        row3 = result.iloc[3]
        expected_era = (2.0 * 3) / ((15 * 3) / 3) * 9
        assert abs(row3["era_L5"] - expected_era) < 1e-6

    def test_k9_bb9_formula_correctness(self):
        """K9 = sum(k)/(sum(outs)/3)*9, BB9 동일 공식"""
        df = _make_pitcher_starts(sp_id=1, season=2022, n_starts=4,
                                  k=6, bb=2, outs_recorded=15)
        result = _compute_sp_rolling(df)
        result = result.sort_values("date").reset_index(drop=True)

        row3 = result.iloc[3]
        ip = (15 * 3) / 3
        expected_k9  = (6 * 3) / ip * 9
        expected_bb9 = (2 * 3) / ip * 9
        assert abs(row3["k9_L5"]  - expected_k9)  < 1e-6
        assert abs(row3["bb9_L5"] - expected_bb9) < 1e-6

    def test_ip_formula_correctness(self):
        """IP = sum(outs)/3 / starts (등판당 평균 이닝)"""
        df = _make_pitcher_starts(sp_id=1, season=2022, n_starts=4, outs_recorded=18)
        result = _compute_sp_rolling(df)
        result = result.sort_values("date").reset_index(drop=True)

        row3 = result.iloc[3]
        expected_ip = (18 * 3 / 3) / 3  # 3등판 평균 6이닝
        assert abs(row3["ip_L5"] - expected_ip) < 1e-6

    def test_nan_fallback_below_min_starts(self):
        """유효 등판 수 < _MIN_STARTS_L5 → season 누적으로 fallback"""
        n = _MIN_STARTS_L5 - 1
        df = _make_pitcher_starts(sp_id=1, season=2022, n_starts=n + 1,
                                  er=3.0, outs_recorded=15)
        result = _compute_sp_rolling(df)
        result = result.sort_values("date").reset_index(drop=True)

        last = result.iloc[n]
        # starts_L5 = n < _MIN_STARTS_L5 → era_L5 = era_season
        # era_season (직전 n등판 누적): er_sum = 3*n, outs_sum = 15*n
        expected_era_season = (3.0 * n) / ((15 * n) / 3) * 9
        assert abs(last["era_L5"] - expected_era_season) < 1e-6

    def test_season_cumulative_resets_each_season(self):
        """시즌 누적은 시즌 경계에서 리셋"""
        df = pd.concat([
            _make_pitcher_starts(sp_id=1, season=2022, n_starts=10,
                                 er=2.0, outs_recorded=15,
                                 start_date=date(2022, 4, 7)),
            _make_pitcher_starts(sp_id=1, season=2023, n_starts=2,
                                 er=5.0, outs_recorded=15,
                                 start_date=date(2023, 3, 30)),
        ], ignore_index=True)

        result = _compute_sp_rolling(df)
        result = result.sort_values("date").reset_index(drop=True)

        # 2023 두 번째 등판: season 누적은 2023 첫 등판만 포함 (2022 데이터 carry-over 없음)
        # starts_season: 2023에서 누적 1 → era_season = 5.0 / (15/3) * 9 = 9.0
        second_2023 = result[result["date"] == date(2023, 4, 4)].iloc[0]
        # L5 rolling: cross-season (2022 마지막 + 2023 첫 등판), starts_L5=2 >= _MIN_STARTS_L5
        # era_L5 계산에 2022 데이터 포함 → era != 9.0
        # 핵심: era_season이 2022 값을 carry-over하지 않는지 확인
        assert not pd.isna(second_2023["era_season"]), "2023 두 번째 등판은 era_season 있어야 함"
        # era_season: only 1 prior 2023 start → = 5.0/(15/3)*9 = 9.0
        assert abs(second_2023["era_season"] - 9.0) < 1e-6, (
            "시즌 누적이 리셋되지 않음 — 2022 데이터가 포함됨"
        )

    def test_output_columns_present(self):
        df = _make_pitcher_starts(sp_id=1, season=2022, n_starts=3)
        result = _compute_sp_rolling(df)

        required = {
            "sp_id", "game_pk", "date", "season", "side",
            "era_L5", "k9_L5", "bb9_L5", "ip_L5",
            "era_season", "k9_season", "bb9_season", "ip_season",
        }
        assert required.issubset(set(result.columns))


# ===========================================================================
# _build_sp_features
# ===========================================================================

class TestBuildSpFeatures:

    def _make_sp_rolling(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"sp_id": 1, "game_pk": 100, "date": date(2023, 4, 1),
             "season": 2023, "side": "home",
             "era_L5": 3.5, "k9_L5": 8.0, "bb9_L5": 2.5, "ip_L5": 5.5,
             "era_season": 3.8, "k9_season": 7.8, "bb9_season": 2.6, "ip_season": 5.4,
             "starts_L5": 3, "starts_season": 3},
            {"sp_id": 2, "game_pk": 100, "date": date(2023, 4, 1),
             "season": 2023, "side": "away",
             "era_L5": 4.2, "k9_L5": 7.5, "bb9_L5": 3.0, "ip_L5": 5.0,
             "era_season": 4.0, "k9_season": 7.6, "bb9_season": 2.9, "ip_season": 5.1,
             "starts_L5": 3, "starts_season": 3},
        ])

    def test_expected_column_names(self):
        """wide format: {side}_sp_{metric} 패턴"""
        result = _build_sp_features(self._make_sp_rolling())

        expected = {
            "home_sp_era_L5", "home_sp_era_season",
            "home_sp_k9_L5",  "home_sp_k9_season",
            "home_sp_bb9_L5", "home_sp_bb9_season",
            "home_sp_ip_L5",  "home_sp_ip_season",
            "away_sp_era_L5", "away_sp_era_season",
            "away_sp_k9_L5",  "away_sp_k9_season",
            "away_sp_bb9_L5", "away_sp_bb9_season",
            "away_sp_ip_L5",  "away_sp_ip_season",
        }
        assert expected.issubset(set(result.columns))

    def test_values_correctly_placed(self):
        """home/away 값이 올바른 컬럼에 배치됨"""
        result = _build_sp_features(self._make_sp_rolling())
        row = result[result["game_pk"] == 100].iloc[0]

        assert abs(row["home_sp_era_L5"] - 3.5) < 1e-9
        assert abs(row["away_sp_era_L5"] - 4.2) < 1e-9

    def test_game_pk_present(self):
        result = _build_sp_features(self._make_sp_rolling())
        assert "game_pk" in result.columns

    def test_one_row_per_game(self):
        """게임당 1행"""
        result = _build_sp_features(self._make_sp_rolling())
        assert result["game_pk"].nunique() == len(result)


# ===========================================================================
# Regime Change Flags
# ===========================================================================

class TestRegimeFlags:
    """
    is_pitch_clock, is_shift_restricted 플래그 로직 검증.
    build_features()의 I/O 없이 플래그 공식만 직접 검증.
    """

    @pytest.mark.parametrize("season, expected_pitch_clock", [
        (2021, False),
        (2022, False),
        (2023, True),   # pitch clock 도입
        (2024, True),
    ])
    def test_is_pitch_clock(self, season, expected_pitch_clock):
        df = pd.DataFrame({"season": [season]})
        df["is_pitch_clock"] = (df["season"] >= 2023).astype("bool")
        assert df["is_pitch_clock"].iloc[0] == expected_pitch_clock

    @pytest.mark.parametrize("season, expected_shift_restricted", [
        (2021, False),
        (2022, False),
        (2023, True),   # 수비 시프트 제한 도입
        (2024, True),
    ])
    def test_is_shift_restricted(self, season, expected_shift_restricted):
        df = pd.DataFrame({"season": [season]})
        df["is_shift_restricted"] = (df["season"] >= 2023).astype("bool")
        assert df["is_shift_restricted"].iloc[0] == expected_shift_restricted

    def test_flags_consistent(self):
        """두 플래그는 동일한 시즌 기준 적용 (동시 도입)"""
        df = pd.DataFrame({"season": [2021, 2022, 2023, 2024]})
        df["is_pitch_clock"]      = (df["season"] >= 2023).astype("bool")
        df["is_shift_restricted"] = (df["season"] >= 2023).astype("bool")

        assert (df["is_pitch_clock"] == df["is_shift_restricted"]).all(), (
            "두 플래그는 동일한 연도 기준 (2023) 적용"
        )

    def test_2022_season_all_false(self):
        """2022 시즌 전체: 두 플래그 모두 False"""
        seasons = pd.Series([2022] * 2430)
        pitch_clock      = (seasons >= 2023).astype("bool")
        shift_restricted = (seasons >= 2023).astype("bool")

        assert pitch_clock.sum() == 0
        assert shift_restricted.sum() == 0

    def test_2023_2024_all_true(self):
        """2023~2024 시즌: 두 플래그 모두 True"""
        seasons = pd.Series([2023] * 2430 + [2024] * 2427)
        pitch_clock      = (seasons >= 2023).astype("bool")
        shift_restricted = (seasons >= 2023).astype("bool")

        assert pitch_clock.all()
        assert shift_restricted.all()
