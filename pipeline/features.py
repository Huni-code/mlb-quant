"""
Phase 3: 피처 엔지니어링 (Leakage-free)

설계 원칙:
    - 모든 피처는 경기 당일 데이터 사용 금지 (shift(1) — 당일 경기 제외)
    - L15: 최근 15경기 기준 (날짜 아닌 경기 수 기준, 시즌 경계 무관 cross-season rolling)
    - 시즌 누적: 해당 시즌 내 직전 경기까지 누적 (시즌 초 안정성용)
    - NaN fallback: L15 유효 경기 수 < 5 → 시즌 누적값으로 대체
      (B안 전년도 대체, C안 NaN 그대로는 MVP 이후 고려)

조인 구조 (경기당 1행 wide format):
    game_results (기준)
        ↓ game_pk
    pitcher_starts  → home/away SP 컬럼으로 pivot
        ↓
    lineup × batter_rolling → 팀 레벨 집계 (선발 9명 단순 평균)

출력: data/processed/features_{year}.parquet
    - game_pk 기준 1행
    - 3-2 타선 피처: home/away × vs LHP/RHP × L15/시즌 wOBA (8개)
    - 3-3 투수 피처: 추후 추가
    - 3-4 ~ 3-7 피처: 추후 추가
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import load_config
from config.logger import get_logger
from pipeline.storage import load_raw, save_processed

log = get_logger(__name__)
cfg = load_config()

_L             = 15   # rolling window 크기 (경기 수 기준)
_MIN_GAMES_L15 = 5    # L15 유효 최소 경기 수 — 미달 시 시즌 누적으로 fallback


# ===========================================================================
# 3-2. Handedness Split 피처 (타선 vs LHP / vs RHP)
# ===========================================================================

def _compute_batter_rolling(df: pd.DataFrame, L: int = _L) -> pd.DataFrame:
    """
    batter_stats에서 각 타자의 경기별 rolling wOBA (vs LHP / vs RHP) 계산.

    Leakage 방지: shift(1) → 당일 경기 결과 미포함.

    L15 rolling:
        - 직전 L경기 woba_sum / pa 합계
        - 시즌 경계 무관 (예: 2022 마지막 경기 → 2023 첫 경기에 반영)

    시즌 누적:
        - 해당 시즌 직전 경기까지 누적 woba_sum / pa
        - L15 경기 수 < _MIN_GAMES_L15 일 때 fallback 용도

    Args:
        df: 전체 시즌 batter_stats 병합 DataFrame (multi-season 권장)
        L:  rolling window 경기 수 (기본 15)

    Returns:
        (batter_id, game_date, p_throws) 기준 피처 DataFrame.
        lineup 조인 키: (batter_id, game_date).
    """
    df = (
        df
        .sort_values(['batter_id', 'p_throws', 'game_date'])
        .reset_index(drop=True)
    )

    # L15 rolling — 시즌 경계 무관
    def _apply_rolling(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.copy()
        ws = grp['woba_sum'].shift(1)   # 당일 제외
        ps = grp['pa'].shift(1)
        grp['woba_sum_L15']   = ws.rolling(L, min_periods=1).sum()
        grp['pa_L15']         = ps.rolling(L, min_periods=1).sum()
        grp['game_count_L15'] = ps.rolling(L, min_periods=1).count()
        return grp

    df = df.groupby(['batter_id', 'p_throws'], group_keys=False).apply(_apply_rolling)

    # 시즌 누적 — 시즌별 리셋
    def _apply_season(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.copy()
        ws = grp['woba_sum'].shift(1)
        ps = grp['pa'].shift(1)
        grp['woba_sum_season'] = ws.cumsum()
        grp['pa_season']       = ps.cumsum()
        return grp

    df = (
        df
        .sort_values(['batter_id', 'p_throws', 'season', 'game_date'])
        .groupby(['batter_id', 'p_throws', 'season'], group_keys=False)
        .apply(_apply_season)
    )

    # wOBA 비율 (분모 0 방지)
    df['woba_L15']    = df['woba_sum_L15']   / df['pa_L15'].replace(0, np.nan)
    df['woba_season'] = df['woba_sum_season'] / df['pa_season'].replace(0, np.nan)

    # NaN fallback: L15 유효 경기 수 부족 → 시즌 누적으로 대체
    # np.where로 처리 — nullable Float64 vs float64 dtype 충돌 방지
    insufficient = df['game_count_L15'] < _MIN_GAMES_L15
    df['woba_L15'] = np.where(insufficient, df['woba_season'], df['woba_L15'])

    return df[[
        'batter_id', 'game_date', 'season', 'p_throws',
        'woba_L15', 'woba_season',
        'pa_L15', 'pa_season', 'game_count_L15',
    ]]


def _build_team_batting_features(
    lineup: pd.DataFrame,
    batter_rolling: pd.DataFrame,
) -> pd.DataFrame:
    """
    lineup × batter_rolling → game_pk 기준 팀 타선 피처 (wide format).

    각 경기 선발 타자 9명의 rolling wOBA를 팀 단순 평균으로 집계.
    vs LHP / vs RHP 별도 집계 — 상대 SP hand에 맞는 값을 모델이 선택.

    출력 컬럼 예시 (8개):
        home_bat_woba_vs_lhp_L15    away_bat_woba_vs_lhp_L15
        home_bat_woba_vs_lhp_season away_bat_woba_vs_lhp_season
        home_bat_woba_vs_rhp_L15    away_bat_woba_vs_rhp_L15
        home_bat_woba_vs_rhp_season away_bat_woba_vs_rhp_season

    Args:
        lineup:         data/raw/lineup_{year}.parquet
        batter_rolling: _compute_batter_rolling() 결과

    Returns:
        game_pk 기준 wide DataFrame
    """
    lineup         = lineup.copy()
    batter_rolling = batter_rolling.copy()

    # 날짜 타입 통일 (parquet date → datetime)
    lineup['date']                 = pd.to_datetime(lineup['date'])
    batter_rolling['game_date']    = pd.to_datetime(batter_rolling['game_date'])

    # 각 선발 타자의 당일 rolling 값 조인
    merged = lineup.merge(
        batter_rolling[['batter_id', 'game_date', 'p_throws', 'woba_L15', 'woba_season']],
        left_on=['batter_id', 'date'],
        right_on=['batter_id', 'game_date'],
        how='left',
    )

    # (game_pk, side, p_throws) → 팀 평균 wOBA
    agg = (
        merged
        .groupby(['game_pk', 'side', 'p_throws'])
        .agg(
            woba_L15=('woba_L15',    'mean'),
            woba_season=('woba_season', 'mean'),
        )
        .reset_index()
    )

    # p_throws → 컬럼 접두어
    hand_map = {'L': 'lhp', 'R': 'rhp', 'S': 'shp'}
    agg['hand']   = agg['p_throws'].map(hand_map).fillna('other')
    agg['prefix'] = agg['side'] + '_bat_woba_vs_' + agg['hand']

    # wide pivot
    wide_L15 = (
        agg
        .pivot_table(index='game_pk', columns='prefix', values='woba_L15', aggfunc='first')
        .add_suffix('_L15')
    )
    wide_season = (
        agg
        .pivot_table(index='game_pk', columns='prefix', values='woba_season', aggfunc='first')
        .add_suffix('_season')
    )

    result = wide_L15.join(wide_season).reset_index()
    result.columns.name = None

    # S 투수(switch-hand)나 미확인 컬럼 제거 — 극히 드문 케이스
    drop_cols = [c for c in result.columns if '_shp_' in c or '_other_' in c]
    if drop_cols:
        log.warning(f"비표준 p_throws 컬럼 제거: {drop_cols}")
        result = result.drop(columns=drop_cols)

    return result


def build_batting_features(
    years: list[int],
    target_year: int,
) -> pd.DataFrame:
    """
    타선 Handedness Split 피처를 계산하여 반환 (3-2).

    rolling 계산: years 전 시즌 통합으로 (cross-season L15 허용)
    출력:         target_year 경기만 필터

    Args:
        years:       rolling 계산에 포함할 시즌 리스트 (예: [2022, 2023, 2024])
        target_year: 피처를 출력할 시즌

    Returns:
        game_pk 기준 타선 피처 DataFrame

    Raises:
        RuntimeError: 필요한 raw 파일 없을 때
    """
    log.info(f"타선 피처 계산 시작: target={target_year}, rolling 범위={years}")

    batter_stats = pd.concat(
        [load_raw('batter_stats', y) for y in years], ignore_index=True
    )
    lineup_all = pd.concat(
        [load_raw('lineup', y) for y in years], ignore_index=True
    )

    log.info(f"batter_stats 로드: {len(batter_stats):,}행 | lineup 로드: {len(lineup_all):,}행")

    batter_rolling = _compute_batter_rolling(batter_stats)

    lineup = lineup_all[lineup_all['season'] == target_year].copy()
    features = _build_team_batting_features(lineup, batter_rolling)

    n_games = features['game_pk'].nunique()
    n_feats  = len(features.columns) - 1  # game_pk 제외
    log.info(f"{target_year}시즌 타선 피처 완료: {n_games}경기 × {n_feats}피처")

    return features


# ===========================================================================
# 3-3. 선발 투수 피처 (ERA, K9, BB9, IP rolling)
# ===========================================================================

_L_SP          = 5   # SP rolling window (등판 수 기준)
_MIN_STARTS_L5 = 2   # L5 유효 최소 등판 수 — 미달 시 시즌 누적으로 fallback


def _compute_sp_rolling(df: pd.DataFrame, L: int = _L_SP) -> pd.DataFrame:
    """
    pitcher_starts에서 각 투수의 등판별 rolling 성적 계산.

    Leakage 방지: shift(1) → 당일 등판 결과 미포함.
    L5: 직전 L등판 기준 (시즌 경계 무관 cross-season rolling)
    시즌 누적: 해당 시즌 직전 등판까지 누적

    계산식:
        ERA  = sum(er) / (sum(outs) / 3) * 9
        K9   = sum(k)  / (sum(outs) / 3) * 9
        BB9  = sum(bb) / (sum(outs) / 3) * 9
        IP   = sum(outs) / 3 / starts  (등판당 평균 이닝)

    NaN fallback: L5 유효 등판 수 < _MIN_STARTS_L5 → 시즌 누적으로 대체

    Args:
        df: 전체 pitcher_starts 병합 DataFrame (multi-season)
        L:  rolling window 등판 수 (기본 5)

    Returns:
        (sp_id, game_pk, side) 기준 피처 DataFrame.
        game_results와 game_pk + side로 조인.
    """
    df = df.sort_values(['sp_id', 'date']).reset_index(drop=True)

    # L5 rolling — 시즌 경계 무관
    def _apply_rolling(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.copy()
        er_s   = grp['er'].shift(1)
        k_s    = grp['k'].shift(1)
        bb_s   = grp['bb'].shift(1)
        outs_s = grp['outs_recorded'].shift(1)
        grp['er_L5']     = er_s.rolling(L, min_periods=1).sum()
        grp['k_L5']      = k_s.rolling(L, min_periods=1).sum()
        grp['bb_L5']     = bb_s.rolling(L, min_periods=1).sum()
        grp['outs_L5']   = outs_s.rolling(L, min_periods=1).sum()
        grp['starts_L5'] = outs_s.rolling(L, min_periods=1).count()
        return grp

    df = df.groupby('sp_id', group_keys=False).apply(_apply_rolling)

    # 시즌 누적 — 시즌별 리셋
    def _apply_season(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.copy()
        er_s   = grp['er'].shift(1)
        k_s    = grp['k'].shift(1)
        bb_s   = grp['bb'].shift(1)
        outs_s = grp['outs_recorded'].shift(1)
        grp['er_season']     = er_s.cumsum()
        grp['k_season']      = k_s.cumsum()
        grp['bb_season']     = bb_s.cumsum()
        grp['outs_season']   = outs_s.cumsum()
        # 유효 등판 수 (outs_recorded가 있는 행만 카운트)
        grp['starts_season'] = outs_s.notna().astype(int).cumsum()
        return grp

    df = (
        df
        .sort_values(['sp_id', 'season', 'date'])
        .groupby(['sp_id', 'season'], group_keys=False)
        .apply(_apply_season)
    )

    # 비율 계산 (분모 0 → NaN)
    ip_L5     = df['outs_L5']     / 3
    ip_season = df['outs_season'] / 3

    df['era_L5']      = df['er_L5']  / ip_L5.replace(0, np.nan) * 9
    df['k9_L5']       = df['k_L5']   / ip_L5.replace(0, np.nan) * 9
    df['bb9_L5']      = df['bb_L5']  / ip_L5.replace(0, np.nan) * 9
    df['ip_L5']       = ip_L5        / df['starts_L5'].replace(0, np.nan)

    df['era_season']  = df['er_season']  / ip_season.replace(0, np.nan) * 9
    df['k9_season']   = df['k_season']   / ip_season.replace(0, np.nan) * 9
    df['bb9_season']  = df['bb_season']  / ip_season.replace(0, np.nan) * 9
    df['ip_season']   = ip_season        / df['starts_season'].replace(0, np.nan)

    # NaN fallback: L5 유효 등판 수 부족 → 시즌 누적으로 대체
    insufficient = df['starts_L5'] < _MIN_STARTS_L5
    for metric in ['era', 'k9', 'bb9', 'ip']:
        df[f'{metric}_L5'] = np.where(
            insufficient, df[f'{metric}_season'], df[f'{metric}_L5']
        )

    return df[[
        'sp_id', 'game_pk', 'date', 'season', 'side',
        'era_L5', 'k9_L5', 'bb9_L5', 'ip_L5',
        'era_season', 'k9_season', 'bb9_season', 'ip_season',
        'starts_L5', 'starts_season',
    ]]


def _build_sp_features(sp_rolling: pd.DataFrame) -> pd.DataFrame:
    """
    sp_rolling → game_pk 기준 wide format.
    side 'home'/'away' → home_sp_* / away_sp_* 컬럼.

    출력 컬럼 (16개):
        home_sp_era_L5, home_sp_era_season
        home_sp_k9_L5,  home_sp_k9_season
        home_sp_bb9_L5, home_sp_bb9_season
        home_sp_ip_L5,  home_sp_ip_season
        (away_sp_* 동일)
    """
    metrics = ['era_L5', 'k9_L5', 'bb9_L5', 'ip_L5',
               'era_season', 'k9_season', 'bb9_season', 'ip_season']

    wide = sp_rolling.pivot_table(
        index='game_pk',
        columns='side',
        values=metrics,
        aggfunc='first',
    )

    # 컬럼명: (metric, side) → {side}_sp_{metric}
    wide.columns = [f'{side}_sp_{metric}' for metric, side in wide.columns]
    wide = wide.reset_index()
    wide.columns.name = None

    return wide


def build_sp_features(
    years: list[int],
    target_year: int,
) -> pd.DataFrame:
    """
    선발 투수 rolling 피처를 계산하여 반환 (3-3).

    rolling 계산: years 전 시즌 통합 (cross-season L5 허용)
    출력:         target_year 경기만 필터

    Args:
        years:       rolling 계산에 포함할 시즌 리스트
        target_year: 피처를 출력할 시즌

    Returns:
        game_pk 기준 SP 피처 DataFrame
    """
    log.info(f"SP 피처 계산 시작: target={target_year}, rolling 범위={years}")

    pitcher_starts = pd.concat(
        [load_raw('pitcher_starts', y) for y in years], ignore_index=True
    )

    log.info(f"pitcher_starts 로드: {len(pitcher_starts):,}행")

    sp_rolling = _compute_sp_rolling(pitcher_starts)

    # target_year 경기만 필터
    sp_target = sp_rolling[sp_rolling['season'] == target_year]
    features  = _build_sp_features(sp_target)

    n_games = features['game_pk'].nunique()
    n_feats = len(features.columns) - 1
    log.info(f"{target_year}시즌 SP 피처 완료: {n_games}경기 × {n_feats}피처")

    return features


# ===========================================================================
# 전체 피처 빌더
# ===========================================================================

def build_features(
    target_year: int,
    years: list[int] | None = None,
    save: bool = True,
    target_date_filter: str | None = None,
    supplement_games: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    전체 피처 빌더: game_results를 기준으로 모든 피처를 병합하여 반환.

    현재 구현:
        - 3-2: 타선 Handedness Split (wOBA vs L/R, L15 + 시즌)
        - 3-3: 선발 투수 rolling 성적 (ERA/K9/BB9/IP, L5 + 시즌)

    추후 추가 예정:
        - 3-4: Park Factor
        - 3-5: Weather
        - 3-6: Fatigue & Travel

    Args:
        target_year:        피처를 생성할 시즌
        years:              rolling 계산 범위 (기본: settings.yaml 전 시즌 + 2021)
        save:               True면 data/processed/features_{year}.parquet 저장
                            target_date_filter 지정 시 자동으로 False
        target_date_filter: 'YYYY-MM-DD' 지정 시 해당 날짜 경기만 반환 (일일 파이프라인용)
                            rolling 계산은 전체 시즌 기준으로 수행되므로 leakage-free 유지
        supplement_games:   game_results에 없는 오늘 예정 경기를 주입할 때 사용.
                            fetch_today_schedule() 반환값. game_pk 중복 시 기존 우선.

    Returns:
        game_pk 기준 wide DataFrame (경기당 1행)
    """
    start = cfg['data']['season_start']
    end   = cfg['data']['season_end']
    # 2021 포함: 2022 시즌 첫 경기의 rolling 데이터 확보용
    years = years or list(range(start - 1, end + 1))

    # target_date_filter 지정 시 저장 불필요
    if target_date_filter is not None:
        save = False

    log.info(
        f"=== 피처 빌드: {target_year}시즌 (rolling 범위: {years})"
        + (f" | date_filter={target_date_filter}" if target_date_filter else "")
        + " ==="
    )

    _GAME_COLS = [
        'game_pk', 'date', 'season', 'home_team', 'away_team',
        'home_score', 'away_score', 'total',
        'home_score_f5', 'away_score_f5', 'total_f5', 'f5_official',
        'venue_id',
    ]

    # 기준 테이블: game_results
    game_results = load_raw('game_results', target_year)[_GAME_COLS].rename(
        columns={'venue_id': 'park_id'}
    )

    # 오늘 예정 경기 주입 (daily pipeline 전용 — game_results에 아직 없는 경기)
    if supplement_games is not None and not supplement_games.empty:
        supp_cols = [c for c in _GAME_COLS if c in supplement_games.columns]
        supp = supplement_games[supp_cols].rename(columns={'venue_id': 'park_id'})
        existing_pks = set(game_results['game_pk'])
        supp = supp[~supp['game_pk'].isin(existing_pks)]
        if not supp.empty:
            game_results = pd.concat([game_results, supp], ignore_index=True)
            log.info(f"  오늘 예정 경기 {len(supp)}건 주입")

    # 3-2: 타선 피처
    batting_feats = build_batting_features(years=years, target_year=target_year)

    # 3-3: SP 피처
    sp_feats = build_sp_features(years=years, target_year=target_year)

    # 병합 (모두 left join — 피처 없는 경기는 NaN)
    features = (
        game_results
        .merge(batting_feats, on='game_pk', how='left')
        .merge(sp_feats,      on='game_pk', how='left')
    )

    # 3-6: Differential Features (상대 강도 차이)
    # 음수 = 홈팀 투수가 더 좋음 (ERA 낮음 / BB9 낮음)
    # 양수 = 홈팀 투수가 나쁨 (ERA 높음 / BB9 높음)
    features['sp_era_diff_L5'] = features['home_sp_era_L5']  - features['away_sp_era_L5']
    features['sp_k9_diff_L5']  = features['home_sp_k9_L5']   - features['away_sp_k9_L5']
    features['sp_bb9_diff_L5'] = features['home_sp_bb9_L5']  - features['away_sp_bb9_L5']
    features['sp_ip_diff_L5']  = features['home_sp_ip_L5']   - features['away_sp_ip_L5']
    # 양수 = 홈팀 타선이 더 강함
    features['bat_woba_vs_rhp_diff_L15'] = (
        features['home_bat_woba_vs_rhp_L15'] - features['away_bat_woba_vs_rhp_L15']
    )
    features['bat_woba_vs_lhp_diff_L15'] = (
        features['home_bat_woba_vs_lhp_L15'] - features['away_bat_woba_vs_lhp_L15']
    )

    # 3-7: Regime Change Flag
    # 2023년 pitch clock 도입 + 수비 시프트 제한 동시 시행
    features['is_pitch_clock']      = (features['season'] >= 2023).astype('bool')
    features['is_shift_restricted'] = (features['season'] >= 2023).astype('bool')

    # 날짜 필터 (일일 파이프라인 — rolling은 전체 계산 후 출력만 필터)
    if target_date_filter is not None:
        features['date'] = pd.to_datetime(features['date'])
        filter_dt = pd.Timestamp(target_date_filter)
        features = features[features['date'] == filter_dt].copy()

    if save:
        save_processed(features, f'features_{target_year}')

    n_bat = len(batting_feats.columns) - 1
    n_sp  = len(sp_feats.columns) - 1
    log.info(
        f"피처 빌드 완료: {len(features)}경기 × {len(features.columns)}컬럼 "
        f"(game_results {len(game_results.columns)} + batting {n_bat} + sp {n_sp} + regime 2)"
    )

    return features


# ===========================================================================
# 일일 파이프라인 전용
# ===========================================================================

def build_daily_features(target_date: str, year: int) -> pd.DataFrame:
    """
    target_date 경기만 피처 생성 — daily_pipeline.py 전용.

    rolling 계산은 year 시즌 전체 기준으로 수행 후 target_date 필터.
    leakage-free: 당일 경기의 rolling 값은 직전 경기까지만 반영됨.

    오늘 경기가 game_results에 없으면(아직 Final 아님) fetch_today_schedule로
    예정 경기를 주입하여 피처 빌드를 진행한다.

    Args:
        target_date: 'YYYY-MM-DD'
        year:        시즌 연도

    Returns:
        target_date 경기 피처 DataFrame (경기 없으면 빈 DataFrame)
    """
    from pipeline.game_collector import fetch_today_schedule
    from pipeline.storage import raw_exists

    start = cfg['data']['season_start']
    # rolling 범위: season_start-1 (cross-season rolling 확보) ~ year
    years = list(range(start - 1, year + 1))

    # 오늘 경기가 game_results에 없으면 MLB API에서 스케줄 가져오기
    supplement = None
    if raw_exists('game_results', year):
        gr = load_raw('game_results', year)
        gr['date'] = pd.to_datetime(gr['date'])
        today_in_results = (
            gr['date'].dt.strftime('%Y-%m-%d') == target_date
        ).any()
        if not today_in_results:
            log.info(f"[features] {target_date}: game_results에 없음 → schedule API 조회")
            supplement = fetch_today_schedule(target_date)
    else:
        supplement = fetch_today_schedule(target_date)

    features = build_features(
        target_year=year,
        years=years,
        save=False,
        target_date_filter=target_date,
        supplement_games=supplement,
    )

    if features.empty:
        log.info(f"[features] {target_date}: 경기 없음")
    else:
        log.info(f"[features] {target_date}: {len(features)}경기 × {features.shape[1]}컬럼")

    return features
