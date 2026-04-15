# MLB Quant — Claude 컨텍스트 복원 파일
# 업데이트: 2026-04-16
#
# ⚠️ 세션 시작 시 필독 순서 (전체 읽기, 건너뛰기 금지)
#   1. c:/Users/aa/cs212/plan.txt                   ← 최우선
#   2. c:/Users/aa/cs212/mlb_quant_development.txt  ← 두 번째
#   3. 이 파일 (CLAUDE_CONTEXT.md)                  ← 세 번째
# 위 3개 완독 후 작업 시작.

================================================================================
## 프로젝트 현황
================================================================================

- 상태: Phase 1~10 완료 + 즉시 구현 항목 전부 완료, 2026 시즌 실전 운용 중
- 위치: c:/Users/aa/cs212/mlb_quant/
- 실행 (PowerShell): cd C:\Users\aa\cs212\mlb_quant → .venv\Scripts\python -m pipeline.daily_pipeline
- 실행 (bash): cd /c/Users/aa/cs212/mlb_quant → python -m pipeline.daily_pipeline
- PYTHONPATH 필요: $env:PYTHONPATH = "C:\Users\aa\cs212\mlb_quant" (PowerShell 스크립트 실행 시)
- 첫 실전: 2026-04-14, 후보 2경기 (MIN +118, STL +109) → 2/2 적중

모델 성능:
  AUC:       0.610 (3시즌 OOT 검증 완료)
  OOT ROI:   2022 +18.8% / 2023 +21.7% / 2024 +67.2%
  n_bets:    637 (3시즌 합산, borderline significant z~2.5)
  전략:      F5 모델 → Full-game ML 마켓 handicapper (의도적 설계, F5↔9이닝 상관 ~0.77)

================================================================================
## 2026 시즌 중 절대 금지
================================================================================

  ✗ 피처 추가 후 모델 재학습 → 현재 실전 모델 교체 금지
  ✗ backtesting.py 로직 변경 → 기존 검증 수치 무효화
  ✗ train/test split 변경
  ✗ 현재 활성 모델 파일 교체 (meta_lr_v1_final.pkl, meta_lr.pkl)

================================================================================
## 2026 시즌 중 구현 완료 현황
================================================================================

  ✓ Circuit Breaker          — daily_pipeline.py _sanity_check() (Step 3.5)
  ✓ Portfolio Heat Filter    — daily_pipeline.py max_portfolio_kelly=0.15
  ✓ max_daily_loss 캡        — daily_pipeline.py max_daily_loss=0.10
  ✓ CLV 트래킹               — data/daily/execution_log.parquet
  ✓ update_execution_log.py  — pipeline/update_execution_log.py (경기 후 수동 입력)
  ✓ Conditional SHAP         — notebooks/conditional_shap.py (결과: 전 피처 유효)
  ✓ PSI Monitor              — mlops/psi_monitor.py (주 1회, psi_report_{date}.parquet)
  ✓ PSI known_exceptions     — settings.yaml + psi_monitor.py (is_pitch_clock, is_shift_restricted)
  ✓ Uncertainty Kelly        — inference.py line 255 (np.clip 고정 스케일 0.25, 최소 50% 보존)
  ✓ features_2026 저장       — daily_pipeline.py _append_features() (PSI 실전 연동)
  ✓ line_velocity            — odds_collector.py A+B 통합 (2026-04-15)
                               A: consensus_home_open, line_move_prob, line_move_american
                               B: odds_history_{year}.parquet 전체 스냅샷 누적
                               daily_pipeline: home_team+date 조인 → candidates에 포함
                               2026 시즌 백필: collect_season(2026) 실행 (3/26~현재)
  ✓ 자동화 (Task Scheduler)  — 2026-04-16 설정 완료
                               MLBQuant_Wake   12:25 PM ET (절전 해제, SYSTEM)
                               MLBQuant_Daily  12:30 PM ET (파이프라인, InteractiveToken)
                               MLBQuant_Sleep  1:00 PM ET  (절전 복귀, SYSTEM)
                               MLBQuant_PSI    12:35 PM ET 매주 월요일 (PSI 모니터링)
                               MLBQuant_Results 11:00 PM ET (경기 결과 자동 W/L 입력)
                               스크립트: scripts/run_daily.ps1, run_psi.ps1, run_results.ps1
  ✓ 경기결과 자동 입력       — pipeline/auto_results.py (game_results home_score > away_score → W/L)
  ✓ 대시보드                 — scripts/dashboard.py (Streamlit, 5분 자동갱신)
                               실행: .venv/Scripts/streamlit run scripts/dashboard.py → localhost:8501
                               섹션: 오늘의 픽 / 시즌 성과 / 베팅 히스토리 / PSI 모델 상태
                               히스토리: 최신순, 15행 페이지네이션, 배당(소수), 누적수익률, 적중여부
  ✓ 2026 시즌 백필           — scripts/backfill_predictions.py (3/26~4/13 실행 완료)
                               21베팅 기록, 10W/11L, 손익분기 승률 44.4% vs 실제 47.6% (+3.2%)

================================================================================
## 확정된 파라미터 (변경 시 backtesting 재실행 필요)
================================================================================

  kelly_fraction:    0.15
  ev_filter_threshold: 0.07          # model_inference 섹션
  max_home_ml:       200
  slippage:          0.02
  max_bet_fraction:  0.05
  max_daily_loss:    0.10
  max_portfolio_kelly: 0.15
  circuit_breaker_nan_threshold: 0.40  # 시즌 초반 (4~5월), 중반 이후 낮춰야 함
  circuit_breaker_join_rate:     0.80
  use_calibration:   false
  use_stacking:      true            # meta_lr_v1_final.pkl (LR L2, C=2.7826)
  psi_known_exceptions: [is_pitch_clock, is_shift_restricted]

================================================================================
## 핵심 파일 구조
================================================================================

  pipeline/daily_pipeline.py        — 일일 파이프라인 (Circuit Breaker, max_daily_loss, Portfolio Heat, line_move 조인)
  pipeline/features.py              — 피처 빌드 (build_daily_features, supplement_games 주입)
  pipeline/inference.py             — 추론 + EV + Kelly + Uncertainty Kelly (predict_today)
  pipeline/backtesting.py           — 백테스트 (_recompute_consensus 포함)
  pipeline/odds_collector.py        — covers.com 오즈 + line_velocity (A+B 통합)
  pipeline/batter_collector.py      — 증분 업데이트 (collect_batter_stats_incremental)
  pipeline/game_collector.py        — 경기 결과 + 오늘 스케줄 주입 (fetch_today_schedule)
  pipeline/update_execution_log.py  — 경기 후 결과 입력 (CLI: --date --game_pk --result W/L)
  pipeline/auto_results.py          — 경기 결과 자동 W/L 입력 (game_results 매칭, 매일 23:00 자동 실행)
  models/validate.py                — OOT 검증 (predict_base_models public wrapper, iso_prob 분리)
  models/stack.py                   — 메타 모델 학습 + shutil.copy 동기화
  models/meta_lr_v1_final.pkl       — 실전 배포 메타 모델 (= meta_lr.pkl 동일)
  mlops/psi_monitor.py              — PSI 드리프트 모니터링 (known_exception 지원)
  notebooks/conditional_shap.py     — Conditional SHAP 분석 (3모델 교차, underdog vs global)
  config/settings.yaml              — 전역 설정
  data/daily/execution_log.parquet  — 실전 베팅 기록 (CLV, result, line_move 누적)
  data/daily/{date}_candidates.parquet — 일일 베팅 후보 (line_move_prob 포함)
  data/raw/odds_history_{year}.parquet — 북메이커별 전체 스냅샷 이력 (Bet Timing Model용)
  models/psi_report_{date}.parquet  — PSI 주간 리포트
  models/conditional_shap_results.parquet — SHAP 분석 결과
  scripts/dashboard.py               — Streamlit 대시보드 (로컬 전용, localhost:8501)
  scripts/backfill_predictions.py    — 과거 날짜 예측 백필 (--start --end 옵션)
  scripts/run_daily.ps1              — 파이프라인 래퍼 (Task Scheduler용)
  scripts/run_psi.ps1                — PSI 모니터 래퍼
  scripts/run_results.ps1            — 결과 자동 입력 래퍼

================================================================================
## 알려진 설계 결정 (이유 포함)
================================================================================

1. F5 모델 → Full-game ML 베팅
   이유: F5 오즈 재수집 비용 > 효용. F5↔9이닝 상관 0.77 + 3시즌 양수 ROI = 신호 유효.
   위치: backtesting.py run_backtest() docstring에 명시됨.

2. Isotonic Calibration 비활성화
   이유: holdout에서 개선됐으나 2024 OOT에서 Log-Loss 악화 (overfit 확인).
   설정: use_calibration: false. validate.py는 iso_prob 변수로 TEST 2 비교용만 사용.

3. consensus 오즈 = decimal 평균 후 american 역변환
   이유: American odds 직접 평균은 수학적 오류.
   위치: odds_collector.py _to_decimal/_to_american, backtesting.py _recompute_consensus

4. batter_stats 증분 업데이트 (through_date = pipeline_date - 1)
   이유: 오늘 경기 결과 미포함 → leakage 방지.

5. 오늘 예정 경기 supplement 주입
   이유: game_collector가 Final 경기만 저장 → 오늘 피처 0건 방지.

6. meta_lr.pkl = meta_lr_v1_final.pkl (동일 파일)
   이유: 구 파일명 호환성. stack.py 재학습 시 shutil.copy로 자동 동기화.

7. min_edge_threshold deprecated
   이유: ev_filter_threshold(0.07)로 대체. settings.yaml 주석처리, __init__.py 검증 제거.

8. Athletics 팀명 2025+
   이유: Oakland Athletics → Athletics. inference.py predict_today() 조인 직후 replace.

9. PSI known exceptions: is_pitch_clock, is_shift_restricted
   이유: 2023 rule change로 train(2022~23)과 live(2025~26) 값이 구조적으로 다름.
   현황: settings.yaml psi_known_exceptions 리스트로 관리. status="known_exception" 표시.
   park_id PSI=0.70 (retrain 트리거) — Athletics 이전으로 설명됨, 오프시즌에 known_exception 추가 검토.

10. circuit_breaker_nan_threshold 시즌별 조정
    이유: 4~5월 시즌 초반 rolling NaN 25~26% 정상. 현재 0.40.
    향후: 6월 이후 0.25~0.30으로 낮출 것.

11. Uncertainty Kelly 고정 스케일 0.25
    이유: pred_std.max() 기준 정규화 시 후보 중 최대 std 경기가 항상 0이 되는 구조적 결함.
    수정: np.clip(1 - pred_std / 0.25, 0.5, 1.0) — 이론 최대 ~0.236, 최소 50% 보존.
    위치: inference.py line 255.

12. line_velocity — 모델 피처 아님 (참고용)
    이유: 2026 시즌 중 모델 재학습 금지. 오프시즌에 _FEATURE_COLS 편입 + 재학습 예정.
    현황: candidates/execution_log에 line_move_prob, line_move_american 포함.
    조인 키: home_team(full) + date — game_id(covers) ≠ game_pk(MLB API) 다른 체계.

13. odds_history — Bet Timing Model 데이터 수집 목적
    이유: 2027 시즌 Bet Timing Model 학습용. API가 경기당 11~21개 스냅샷 제공.
    현황: collect_today_odds() 매일 자동 누적. 2026 시즌 백필 완료 (3/26~).
    스키마: game_id | book | snapshot_ts | home_odds | away_odds | home_decimal | away_decimal | collected_at

14. daily_pipeline.py 중복 dedup (2026-04-16 버그픽스)
    이유: line_move 조인 시 odds_move에 동일 home_team+date 중복 존재 → features 행 증가 → base_probs index 초과.
    수정: line_move 조인 후 drop_duplicates(game_pk) + execution_log 저장 전 drop_duplicates(game_pk).
    위치: daily_pipeline.py line_move 조인 블록 + exec_entry 생성 직전.

15. 파이프라인 실행 시간 — 12:30 PM ET
    이유: MLB 라인업은 첫 경기(보통 1PM ET) 1시간 전 확정. 11AM ET는 라인업 미확정으로 전 피처 NaN.
    현황: Task Scheduler 12:30 PM ET 설정. 11PM ET에 경기 결과 자동 입력.

16. 대시보드 로컬 전용
    이유: 2026 시즌 실전 검증 전 공개 보류 결정. CLV 30~50건 이상 축적 후 재검토.
    실행: .venv/Scripts/streamlit run scripts/dashboard.py

================================================================================
## Conditional SHAP 결과 요약 (2026-04-15)
================================================================================

- 전체 27개 피처 → 제거 대상 0개
- 모든 피처 "Stable Signal → 유지"
- 주목: is_shift_restricted (n_models_silent=2, 사실상 XGB/LGB 무시)
- sign_flip=3 피처: away_bat_woba_vs_rhp_season, home_sp_k9/ip/bb9_season
  → 방향 반전이지만 절대값 높아 제거 불가, underdog interaction 피처로 활용 검토 (오프시즌)

================================================================================
## 로드맵 우선순위 (2026-04-15 기준)
================================================================================

  [즉시 — 전부 완료]
  1. ✓ Uncertainty Kelly      inference.py line 255
  2. ✓ features_2026 저장     daily_pipeline.py _append_features()
  3. ✓ line_velocity          odds_collector A+B + daily_pipeline 조인 + 2026 백필

  [오프시즌 — 2026년 10월]
  4. line_move_prob → _FEATURE_COLS 편입 + 모델 재학습
  5. matchup interaction 피처 + 모델 재학습
  6. Uncertainty Step 2 (temporal + PSI)
  7. Bet Timing Model 피처 엔지니어링 (odds_history 기반)
  8. 파크팩터 × 풍향 × 공기밀도
  9. MLflow 실험 추적
  10. park_id → psi_known_exceptions 추가 여부 결정

  [2027 시즌]
  11. Bet Timing Model 실전
  12. Pinnacle API 연동
  13. Umpire + Catcher Framing

================================================================================
## 데이터 경로
================================================================================

  data/raw/                              — game_results, pitcher, batter, lineup, odds_{year}
  data/raw/odds_history_{year}.parquet   — 북메이커별 전체 스냅샷 이력 (Bet Timing Model용)
  data/processed/dataset.parquet         — 학습용 통합 데이터셋
  data/processed/features_{year}.parquet — 연도별 피처 (2022~2026 존재)
  data/daily/                            — {date}_candidates.parquet, execution_log.parquet
  models/                                — pkl/json/cbm 모델 파일, psi_report_{date}.parquet
  logs/                                  — 로그
