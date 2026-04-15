# v2_diff_features_train2022-2023

백업 날짜: 2026-04-15

## 모델 설정
- train_years: [2022, 2023]
- test_year: 2024
- 피처 수: 33 (27 원본 + 6 diff)
- val_start_date: 2023-08-01

## 추가된 피처 (diff features)
- sp_era_diff_L5, sp_k9_diff_L5, sp_bb9_diff_L5, sp_ip_diff_L5
- bat_woba_vs_rhp_diff_L15, bat_woba_vs_lhp_diff_L15

## 2024 test 성능
- AUC (Stacked LR): 0.5694
- Fold2 Holdout AUC: XGB=0.6096, LGB=0.5990, CAT=0.5841

## 핵심 검증 결과 (2024 test)
- EV>0.07 과대추정: +0.098 (구 모델) → -0.004 (이 모델) ✅
- 전체 calibration bias: -0.020
- FlatROI (flat -110): +26.94% (n=194)

## 백업 이유
- diff 피처가 home underdog 과대추정 문제를 해결했음을 2024로 검증
- 2단계(train에 2024 추가) 진행 전 유일한 독립 검증 기준점
- 이 파일 없이는 diff 피처 효과를 다시 측정할 수 없음
