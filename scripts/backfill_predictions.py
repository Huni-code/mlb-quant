"""
2026 시즌 예측 백필 — 개막일 ~ 4/13

실행:
    cd C:/Users/aa/cs212/mlb_quant
    .venv/Scripts/python scripts/backfill_predictions.py
    .venv/Scripts/python scripts/backfill_predictions.py --start 2026-04-01 --end 2026-04-13

흐름:
    1. 날짜별 daily_pipeline.run() 실행
    2. Circuit Breaker 실패 시 스킵 (로그 기록)
    3. 완료 후 auto_results 실행 → W/L 자동 입력
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.logger import get_logger

log = get_logger(__name__)


def daterange(start: str, end: str):
    d = date.fromisoformat(start)
    e = date.fromisoformat(end)
    while d <= e:
        yield str(d)
        d += timedelta(days=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-03-26")
    parser.add_argument("--end",   default="2026-04-13")
    args = parser.parse_args()

    from pipeline.daily_pipeline import run as pipeline_run

    results = {"ok": [], "skip": [], "error": []}

    dates = list(daterange(args.start, args.end))
    print(f"\n백필 시작: {args.start} ~ {args.end} ({len(dates)}일)\n{'='*50}")

    for d in dates:
        print(f"\n[{d}]")
        try:
            cands = pipeline_run(d)
            n = len(cands) if cands is not None and not cands.empty else 0
            if n > 0:
                print(f"  → 후보 {n}경기")
                results["ok"].append((d, n))
            else:
                print(f"  → 후보 없음")
                results["skip"].append(d)
        except RuntimeError as e:
            if "Circuit Breaker" in str(e):
                print(f"  → Circuit Breaker (NaN 과다) — 스킵")
                results["skip"].append(d)
            else:
                print(f"  → 오류: {e}")
                results["error"].append((d, str(e)))
        except Exception as e:
            print(f"  → 오류: {e}")
            results["error"].append((d, str(e)))

    # 결과 자동 업데이트
    print(f"\n{'='*50}")
    print("경기 결과 자동 입력 중...")
    from pipeline.auto_results import run as results_run
    updated = results_run()

    # 요약
    print(f"\n{'='*50}")
    print(f"백필 완료 요약")
    print(f"  후보 있음: {len(results['ok'])}일")
    for d, n in results["ok"]:
        print(f"    {d}: {n}경기")
    print(f"  후보 없음/스킵: {len(results['skip'])}일")
    print(f"  오류: {len(results['error'])}일")
    if results["error"]:
        for d, e in results["error"]:
            print(f"    {d}: {e}")
    print(f"  결과 자동 입력: {updated}건")


if __name__ == "__main__":
    main()
