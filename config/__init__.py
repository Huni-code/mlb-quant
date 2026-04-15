"""
Config 패키지.
settings.yaml 로딩 및 검증을 담당한다.
로거는 config.logger.get_logger(__name__) 으로 사용한다.
"""
import yaml
from pathlib import Path

from config.logger import get_logger  # 패키지 수준에서 재노출 — from config import get_logger 허용

__all__ = ["load_config", "validate_config", "get_logger"]


# settings.yaml에 반드시 존재해야 하는 최상위 키와 그 하위 필수 키
# Phase 1~4 기준 필수 섹션만 포함.
# 추후 Phase별로 섹션 추가 예정:
#   Phase 6: "calibration" 섹션 추가
#   Phase 8: "backtesting" 섹션 추가
#   Phase 9: "risk" 하위 max_bet_fraction, max_daily_loss 추가
#   Phase 10: "mlops" 섹션 추가
_REQUIRED_KEYS: dict[str, list[str]] = {
    "paths":            ["raw", "snapshots", "processed", "models"],
    "data":             ["season_start", "season_end", "regime_change_year"],
    "split":            ["train_years", "test_year", "val_start_date", "holdout_start_date"],
    "risk":             ["kelly_fraction"],
    "models":           ["xgboost", "lightgbm", "catboost", "cv"],
    "model_inference":  ["use_stacking", "use_calibration", "active_meta_model"],
}


def validate_config(cfg: dict) -> None:
    """
    settings.yaml 로딩 후 필수 키 존재 및 타입을 검증한다.
    누락/오류 발견 시 즉시 ValueError를 발생시켜 런타임 KeyError 방지.

    Args:
        cfg: load_config()가 반환한 dict

    Raises:
        ValueError: 필수 키 누락 또는 타입 불일치
    """
    errors: list[str] = []

    for section, sub_keys in _REQUIRED_KEYS.items():
        if section not in cfg:
            errors.append(f"최상위 섹션 누락: '{section}'")
            continue
        for key in sub_keys:
            if key not in cfg[section]:
                errors.append(f"'{section}.{key}' 누락")

    # 타입 검증 — 숫자여야 하는 리스크 값
    try:
        kf = cfg["risk"]["kelly_fraction"]
        if not (0 < kf <= 1):
            errors.append(f"risk.kelly_fraction은 (0, 1] 범위여야 함. 현재값: {kf}")
    except (KeyError, TypeError):
        pass  # 위 섹션 검증에서 이미 잡힘

    # min_edge_threshold: deprecated — ev_filter_threshold (model_inference) 로 대체됨

    if errors:
        raise ValueError("settings.yaml 검증 실패:\n" + "\n".join(f"  - {e}" for e in errors))


def load_config(config_path: str = None) -> dict:
    """
    settings.yaml을 읽어 dict로 반환한다.
    로딩 후 자동으로 validate_config()를 실행하여 필수 키를 검증한다.

    Args:
        config_path: yaml 파일 경로. None이면 이 파일 기준 settings.yaml 사용.

    Returns:
        검증된 설정 dict

    Raises:
        FileNotFoundError: config 파일이 없을 때
        ValueError: 필수 키 누락 또는 값 오류
    """
    if config_path is None:
        config_path = Path(__file__).parent / "settings.yaml"

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"config 파일을 찾을 수 없음: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        raise ValueError(f"settings.yaml이 비어 있습니다: {config_path}")

    validate_config(cfg)
    return cfg
