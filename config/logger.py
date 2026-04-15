"""
프로젝트 전역 로거 설정.
모든 모듈은 get_logger(__name__) 으로 로거를 가져온다.
"""
import io
import sys
import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path


def get_logger(name: str, log_dir: str = "logs") -> logging.Logger:
    """
    이름 기반 로거를 반환한다.

    - 콘솔  : INFO 레벨 이상 출력
    - 파일  : DEBUG 레벨 이상 저장, 자정마다 로테이션, 14일치 보관
              logs/{name}.log → logs/{name}.log.2026-04-14 형태로 백업

    Args:
        name:    보통 __name__ 전달. 파일명과 로거 계층에 사용됨.
        log_dir: 로그 파일을 저장할 디렉토리 (기본: 실행 경로 기준 logs/)
    """
    logger = logging.getLogger(name)

    # 이미 핸들러가 붙어 있으면 중복 등록 방지
    # (Jupyter에서 셀 재실행 시 핸들러가 2배, 3배로 붙는 문제 차단)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # 로그 디렉토리 자동 생성
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 콘솔 핸들러 (INFO 이상) — Windows CP949 터미널 UTF-8 대응
    stream = (
        io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        if hasattr(sys.stdout, "buffer")
        else sys.stdout
    )
    console_handler = logging.StreamHandler(stream)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # 파일 핸들러 — 자정마다 로테이션, 14일치 보관
    # 한 시즌(~180경기) 돌려도 로그 파일이 수백 MB로 불어나지 않음
    safe_name = name.replace(".", "_")
    file_handler = TimedRotatingFileHandler(
        filename=log_path / f"{safe_name}.log",
        when="midnight",        # 자정마다 새 파일
        backupCount=14,         # 14일치 보관 후 자동 삭제
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
