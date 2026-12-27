"""Structured logging configuration, wall-clock formatting, and Zoom Band context."""

from __future__ import annotations

import contextvars
import logging
import os
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TextIO

PACKAGE_LOGGER_NAME = "jarret"
LOG_LEVEL_ENV_VAR = "JARRETT_LOG_LEVEL"
LOG_LEVEL_CHOICES = ("debug", "info", "warning", "error")

_LEVEL_MAP: dict[str, int] = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}

_SECONDS_PER_MINUTE = 60.0
_SUBSECOND_THRESHOLD_S = 1.0

_band_context: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "jarrett_band_context",
    default=None,
)


@contextmanager
def band_log_context(band_name: str | None) -> Iterator[None]:
    """Tag all log records emitted within this block with *band_name*."""
    token = _band_context.set(band_name)
    try:
        yield
    finally:
        _band_context.reset(token)


def current_band_context() -> str | None:
    """Return the active Zoom Band log context, or ``None`` outside a band block."""
    return _band_context.get()


def format_duration(seconds: float) -> str:
    """Format an elapsed duration in seconds for human-readable progress logs."""
    clamped = max(0.0, float(seconds))
    if clamped >= _SECONDS_PER_MINUTE:
        minutes = int(clamped // _SECONDS_PER_MINUTE)
        rem = clamped - minutes * _SECONDS_PER_MINUTE
        return f"{minutes}m {rem:.1f}s"
    if clamped < _SUBSECOND_THRESHOLD_S:
        return f"{clamped:.2f}s"
    return f"{clamped:.1f}s"


class _BandContextFilter(logging.Filter):
    """Attach the active Zoom Band prefix to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        band = _band_context.get()
        record.band = band  # type: ignore[attr-defined]
        record.band_prefix = f"[{band}] " if band else ""  # type: ignore[attr-defined]
        return True


class _JarrettFormatter(logging.Formatter):
    """Wall-clock formatter that omits the level tag on INFO lines for clean progress output."""

    def __init__(self) -> None:
        super().__init__(datefmt="%H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, self.datefmt)
        band_prefix = getattr(record, "band_prefix", "")
        msg = record.getMessage()
        if record.levelno == logging.INFO:
            line = f"{ts} {band_prefix}{msg}"
        else:
            line = f"{ts} {record.levelname} {band_prefix}{msg}"
        if record.exc_info:
            if not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            line = f"{line}\n{record.exc_text}"
        if record.stack_info:
            line = f"{line}\n{self.formatStack(record.stack_info)}"
        return line


def resolve_log_level(
    level_name: str | None = None,
    *,
    verbose: bool = False,
    quiet: bool = False,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve the effective ``logging`` level from CLI flags and ``JARRETT_LOG_LEVEL``."""
    if level_name is not None:
        normalized = level_name.strip().lower()
        if normalized not in _LEVEL_MAP:
            valid = ", ".join(LOG_LEVEL_CHOICES)
            raise ValueError(f"Unknown log level {level_name!r}; expected one of: {valid}.")
        return _LEVEL_MAP[normalized]
    if verbose:
        return logging.DEBUG
    if quiet:
        return logging.WARNING
    env_map = os.environ if env is None else env
    raw_env = env_map.get(LOG_LEVEL_ENV_VAR)
    if raw_env is not None and raw_env.strip():
        normalized = raw_env.strip().lower()
        if normalized not in _LEVEL_MAP:
            valid = ", ".join(LOG_LEVEL_CHOICES)
            raise ValueError(
                f"Invalid {LOG_LEVEL_ENV_VAR}={raw_env!r}; expected one of: {valid}."
            )
        return _LEVEL_MAP[normalized]
    return logging.INFO


def configure_logging(
    level: int | str = logging.INFO,
    *,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure the ``jarret`` package logger for CLI execution on *stream* (default stderr)."""
    resolved = resolve_log_level(level) if isinstance(level, str) else int(level)
    pkg_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    pkg_logger.setLevel(resolved)

    for existing in list(pkg_logger.handlers):
        if getattr(existing, "_jarrett_cli_handler", False):
            pkg_logger.removeHandler(existing)

    handler = logging.StreamHandler(sys.stderr if stream is None else stream)
    handler.setLevel(resolved)
    handler.setFormatter(_JarrettFormatter())
    handler.addFilter(_BandContextFilter())
    handler._jarrett_cli_handler = True  # type: ignore[attr-defined]
    pkg_logger.addHandler(handler)
    return pkg_logger


class StageProgress:
    """Mutable handle yielded by :func:`log_stage` for recording a completion summary."""

    def __init__(self, start_time: float) -> None:
        self._start_time = start_time
        self.detail: str | None = None

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self._start_time


@contextmanager
def log_stage(
    logger: logging.Logger,
    start_message: str,
    *,
    level: int = logging.INFO,
    done_prefix: str = "  ",
) -> Iterator[StageProgress]:
    """Log *start_message* on entry and an optional completion line with duration on exit."""
    t0 = time.perf_counter()
    logger.log(level, "%s", start_message)
    progress = StageProgress(t0)
    yield progress
    if progress.detail is not None:
        logger.log(
            level,
            "%s%s (%s)",
            done_prefix,
            progress.detail,
            format_duration(progress.elapsed),
        )
