"""Shared pytest fixtures."""

from __future__ import annotations

import logging

import pytest

from jarret.log import PACKAGE_LOGGER_NAME


@pytest.fixture(autouse=True)
def _restore_package_logger():
    """Undo any logging setup a test leaves behind, such as through ``main()``."""
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    level, handlers = logger.level, list(logger.handlers)
    yield
    logger.setLevel(level)
    logger.handlers[:] = handlers
