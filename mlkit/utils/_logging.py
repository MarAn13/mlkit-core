import logging
import sys
from collections.abc import Generator
from contextlib import contextmanager

from ._typing import VerboseLevel


class PrefixFilter(logging.Filter):
    """Include additional prefix for logging."""

    def filter(self, record):
        if hasattr(record, "prefix"):
            record.prefix += " "
        else:
            # fallback prefix when it's not provided
            record.prefix = ""
        return True


def setup_logging():
    """Initialize global logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(prefix)s%(message)s",
        force=True,
    )
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        # check whether filter is already set
        if not any(isinstance(f, PrefixFilter) for f in handler.filters):
            handler.addFilter(PrefixFilter())


setup_logging()


@contextmanager
def scope_logger_level(
    prefix: str, verbose: VerboseLevel
) -> Generator[logging.LoggerAdapter]:
    """Context manager for logging usage."""
    # determine module that invokes the context
    try:
        caller_module_name = sys._getframe(1).f_globals.get("__name__", "root")
    except (AttributeError, ValueError):
        caller_module_name = "root"

    logger = logging.getLogger(caller_module_name)

    level = logger.level
    match verbose:
        case VerboseLevel.SILENT:
            scope_level = logging.ERROR
        case VerboseLevel.INFO:
            scope_level = logging.INFO
        case VerboseLevel.DEBUG:
            scope_level = logging.DEBUG

    try:
        logger.setLevel(scope_level)
        adapter = logging.LoggerAdapter(logger, extra={"prefix": f"[{prefix}]"})
        yield adapter
    finally:
        logger.setLevel(level)
