import functools
import logging
from collections.abc import Callable
from contextlib import ContextDecorator
from contextvars import ContextVar
from typing import Any, Self

from mlkit.base import BaseEstimator

from ._typing import VerboseLevel

_LOG_CONTEXT: ContextVar[tuple[str, int] | None] = ContextVar(
    "_LOG_CONTEXT", default=None
)

_VERBOSE_TO_LEVEL = {
    VerboseLevel.SILENT: logging.ERROR,
    VerboseLevel.INFO: logging.INFO,
    VerboseLevel.DEBUG: logging.DEBUG,
}


class ScopedContextFilter(logging.Filter):
    """Injects the active `[prefix]` and enforces scoped `verbose` filtering."""

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = _LOG_CONTEXT.get()
        if ctx is None:
            record.prefix = ""
            return True

        prefix, min_level = ctx
        # filter out the logs that are more verbose than allowed
        if record.levelno < min_level:
            return False

        record.prefix = f"[{prefix}] "
        return True


def setup_logging(default_level: int = logging.INFO) -> None:
    """Initialize global logging."""
    logging.basicConfig(
        level=default_level,
        format="%(asctime)s - %(levelname)s - %(prefix)s%(message)s",
        force=True,
    )
    logging.getLogger("mlkit").setLevel(logging.DEBUG)

    # inject context filter into root handlers
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if not any(isinstance(f, ScopedContextFilter) for f in handler.filters):
            handler.addFilter(ScopedContextFilter())


setup_logging()


class ScopeLogger(ContextDecorator):
    """Context manager and decorator for scoped prefix and verbosity control."""

    def __init__(self, prefix: str, verbose: VerboseLevel) -> None:
        self.prefix = prefix
        self.level = _VERBOSE_TO_LEVEL[verbose]
        self._tokens = []

    def __enter__(self) -> Self:
        self._tokens.append(_LOG_CONTEXT.set((self.prefix, self.level)))
        return self

    def __exit__(self, *exc: Any) -> None:
        # use stack to handle recursive calls
        if self._tokens:
            _LOG_CONTEXT.reset(self._tokens.pop())


def log_estimator_scope[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Method decorator for estimators that inherit from `BaseEstimator`."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if not args or not isinstance(args[0], BaseEstimator):
            raise TypeError(
                f"@log_estimator_scope can only decorate methods of BaseEstimator estimators, got {func.__qualname__}"
            )

        self = args[0]
        prefix = type(self).__name__
        verbose = getattr(self, "_verbose", VerboseLevel.INFO)
        with ScopeLogger(prefix, verbose):
            return func(*args, **kwargs)

    return wrapper
