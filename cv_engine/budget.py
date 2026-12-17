"""cv_engine/budget.py
───────────────────
Execution budgets, monotonic deadlines, and job-scoped resource tracking (G09, G10).
"""

from __future__ import annotations

import contextvars
import time
from typing import Callable


class ContextBudgetExceededError(ValueError):
    """Raised when total prompt context exceeds configured character budget."""


class JobBudget:
    """Tracks monotonic execution deadline, retries, and OCR allowances for a single job."""

    def __init__(
        self,
        job_id: str = "",
        overall_timeout: float | None = None,
        timeout_seconds: float | None = None,
        max_retries: int = 3,
        max_ocr_calls: int = 50,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.job_id = job_id
        t = overall_timeout if overall_timeout is not None else (timeout_seconds if timeout_seconds is not None else 180.0)
        self.overall_timeout = max(0.001, float(t))
        self.max_retries = max(0, int(max_retries))
        self.max_ocr_calls = max(0, int(max_ocr_calls))
        self.clock = clock
        self.sleep_fn = sleep_fn
        self.start_monotonic = self.clock()
        self.deadline = self.start_monotonic + self.overall_timeout
        self.ocr_calls_made = 0
        self.llm_calls_made = 0

    def remaining_time(self) -> float:
        rem = self.deadline - self.clock()
        return max(0.0, rem)

    def is_expired(self) -> bool:
        return self.clock() >= self.deadline

    def check_deadline(self, context: str = "") -> None:
        if self.is_expired():
            ctx_msg = f" during {context}" if context else ""
            raise TimeoutError(
                f"Job execution deadline of {self.overall_timeout:.2f}s exceeded{ctx_msg} "
                f"(remaining: 0.00s)"
            )

    def bound_timeout(
        self, connect_timeout: float = 10.0, read_timeout: float = 120.0
    ) -> tuple[float, float]:
        """
        Bound network (connect, read) timeout values by remaining job budget (Finding 2).
        Raises TimeoutError if budget is already expired.
        """
        rem = self.remaining_time()
        if rem <= 0.0 or self.is_expired():
            raise TimeoutError(
                f"Job execution deadline of {self.overall_timeout:.2f}s exceeded before network request"
            )
        conn = max(0.001, min(float(connect_timeout), rem))
        read = max(0.001, min(float(read_timeout), rem))
        return (conn, read)

    def bound_read_timeout(self, read_timeout: float = 120.0) -> float:
        """
        Bound a single read/call timeout value by remaining job budget (Finding 2).
        Raises TimeoutError if budget is already expired.
        """
        rem = self.remaining_time()
        if rem <= 0.0 or self.is_expired():
            raise TimeoutError(
                f"Job execution deadline of {self.overall_timeout:.2f}s exceeded before network request"
            )
        return max(0.001, min(float(read_timeout), rem))

    def can_make_ocr_call(self) -> bool:
        return self.ocr_calls_made < self.max_ocr_calls

    def record_ocr_call(self) -> int:
        self.ocr_calls_made += 1
        return self.ocr_calls_made

    def __enter__(self):
        self._token = _current_job_budget.set(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if hasattr(self, "_token"):
            _current_job_budget.reset(self._token)


_current_job_budget: contextvars.ContextVar[JobBudget | None] = contextvars.ContextVar(
    "current_job_budget", default=None
)


def set_job_budget(budget: JobBudget) -> contextvars.Token:
    return _current_job_budget.set(budget)


def reset_job_budget(token: contextvars.Token) -> None:
    _current_job_budget.reset(token)


def get_job_budget() -> JobBudget | None:
    return _current_job_budget.get()
