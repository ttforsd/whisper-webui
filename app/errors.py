"""Shared error types used across the pipeline."""

from __future__ import annotations


class JobError(Exception):
    """A user-facing failure with a stable machine code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retry_after_s: float | None = None,
        rate_limit: dict | None = None,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_after_s = retry_after_s
        self.rate_limit = rate_limit
        self.details = details or {}

    def to_dict(self) -> dict:
        out: dict = {"code": self.code, "message": self.message}
        if self.retry_after_s is not None:
            out["retry_after_s"] = self.retry_after_s
        if self.rate_limit:
            out["rate_limit"] = self.rate_limit
        if self.details:
            out["details"] = self.details
        return out


class UrlNotAllowed(JobError):
    """A URL failed syntax or SSRF validation."""

    def __init__(self, message: str) -> None:
        super().__init__("url_not_allowed", message)


class JobCancelled(Exception):
    """Raised when the user cancels a running job."""
