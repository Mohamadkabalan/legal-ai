"""Failures of an LLM call, the same for every provider.

Each error says what is known about its cost: ``attempts`` lists the model runs the
provider reported, ``()`` means nothing was billed (the API answered with an HTTP
error), and ``None`` means the cost is unknown (a timeout or a broken stream), so the
spend ledger keeps the call's worst-case reservation.
"""

from lex.llm.types import Attempt


class LLMError(Exception):
    code = "llm_error"

    def __init__(
        self, message: str, *, attempts: tuple[Attempt, ...] | None, retryable: bool = False
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.retryable = retryable
        """True when a stream failed after it opened; the client restarts it once if no
        text had arrived. Errors before that were already retried by the SDK."""


class ProviderError(LLMError):
    """The API failed: an HTTP error after the SDK's retries, or a broken connection."""

    code = "provider_unavailable"

    def __init__(
        self,
        message: str,
        *,
        status: int | None,
        attempts: tuple[Attempt, ...] | None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message, attempts=attempts, retryable=retryable)
        self.status = status


class LLMTimeoutError(LLMError):
    code = "provider_timeout"


class RefusalError(LLMError):
    """The model, and any fallback model, declined for policy reasons."""

    code = "provider_refusal"

    def __init__(
        self, message: str, *, category: str | None, attempts: tuple[Attempt, ...] | None
    ) -> None:
        super().__init__(message, attempts=attempts)
        self.category = category


class OutputTruncatedError(LLMError):
    """The output reached ``max_tokens`` (thinking counts towards it)."""

    code = "output_truncated"


class InvalidOutputError(LLMError):
    """Structured output that does not match its schema, or an unexpected stop reason."""

    code = "invalid_output"


class BudgetExhaustedError(LLMError):
    """The call could exceed today's spend cap, so it was not made."""

    code = "budget_exhausted"

    def __init__(self, message: str) -> None:
        super().__init__(message, attempts=())
