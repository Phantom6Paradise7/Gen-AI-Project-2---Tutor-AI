"""Official google-genai SDK wrapper with robust error handling and streaming."""

from __future__ import annotations

import json
import os
from typing import Any, Iterator

from dotenv import load_dotenv
from google import genai
from google.genai import _interactions_errors as ix_errors
from google.genai import errors as genai_errors
from google.genai import types

from config import BASE_DIR, DEFAULT_GEMINI_MODEL


class GeminiServiceError(Exception):
    """Normalized, user-friendly exception for Gemini API failures."""

    def __init__(
        self,
        user_message: str,
        *,
        error_type: str = "unknown",
        status_code: int | None = None,
        raw_detail: str = "",
    ) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.error_type = error_type
        self.status_code = status_code
        self.raw_detail = raw_detail


def _extract_error_detail(exc: Exception) -> str:
    """Safely extract readable error text without leaking secrets."""
    msg = getattr(exc, "message", None) or str(exc)
    return msg[:400]


def map_gemini_exception(exc: Exception, model: str) -> GeminiServiceError:
    """Translate low-level SDK and transport exceptions into helpful user messages."""
    detail = _extract_error_detail(exc)
    lower = detail.lower()

    if isinstance(exc, GeminiServiceError):
        return exc

    if isinstance(exc, ValueError) and "api key" in lower:
        return GeminiServiceError(
            "Missing Gemini API key. Add `GEMINI_API_KEY` to your `.env` file and restart or reload.",
            error_type="missing_key",
            raw_detail=detail,
        )

    # Interactions API specific errors
    if isinstance(exc, (ix_errors.AuthenticationError, ix_errors.PermissionDeniedError)):
        return GeminiServiceError(
            "Invalid or unauthorized Gemini API key. Check `GEMINI_API_KEY` in `.env` and verify it in Google AI Studio.",
            error_type="auth",
            status_code=getattr(exc, "status_code", 401),
            raw_detail=detail,
        )

    if isinstance(exc, ix_errors.RateLimitError):
        return GeminiServiceError(
            f"API quota or rate limit reached for `{model}`. Please wait a moment and retry, "
            "or switch to another model (e.g., `gemini-3.5-flash-lite`) in the sidebar.",
            error_type="quota",
            status_code=429,
            raw_detail=detail,
        )

    if isinstance(exc, ix_errors.NotFoundError):
        return GeminiServiceError(
            f"Model `{model}` is unavailable or not found for this API key. "
            "Select a supported model in the sidebar or update `GEMINI_MODEL` in `.env`.",
            error_type="not_found",
            status_code=404,
            raw_detail=detail,
        )

    if isinstance(exc, ix_errors.BadRequestError):
        if "api key" in lower or "api_key_invalid" in lower:
            return GeminiServiceError(
                "Invalid Gemini API key. Please verify `GEMINI_API_KEY` in your `.env` file.",
                error_type="auth",
                status_code=400,
                raw_detail=detail,
            )
        if "model" in lower and ("not found" in lower or "unsupported" in lower or "invalid" in lower):
            return GeminiServiceError(
                f"Model `{model}` is not supported or invalid. Choose a supported model in the sidebar.",
                error_type="not_found",
                status_code=400,
                raw_detail=detail,
            )
        return GeminiServiceError(
            f"The request could not be processed by Gemini (`{detail}`). Try shortening your input or rephrasing.",
            error_type="bad_request",
            status_code=400,
            raw_detail=detail,
        )

    if isinstance(exc, ix_errors.InternalServerError):
        status = getattr(exc, "status_code", 503)
        return GeminiServiceError(
            f"Model `{model}` is temporarily unavailable due to high demand or a server issue (HTTP {status}). "
            "Please retry in a moment or switch to `gemini-3.5-flash-lite` in the sidebar.",
            error_type="unavailable",
            status_code=status,
            raw_detail=detail,
        )

    if isinstance(exc, (ix_errors.APITimeoutError, ix_errors.APIConnectionError, TimeoutError, ConnectionError)):
        return GeminiServiceError(
            "Network error or timeout while connecting to the Gemini API. "
            "Check your internet connection and try again.",
            error_type="network",
            raw_detail=detail,
        )

    if isinstance(exc, ix_errors.APIStatusError):
        status = getattr(exc, "status_code", None)
        if status in (401, 403):
            return GeminiServiceError(
                "Authentication failed for the Gemini API key. Please check `.env`.",
                error_type="auth",
                status_code=status,
                raw_detail=detail,
            )
        if status == 429:
            return GeminiServiceError(
                f"Rate limit or quota exceeded for `{model}`. Please retry shortly or switch models.",
                error_type="quota",
                status_code=429,
                raw_detail=detail,
            )
        if status and status >= 500:
            return GeminiServiceError(
                f"Gemini service returned an unexpected server error (HTTP {status}) for `{model}`.",
                error_type="unavailable",
                status_code=status,
                raw_detail=detail,
            )

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403) or "api key" in lower:
            return GeminiServiceError(
                "Invalid or unauthorized Gemini API key. Check `GEMINI_API_KEY` in `.env`.",
                error_type="auth",
                status_code=code,
                raw_detail=detail,
            )
        if code == 429 or "quota" in lower or "rate limit" in lower:
            return GeminiServiceError(
                f"API quota or rate limit reached for `{model}`.",
                error_type="quota",
                status_code=429,
                raw_detail=detail,
            )
        if code == 404:
            return GeminiServiceError(
                f"Model `{model}` was not found or is unavailable.",
                error_type="not_found",
                status_code=404,
                raw_detail=detail,
            )

    if "name resolution" in lower or "nodename" in lower or "timed out" in lower or "connection" in lower:
        return GeminiServiceError(
            "Network connectivity issue while reaching Gemini API. Check your internet connection.",
            error_type="network",
            raw_detail=detail,
        )

    return GeminiServiceError(
        f"Unexpected Gemini API error: {detail or exc.__class__.__name__}",
        error_type="unknown",
        raw_detail=detail,
    )


class GeminiClient:
    """Thin, resilient wrapper around `google.genai.Client` Interactions API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 45.0,
    ) -> None:
        load_dotenv(BASE_DIR / ".env", override=False)
        self._api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.default_model = (
            model if model is not None else os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        ).strip() or DEFAULT_GEMINI_MODEL
        self.timeout_seconds = timeout_seconds
        self._client: genai.Client | None = None

    def _ensure_client(self) -> genai.Client:
        if not self._api_key or self._api_key == "YOUR_API_KEY":
            raise GeminiServiceError(
                "Gemini API key is not configured. Please set `GEMINI_API_KEY` in your `.env` file.",
                error_type="missing_key",
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=2, initial_delay=0.8, max_delay=3.0),
                    timeout=int(self.timeout_seconds * 1000),
                ),
            )
        return self._client

    @staticmethod
    def _build_generation_config(thinking_level: str = "low") -> dict[str, Any]:
        # Gemini 4 models and 3.5-flash-lite use thinking_level rather than temperature/top_p
        return {
            "thinking_level": thinking_level,
        }

    def generate_text(
        self,
        *,
        system_instruction: str,
        contents: Any,
        model: str | None = None,
        thinking_level: str = "low",
    ) -> tuple[str, str | None]:
        """Execute a non-streaming interaction and return `(text, interaction_id)`."""
        active_model = (model or self.default_model).strip()
        client = self._ensure_client()
        try:
            interaction = client.interactions.create(
                model=active_model,
                system_instruction=system_instruction,
                input=contents,
                generation_config=self._build_generation_config(thinking_level),
                timeout=self.timeout_seconds,
            )
            text = (interaction.output_text or "").strip()
            if not text:
                raise GeminiServiceError(
                    "Gemini returned an empty response. Please try rephrasing your question.",
                    error_type="empty_response",
                )
            return text, getattr(interaction, "id", None)
        except Exception as exc:
            raise map_gemini_exception(exc, active_model) from exc

    def stream_text(
        self,
        *,
        system_instruction: str,
        contents: Any,
        model: str | None = None,
        thinking_level: str = "low",
    ) -> Iterator[str]:
        """Stream text deltas incrementally from the Gemini Interactions API."""
        active_model = (model or self.default_model).strip()
        client = self._ensure_client()
        emitted = False
        try:
            stream = client.interactions.create(
                model=active_model,
                system_instruction=system_instruction,
                input=contents,
                generation_config=self._build_generation_config(thinking_level),
                stream=True,
                timeout=self.timeout_seconds,
            )
            for event in stream:
                ev_type = getattr(event, "event_type", "")
                if ev_type == "step.delta":
                    delta = getattr(event, "delta", None)
                    if delta is not None and getattr(delta, "type", None) == "text":
                        chunk = getattr(delta, "text", "") or ""
                        if chunk:
                            emitted = True
                            yield chunk
                elif ev_type == "interaction.completed":
                    interaction_obj = getattr(event, "interaction", None)
                    if not emitted and interaction_obj is not None:
                        fallback = getattr(interaction_obj, "output_text", "") or ""
                        if fallback:
                            emitted = True
                            yield fallback
        except Exception as exc:
            raise map_gemini_exception(exc, active_model) from exc

    def generate_structured_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        schema: dict[str, Any],
        model: str | None = None,
        thinking_level: str = "low",
    ) -> dict[str, Any]:
        """Request schema-enforced JSON output and parse it into a Python dictionary."""
        active_model = (model or self.default_model).strip()
        client = self._ensure_client()
        try:
            interaction = client.interactions.create(
                model=active_model,
                system_instruction=system_instruction,
                input=prompt,
                generation_config=self._build_generation_config(thinking_level),
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
                timeout=self.timeout_seconds,
            )
            raw = (interaction.output_text or "").strip()
            if not raw:
                raise GeminiServiceError(
                    "Gemini returned an empty structured response. Please retry.",
                    error_type="empty_response",
                )
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GeminiServiceError(
                "Received malformed structured data from Gemini while generating the quiz. Please try again.",
                error_type="parse_error",
                raw_detail=str(exc),
            ) from exc
        except Exception as exc:
            raise map_gemini_exception(exc, active_model) from exc

    def health_check(self, model: str | None = None) -> tuple[bool, str]:
        """Verify API key and model connectivity with a minimal prompt."""
        active_model = (model or self.default_model).strip()
        try:
            text, _ = self.generate_text(
                system_instruction="Reply with exactly: OK",
                contents="Connection check.",
                model=active_model,
                thinking_level="low",
            )
            return True, f"Connected to `{active_model}` ({text[:40]})"
        except GeminiServiceError as exc:
            return False, exc.user_message
