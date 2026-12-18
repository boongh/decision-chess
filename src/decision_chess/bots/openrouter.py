"""OpenRouter Decisions API (`/api/v1/decisions`) client and DecisionModelBot adapter."""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import httpx
import yaml

from decision_chess.bots.base import BotAdapter, MoveResult
from decision_chess.representations import PRIMARY_TRACK, format_position

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"


def resolve_env_key(key_name: str = "OPENROUTER_API_KEY", env_path: Path | None = None) -> str | None:
    """Resolve an API key from ``os.environ``, falling back to a local ``.env`` file."""
    val = os.environ.get(key_name)
    if val:
        return val.strip()

    candidate = env_path or Path(".env")
    if not candidate.is_file():
        return None

    for raw_line in candidate.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() != key_name:
            continue
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        return v or None
    return None


class DecisionAPIError(RuntimeError):
    """Raised when a decision model API request fails or returns an unusable answer."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Serializable configuration for an OpenRouter System 1 decision model."""

    bot_id: str
    slug: str
    tier: str = "free"
    free: bool = False
    input_price_per_m: float = 0.0
    modalities: list[str] = field(default_factory=lambda: ["text"])
    state_format: str = "string"  # "string" | "messages"
    notes: str = ""
    enabled: bool = True


def load_model_specs(
    config_path: str | Path,
    *,
    free_only: bool = False,
    bot_ids: list[str] | None = None,
) -> list[ModelSpec]:
    """Load decision model specs from YAML with optional free-only or ID filter."""
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    allowed = set(bot_ids) if bot_ids else None
    specs: list[ModelSpec] = []
    for entry in data.get("models", []):
        spec = ModelSpec(
            bot_id=entry["bot_id"],
            slug=entry["slug"],
            tier=str(entry.get("tier", "unknown")),
            free=bool(entry.get("free", False)),
            input_price_per_m=float(entry.get("input_price_per_m", 0.0)),
            modalities=list(entry.get("modalities", ["text"])),
            state_format=str(entry.get("state_format", "string")),
            notes=str(entry.get("notes", "")),
            enabled=bool(entry.get("enabled", True)),
        )
        if not spec.enabled:
            continue
        if free_only and not spec.free:
            continue
        if allowed is not None and spec.bot_id not in allowed:
            continue
        specs.append(spec)
    return specs


@dataclass(slots=True)
class ChoiceResponse:
    """Parsed single-question `choice` response from OpenRouter Decisions API."""

    choice: str
    probabilities: dict[str, float] | None
    confidence: float | None
    latency_ms: float
    cost_usd: float
    input_tokens: int
    output_tokens: int
    provider: str | None = None
    raw_id: str | None = None


class OpenRouterDecisionsClient:
    """HTTP client for OpenRouter's `POST /api/v1/decisions` endpoint."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint: str = OPENROUTER_DECISIONS_URL,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        app_title: str = "decision-chess",
    ) -> None:
        self.api_key = api_key if api_key is not None else resolve_env_key("OPENROUTER_API_KEY")
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.app_title = app_title
        self._client: httpx.Client | None = None

    def open(self) -> None:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout_s)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-Title": self.app_title,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def decide_choice(
        self,
        *,
        model: str,
        state: str | list[dict[str, Any]],
        instructions: str,
        criteria: dict[str, str],
        question_key: str = "best_move",
    ) -> ChoiceResponse:
        """Send one `choice` decision request and return parsed choice + telemetry."""
        if self._client is None:
            self.open()
        assert self._client is not None

        payload = {
            "model": model,
            "state": state,
            "questions": {
                question_key: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._client.post(
                    self.endpoint,
                    headers=self._headers(),
                    json=payload,
                )
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 8.0))
                    continue
                raise DecisionAPIError(f"Network error calling {model}: {exc}") from exc

            latency_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                delay = self._compute_retry_delay(resp, attempt)
                time.sleep(delay)
                continue

            if resp.status_code >= 400:
                snippet = resp.text[:400].strip()
                raise DecisionAPIError(
                    f"OpenRouter HTTP {resp.status_code} for {model}: {snippet}"
                )

            data = resp.json()
            return self._parse_choice_response(
                data=data,
                model=model,
                question_key=question_key,
                valid_options=set(criteria.keys()),
                latency_ms=latency_ms,
            )

        raise DecisionAPIError(f"Exhausted retries calling {model}: {last_err}")

    @staticmethod
    def _compute_retry_delay(resp: httpx.Response, attempt: int) -> float:
        retry_after = resp.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, min(float(retry_after), 65.0))
            except ValueError:
                pass

        # OpenRouter free-tier 429s expose X-RateLimit-Reset (epoch ms) in headers or JSON metadata.
        reset_raw = resp.headers.get("X-RateLimit-Reset")
        if reset_raw is None and resp.status_code == 429:
            try:
                meta_headers = (
                    resp.json().get("error", {}).get("metadata", {}).get("headers", {})
                )
                reset_raw = meta_headers.get("X-RateLimit-Reset")
            except ValueError:
                reset_raw = None

        if reset_raw is not None:
            try:
                reset_val = float(reset_raw)
                reset_epoch_s = reset_val / 1000.0 if reset_val > 1e11 else reset_val
                wait_s = reset_epoch_s - time.time() + 1.0
                if 0.0 < wait_s <= 65.0:
                    return wait_s
            except ValueError:
                pass

        return min(2.0**attempt, 16.0)

    @staticmethod
    def _parse_choice_response(
        *,
        data: dict[str, Any],
        model: str,
        question_key: str,
        valid_options: set[str],
        latency_ms: float,
    ) -> ChoiceResponse:
        answers = data.get("answers")
        if not isinstance(answers, dict) or question_key not in answers:
            raise DecisionAPIError(
                f"Malformed response from {model}: missing answers[{question_key!r}]"
            )
        ans = answers[question_key]
        if ans.get("type") == "refusal":
            raise DecisionAPIError(f"Model {model} refused question: {ans}")

        raw_probs = ans.get("probabilities")
        probs: dict[str, float] | None = None
        if isinstance(raw_probs, dict) and raw_probs:
            probs = {str(k): float(v) for k, v in raw_probs.items() if str(k) in valid_options}

        choice = ans.get("choice")
        if (choice is None or str(choice) not in valid_options) and probs:
            choice = max(probs.items(), key=lambda kv: kv[1])[0]

        if choice is None or str(choice) not in valid_options:
            raise DecisionAPIError(
                f"Model {model} returned invalid choice {choice!r} "
                f"(not in {len(valid_options)} legal options)"
            )

        usage = data.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        cost_usd = float(usage.get("cost") or 0.0)
        confidence = float(ans["confidence"]) if ans.get("confidence") is not None else None

        return ChoiceResponse(
            choice=str(choice),
            probabilities=probs,
            confidence=confidence,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider=data.get("provider"),
            raw_id=data.get("id"),
        )


class DecisionModelBot(BotAdapter):
    """Plays chess zero-shot by querying an OpenRouter System 1 decision model."""

    def __init__(
        self,
        bot_id: str,
        model_slug: str,
        *,
        track: str = PRIMARY_TRACK,
        state_format: str = "string",
        client: OpenRouterDecisionsClient | None = None,
        api_key: str | None = None,
        endpoint: str = OPENROUTER_DECISIONS_URL,
        timeout_s: float = 30.0,
    ) -> None:
        super().__init__(bot_id)
        self.model_slug = model_slug
        self.track = track
        self.state_format = state_format
        self._owns_client = client is None
        self._client = client or OpenRouterDecisionsClient(
            api_key=api_key,
            endpoint=endpoint,
            timeout_s=timeout_s,
        )

    def open(self) -> None:
        self._client.open()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def select_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: random.Random,
    ) -> MoveResult:
        if len(legal_moves) == 1:
            mv = legal_moves[0]
            return MoveResult(move=mv, latency_ms=0.0, probs={mv.uci(): 1.0}, cost_usd=0.0)

        formatted = format_position(board, legal_moves, track=self.track)
        state_payload: str | list[dict[str, Any]] = (
            [{"role": "user", "content": formatted.state}]
            if self.state_format == "messages"
            else formatted.state
        )
        resp = self._client.decide_choice(
            model=self.model_slug,
            state=state_payload,
            instructions=formatted.instructions,
            criteria=formatted.criteria,
        )

        chosen_move = formatted.label_to_move[resp.choice]
        probs_uci: dict[str, float] | None = None
        if resp.probabilities is not None:
            probs_uci = {
                formatted.label_to_move[label].uci(): prob
                for label, prob in resp.probabilities.items()
                if label in formatted.label_to_move
            }

        return MoveResult(
            move=chosen_move,
            latency_ms=resp.latency_ms,
            probs=probs_uci,
            cost_usd=resp.cost_usd,
            meta={
                "model_slug": self.model_slug,
                "track": self.track,
                "confidence": resp.confidence,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "provider": resp.provider,
                "raw_id": resp.raw_id,
            },
        )
