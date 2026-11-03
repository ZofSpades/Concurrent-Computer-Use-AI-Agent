"""Cost optimizer - decides when inference is worth the cost.

Rules:
1. No intent or frame -> do not infer.
2. Idle (no new frame and no new intent for idle_timeout) -> do not infer.
3. Same frame hash + same intent, within cache_ttl -> skip (cache hit).
4. Rate limit -> at most max_inferences_per_second calls.
"""

import logging
import time
from typing import Dict, Optional, Tuple

from ..core.buffers import Frame, Intent
from ..core.config import InferenceConfig

logger = logging.getLogger(__name__)

# Rough token and price estimates for cost reporting (USD).
IMAGE_TOKENS = 1100
SYSTEM_TOKENS = 450
OUTPUT_TOKENS_EST = 120


class CostOptimizer:
    """Gates inference calls and tracks estimated API cost."""

    def __init__(self, config: InferenceConfig, prices: Optional[Dict[str, float]] = None):
        self.config = config
        self.prices = prices or {
            "input_per_million": 3.0,
            "cached_input_per_million": 0.30,
            "output_per_million": 15.0,
        }

        self.last_inference_time = 0.0
        self.idle_since: Optional[float] = None
        self.inference_cache: Dict[str, float] = {}  # key -> time cached

        # metrics
        self.api_calls = 0
        self.cache_hits = 0
        self.idle_skips = 0
        self.rate_limited = 0
        self.no_intent_skips = 0
        self.tokens_in_est = 0
        self.tokens_cached_est = 0
        self.tokens_out_est = 0
        self.cost_usd_est = 0.0

    def _cache_key(self, frame: Frame, intent: Intent) -> str:
        # The intent version is part of the key, so a new or repeated command
        # always runs even if the frame did not change.
        frame_key = frame.hash or frame.id
        return f"{frame_key}:{intent.version}:{intent.text.strip().lower()}"

    def _cache_valid(self, key: str, now: float) -> bool:
        cached_time = self.inference_cache.get(key)
        return cached_time is not None and (now - cached_time) < self.config.cache_ttl

    async def should_infer(self, frame: Optional[Frame], intent: Optional[Intent]) -> Tuple[bool, str]:
        """Decide if inference should run now."""
        # Rule 1: need a frame and an intent.
        if frame is None:
            self.no_intent_skips += 1
            return False, "no frame"
        if intent is None or not intent.text or len(intent.text.strip()) < 3:
            self.no_intent_skips += 1
            return False, "no intent"

        now = time.time()

        # Rule 2: idle detection. Activity = latest of frame time and intent time.
        last_activity = max(frame.timestamp, intent.timestamp)
        if now - last_activity > self.config.idle_timeout:
            if self.idle_since is None:
                self.idle_since = now
            if now - self.idle_since > self.config.idle_timeout:
                self.idle_skips += 1
                return False, "idle"
        else:
            self.idle_since = None

        # Rule 3: cache hit (same frame + same intent, recently handled).
        key = self._cache_key(frame, intent)
        if self._cache_valid(key, now):
            self.cache_hits += 1
            return False, "cache hit"

        # Rule 4: rate limit.
        min_interval = 1.0 / max(1, self.config.max_inferences_per_second)
        if now - self.last_inference_time < min_interval:
            self.rate_limited += 1
            return False, "rate limited"

        return True, "ok"

    async def record_inference(self, frame: Frame, intent: Intent, elapsed: float):
        """Record a finished inference: update cache and cost estimates."""
        now = time.time()
        key = self._cache_key(frame, intent)
        self.last_inference_time = now
        self.inference_cache[key] = now

        # Drop old cache entries.
        self.inference_cache = {
            k: t for k, t in self.inference_cache.items() if now - t < max(self.config.cache_ttl, 5.0)
        }

        # Estimate tokens and cost.
        text_tokens = max(1, len(intent.text) // 4)
        output_tokens = min(OUTPUT_TOKENS_EST, max(20, int(elapsed * 100) + 30))
        if self.config.use_prompt_caching:
            cached = SYSTEM_TOKENS
            fresh = IMAGE_TOKENS + text_tokens
        else:
            cached = 0
            fresh = SYSTEM_TOKENS + IMAGE_TOKENS + text_tokens

        self.api_calls += 1
        self.tokens_in_est += fresh
        self.tokens_cached_est += cached
        self.tokens_out_est += output_tokens
        self.cost_usd_est += (
            fresh * self.prices["input_per_million"]
            + cached * self.prices["cached_input_per_million"]
            + output_tokens * self.prices["output_per_million"]
        ) / 1_000_000

    def get_metrics(self) -> dict:
        return {
            "api_calls": self.api_calls,
            "cache_hits": self.cache_hits,
            "idle_skips": self.idle_skips,
            "rate_limited": self.rate_limited,
            "no_intent_skips": self.no_intent_skips,
            "tokens_in_est": self.tokens_in_est,
            "tokens_cached_est": self.tokens_cached_est,
            "tokens_out_est": self.tokens_out_est,
            "cost_usd_est": round(self.cost_usd_est, 6),
        }
