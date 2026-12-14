"""Hash of everything that is sent to the LLM for a fixed map (prompts, schemas, place list)."""

from __future__ import annotations

import hashlib
import json

from clarify_nav import llm_direct, llm_grounding
from clarify_nav.semantic_map import SemanticMap


def prompt_sha256(smap: SemanticMap) -> str:
    """Frozen together with the dev-tuned parameters, so prompts cannot change before the test."""
    parts = [
        llm_grounding.GROUND_SYSTEM,
        llm_grounding.NOLIST_NOTE,
        llm_grounding.ground_schema(),
        llm_direct.SYSTEM,
        llm_direct.LAST,
        llm_direct.schema(),
        llm_grounding.places_block(smap),
    ]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
