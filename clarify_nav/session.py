"""One interactive robot session (demo, ROS node): command in, questions out, goal out.

Uses the same grounders and dialogue loop as the experiments, with live LLM calls allowed.
"""

from __future__ import annotations

from .config import Config
from .llm import LLMClient
from .llm_grounding import interpret_answer
from .policy import AnswerFn, Condition, DialogueResult
from .question import Question, parse_answer
from .runner import Grounders, run_case
from .semantic_map import SemanticMap


class Session:
    """Runs dialogues for one condition. If the LLM is unreachable, TF-IDF takes over."""

    def __init__(
        self, cfg: Config, smap: SemanticMap, cond: Condition, llm_cache: str | None = None
    ) -> None:
        self.cfg, self.smap, self.cond = cfg, smap, cond
        self.uses_llm = cond.selector == "llm" or cond.source.startswith("llm")
        # llm_cache: record this session's responses in their own file (default: the shared cache)
        self.client = LLMClient(cfg.llm, cache_path=llm_cache) if self.uses_llm else None
        self.grounders = Grounders(smap, cfg, self.client)

    def run(self, command: str, answer_fn: AnswerFn) -> DialogueResult:
        """One dialogue."""
        self.grounders = Grounders(self.smap, self.cfg, self.client)  # retry the LLM every time
        return run_case(command, self.cond, self.cfg, self.smap, self.grounders, answer_fn)

    def parse(self, text: str, q: Question) -> str | None:
        """Free-text answer -> option value, ``None`` ("I don't know") or ``INVALID``."""
        if self.client is not None and q.attr != "name":
            return interpret_answer(text, q, self.smap, self.client)
        return parse_answer(text, q, self.smap)
