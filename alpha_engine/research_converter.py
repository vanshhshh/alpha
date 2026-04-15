from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from alpha_engine.utils import LOOKBACKS


@dataclass(slots=True)
class ResearchAlpha:
    idea: str
    expression: str
    concept_tag: str
    template_type: str


class ResearchIdeaConverter:
    def __init__(self, parser) -> None:
        self.parser = parser

    def convert_idea(self, idea: str) -> ResearchAlpha | None:
        normalized_idea = self._normalize_text(idea)
        if not normalized_idea:
            return None

        components: list[str] = []
        concepts: list[str] = []
        template_type = "research_template"

        if self._contains_any(normalized_idea, ("volume spike", "volume surge", "unusual volume", "relative volume")):
            components.append(self._volume_spike_expression(10))
            concepts.append("volume")

        if self._contains_any(normalized_idea, ("reversal", "mean reversion", "revert", "contrarian")):
            components.append("(-delta(close, 1))")
            concepts.append("reversal")

        if self._contains_any(normalized_idea, ("momentum", "trend", "follow through", "breakout")):
            components.append("delta(close, 5)")
            concepts.append("momentum")

        if self._contains_any(normalized_idea, ("volatility", "volatile", "dispersion")):
            components.append("stddev(returns, 20)")
            concepts.append("volatility")

        if self._contains_any(normalized_idea, ("vwap", "price dislocation", "gap to vwap")):
            components.append("(close - vwap)")
            concepts.append("reversal")

        if not components:
            expression = "rank(ts_rank((close - ts_delay(close, 20)), 60))"
            return ResearchAlpha(
                idea=idea,
                expression=self.parser.to_brain_expression(expression),
                concept_tag="momentum",
                template_type=template_type,
            )

        payload = self._combine_components(components, normalized_idea)
        expression = f"rank({payload})"
        if not self.parser.is_valid(expression):
            return None

        concept_tag = self._resolve_concept(concepts)
        return ResearchAlpha(
            idea=idea,
            expression=self.parser.to_brain_expression(expression),
            concept_tag=concept_tag,
            template_type=template_type,
        )

    def convert_ideas(self, ideas: Sequence[str]) -> list[ResearchAlpha]:
        converted: list[ResearchAlpha] = []
        seen: set[str] = set()
        for idea in ideas:
            research_alpha = self.convert_idea(idea)
            if research_alpha is None or research_alpha.expression in seen:
                continue
            seen.add(research_alpha.expression)
            converted.append(research_alpha)
        return converted

    def _combine_components(self, components: list[str], normalized_idea: str) -> str:
        if len(components) == 1:
            return components[0]
        if self._contains_any(normalized_idea, ("leads to", "drives", "predicts", "with", "under")):
            return " * ".join(components[:2])
        return " + ".join(components[:2])

    def _resolve_concept(self, concepts: list[str]) -> str:
        if not concepts:
            return "hybrid"
        unique = list(dict.fromkeys(concepts))
        if len(unique) == 1:
            return unique[0]
        return "hybrid"

    def _volume_spike_expression(self, preferred_lookback: int) -> str:
        lookback = preferred_lookback if preferred_lookback in LOOKBACKS else 10
        return f"(volume / ts_mean(volume, {lookback}))"

    @staticmethod
    def _normalize_text(idea: str) -> str:
        return re.sub(r"\s+", " ", idea.strip().lower())

    @staticmethod
    def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
        return any(pattern in text for pattern in patterns)
