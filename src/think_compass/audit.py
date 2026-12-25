"""RAW Chain-of-Thought vs. API Summary authenticity auditor.

Commercial APIs sometimes return a third-party rewritten *action summary* (e.g.
"Parsing configuration files...", "I'm checking the test suite...") inside
`reasoning_content` instead of native raw reasoning tokens. Mixing summaries into a
raw CoT stylometry benchmark severely distorts similarity metrics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

from .masking import SENT_SPLIT_RE, WORD_RE, strip_prose, tokenize_words
from .schema import Trajectory, iter_cot_texts

GERUND_OPENER_RE = re.compile(r"^\s*(?:\*\*)?[A-Z][a-z]{2,}ing\b")
IM_VING_RE = re.compile(r"\bi['’]m\s+[a-z]+ing\b", re.IGNORECASE)
BULLET_RE = re.compile(r"(?m)^\s*(?:[-*]|\d+\.)\s+")


@dataclass
class AuditResult:
    """Authenticity report for a collection of reasoning turns."""

    n_turns: int
    total_words: int
    gerund_opener_pct: float
    im_ving_per_10k: float
    mean_sent_len: float
    bullet_pct: float
    is_likely_summary: bool
    verdict: str
    reasons: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_turns": self.n_turns,
            "total_words": self.total_words,
            "gerund_opener_pct": self.gerund_opener_pct,
            "im_ving_per_10k": self.im_ving_per_10k,
            "mean_sent_len": self.mean_sent_len,
            "bullet_pct": self.bullet_pct,
            "is_likely_summary": self.is_likely_summary,
            "verdict": self.verdict,
            "reasons": self.reasons,
        }


def audit_cot_texts(
    texts: Sequence[str],
    gerund_threshold_pct: float = 30.0,
    im_ving_threshold_10k: float = 60.0,
) -> AuditResult:
    """Detect whether a list of CoT strings looks like native raw reasoning or rewritten summaries."""
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return AuditResult(
            n_turns=0,
            total_words=0,
            gerund_opener_pct=0.0,
            im_ving_per_10k=0.0,
            mean_sent_len=0.0,
            bullet_pct=0.0,
            is_likely_summary=False,
            verdict="empty",
            reasons=["No non-empty reasoning turns found."],
        )

    sample = cleaned[:500]
    gerund_hits = sum(1 for t in sample if GERUND_OPENER_RE.match(t))
    gerund_pct = gerund_hits / len(sample) * 100.0

    joined_raw = "\n".join(sample)
    joined_prose = strip_prose(joined_raw)
    words = tokenize_words(joined_prose)
    n_words = max(1, len(words))

    im_ving_rate = len(IM_VING_RE.findall(joined_prose)) / n_words * 10000.0
    sents = [s.strip() for s in SENT_SPLIT_RE.split(joined_prose) if len(s.strip()) >= 3]
    slens = [len(WORD_RE.findall(s)) for s in sents]
    slens = [x for x in slens if x > 0] or [0]
    mean_sent = sum(slens) / len(slens)
    bullet_pct = len(BULLET_RE.findall(joined_raw)) / max(1, joined_raw.count("\n") + 1) * 100.0

    reasons: List[str] = []
    if gerund_pct >= gerund_threshold_pct:
        reasons.append(
            f"High third-person gerund turn openers ({gerund_pct:.1f}% >= {gerund_threshold_pct:.0f}%), typical of action summaries."
        )
    if im_ving_rate >= im_ving_threshold_10k and mean_sent > 16.0 and bullet_pct < 2.0:
        reasons.append(
            f"High first-person progressive narration `I'm <verb>ing` ({im_ving_rate:.1f}/10k >= {im_ving_threshold_10k:.0f}/10k) with uniform prose sentences."
        )

    is_summary = bool(reasons)
    verdict = "likely_summary" if is_summary else "raw_cot"
    if not reasons:
        reasons.append("Passed raw reasoning authenticity checks (low summary gerund & narration signals).")

    return AuditResult(
        n_turns=len(cleaned),
        total_words=len(words),
        gerund_opener_pct=round(gerund_pct, 1),
        im_ving_per_10k=round(im_ving_rate, 1),
        mean_sent_len=round(mean_sent, 1),
        bullet_pct=round(bullet_pct, 1),
        is_likely_summary=is_summary,
        verdict=verdict,
        reasons=reasons,
    )


def audit_cot_records(trajs: Iterable[Trajectory]) -> AuditResult:
    """Convenience wrapper to audit `Trajectory` records directly."""
    return audit_cot_texts(list(iter_cot_texts(trajs)))
