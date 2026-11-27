"""Confidence-weighted jersey votes for one track and for one entity.

A number is assigned only when it has at least ``min_votes`` supporting reads
and its confidence weight is at least ``min_vote_ratio`` of the weight of every
accepted read. Anything weaker leaves ``jersey_number`` as ``None``. Ties do
not pick a winner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class NumberRead:
    """One accepted OCR observation of a jersey digit."""

    number: int
    confidence: float


@dataclass(frozen=True)
class VoteResult:
    """The vote for one track or one entity.

    ``jersey_number`` is ``None`` when the threshold is not met. ``jersey_votes``
    is the number of reads that supported the assigned digit, or 0 when no
    digit is assigned. ``vote_share`` is the winning weight divided by the
    total weight, and stays available when the vote is rejected so a caller
    can see why.
    """

    jersey_number: int | None
    jersey_confidence: float | None
    jersey_votes: int
    vote_share: float


def filter_reads(
    reads: Sequence[NumberRead],
    *,
    min_confidence: float,
    min_number: int,
    max_number: int,
) -> list[NumberRead]:
    """Drop reads that are too weak or outside the jersey range.

    ``0`` and three-digit values never reach this list when the OCR parser did
    its job. The filter is a second gate so a custom backend cannot vote with
    a number the configuration does not allow.
    """

    kept: list[NumberRead] = []
    for read in reads:
        if isinstance(read.number, bool) or not isinstance(read.number, int):
            continue
        if read.number < min_number or read.number > max_number:
            continue
        confidence = float(read.confidence)
        if not math.isfinite(confidence) or confidence < min_confidence:
            continue
        kept.append(NumberRead(number=int(read.number), confidence=confidence))
    return kept


def weighted_vote(
    reads: Sequence[NumberRead],
    *,
    min_votes: int,
    min_vote_ratio: float,
) -> VoteResult:
    """Vote with confidence as the weight.

    The winning number needs ``min_votes`` reads and a weight share of at
    least ``min_vote_ratio``. Two numbers with the same weight produce no
    assignment. An empty list produces no assignment.
    """

    grouped: dict[int, list[float]] = {}
    for read in reads:
        grouped.setdefault(int(read.number), []).append(float(read.confidence))
    if not grouped:
        return VoteResult(None, None, 0, 0.0)
    total_weight = sum(sum(scores) for scores in grouped.values())
    ranking = sorted(
        grouped.items(),
        key=lambda item: (-sum(item[1]), -len(item[1]), item[0]),
    )
    number, scores = ranking[0]
    weight = sum(scores)
    votes = len(scores)
    share = (weight / total_weight) if total_weight > 0.0 else 0.0
    tied = False
    if len(ranking) > 1:
        second_weight = sum(ranking[1][1])
        tied = math.isclose(second_weight, weight, rel_tol=0.0, abs_tol=1e-9)
    if tied or votes < min_votes or share < min_vote_ratio:
        return VoteResult(None, None, 0, share)
    return VoteResult(
        jersey_number=number,
        jersey_confidence=weight / votes,
        jersey_votes=votes,
        vote_share=share,
    )
