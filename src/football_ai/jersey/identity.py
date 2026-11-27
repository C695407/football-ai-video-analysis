"""Canonical player keys from voted jersey numbers.

``T0-#10`` is team 0 wearing 10. ``T?-#10`` is a voted number whose team was
not clustered. ``E<entity_id>`` is a player whose number was not accepted.

When ``merge_same_team_jersey`` is true, entities that share a known ``team_id``
and the same accepted number become one player. Two entities that appear in
the same frame are never merged, including transitively through a component:
a component is not united with another when any member of one co-occurs with
any member of the other. Unknown teams are not merged, because a missing
``team_id`` is not evidence that two number 10s play for the same club.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from football_ai.jersey.voting import VoteResult


@dataclass(frozen=True)
class EntityObservation:
    """One cross-shot entity and the vote computed from its tracks."""

    entity_id: int
    team_id: int | None
    frames: frozenset[int]
    track_ids: frozenset[int]
    decision: VoteResult


@dataclass(frozen=True)
class PlayerIdentity:
    """One canonical player written to ``identities.json``."""

    player_key: str
    team_id: int | None
    jersey_number: int | None
    jersey_confidence: float | None
    jersey_votes: int
    entity_ids: tuple[int, ...]
    track_ids: tuple[int, ...]
    frames_seen: int

    def to_dict(self) -> dict[str, object]:
        confidence = self.jersey_confidence
        if confidence is not None:
            confidence = round(float(confidence), 6)
        return {
            "player_key": self.player_key,
            "team_id": self.team_id,
            "jersey_number": self.jersey_number,
            "jersey_confidence": confidence,
            "jersey_votes": self.jersey_votes,
            "entity_ids": list(self.entity_ids),
            "track_ids": list(self.track_ids),
            "frames_seen": self.frames_seen,
        }


def build_player_key(team_id: int | None, jersey_number: int | None, entity_id: int) -> str:
    """Return the canonical key for one player.

    A missing number always uses ``E<entity_id>``, even when the team is known.
    A known number with no team uses ``T?``.
    """

    if jersey_number is None:
        return f"E{int(entity_id)}"
    team = "T?" if team_id is None else f"T{int(team_id)}"
    return f"{team}-#{int(jersey_number)}"


def cooccurrence_from_frames(frames: Sequence[Sequence[int]]) -> dict[int, set[int]]:
    """Map each entity to the entities that share at least one frame with it.

    Each inner sequence is the set of entity ids visible together. An entity
    is not recorded as co-occurring with itself.
    """

    conflicts: dict[int, set[int]] = {}
    for group in frames:
        unique = sorted({int(entity_id) for entity_id in group})
        for entity_id in unique:
            conflicts.setdefault(entity_id, set())
        for index, left in enumerate(unique):
            for right in unique[index + 1 :]:
                conflicts[left].add(right)
                conflicts[right].add(left)
    return conflicts


def associate_identities(
    entities: Sequence[EntityObservation],
    *,
    merge_same_team_jersey: bool,
    cooccurrence: Mapping[int, set[int]] | None = None,
) -> tuple[list[PlayerIdentity], int]:
    """Build canonical players and the count of entities absorbed by a merge.

    ``merged_entities_count`` is the number of extra entities folded into a
    player (a group of three contributes 2). A co-occurrence conflict leaves
    the entities separate, so they do not increase the count. When several
    separate players would otherwise share one key, the component with the
    lowest entity id keeps ``T0-#10`` and the others are suffixed ``-E<id>``.
    """

    conflicts = cooccurrence or {}
    parent = {entity.entity_id: entity.entity_id for entity in entities}
    by_id = {entity.entity_id: entity for entity in entities}

    def find(entity_id: int) -> int:
        while parent[entity_id] != entity_id:
            parent[entity_id] = parent[parent[entity_id]]
            entity_id = parent[entity_id]
        return entity_id

    def component_ids(root: int) -> list[int]:
        return [entity_id for entity_id in list(parent) if find(entity_id) == root]

    def components_conflict(left_root: int, right_root: int) -> bool:
        left_ids = component_ids(left_root)
        right_ids = set(component_ids(right_root))
        for entity_id in left_ids:
            if conflicts.get(entity_id, set()) & right_ids:
                return True
        return False

    if merge_same_team_jersey:
        buckets: dict[tuple[int, int], list[EntityObservation]] = {}
        for entity in entities:
            number = entity.decision.jersey_number
            if number is None or entity.team_id is None:
                continue
            buckets.setdefault((int(entity.team_id), int(number)), []).append(entity)
        for group in buckets.values():
            pairs: list[tuple[int, int, int]] = []
            ordered = sorted(group, key=lambda item: item.entity_id)
            for index, left in enumerate(ordered):
                for right in ordered[index + 1 :]:
                    frames = len(left.frames) + len(right.frames)
                    pairs.append((-frames, left.entity_id, right.entity_id))
            pairs.sort()
            for _frames, left_id, right_id in pairs:
                left_root = find(left_id)
                right_root = find(right_id)
                if left_root == right_root or components_conflict(left_root, right_root):
                    continue
                parent[right_root] = left_root

    components: dict[int, list[EntityObservation]] = {}
    for entity in entities:
        components.setdefault(find(entity.entity_id), []).append(by_id[entity.entity_id])

    plain_groups: dict[str, list[list[EntityObservation]]] = {}
    unrecognized: list[EntityObservation] = []
    for component in components.values():
        number = _shared_number(component)
        if number is None:
            unrecognized.extend(component)
            continue
        team = _shared_team(component)
        plain = build_player_key(team, number, min(item.entity_id for item in component))
        plain_groups.setdefault(plain, []).append(component)

    identities: list[PlayerIdentity] = []
    merged = 0
    for plain, grouped in plain_groups.items():
        grouped.sort(key=lambda component: min(item.entity_id for item in component))
        for index, component in enumerate(grouped):
            entity_ids = tuple(sorted(item.entity_id for item in component))
            key = plain if index == 0 else f"{plain}-E{entity_ids[0]}"
            merged += max(0, len(component) - 1)
            identities.append(_identity(key, component))
    for entity in unrecognized:
        identities.append(_identity(f"E{entity.entity_id}", [entity]))
    identities.sort(key=lambda item: (item.jersey_number is None, item.jersey_number or 0, item.player_key))
    return identities, merged


def _shared_number(component: Sequence[EntityObservation]) -> int | None:
    numbers = {item.decision.jersey_number for item in component}
    numbers.discard(None)
    if len(numbers) != 1:
        return None
    return int(next(iter(numbers)))


def _shared_team(component: Sequence[EntityObservation]) -> int | None:
    teams = {item.team_id for item in component}
    if len(teams) == 1:
        team = next(iter(teams))
        return None if team is None else int(team)
    return None


def _identity(player_key: str, component: Sequence[EntityObservation]) -> PlayerIdentity:
    votes = 0
    weight = 0.0
    number: int | None = _shared_number(component)
    frames: set[int] = set()
    tracks: set[int] = set()
    for entity in component:
        frames.update(int(frame) for frame in entity.frames)
        tracks.update(int(track_id) for track_id in entity.track_ids)
        decision = entity.decision
        if number is None or decision.jersey_number != number:
            continue
        votes += int(decision.jersey_votes)
        if decision.jersey_confidence is not None and decision.jersey_votes:
            weight += float(decision.jersey_confidence) * int(decision.jersey_votes)
    confidence = (weight / votes) if votes else None
    if number is None:
        votes = 0
        confidence = None
    return PlayerIdentity(
        player_key=player_key,
        team_id=_shared_team(component),
        jersey_number=number,
        jersey_confidence=confidence,
        jersey_votes=votes,
        entity_ids=tuple(sorted(item.entity_id for item in component)),
        track_ids=tuple(sorted(tracks)),
        frames_seen=len(frames),
    )
