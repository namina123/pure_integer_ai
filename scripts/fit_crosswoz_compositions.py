"""从已学习的骨架和原位片段形成未见过的完整筛选排列。"""

from collections import defaultdict
from itertools import product

from fit_crosswoz_fragments import _scopes
from pure_integer_ai.cognition.shared.selection_program import MAX_CONDITIONS
from pure_integer_ai.experiments.trained_selection_turns import (
    DOMAIN_NAME, MAX_LITERAL_WIDTH, MAX_PART_WIDTH, MAX_TURN_PARTS, OPENING, QUANTITY, REQUEST_CUE, turn_key,
)


def _valid_skeleton(skeleton):
    """交付所需的请求和域各出现一次，字段保持原身份和顺序。"""
    fields = tuple(role for role in skeleton if role < OPENING)
    return (skeleton.count(REQUEST_CUE) == skeleton.count(DOMAIN_NAME) == 1
            and skeleton.count(QUANTITY) <= 1 and 1 <= len(fields) <= MAX_CONDITIONS)


def _join(skeleton, gaps):
    """交错恢复片段和骨架，不对承重锚点重排。"""
    return (*tuple(role for gap, anchor in zip(gaps, skeleton) for role in (*gap, anchor)), *gaps[-1])


def learn_compositions(observations, support):
    """仅组合已证骨架原位的片段，词形仍按同域、数量和局部作用域取证。"""
    seen = set()
    frames, scopes = defaultdict(set), defaultdict(set)
    positions = defaultdict(set)
    members = defaultdict(lambda: defaultdict(set))

    for dialogue, _, domain, limit, parts in observations:
        roles = tuple(role for role, *_ in parts)
        frame = domain, limit
        seen.add((frame, roles))
        skeleton, segments, locations = _scopes(roles)
        if not _valid_skeleton(skeleton):
            continue
        frames[frame, skeleton].add(dialogue)
        for index, segment in enumerate(segments):
            scopes[frame, segment].add(dialogue)
            positions[frame, skeleton, index].add(segment)
        for location, (*_, word) in zip(locations, parts, strict=True):
            if word:
                members[frame, location][word].add(dialogue)

    adopted = {}
    for (frame, skeleton), dialogues in sorted(frames.items()):
        if len(dialogues) < support:
            continue
        choices = tuple(tuple(segment for segment in sorted(positions[frame, skeleton, index])
                              if len(scopes[frame, segment]) >= support)
                        for index in range(len(skeleton) + 1))
        for segments in product(*choices):
            roles = _join(skeleton, tuple(segment[-1] for segment in segments))
            if len(roles) > MAX_TURN_PARTS or (frame, roles) in seen:
                continue
            _, _, locations = _scopes(roles)
            parts, witnesses = [], []
            for ordinal, (role, location) in enumerate(zip(roles, locations, strict=True)):
                if role < OPENING:
                    parts.append((role, ()))
                    continue
                words = members.get((frame, location), {})
                approved = tuple(word for word, dialogs in sorted(words.items())
                                 if len(dialogs) >= support and len(word) <= MAX_PART_WIDTH)
                if not approved:
                    break
                parts.append((role, approved))
                witnesses.extend((ordinal, word, len(words[word])) for word in approved)
            if (len(parts) == len(roles)
                    and sum(max(map(len, words), default=0) for _, words in parts) <= MAX_LITERAL_WIDTH):
                count = min(len(dialogues), *(len(scopes[frame, segment]) for segment in segments))
                adopted[turn_key(*frame, parts)] = count, tuple(witnesses)
    return adopted
