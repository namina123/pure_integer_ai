"""从训练观察归纳能与不同筛选主体组合的外围分句。"""

from collections import defaultdict
from typing import NamedTuple

from fit_crosswoz_turns import supported_layouts
from pure_integer_ai.experiments.trained_selection_turns import (
    CLOSING, CONNECTOR, CONTEXT, LEADING_CLAUSE, MAX_LITERAL_WIDTH, MAX_PART_WIDTH, MAX_TURN_PARTS, OPENING,
    TRAILING_CLAUSE, turn_key,
)


CLAUSE_BOUNDARIES = frozenset((ord(mark),) for mark in "，,。！!")
STATEMENT_ENDS = frozenset((ord(mark),) for mark in "。！!")
THANKS = tuple(map(ord, "谢谢"))
COURTESY_BOUNDARIES = frozenset((ord(mark),) for mark in "，,")


class ClauseLearning(NamedTuple):
    """外围组合图和能够从原始跨度重验的观察。"""

    layouts: dict
    observations: tuple


def split_clauses(parts):
    """只移出明确停顿前的寒暄或背景，以及完整句尾标点或致谢。"""
    left = 0
    for index, (role, _, _, _, word) in enumerate(parts):
        if role in (OPENING, CONTEXT):
            continue
        if role == CONNECTOR and word in CLAUSE_BOUNDARIES and index and parts[index - 1][0] in (OPENING, CONTEXT):
            left = index + 1
            continue
        break
    right = len(parts)
    if parts[-1][0] == CLOSING and parts[-1][-1] in STATEMENT_ENDS:
        right -= 1
    if (right >= left + 2 and parts[right - 1][0] == CLOSING and parts[right - 1][-1] == THANKS
            and parts[right - 2][0] == CONNECTOR and parts[right - 2][-1] in COURTESY_BOUNDARIES):
        right -= 2
    return parts[:left], parts[left:right], parts[right:]


def _surface(parts):
    """按原序拼接已分出的字面，空侧仍参与有无计数。"""
    return tuple(value for part in parts for value in part[-1])


def learn_clauses(observations, support):
    """以主体边缘为授权点，外围借用须有多个主体排列的重复证据。"""
    cores, evidence = [], []
    contexts = defaultdict(lambda: defaultdict(set))
    shapes = defaultdict(lambda: defaultdict(set))
    for dialogue, turn, domain, limit, parts in observations:
        leading, body, trailing = split_clauses(parts)
        shape = tuple(part[0] for part in body)
        first, last = _surface(leading), _surface(trailing)
        if max(len(first), len(last)) > MAX_PART_WIDTH:
            continue
        cores.append((dialogue, turn, domain, limit, body))
        evidence.append((dialogue, turn, domain, limit, len(leading), len(trailing)))
        for side, edge, word in ((LEADING_CLAUSE, shape[0], first), (TRAILING_CLAUSE, shape[-1], last)):
            key = domain, limit, side, edge
            contexts[key][word].add(dialogue)
            shapes[key][word].add(shape)
    approved = {
        key: tuple(sorted((word, len(dialogues)) for word, dialogues in options.items()
                          if len(dialogues) >= support and len(shapes[key][word]) >= 2))
        for key, options in contexts.items()
    }
    result = {}
    for domain, limit, body, count, witnesses in supported_layouts(cores, support):
        left = approved[domain, limit, LEADING_CLAUSE, body[0][0]]
        right = approved[domain, limit, TRAILING_CLAUSE, body[-1][0]]
        if not left or not right:
            continue
        leading, trailing = (tuple(word for word, _ in side) for side in (left, right))
        head = ((LEADING_CLAUSE, leading),) if any(leading) else ()
        tail = ((TRAILING_CLAUSE, trailing),) if any(trailing) else ()
        parts = (*head, *body, *tail)
        if (parts == body or len(parts) > MAX_TURN_PARTS
                or sum(max(map(len, words), default=0) for _, words in parts) > MAX_LITERAL_WIDTH):
            continue
        members = []
        if head:
            members.extend((0, word, dialogs) for word, dialogs in left)
        members.extend((index + len(head), word, dialogs) for index, word, dialogs in witnesses)
        if tail:
            members.extend((len(parts) - 1, word, dialogs) for word, dialogs in right)
        result[turn_key(domain, limit, parts)] = count, tuple(members)
    return ClauseLearning(result, tuple(evidence))
