"""用有序筛选骨架和局部排列的独立见证归纳整轮读法。"""

from collections import defaultdict
from itertools import pairwise, product

from fit_crosswoz_turns import TurnLearning, _course, observe_turns, supported_layouts
from pure_integer_ai.experiments.trained_selection_turns import (
    CLOSING, CONNECTOR, CONTEXT, DOMAIN_NAME, MAX_LITERAL_WIDTH, OPENING, PREFERENCE, QUANTITY,
    REQUEST_CUE, turn_key,
)


REQUEST_PREFIXES = (
    "我想", "我还想", "我打算", "我计划", "我要", "想", "想要",
    "麻烦你", "麻烦您", "请你", "请您", "可以为我", "能为我",
)
REQUEST_FORMS = (
    *(prefix + verb for prefix, verb in product(REQUEST_PREFIXES, ("找", "推荐", "介绍"))),
    "有合适的推荐", "有什么好地方", "有什么好的地方", "有什么好推荐", "有哪些推荐",
    "你有什么好的推荐", "你有什么推荐", "你有推荐", "有什么好去处",
)
CONTEXT_FORMS = (
    "想去休息", "我想带女友去", "玩饿了", "我想出去玩", "我想和朋友去", "我想请朋友",
    "带家人出去玩", "想带家人出去玩", "去玩", "出去玩", "逛逛", "办入住", "住一晚",
)
ANCHORS = (REQUEST_CUE, DOMAIN_NAME, QUANTITY)
FIELD_POSITION = 1


def fragment_course(area, limit, position):
    """扩展只在训练中使用的言语角色候选。"""
    words = dict(_course(area, limit, position))
    for role, members in (
        (REQUEST_CUE, REQUEST_FORMS),
        (CONTEXT, CONTEXT_FORMS),
        (CONNECTOR, ("再帮", "接着", "最后", "也", "还想", "并", "并且要", "，然后", "、然后")),
        (PREFERENCE, ("最好能", "最好能有", "希望能", "要求在")),
        (OPENING, ("您好呀", "你好啊", "你好呀", "嗨", "收到", "那", "好的呀") if position == 0 else ()),
        (CLOSING, ("行吗", "如何", "可以", "啊", "啦", "了", "多谢", "谢了") if position == 2 else ("吧", "吗")),
    ):
        words.update((word, role) for word in members)
    return tuple(sorted(words.items(), key=lambda item: (-len(item[0]), item[0])))


def _scopes(roles):
    """划分有序骨架和相邻锚点之间的局部成员。"""
    boundaries = (-1, *(index for index, role in enumerate(roles) if role < OPENING or role in ANCHORS), len(roles))
    anchor_roles = (0, *(roles[index] for index in boundaries[1:-1]), 0)
    local = [()] * len(roles)
    segments = []
    for ordinal, (left, right) in enumerate(pairwise(boundaries)):
        head, tail = anchor_roles[ordinal:ordinal + 2]
        head = FIELD_POSITION if 0 < head < OPENING else head
        tail = FIELD_POSITION if 0 < tail < OPENING else tail
        phase = min(2, sum(0 < role < OPENING for role in anchor_roles[:ordinal + 1]))
        gap = roles[left + 1:right]
        scope = head, tail, phase
        segments.append((*scope, gap))
        for offset, role in enumerate(gap, left + 1):
            local[offset] = (*scope, role,
                             roles[offset - 1] if offset > left + 1 else 0,
                             roles[offset + 1] if offset + 1 < right else 0)
        if right < len(roles):
            local[right] = (tail, phase)
    return anchor_roles[1:-1], tuple(segments), tuple(local)


def learn_fragments(observations, support):
    """投影见过的排列，核对骨架、局部次序及词形有独立供证。"""
    shapes, skeletons, segments = set(), defaultdict(set), defaultdict(set)
    members = defaultdict(lambda: defaultdict(set))
    for dialogue, _, domain, limit, parts in observations:
        roles = tuple(role for role, *_ in parts)
        skeleton, gaps, locations = _scopes(roles)
        frame = domain, limit
        shapes.add((*frame, roles))
        skeletons[frame, skeleton].add(dialogue)
        for scope in gaps:
            segments[frame, scope].add(dialogue)
        for scope, (*_, word) in zip(locations, parts, strict=True):
            if word:
                members[frame, scope][word].add(dialogue)

    adopted = {}
    for domain, limit, roles in sorted(shapes):
        frame = domain, limit
        skeleton, gaps, locations = _scopes(roles)
        count = min(len(skeletons[frame, skeleton]), *(len(segments[frame, scope]) for scope in gaps))
        if count < support:
            continue
        parts, witnesses = [], []
        for ordinal, (role, scope) in enumerate(zip(roles, locations, strict=True)):
            words = members.get((frame, scope), {})
            choices = tuple(word for word, dialogs in sorted(words.items()) if len(dialogs) >= support)
            if not choices and role >= OPENING:
                break
            parts.append((role, choices))
            witnesses.extend((ordinal, word, len(words[word])) for word in choices)
        if (len(parts) == len(roles)
                and sum(max(map(len, words), default=0) for _, words in parts) <= MAX_LITERAL_WIDTH):
            adopted[turn_key(domain, limit, parts)] = count, tuple(witnesses)
    return adopted


def fit_fragments(aligned, forms, areas, support):
    """同时保留新课程的整轮对照和局部排列组合。"""
    observations = observe_turns(aligned, forms, areas, fragment_course)
    whole_turns = {turn_key(domain, limit, parts): (count, witnesses)
                   for domain, limit, parts, count, witnesses in supported_layouts(observations, support)}
    return whole_turns, TurnLearning(learn_fragments(observations, support), observations)
