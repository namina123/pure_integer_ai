"""从已对齐的训练话轮学习可重组的整轮角色成员。"""

from collections import defaultdict
from itertools import product
from typing import NamedTuple

from pure_integer_ai.experiments.trained_selection_graph import SelectionRule
from pure_integer_ai.experiments.trained_selection_turns import (
    CLOSING, CONNECTOR, CONTEXT, DOMAIN_NAME, MAX_LITERAL_WIDTH, MAX_TURN_PARTS, OPENING, PREFERENCE, QUANTITY,
    REQUEST_CUE, turn_key,
)


ROLE_COURSE = {
    OPENING: ("你好", "您好", "好的", "好", "嗯呢", "嗯", "谢谢"),
    CONTEXT: (
        "吃完饭", "游玩结束后", "游玩结束", "玩完之后", "休息好了", "吃完饭后", "晚上", "今天", "明天",
        "我想去游玩", "想去游玩", "我想去酒店住宿", "想去住宿", "我想去吃饭", "想去吃饭",
        "我想请客户吃饭", "我想和家人出去吃饭", "接下来", "我想去", "我想找", "我想带女朋友去",
        "我想带女朋友找", "游玩", "去游玩", "住宿", "入住", "吃饭", "去吃饭", "用餐", "去用餐",
    ),
    PREFERENCE: (
        "我希望", "我们希望", "我希望是", "希望", "最好是", "最好", "还希望", "要求是", "要求",
        "我想要", "想要", "再", "要",
    ),
    CONNECTOR: ("，", ",", "。", "、", "！", "!", "；", " ", "的", "而且", "并且", "且", "然后", "还要"),
    CLOSING: ("吗", "么", "呢", "吧", "呗", "呀", "好吗", "可以吗", "谢谢", "就行", "就可以", "。", "！", "？", "!", "?"),
}
DOMAIN_COURSE = {
    "景点": ("景点", "旅游景点"),
    "酒店": ("酒店", "宾馆"),
    "餐馆": ("餐馆", "餐厅", "饭店"),
}
REQUEST_PREFIXES = ("", "请", "帮我", "请帮我", "能帮我", "你能帮我", "可以帮我", "您能帮我",
                    "给我", "给", "请给我", "能给我", "可以给我", "麻烦帮我", "帮忙", "再帮我")
REQUEST_VERBS = ("推荐一下", "推荐", "找一下", "找", "介绍一下", "介绍")
REQUEST_COURSE = (
    *(prefix + verb for prefix, verb in product(REQUEST_PREFIXES, REQUEST_VERBS) if prefix or verb.startswith("推荐")),
    "有推荐的", "有推荐", "有什么推荐", "有什么好的推荐", "有什么好的建议", "有什么建议",
    "求推荐", "有没有", "你知道哪家", "您知道哪家", "哪家", "哪个", "哪里有", "有哪家",
)
QUANTITY_COURSE = {1: ("一个", "一家", "一处", "个", "家"), 3: ("几家", "几个")}


class TurnLearning(NamedTuple):
    """模型关系和可按训练会话重验的采用账本。"""

    layouts: dict
    observations: tuple


def _course(area, limit, position):
    """为各范围提出词形假设，显式约束域名、数量与前后位置。"""
    words = {word: role for role, candidates in ROLE_COURSE.items() if role not in (OPENING, CLOSING)
             for word in candidates}
    if position == 0:
        words.update((word, OPENING) for word in ROLE_COURSE[OPENING])
    if position == 2:
        words.update((word, CLOSING) for word in ROLE_COURSE[CLOSING])
    words.update((word, DOMAIN_NAME) for word in DOMAIN_COURSE[area])
    words.update((word, REQUEST_CUE) for word in REQUEST_COURSE)
    words.update((word, QUANTITY) for word in QUANTITY_COURSE[limit])
    if limit == 3:
        words.update((word, REQUEST_CUE) for word in ("哪些", "有哪些"))
    return tuple(sorted(words.items(), key=lambda item: (-len(item[0]), item[0])))


def _parts(rule, courses, spans):
    """从原始间隙和已证条件恢复连续角色跨度，完全对齐才保留。"""
    parts = []
    for ordinal, gap in enumerate(rule.gaps):
        position = min(ordinal, 1) if ordinal < len(rule.slots) else 2
        course = courses[rule.domain, rule.limit, position]
        raw = "".join(map(chr, gap))
        start = spans[ordinal - 1][1] if ordinal else 0
        cursor = 0
        while cursor < len(gap):
            match = next(((word, role) for word, role in course if raw.startswith(word, cursor)), None)
            if match is None:
                return ()
            word, role = match
            end = cursor + len(word)
            parts.append((role, position, start + cursor, start + end, gap[cursor:end]))
            cursor = end
        if ordinal < len(rule.slots):
            left, right, _, _ = spans[ordinal]
            parts.append((rule.slots[ordinal], position, left, right, ()))
    roles = {role for role, _, _, _, word in parts if word}
    return tuple(parts) if {REQUEST_CUE, DOMAIN_NAME} <= roles else ()


def _member_scopes(parts):
    """字面成员按条件组相对位置和直接相邻角色统计独立供证。"""
    roles = (0, *(part[0] for part in parts), 0)
    return tuple((roles[index], role, roles[index + 2], position)
                 for index, (role, position, *_) in enumerate(parts))


def observe_turns(aligned, learned_forms, areas, course):
    """用给定课程为已对齐条件查找完整、连续的角色观察。"""
    courses = {(info[0], limit, position): course(area, limit, position)
               for area, info in areas.items() for limit in (1, 3) for position in range(3)}
    observations = []
    for dialogue, turn, key, spans in aligned:
        if not all(form in learned_forms for _, _, form, _ in spans):
            continue
        rule = SelectionRule.from_key(key)
        parts = _parts(rule, courses, spans)
        if parts and len(parts) <= MAX_TURN_PARTS:
            observations.append((dialogue, turn, rule.domain, rule.limit, parts))
    return tuple(observations)


def learn_turns(aligned, learned_forms, areas, support):
    """从条件对齐提取角色观察，归纳有独立证据的整轮布局。"""
    observations = observe_turns(aligned, learned_forms, areas, _course)
    layouts = {turn_key(domain, limit, choices): (count, witnesses)
               for domain, limit, choices, count, witnesses in supported_layouts(observations, support)}
    return TurnLearning(layouts, observations)


def supported_layouts(observations, support):
    """在同域与义务下统计布局和各邻接位置的独立会话。"""
    layouts = defaultdict(set)
    words = defaultdict(lambda: defaultdict(set))
    for dialogue, _, domain, limit, parts in observations:
        shape = tuple(part[0] for part in parts)
        scopes = _member_scopes(parts)
        layouts[domain, limit, shape].add(dialogue)
        for scope, (*_, word) in zip(scopes, parts, strict=True):
            if word:
                words[domain, limit, scope][word].add(dialogue)
    for (domain, limit, shape), members in sorted(layouts.items()):
        if len(members) < support:
            continue
        fields = sum(role < OPENING for role in shape)
        ordinal, scaffold = 0, []
        for role in shape:
            position = 2 if ordinal == fields else min(ordinal, 1)
            scaffold.append((role, position, 0, 0, ()))
            ordinal += int(role < OPENING)
        choices, witnesses = [], []
        for index, scope in enumerate(_member_scopes(scaffold)):
            local = words[domain, limit, scope]
            role = shape[index]
            if role < OPENING:
                choices.append((role, ()))
                continue
            approved = tuple(sorted(word for word, dialogs in local.items() if len(dialogs) >= support))
            if not approved:
                break
            choices.append((role, approved))
            witnesses.extend((index, word, len(local[word])) for word in approved)
        if (len(choices) == len(shape)
                and sum(max(map(len, group), default=0) for _, group in choices) <= MAX_LITERAL_WIDTH):
            yield domain, limit, tuple(choices), len(members), tuple(witnesses)
