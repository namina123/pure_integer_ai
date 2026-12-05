"""从紧邻的公开问答归纳筛选后的属性续问。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
import re

from fit_crosswoz_selection import ALLOWED, AREAS, FIELDS, ORDINARY_SUPPORT, numeric, units
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_selection_graph import ENTITY
from pure_integer_ai.experiments.trained_selection_details import (
    ADDRESS, DIRECTORY_VALUE, DISHES, DURATION, ENTITY_LIST, HOTEL_TYPE, HOURS,
    MAX_DETAIL_FIELDS, NEARBY_ATTRACTION,
    NEARBY_HOTEL, NEARBY_RESTAURANT, PROPERTY, QUESTION, REFERENCE, SUBWAY, TARGET_DOMAINS,
    TELEPHONE, VALUE_KINDS, VICINITY, WORD_LIST, detail_turn_key, joined_properties,
)
from pure_integer_ai.experiments.trained_selection_turns import (
    CLOSING, CONNECTOR, DOMAIN_NAME, MAX_LITERAL_WIDTH, MEMBER, OPENING, REQUEST_CUE,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


DIRECTORY_FIELDS = {
    "地址": (ADDRESS, ("地址", "位置", "具体位置", "在哪里", "在哪儿", "在哪")),
    "电话": (TELEPHONE, ("电话", "电话号码", "联系电话", "联系方式", "联系号码")),
    "营业时间": (HOURS, ("营业时间", "开门时间", "营业时段", "几点营业", "什么时间营业")),
    "酒店类型": (HOTEL_TYPE, ("类型", "酒店类型", "档次", "类别")),
    "推荐菜": (DISHES, ("推荐菜", "招牌菜", "特色菜", "拿手菜")),
    "周边景点": (NEARBY_ATTRACTION, ("景点", "旅游景点", "景区")),
    "周边酒店": (NEARBY_HOTEL, ("酒店", "宾馆", "住宿")),
    "周边餐馆": (NEARBY_RESTAURANT, ("餐馆", "餐厅", "饭馆", "吃饭的地方")),
    "游玩时间": (DURATION, ("游玩时间", "游玩时长", "玩多久", "游玩多久", "游玩多长时间")),
    "地铁": (SUBWAY, ("地铁站", "地铁", "最近的地铁站")),
}
FIELD_IDS = {name: entry[0] for name, entry in (FIELDS | DIRECTORY_FIELDS).items()}
MISSING = frozenset(("", "-", "--", "无", "暂无", "未知", "暂无信息", "暂无电话", "无电话", "无地址"))
DELIVERY_ACTS = frozenset(("Inform", "Recommend"))
NUMBER = re.compile(r"(?<![0-9])[0-9]+(?:\.[0-9]+)?(?![0-9])")
PHONE_VALUES = re.compile(r"[0-9]+(?:[-－][0-9]+)*")
QUESTION_PUNCT = frozenset("？?")
WEAK_REQUESTS = frozenset(("有", "你有", "你知道", "知道", "把", "请把", "麻烦把"))
LIST_QUESTIONS = frozenset(("有", "还有", "都"))
QUESTION_WORDS = (
    "多少", "多少钱", "多钱", "几分", "多少分", "多久", "多长时间", "几点", "什么", "啥", "哪",
    "在哪", "在哪儿", "在哪里", "哪儿", "哪里", "哪边", "哪个", "哪一个", "哪些", "哪几个", "哪几家",
    "怎么样", "怎样", "咋样", "是什么", "是啥", "有啥", "有什么", "有哪些", "有没有",
    "还有哪些", "还有什么", "还有啥", "都有哪些", "都有什么", "都有啥", "有", "还有", "都",
)
QUESTION_PROPERTIES = frozenset(("在哪", "在哪儿", "在哪里", "几点营业", "什么时间营业",
                                  "玩多久", "游玩多久", "游玩多长时间"))


@dataclass(frozen=True, slots=True)
class DetailLearning:
    """保留可挂载布局与可逐条重读的训练观察。"""

    layouts: tuple
    observations: tuple
    stats: Counter


def directory_rows(catalog, entities):
    """把已核验目录编为类型化属性和按源位置排列的邻接边。"""
    identities = {}
    for key in entities:
        (entity, domain), name = unpack_record(key, ENTITY)
        identities[domain, name] = entity
    rows = []
    for domain, name, line, checksum, properties in catalog:
        entity = identities.get((domain, name))
        if entity is None:
            continue
        for slot, (field, _) in DIRECTORY_FIELDS.items():
            value = properties.get(slot)
            kind = VALUE_KINDS[field]
            if not value:
                continue
            if kind == ENTITY_LIST:
                raw = tuple(identities.get((TARGET_DOMAINS[field], units(member)), 0) for member in value)
                # 空位保留原目录位置，包括重复而无法独立交付的成员。
                seen = {0, entity}
                targets = []
                for target in raw:
                    targets.append(0 if target in seen else target)
                    seen.add(target)
                if not any(targets):
                    continue
                members = (tuple(targets),)
            elif kind == WORD_LIST:
                members = tuple(units(member) for member in dict.fromkeys(value) if member not in MISSING)
                if not members:
                    continue
            else:
                if value in MISSING or (field == TELEPHONE and not PHONE_VALUES.search(value)):
                    continue
                members = (units(value),)
            rows.append(pack_record(DIRECTORY_VALUE, (entity, field, kind, line),
                                    tuple(bytes.fromhex(checksum)), *members))
    return tuple(rows)


def _course(area, slot):
    """课程提供语义角色候选，所有采用和词形替换需要公开观察。"""
    nouns = {"景点": ("景点", "景区"), "酒店": ("酒店", "宾馆"), "餐馆": ("餐馆", "餐厅", "饭馆")}[area]
    domain_words = tuple(head + noun for head, noun in product(("", "这家", "这个", "该", "那家"), nouns))
    aliases = (FIELDS[slot][2] if slot in FIELDS else DIRECTORY_FIELDS[slot][1])
    if slot == "地址":
        aliases = (*aliases, "在哪边", "在哪个位置")
    words = {
        OPENING: ("那", "那么", "另外", "还有", "再", "然后", "嗯", *(
            head + mark for head, mark in product(
                ("哦", "嗯", "恩", "好", "好啊", "好呀", "好吧", "好的", "好的啊", "行", "行啊", "行吧",
                 "可以", "可以啊", "不错", "也行", "也可以", "那好吧", "那好", "是吗", "谢谢", "多谢"),
                ("，", ",", "。", "！", "！ ", "？")))),
        REQUEST_CUE: ("请问", "我想问一下", "想问一下", "我想知道", "我想了解", "能告诉我", "请告诉我", "告诉我",
                      "能否告诉我", "可以告诉我", "可否告诉我", "麻烦告诉我", "说一下", "查一下", "帮我查一下",
                      "能帮我查一下", "麻烦帮我查一下", "帮我看看", "能给我", "给我", "发给我", "能发一下",
                      "帮我发一下", "给我说一下", "你知道", "知道", "你有", "告诉我一下", "告诉我好吗",
                      "可以告诉我吗", "告诉我吧", "帮我查查", "能提供", "有", "麻烦把", "请把", "把"),
        DOMAIN_NAME: domain_words,
        REFERENCE: ("它", "它家", "他家", "这家", "那家", "这家店", "这个店", "该店", "这个地方", "这地方",
                    "这儿", "那儿", "这里", "那里", "这个", "那个", "此处"),
        CONNECTOR: ("的", "是", "为", "就", "也", "在", "里", "属于", "是个", "是一家", "是一个", "具体", "其他",
                    "别的", "其它", "个", "家", "比较", "一下"),
        PROPERTY: aliases,
        QUESTION: QUESTION_WORDS,
        VICINITY: ("周边", "附近", "周围", "四周", "旁边") if FIELD_IDS[slot] in TARGET_DOMAINS else (),
        CLOSING: tuple(particle + mark for particle, mark in product(
            ("", "吗", "么", "嘛", "不", "呢", "啊", "呀", "了", "吧", "好吗"),
            ("？", "?", "。", "！", "!", "")) if particle or mark),
    }
    return tuple(sorted({(role, word) for role, values in words.items() for word in values},
                        key=lambda pair: (-len(pair[1]), pair[0], pair[1])))


def _read_question(raw, course, nearby, property_roles=(PROPERTY,)):
    """返回完整原序读法，作用域外文本不进入可复用成员。"""
    if not 1 <= len(raw) <= MAX_LITERAL_WIDTH:
        return None
    stack = [(0, ())]
    matches = []
    properties = frozenset(property_roles)
    group = len(properties) > 1
    while stack:
        start, parts = stack.pop()
        roles = tuple(item[0] for item in parts)
        if start == len(raw):
            if (properties.issubset(roles) and roles.count(VICINITY) == nearby
                    and (not group or joined_properties(roles, properties))
                    and (raw[-1] in QUESTION_PUNCT or raw.rstrip("。！!").endswith(("呢", "吗", "么", "嘛", "不"))
                         or any((role in properties and raw[left:right] in QUESTION_PROPERTIES)
                                or (role == REQUEST_CUE and raw[left:right] not in WEAK_REQUESTS)
                                or (role == QUESTION and raw[left:right] not in LIST_QUESTIONS)
                                for role, left, right in parts))):
                matches.append(parts)
            continue
        if len(parts) >= 14:
            continue
        for role, word in course.get(raw[start], ()):
            end = start + len(word)
            if (not raw.startswith(word, start)
                    or (role == CLOSING and end != len(raw))
                    or (role == OPENING and any(existing != OPENING for existing in roles))
                    or (role in (REFERENCE, DOMAIN_NAME) and any(
                        existing in (REFERENCE, DOMAIN_NAME) for existing in roles))
                    or ((role in properties or role == VICINITY) and role in roles)):
                continue
            stack.append((end, (*parts, (role, start, end))))
    if not matches or (group and len({tuple(role for role, _, _ in parts if role in properties)
                                      for parts in matches}) != 1):
        return None
    return min(matches, key=lambda parts: (
        -int(any(role == DOMAIN_NAME for role, _, _ in parts)), len(parts),
        tuple((left - right, role) for role, left, right in parts),
    ))


def _stated_value(slot, value, labels, reply):
    """核对同一目录值的答复标注和实际交付原文。"""
    if not labels or value is None:
        return None
    if slot in FIELDS:
        _, unit, _ = FIELDS[slot]
        expected = numeric(value)
        if (expected is not None and len(set(labels)) == 1
                and numeric(labels[0].removesuffix(unit)) == expected
                and any(numeric(match[0]) == expected for match in NUMBER.finditer(reply))):
            return (str(value),)
    elif isinstance(value, list):
        if all(label in value and label in reply and label not in MISSING for label in labels):
            return tuple(dict.fromkeys(labels))
    elif value not in MISSING:
        if slot == "电话":
            def numbers(text):
                return tuple(part.replace("-", "").replace("－", "") for part in PHONE_VALUES.findall(text))

            expected = numbers(value)
            spoken = numbers(reply)
            if (expected and len(labels) == 1 and numbers(labels[0]) == expected
                    and any(spoken[i:i + len(expected)] == expected for i in range(len(spoken)))):
                return (value,)
        elif set(labels) == {value} and value in reply:
            return (value,)
    return None


def grounded_details(dialogues, catalog, stats, *, multiple=False):
    """沿紧邻答复核对同一对象与全部请求的目录字段。"""
    by_area = {name: {} for name in AREAS}
    areas = {entry[0]: name for name, entry in AREAS.items()}
    for domain, name, line, checksum, properties in catalog:
        by_area[areas[domain]].setdefault("".join(map(chr, name)), []).append((line, checksum, properties))
    for identifier, dialogue in sorted(dialogues.items()):
        messages = dialogue["messages"]
        for turn in range(1, len(messages) - 1):
            prior, current, following = messages[turn - 1:turn + 2]
            if (prior["role"], current["role"], following["role"]) != ("sys", "usr", "sys"):
                continue
            requests = {(area, slot) for act, area, slot, _ in current["dialog_act"] if act == "Request"}
            minimum, maximum = (2, MAX_DETAIL_FIELDS) if multiple else (1, 1)
            areas_requested = {area for area, _ in requests}
            if not minimum <= len(requests) <= maximum or len(areas_requested) != 1:
                continue
            area, = areas_requested
            slots = tuple(sorted(slot for _, slot in requests))
            if area not in AREAS or any(slot not in FIELD_IDS for slot in slots):
                continue
            domain = AREAS[area][0]
            if any((slot in FIELDS and slot not in ALLOWED[domain])
                   or (multiple and FIELD_IDS[slot] in TARGET_DOMAINS) for slot in slots) or any(
                act in ("Inform", "Select") and (where != area or prop != "名称")
                for act, where, prop, _ in current["dialog_act"]
            ):
                continue
            stats["detail_eligible"] += 1
            names = {(where, value) for act, where, prop, value in prior["dialog_act"]
                     if act in DELIVERY_ACTS and prop == "名称" and where in AREAS and isinstance(value, str)
                     and value and value in prior["content"]}
            if len(names) != 1:
                continue
            where, name = next(iter(names))
            if where != area or any(value != name for act, _, prop, value in current["dialog_act"]
                                    if act == "Inform" and prop == "名称"):
                continue
            if any(other != name for act, adv_area, prop, other in following["dialog_act"]
                   if act in DELIVERY_ACTS and adv_area == area and prop == "名称"):
                continue
            rows = by_area[area].get(name, ())
            if len(rows) != 1:
                continue
            line, checksum, attributes = rows[0]
            if multiple:
                stats["detail_subject"] += 1
            answers = {slot: [] for slot in slots}
            for act, where, prop, value in following["dialog_act"]:
                if act in DELIVERY_ACTS and where == area and prop in answers and isinstance(value, str):
                    answers[prop].append(value)
            values = tuple(_stated_value(slot, attributes.get(slot), answers[slot], following["content"])
                           for slot in slots)
            if None in values:
                continue
            stats["detail_grounded"] += 1
            yield identifier, turn, area, domain, line, checksum, slots, values, current["content"]


def learn_details(dialogues, catalog):
    """用不同来源会话和对象支持每个位置的原序关系。"""
    courses, observations, stats = {}, [], Counter()
    for identifier, turn, area, domain, line, checksum, (slot,), (values,), raw in grounded_details(
            dialogues, catalog, stats):
        field = FIELD_IDS[slot]
        if (area, slot) not in courses:
            first = defaultdict(list)
            for role, word in _course(area, slot):
                first[word[0]].append((role, word))
            courses[area, slot] = first
        spans = _read_question(raw, courses[area, slot], field in TARGET_DOMAINS)
        if spans is None:
            continue
        parts = tuple((role, start, end, units(raw[start:end])) for role, start, end in spans)
        scope = domain if any(role == DOMAIN_NAME for role, *_ in parts) else 0
        observations.append((identifier, turn, domain, line, checksum, scope, field, parts, values))
    layouts = adopt_details(observations, reuse_members=True)
    stats.update(detail_observations=len(observations), detail_layouts=len(layouts))
    return DetailLearning(layouts, tuple(observations), stats)


def _member_context(scope, field, roles, ordinal, ending):
    """在属性或域的许可内复用同一邻接位置的词形。"""
    role = roles[ordinal]
    left = roles[ordinal - 1] if ordinal else 0
    right = roles[ordinal + 1] if ordinal + 1 < len(roles) else 0
    if role == CONNECTOR:
        return scope, field, roles, ordinal, ending
    if role == DOMAIN_NAME:
        meaning = scope
    elif role in (PROPERTY, QUESTION, REQUEST_CUE):
        meaning = field
    else:
        meaning = ending if role == CLOSING else 0
    return role, meaning, left, right


def adopt_details(observations, *, reuse_members):
    """只采用观察过的完整角色序，为每个词形保存独立支持数。"""
    supporters, members = defaultdict(set), defaultdict(lambda: defaultdict(set))
    for identifier, _, domain, line, _, scope, field, parts, _ in observations:
        roles = tuple(role for role, *_ in parts)
        ending = 0
        if roles[-1] == CLOSING:
            ending = int(any(unit in parts[-1][3] for unit in units("？?吗么嘛呢不")))
        layout = scope, field, roles, ending
        witness = identifier, domain, line
        supporters[layout].add(witness)
        for ordinal, (_, _, _, word) in enumerate(parts):
            context = _member_context(*layout[:3], ordinal, ending) if reuse_members else (layout, ordinal)
            members[context][word].add(witness)

    def counts(witnesses):
        return len({row[0] for row in witnesses}), len({row[1:] for row in witnesses})

    choices = {}
    for context, words in members.items():
        choices[context] = tuple((word, count, subjects) for word, support in sorted(words.items())
                                 for count, subjects in (counts(support),)
                                 if min(count, subjects) >= ORDINARY_SUPPORT)
    layouts = {}
    for layout, witnesses in sorted(supporters.items()):
        count, subjects = counts(witnesses)
        if min(count, subjects) < ORDINARY_SUPPORT:
            continue
        scope, field, roles, ending = layout
        groups = tuple(choices[_member_context(scope, field, roles, ordinal, ending)
                               if reuse_members else (layout, ordinal)] for ordinal in range(len(roles)))
        parts = tuple((role, tuple(word for word, *_ in group)) for role, group in zip(roles, groups, strict=True))
        if (all(words for _, words in parts)
                and sum(max(map(len, words)) for _, words in parts) <= MAX_LITERAL_WIDTH):
            proof = tuple((ordinal, word, dialogs, objects) for ordinal, group in enumerate(groups)
                          for word, dialogs, objects in group)
            key = detail_turn_key(scope, field, parts)
            layouts[key] = key, count, subjects, proof
    return tuple(layouts[key] for key in sorted(layouts))


def write_detail_evidence(db, learning):
    """账本保留训练来源行、原始跨度、答复值与采用依据。"""
    db.executescript(
        "CREATE TABLE detail_observation(dialogue TEXT,turn INTEGER,domain INTEGER,line INTEGER,source BLOB,scope INTEGER,"
        "field INTEGER,parts BLOB,answer BLOB,PRIMARY KEY(dialogue,turn)) STRICT;"
        "CREATE TABLE detail_layout(key BLOB PRIMARY KEY,dialogs INTEGER,subjects INTEGER) STRICT;"
        "CREATE TABLE detail_member(layout BLOB,ordinal INTEGER,units BLOB,dialogs INTEGER,subjects INTEGER,"
        "PRIMARY KEY(layout,ordinal,units)) STRICT;"
    )
    db.executemany("INSERT INTO detail_observation VALUES(?,?,?,?,?,?,?,?,?)", (
        (dialogue, turn, domain, line, bytes.fromhex(source), scope, field,
         encode_integer_tuple(pack_record(MEMBER, *(pack_record(MEMBER, (role, start, end), word)
                                                    for role, start, end, word in parts))),
         encode_integer_tuple(pack_record(DIRECTORY_VALUE, *(units(value) for value in values))))
        for dialogue, turn, domain, line, source, scope, field, parts, values in learning.observations))
    db.executemany("INSERT INTO detail_layout VALUES(?,?,?)", (
        (encode_integer_tuple(key), count, subjects) for key, count, subjects, _ in learning.layouts))
    db.executemany("INSERT INTO detail_member VALUES(?,?,?,?,?)", (
        (encode_integer_tuple(key), ordinal, encode_integer_tuple(word), count, subjects)
        for key, _, _, members in learning.layouts for ordinal, word, count, subjects in members))
