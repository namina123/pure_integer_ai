"""用整数图中的词形成员和有序角色读取局部属性问句。"""

from dataclasses import dataclass

from pure_integer_ai.cognition.understanding.query_open_roles import pack_record
from pure_integer_ai.experiments.trained_property_context import _read_members, _valid_units


CONSTRUCTION_GRAPH, CONSTRUCTION_USE = 93293, 93294
WORD, CONSTRUCTION = 1, 2
LITERAL, SUBJECT, ATTRIBUTE = 1, 2, 3
INTERROGATIVE, ENDING, INTERROGATIVE_ATTRIBUTE, PROPERTY_WORD, OPENING = 4, 5, 6, 7, 8
VALUE_REQUEST, TYPED_HEAD, CONNECTOR = 9, 10, 11
WORD_ROLES = (INTERROGATIVE, ENDING, PROPERTY_WORD, OPENING, VALUE_REQUEST, TYPED_HEAD, CONNECTOR)


def _contains(values, word):
    """核对当前整数序列是否包含整个词形。"""
    return any(values[start:start + len(word)] == word for start in range(len(values) - len(word) + 1))


@dataclass(frozen=True, slots=True)
class PropertyConstruction:
    """保存规范属性、可选指称域和有序成分。"""

    attribute: tuple[int, ...]
    domain: int
    parts: tuple[tuple[int, ...], ...]
    key: tuple[int, ...]

    def spans(self, values, subject, words):
        """按原序核对跨度，只有完整覆盖才产生读法。"""
        states = ((0, ()),)
        for role, *literal in self.parts:
            if role == SUBJECT:
                choices = (subject,)
            elif role in (*WORD_ROLES, INTERROGATIVE_ATTRIBUTE):
                family, = literal
                word_role = INTERROGATIVE if role == INTERROGATIVE_ATTRIBUTE else role
                choices = words[word_role, family]
            else:
                choices = (tuple(literal),)
            if role in (INTERROGATIVE_ATTRIBUTE, PROPERTY_WORD):
                span_role = ATTRIBUTE
            else:
                span_role = LITERAL if role in WORD_ROLES and role != TYPED_HEAD else role
            states = tuple((start + len(units), (*prior, (span_role, start, start + len(units))))
                           for start, prior in states for units in choices
                           if values[start:start + len(units)] == units)
            if not states:
                break
        return tuple(layout for end, layout in states if end == len(values))


@dataclass(frozen=True, slots=True)
class TrainedPropertyConstructions:
    """只读训练图，运行时仅用词形、角色及顺序边。"""

    identity: tuple[int, ...]
    words: tuple[tuple[tuple[int, int], tuple[tuple[int, ...], ...]], ...]
    rules: tuple[PropertyConstruction, ...]

    def matches(self, values, subjects, blocked, *, typed=None):
        """收集闭合构造及来源身份，当前实体候选由同一图入口提供。"""
        if not 2 <= len(values) <= 256 or any(_contains(values, word) for word in blocked):
            return
        words = dict(self.words)
        mentions = {surface for surface, _, _ in subjects if _contains(values, surface)}
        for rule in self.rules:
            reference_type = next((part[1] for part in rule.parts if part[0] == TYPED_HEAD), 0)
            if typed is not None and typed != bool(reference_type):
                continue
            choices = subjects if (SUBJECT,) in rule.parts else ((((), (), ()),) if not mentions else ())
            for subject, target, alias in choices:
                if subject and any(not _contains(subject, other) for other in mentions):
                    continue
                for layout in rule.spans(values, subject, words):
                    source = pack_record(CONSTRUCTION_USE, self.identity, rule.key)
                    yield subject, rule.attribute, layout, target, alias, rule.domain, source, reference_type


def read_property_constructions(db, parent, *, typed=False, composed=False):
    """从图的物理成员重建词形和构造并核对角色闭合。"""
    table = "property_role_composition" if composed else (
        "typed_property_construction" if typed else "property_construction")
    key, members = _read_members(db, table, CONSTRUCTION_GRAPH, parent)
    if not key:
        return None
    words, rules = {}, []
    for tag, header, *parts in members:
        if tag == (WORD,):
            role, family = header
            units, = parts
            if (role not in WORD_ROLES or family < 1 or not 1 <= len(units) <= 32 or not _valid_units(units)
                    or (role == TYPED_HEAD and (not (typed or composed) or len(units) > 20))
                    or (role == CONNECTOR and (not composed or len(units) > 12))):
                raise ValueError("属性构造词形成员非法")
            words.setdefault((role, family), set()).add(units)
        elif tag == (CONSTRUCTION,):
            attribute, *layout = parts
            domain, = header
            rule_key = pack_record(CONSTRUCTION_GRAPH, tag, header, *parts)
            rules.append(PropertyConstruction(attribute, domain, tuple(layout), rule_key))
        else:
            raise ValueError("属性构造图成员类型不明")
    for rule in rules:
        roles = tuple(part[0] for part in rule.parts if part)
        heads = roles.count(TYPED_HEAD)
        if (not _valid_units(rule.attribute) or rule.domain < 0 or not 2 <= len(roles) <= 12
                or len(roles) != len(rule.parts) or roles[-1] != ENDING or roles.count(ENDING) != 1
                or OPENING in roles[1:] or heads > 1 or (not composed and heads != int(typed))
                or (heads and (rule.domain < 1 or SUBJECT in roles)) or (composed and rule.domain < 1)
                or roles.count(SUBJECT) > 1
                or sum(roles.count(role) for role in (ATTRIBUTE, INTERROGATIVE_ATTRIBUTE, PROPERTY_WORD)) != 1
                or sum(roles.count(role) for role in (INTERROGATIVE, INTERROGATIVE_ATTRIBUTE, VALUE_REQUEST)) != 1):
            raise ValueError("属性构造角色或局部次序未闭合")
        for role, *units in rule.parts:
            if role in (LITERAL, ATTRIBUTE) and _valid_units(units):
                continue
            if role == SUBJECT and not units:
                continue
            word_role = INTERROGATIVE if role == INTERROGATIVE_ATTRIBUTE else role
            if word_role in WORD_ROLES and len(units) == 1 and (word_role, units[0]) in words:
                continue
            raise ValueError("属性构造词形或角色非法")
    if not words or not rules:
        raise ValueError("属性构造缺词形或规则")
    ordered_words = tuple((role, tuple(sorted(units))) for role, units in sorted(words.items()))
    return TrainedPropertyConstructions(key, ordered_words, tuple(rules))
