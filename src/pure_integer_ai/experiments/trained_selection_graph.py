"""挂载数值属性、条件问式和输出词形的整数图。"""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import sqlite3

from pure_integer_ai.cognition.shared.selection_program import (
    ASCENDING, BETWEEN, DESCENDING, DETAIL, EQ, FIND, MAX_RESULTS, MAX_VALUE, NE, ORDER, REVISE,
    Condition, fixed_spans,
)
from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


GRAPH, FORM, RULE, REQUEST, LAYOUT, ENTITY, FACT, PRESENTATION = range(93400, 93408)
LINKS = 93412
MAX_INPUT = 256
MAX_VISITS = 4096
INTRO, SEPARATOR, EMPTY, DETAIL_INTRO = range(1, 5)


@dataclass(frozen=True, slots=True)
class ConditionForm:
    """按域授权的字面前后成员和独立的数量位置。"""

    domain: int
    field: int
    operation: int
    prefix: tuple
    join: tuple
    suffix: tuple
    constant: tuple = ()

    def key(self):
        """保存数值槽位置与条件运算符来源。"""
        return pack_record(FORM, (self.domain, self.field, self.operation),
                           self.prefix, self.join, self.suffix, self.constant)

    @classmethod
    def from_key(cls, key):
        """只接收图中可逆编码的条件成员。"""
        header, prefix, join, suffix, constant = unpack_record(key, FORM)
        form = cls(*header, prefix, join, suffix, constant)
        if (form.domain < 0 or form.field < 1 or form.operation not in range(EQ, NE + 1)
                or not (prefix or suffix) or any(len(part) > 20 for part in (prefix, join, suffix))
                or bool(join) != (form.operation == BETWEEN)
                or (constant and (len(constant) != 1 or not prefix or join or suffix or constant[0] > MAX_VALUE))):
            raise ValueError("条件词形不完整")
        for part in (prefix, join, suffix):
            if part:
                validate_unicode_scalars(part)
        return form

    def matches(self, units, start):
        """只消费该位置的有序成员、数值及其完整量纲。"""
        cursor = start + len(self.prefix)
        if units[start:cursor] != self.prefix:
            return ()
        if self.constant:
            return ((cursor, Condition(self.field, self.operation, self.constant[0])),)
        result = []
        for end, first in fixed_spans(units, cursor):
            if self.join:
                second_start = end + len(self.join)
                if units[end:second_start] != self.join:
                    continue
                pairs = fixed_spans(units, second_start)
            else:
                pairs = ((end, 0),)
            for last, second in pairs:
                slot_end = last + len(self.suffix)
                if units[last:slot_end] == self.suffix and (not self.join or first <= second):
                    result.append((slot_end, Condition(self.field, self.operation, first, second)))
        return tuple(result)


@dataclass(frozen=True, slots=True)
class SelectionRule:
    """请求义务以及与条件槽互相邻接的有序词形成员。"""

    kind: int
    domain: int
    limit: int
    field: int
    direction: int
    slots: tuple
    gaps: tuple

    def key(self):
        """包含规则角色和原序，独立于存储行号。"""
        return pack_record(RULE, (self.kind, self.domain, self.limit, self.field, self.direction),
                           self.slots, *self.gaps)

    @classmethod
    def from_key(cls, key):
        """核对完整作用域、领域约束以及操作的专属角色。"""
        header, slots, *gaps = unpack_record(key, RULE)
        rule = cls(*header, slots, tuple(gaps))
        valid = {
            FIND: rule.domain > 0 and 1 <= rule.limit <= MAX_RESULTS and not rule.field and not rule.direction
                  and 1 <= len(slots) <= 3,
            REVISE: not any((rule.domain, rule.limit, rule.field, rule.direction)) and len(slots) == 1,
            ORDER: not any((rule.domain, rule.limit, len(slots))) and rule.field > 0
                   and rule.direction in (ASCENDING, DESCENDING),
            DETAIL: not any((rule.domain, rule.limit, rule.direction, len(slots))) and rule.field > 0,
        }
        if (not valid.get(rule.kind) or len(gaps) != len(slots) + 1 or not any(gaps)
                or sum(map(len, gaps)) > 96 or any(field < 1 for field in slots)):
            raise ValueError("筛选规则的请求义务不完整")
        for gap in gaps:
            if gap:
                validate_unicode_scalars(gap)
        return rule


@dataclass(frozen=True, slots=True)
class SelectionRequest:
    """当前输入的完整规则、条件及其原始有序跨度。"""

    rule: SelectionRule
    conditions: tuple
    layout: tuple
    links: tuple = ()

    def key(self):
        """保留同一次读法全部条件和值位置。"""
        return pack_record(REQUEST, self.rule.key(),
                           pack_record(REQUEST, *(condition.key() for condition in self.conditions)),
                           pack_record(LAYOUT, *self.layout), *((self.links,) if self.links else ()))


@dataclass(frozen=True, slots=True)
class TrainedSelectionGraph:
    """已验证的语法、对象表层、来源事实和按域与属性的有序派生索引。"""

    identity: tuple
    forms: dict
    rules: tuple
    entities: dict
    facts: dict
    postings: dict
    presentation: dict
    composed: tuple = ()

    def match(self, units):
        """按完整有序跨度匹配，语义不同的候选竞争时维持未决。"""
        if not 1 <= len(units) <= MAX_INPUT:
            return None
        visits = 0
        matches = {}
        exact = ((rule, tuple((gap,) for gap in rule.gaps), ()) for rule in self.rules)
        for rule, alternatives, identity in (*exact, *self.composed):
            stack = [(0, 0, (), (), ())]
            while stack:
                visits += 1
                if visits > MAX_VISITS:
                    return None
                index, start, conditions, layout, chosen = stack.pop()
                for gap in alternatives[index]:
                    end = start + len(gap)
                    if units[start:end] != gap:
                        continue
                    sections = (*layout, (0, start, end)) if gap else layout
                    gaps = (*chosen, gap)
                    if index == len(rule.slots):
                        if end == len(units):
                            concrete = replace(rule, gaps=gaps) if identity else rule
                            request = SelectionRequest(concrete, conditions, sections, identity)
                            semantic = (rule.kind, rule.domain, rule.limit, rule.field, rule.direction, conditions)
                            if semantic not in matches or (bool(identity), request.key()) < (
                                    bool(matches[semantic].links), matches[semantic].key()):
                                matches[semantic] = request
                        continue
                    field = rule.slots[index]
                    for form in self.forms[rule.domain, field]:
                        stack.extend((index + 1, stop, (*conditions, condition), (*sections, (field, end, stop)), gaps)
                                     for stop, condition in form.matches(units, end))
        return next(iter(matches.values())) if len(matches) == 1 else None


def rule_with_links(key):
    """恢复有序骨架的各位置词形成员，验证原布局存在且替换保持非空状态。"""
    original, *packed = unpack_record(key, LINKS)
    rule = SelectionRule.from_key(original)
    alternatives = tuple(unpack_record(part, LINKS) for part in packed)
    if rule.kind != FIND or len(alternatives) != len(rule.gaps):
        raise ValueError("连接布局缺少完整筛选骨架")
    for gap, choices in zip(rule.gaps, alternatives, strict=True):
        if (gap not in choices or choices != tuple(sorted(set(choices)))
                or any(bool(choice) != bool(gap) for choice in choices)):
            raise ValueError("连接成员破坏原有空位布局")
        for choice in choices:
            if choice:
                validate_unicode_scalars(choice)
    identity = tuple(sha256(encode_integer_tuple(key)).digest())
    return rule, alternatives, identity


def selection_graph_identity(provenance, rows):
    """固定事实、语法、生成词形与各自的来源身份。"""
    payload = pack_record(GRAPH, provenance, *(pack_record(GRAPH, *part) for part in rows))
    return tuple(sha256(encode_integer_tuple(payload)).digest())


def read_selection_graph(path):
    """从模型本体恢复规范对象和索引，复核来源及可查询的字段。"""
    file = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)) as db:
        provenance, identity = (decode_integer_tuple(raw) for raw in db.execute(
            "SELECT provenance,identity FROM owner").fetchone())
        tables = ("form", "rule", "entity", "fact", "presentation")
        if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='links'").fetchone():
            tables = (*tables, "links")
        roster = tuple(tuple(sorted(decode_integer_tuple(raw) for raw, in db.execute(f"SELECT key FROM {table}")))
                       for table in tables)
    if identity != selection_graph_identity(provenance, roster):
        raise ValueError("条件图内容与身份不符")
    forms = defaultdict(list)
    for key in roster[0]:
        form = ConditionForm.from_key(key)
        forms[form.domain, form.field].append(form)
    rules = tuple(SelectionRule.from_key(key) for key in roster[1])
    composed = tuple(rule_with_links(key) for group in roster[5:] for key in group)
    entities, facts, postings, presentation = {}, {}, defaultdict(list), {}
    for row in roster[2]:
        (entity, domain), name = unpack_record(row, ENTITY)
        validate_unicode_scalars(name)
        if min(entity, domain, len(name)) < 1 or entity in entities:
            raise ValueError("实体身份或词形重复")
        entities[entity] = (domain, name)
    for row in roster[3]:
        (entity, field, value, line), source = unpack_record(row, FACT)
        if (entity not in entities or min(field, line) < 1 or value > MAX_VALUE
                or len(source) != 32 or any(byte > 255 for byte in source) or (entity, field) in facts):
            raise ValueError("数值属性关系缺少唯一对象或来源")
        facts[entity, field] = (value, row)
        postings[entities[entity][0], field].append((value, entity))
    for row in roster[4]:
        address, units = unpack_record(row, PRESENTATION)
        validate_unicode_scalars(units)
        if not units or address in presentation:
            raise ValueError("条件图存在不完整的输出词形")
        presentation[address] = units
    if (not provenance or not rules or not entities or not facts or any(
        (rule.domain, field) not in forms or (rule.kind == FIND and (rule.domain, field) not in postings)
        for rule in (*rules, *(rule for rule, _, _ in composed)) for field in rule.slots
    ) or not {(INTRO,), (SEPARATOR,), (EMPTY,), (DETAIL_INTRO,)} <= presentation.keys()
            or any((rule.field, DETAIL) not in presentation for rule in rules if rule.kind == DETAIL)):
        raise ValueError("条件图缺少必需的词形、事实或规则")
    return TrainedSelectionGraph(identity, dict(forms), rules, entities, facts,
                                 {key: tuple(sorted(rows)) for key, rows in postings.items()}, presentation, composed)
