"""挂载有类型的属性、条件问式和输出词形的整数图。"""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import chain
from pathlib import Path
import sqlite3

from pure_integer_ai.cognition.shared.selection_program import (
    ASCENDING, BETWEEN, DESCENDING, DETAIL, EQ, FIND,
    MAX_CONDITIONS, MAX_RESULTS, MAX_VALUE, NE, ORDER, PREFERENCE_POSITIONS, REVISE, Condition, fixed_spans,
    normalize_conditions,
)
from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_selection_condition_groups import read_condition_bindings
from pure_integer_ai.experiments.trained_selection_details import (
    COMPOUND_DETAIL, MAX_DETAIL_FIELDS, NEARBY_FIELDS, PROPERTY, TARGET_DOMAINS, index_detail_turns,
    read_directory_value,
)
from pure_integer_ai.experiments.trained_selection_property_clauses import (
    PropertyClauses, has_attribute_subject_prefix, index_attribute_openings, index_property_clauses,
    match_attribute_clauses, match_property_clauses,
)
from pure_integer_ai.experiments.trained_selection_paths import (
    PATH_CHAIN, PATH_ROLES, REQUIRED, RequestPaths, index_request_paths, match_request_paths, preference_markers,
)
from pure_integer_ai.experiments.trained_selection_subject_clauses import AttributeSubjects, index_attribute_subjects
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, CONNECTOR, DISPLAYED_REFERENCE, DISPLAYED_SCOPE, DISPLAYED_TURN, LEADING_CLAUSE, MAX_LITERAL_WIDTH,
    NEARBY_SCOPE, NEARBY_TURN, PREFERENCE, TRAILING_CLAUSE, TURN,
    index_turn_starts, read_turn, starting_turns,
)
from pure_integer_ai.experiments.trained_selection_values import read_typed_forms, read_typed_values
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


GRAPH, FORM, RULE, REQUEST, LAYOUT, ENTITY, FACT, PRESENTATION = range(93400, 93408)
LINKS = 93412
REQUIRED_TABLES = ("form", "rule", "entity", "fact", "presentation")
OPTIONAL_TABLES = ("links", "turns", "directory", "detail_turn",
                   "typed_value", "typed_fact", "typed_form", "typed_alias", "nearby_turn", "displayed_turn",
                   "condition_group", "condition_binding", "compound_detail", "property_clause", "property_link",
                   "displayed_extension", "displayed_condition_group", "displayed_condition_binding",
                   "directory_clause", "directory_link", "request_frame", "request_step",
                   "request_extension_frame", "request_extension_step",
                   "attribute_clause", "attribute_link", "attribute_opening", "attribute_description",
                   "attribute_introduction", "attribute_subject_clause", "attribute_subject_link")
MAX_INPUT = 256
MAX_VISITS = 4096
INTRO, SEPARATOR, EMPTY, DETAIL_INTRO, DETAIL_PARTIAL = range(1, 6)
DETAIL_FIELD_SEPARATOR, DETAIL_UNKNOWN, DETAIL_FIELD_LABEL = 6, 7, 8
PREFERENCE_INTRO = 9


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
                or (constant and (len(constant) != 1 or not prefix or join or suffix))):
            raise ValueError("条件词形不完整")
        if constant:
            Condition(form.field, form.operation, constant[0])
        for part in (prefix, join, suffix):
            if part:
                validate_unicode_scalars(part)
        return form

    def starts(self):
        """返回完整字面前缀或允许的定点数起点。"""
        return (self.prefix,) if self.prefix else tuple((digit,) for digit in range(48, 58))

    def matches(self, units, start, previous=None):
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

    def detail_fields(self):
        """恢复续问字段的原序，兼容已有单属性规则。"""
        return (self.field,) if self.field else self.slots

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
                  and 1 <= len(slots) <= MAX_CONDITIONS,
            REVISE: not any((rule.domain, rule.limit, rule.field, rule.direction)) and len(slots) == 1,
            ORDER: not any((rule.domain, rule.limit, len(slots))) and rule.field > 0
                   and rule.direction in (ASCENDING, DESCENDING),
            DETAIL: not (rule.limit or rule.direction) and (
                (rule.field > 0 and not slots)
                or (rule.field == 0 and 1 <= len(slots) <= MAX_DETAIL_FIELDS
                    and len(set(slots)) == len(slots))),
        }
        if (not valid.get(rule.kind) or len(gaps) != len(slots) + 1 or not any(gaps)
                or sum(map(len, gaps)) > MAX_LITERAL_WIDTH or any(field < 1 for field in slots)):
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
    nearby: tuple = ()
    subject: int = 0
    displayed: tuple = ()
    preferred: tuple = ()

    def needs_previous(self):
        """按当前义务区分具名来源和依赖前轮的对象或集合。"""
        if self.rule.kind == FIND:
            return bool(self.displayed or (self.nearby and not self.nearby[1]))
        return not self.subject

    def key(self):
        """保留同一次读法全部条件和值位置。"""
        return pack_record(REQUEST, self.rule.key(),
                           pack_record(REQUEST, *(condition.key() for condition in self.conditions)),
                           pack_record(LAYOUT, *self.layout), *((self.links,) if self.links else ()),
                           *((pack_record(NEARBY_SCOPE, self.nearby),) if self.nearby else ()),
                           *((pack_record(ANCHOR_NAME, (self.subject,)),) if self.subject else ()),
                           *((pack_record(DISPLAYED_SCOPE, self.displayed),) if self.displayed else ()),
                           *((pack_record(PREFERENCE_POSITIONS, self.preferred),) if self.preferred else ()))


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
    turns: tuple = ()
    directory: dict = field(default_factory=dict)
    detail_turns: dict = field(default_factory=dict)
    typed_witnesses: dict = field(default_factory=dict)
    detail_availability: frozenset = frozenset()
    nearby_turns: tuple = ()
    displayed_turns: tuple = ()
    condition_turns: tuple = ()
    compound_details: dict = field(default_factory=dict)
    property_clauses: PropertyClauses | None = None
    displayed_extensions: tuple = ()
    directory_clauses: PropertyClauses | None = None
    request_paths: RequestPaths | None = None
    request_extensions: RequestPaths | None = None
    attribute_clauses: PropertyClauses | None = None
    attribute_openings: dict = field(default_factory=dict)
    attribute_subjects: tuple[PropertyClauses, AttributeSubjects] | None = None
    _all_turns: tuple = field(init=False, repr=False, compare=False)
    _turn_starts: tuple = field(init=False, repr=False, compare=False)
    _condition_starts: tuple = field(init=False, repr=False, compare=False)
    _displayed_extension_starts: tuple = field(init=False, repr=False, compare=False)
    _forms_by_first: dict = field(init=False, repr=False, compare=False)
    _turn_requirements: dict = field(init=False, repr=False, compare=False)
    _anchor_names: dict = field(init=False, repr=False, compare=False)
    _anchor_widths: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        """从图内的角色和词形派生布局起点、字段位置和必要字段。"""
        all_turns = self.turns + self.nearby_turns + self.displayed_turns
        names, widths = defaultdict(list), defaultdict(set)
        if (self.nearby_turns or self.property_clauses or self.directory_clauses or self.attribute_clauses
                or self.attribute_subjects or self.request_paths or self.request_extensions
                or any(role == ANCHOR_NAME for items in
                                    chain(self.detail_turns.values(), self.compound_details.values())
                                    for _, _, parts, _ in items for role, _ in parts)):
            for node, (_, name) in sorted(self.entities.items()):
                names[name].append(node)
                widths[name[:1]].add(len(name))
        object.__setattr__(self, "_anchor_names", dict(names))
        object.__setattr__(self, "_anchor_widths", {key: tuple(sorted(sizes)) for key, sizes in widths.items()})
        object.__setattr__(self, "_all_turns", all_turns)
        initials = tuple(sorted(widths))
        object.__setattr__(self, "_turn_starts", index_turn_starts(all_turns, self.forms, initials))
        object.__setattr__(self, "_condition_starts", index_turn_starts(self.condition_turns, self.forms, initials))
        object.__setattr__(self, "_displayed_extension_starts",
                           index_turn_starts(self.displayed_extensions, self.forms))
        indexed = defaultdict(list)
        for (domain, field_id), group in self.forms.items():
            for form in group:
                for word in form.starts():
                    indexed[domain, field_id, word[0]].append(form)
        object.__setattr__(self, "_forms_by_first", dict(indexed))
        requirements = {
            identity: (
                tuple(sorted({role for role, words in parts if not words and role != ANCHOR_NAME})),
                tuple(dict.fromkeys(words for _, words in parts if words and words[0])),
            )
            for _, _, parts, identity, *_ in chain(all_turns, self.condition_turns, self.displayed_extensions)
        }
        object.__setattr__(self, "_turn_requirements", requirements)

    def _viable_turns(self, units, turns, index):
        """预查必需的字段和字面跨度，允许整轮解析继续裁决次序与竞争。"""
        available, surfaces, spans = {}, {}, {}
        for turn in starting_turns(turns, index, units):
            domain = turn[0]
            fields, literals = self._turn_requirements[turn[3]]
            for words in literals:
                if words not in surfaces:
                    surfaces[words] = False
                    for word in words:
                        width = len(word)
                        if width not in spans:
                            spans[width] = {units[start:start + width] for start in range(len(units) - width + 1)}
                        if word in spans[width]:
                            surfaces[words] = True
                            break
                if not surfaces[words]:
                    break
            else:
                if all(self._has_field_span(units, domain, role, available) for role in fields):
                    yield turn

    def _has_field_span(self, units, domain, role, available):
        """续接成员必须至少有一个同字段起始成员。"""
        scope = domain, role
        if scope not in available:
            available[scope] = any(
                form.matches(units, start)
                for start, first in enumerate(units)
                for form in self._forms_by_first.get((domain, role, first), ())
            )
        return available[scope]

    def _find_candidates(self, units, turns, index):
        """投影有序筛选义务，保留邻接或集合的来源约束。"""
        for domain, limit, parts, identity, *source in self._viable_turns(units, turns, index):
            priority = 2 + int(parts[0][0] == LEADING_CLAUSE or parts[-1][0] == TRAILING_CLAUSE)
            yield SelectionRule(FIND, domain, limit, 0, 0, (), ()), parts, identity, priority, tuple(source)

    def _detail_candidates(self, units, index):
        """只展开首词或完整来源名可起始的属性布局。"""
        named = index.get(0, ()) if units[:1] in self._anchor_widths else ()
        for rule, parts, identity in _detail_candidates(chain(index.get(units[0], ()), named)):
            yield rule, parts, identity, 1, ()

    def match(self, units):
        """按完整有序跨度匹配，语义不同的候选竞争时维持未决。"""
        if not 1 <= len(units) <= MAX_INPUT:
            return None
        exact = ((rule, tuple((gap,) for gap in rule.gaps), ()) for rule in self.rules)
        legacy = ((rule, tuple(_gap_parts(rule.slots, alternatives)), identity, int(bool(identity)), ())
                  for rule, alternatives, identity in chain(exact, self.composed))
        details = self._detail_candidates(units, self.detail_turns)
        trained = self._find_candidates(units, self._all_turns, self._turn_starts)
        request, remaining = self._match_candidates(units, chain(legacy, trained, details), MAX_VISITS)
        if request is not None or not remaining:
            return self._with_preferences(request, units, remaining)
        if self.condition_turns:
            derived = self._find_candidates(units, self.condition_turns, self._condition_starts)
            request, remaining = self._match_candidates(units, derived, remaining)
        if request is None and remaining and self.compound_details:
            request, remaining = self._match_candidates(
                units, self._detail_candidates(units, self.compound_details), remaining)
        if request is None and remaining and self.property_clauses is not None:
            request, remaining = self._match_properties(self.property_clauses, units, remaining)
        if request is None and remaining and self.displayed_extensions:
            extensions = self._find_candidates(units, self.displayed_extensions, self._displayed_extension_starts)
            request, remaining = self._match_candidates(units, extensions, remaining)
        if request is None and remaining and self.directory_clauses is not None:
            request, remaining = self._match_properties(self.directory_clauses, units, remaining, allow_single=True)
        if request is None and remaining and self.request_paths is not None:
            request, remaining = self._match_paths(self.request_paths, units, remaining)
            if request is not None:
                return request
        if request is None and remaining and self.request_extensions is not None:
            request, remaining = self._match_paths(self.request_extensions, units, remaining)
            if request is not None:
                return request
        subject_prefix = False
        if request is None and remaining and self.attribute_subjects is not None:
            clauses, subjects = self.attribute_subjects
            subject_prefix = has_attribute_subject_prefix(self, subjects, self.attribute_openings, units)
            if subject_prefix:
                read, remaining = match_attribute_clauses(
                    self, clauses, self.attribute_openings, units, remaining, subjects=subjects)
                if read is not None:
                    return self._property_request(read, units)
                if not remaining:
                    return None
        if request is None and remaining and self.attribute_clauses is not None:
            read, remaining = match_attribute_clauses(self, self.attribute_clauses, self.attribute_openings, units, remaining)
            if read is not None:
                return self._property_request(read, units)
        if request is None and remaining and self.attribute_subjects is not None and not subject_prefix:
            clauses, subjects = self.attribute_subjects
            read, _ = match_attribute_clauses(self, clauses, self.attribute_openings, units, remaining, subjects=subjects)
            return self._property_request(read, units)
        return self._with_preferences(request, units, remaining)

    def _match_paths(self, paths, units, remaining):
        """将已完整组合的局部路径绑定为现役请求和证据。"""
        read, remaining = match_request_paths(self, paths, units, remaining)
        if read is None:
            return None, remaining
        (group, conditions, preferred, anchor), spans, proof = read
        domain, limit, kind, *scope = group
        rule = _bound_rule(SelectionRule(FIND, domain, limit, 0, 0, (), ()), units, spans)
        request = SelectionRequest(rule, conditions, spans, proof, (*scope, anchor) if kind == 1 else (),
                                   displayed=tuple(scope) if kind == 2 else (), preferred=preferred) if rule else None
        return request, remaining

    def _with_preferences(self, request, units, remaining):
        """旧读法出现已学习的明确偏好时，使用同义务的完整软条件读法。"""
        if request is None or request.rule.kind != FIND or self.request_paths is None:
            return request
        occupied = tuple((left, right) for role, left, right in request.layout
                         if role not in (0, PREFERENCE, CONNECTOR, REQUIRED))
        explicit = any(units[start:start + len(word)] == word
                       and all(start + len(word) <= left or start >= right for left, right in occupied)
                       for word in self.request_paths.preferences for start in range(len(units) - len(word) + 1))
        if not explicit:
            return request
        markers, remaining = preference_markers(self.request_paths, request.rule.domain, units, occupied, remaining)
        if not remaining:
            return None
        markers = tuple(row for row in markers if not any(role == PREFERENCE and left < row[0] < right
                        for role, left, right in request.layout))
        fields = tuple((left, right) for role, left, right in request.layout if role and role not in PATH_ROLES)
        preferred, soft, cursor = [], False, 0
        for index, (left, _) in enumerate(fields):
            while cursor < len(markers) and markers[cursor][1] <= left:
                soft = markers[cursor][2] == PREFERENCE
                cursor += 1
            if soft:
                preferred.append(index)
        if not preferred:
            return None
        proof = pack_record(PATH_CHAIN, request.links or request.rule.key(), *(identity for *_, identity in markers))
        conditions, optional = normalize_conditions(request.conditions, preferred)
        return replace(request, links=proof, conditions=conditions, preferred=optional)

    def _match_properties(self, clauses, units, remaining, *, allow_single=False):
        """把核验通过的分句和字段原序绑定到现役筛选请求。"""
        read, remaining = match_property_clauses(self, clauses, units, remaining, allow_single=allow_single)
        return self._property_request(read, units), remaining

    @staticmethod
    def _property_request(read, units):
        """按原始输入跨度构造字段义务及其图内读法。"""
        if read is None:
            return None
        (domain, subject, fields), spans, proof = read
        rule = _bound_rule(SelectionRule(DETAIL, domain, 0, 0, 0, fields, ()), units, spans)
        return SelectionRequest(rule, (), spans, proof, subject=subject) if rule is not None else None

    def _match_candidates(self, units, candidates, remaining):
        """共享整轮读取预算，竞争与预算耗尽终止进一步尝试。"""
        matches = {}
        for rule, parts, identity, priority, scope in candidates:
            stack = [(0, 0, (), (), 0)]
            while stack:
                if not remaining:
                    return None, 0
                remaining -= 1
                index, start, conditions, layout, anchor = stack.pop()
                if index == len(parts):
                    if start == len(units):
                        concrete = _bound_rule(rule, units, layout) if identity else rule
                        if concrete is None:
                            continue
                        nearby = (*scope, anchor) if len(scope) == 1 else ()
                        subject = anchor if rule.kind == DETAIL else 0
                        displayed = scope if len(scope) == 2 else ()
                        request = SelectionRequest(concrete, conditions, layout, identity, nearby, subject, displayed)
                        semantic = (rule.kind, rule.domain, rule.limit, rule.field, rule.direction, conditions,
                                    rule.slots if rule.kind == DETAIL else (), nearby, subject, displayed)
                        if matches and semantic not in matches:
                            return None, 0
                        rank = (priority, request.key())
                        if semantic not in matches or rank < matches[semantic][0]:
                            matches[semantic] = rank, request
                    continue
                role, choices = parts[index]
                if choices:
                    for word in choices:
                        end = start + len(word)
                        if units[start:end] == word:
                            spans = (*layout, (role, start, end)) if word else layout
                            stack.append((index + 1, end, conditions, spans, anchor))
                elif role == ANCHOR_NAME:
                    for width in self._anchor_widths.get(units[start:start + 1], ()):
                        end = start + width
                        names = self._anchor_names.get(units[start:end], ()) if end <= len(units) else ()
                        if rule.kind == DETAIL and (len(names) != 1 or self.entities[names[0]][0] != rule.domain):
                            continue
                        stack.extend((index + 1, end, conditions, (*layout, (role, start, end)), node)
                                     for node in names)
                elif start < len(units):
                    previous = conditions[-1] if conditions and layout[-1][0] == conditions[-1].field else None
                    for form in self._forms_by_first.get((rule.domain, role, units[start]), ()):
                        stack.extend((index + 1, end, (*conditions, condition), (*layout, (role, start, end)), anchor)
                                     for end, condition in form.matches(units, start, previous))
        return (next(iter(matches.values()))[1] if matches else None), remaining


def _gap_parts(slots, alternatives):
    """将旧连接读法投影为同一有序成员序列，保留空连接。"""
    for index, choices in enumerate(alternatives):
        yield 0, choices
        if index < len(slots):
            yield slots[index], ()


def _detail_candidates(entries):
    """投影已验证的单字段与多字段续问，兼容旧布局的字段身份。"""
    for domain, fields, parts, identity in entries:
        field, slots = (0, fields) if isinstance(fields, tuple) else (fields, ())
        yield SelectionRule(DETAIL, domain, 0, field, 0, slots, ()), parts, identity


def _bound_rule(rule, units, layout):
    """从已完整消费的原文跨度恢复既有规则的字段和间隙。"""
    slots, gaps, cursor = [], [], 0
    for role, start, end in layout:
        if rule.kind == FIND and role and role not in PATH_ROLES:
            slots.append(role)
        elif rule.kind == DETAIL and rule.slots and role == PROPERTY:
            slots.append(rule.slots[len(slots)])
        else:
            continue
        gaps.append(units[cursor:start])
        cursor = end
    gaps.append(units[cursor:])
    if sum(map(len, gaps)) > MAX_LITERAL_WIDTH:
        return None
    return replace(rule, slots=tuple(slots), gaps=tuple(gaps))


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


def selection_graph_records(path):
    """读取已封存的规范整数关系，校验关系表顺序与图身份。"""
    file = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)) as db:
        provenance, identity = (decode_integer_tuple(raw) for raw in db.execute(
            "SELECT provenance,identity FROM owner").fetchone())
        tables = (*REQUIRED_TABLES,
                  *(name for name in OPTIONAL_TABLES
                  if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (name,)).fetchone()))
        roster = tuple(tuple(sorted(decode_integer_tuple(raw) for raw, in db.execute(f"SELECT key FROM {table}")))
                       for table in tables)
    if identity != selection_graph_identity(provenance, roster):
        raise ValueError("条件图内容与身份不符")
    return provenance, identity, dict(zip(tables, roster, strict=True))


def read_selection_graph(path):
    """从模型本体恢复规范对象和索引，复核来源及可查询的字段。"""
    provenance, identity, records = selection_graph_records(path)
    forms = defaultdict(list)
    for key in records["form"]:
        form = ConditionForm.from_key(key)
        forms[form.domain, form.field].append(form)
    rules = tuple(SelectionRule.from_key(key) for key in records["rule"])
    composed = tuple(rule_with_links(key) for key in records.get("links", ()))
    entities, facts, postings, presentation = {}, {}, defaultdict(list), {}
    for row in records["entity"]:
        (entity, domain), name = unpack_record(row, ENTITY)
        validate_unicode_scalars(name)
        if min(entity, domain, len(name)) < 1 or entity in entities:
            raise ValueError("实体身份或词形重复")
        entities[entity] = (domain, name)
    for row in records["fact"]:
        (entity, field, value, line), source = unpack_record(row, FACT)
        if (entity not in entities or min(field, line) < 1 or value > MAX_VALUE
                or len(source) != 32 or any(byte > 255 for byte in source) or (entity, field) in facts):
            raise ValueError("数值属性关系缺少唯一对象或来源")
        facts[entity, field] = (value, row)
        postings[entities[entity][0], field].append((value, entity))
    typed_values, typed_witnesses, typed_postings = read_typed_values(
        records.get("typed_value", ()), records.get("typed_fact", ()), entities, postings)
    if forms.keys() & typed_postings.keys():
        raise ValueError("同一字段同时使用数值与类型值")
    forms.update(read_typed_forms(records.get("typed_form", ()), records.get("typed_alias", ()), typed_values))
    postings.update(typed_postings)
    for row in records["presentation"]:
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
    turns = tuple(read_turn(key, forms, postings) for key in records.get("turns", ()) if key[:1] == (TURN,))
    if len(turns) != len(records.get("turns", ())):
        raise ValueError("独立筛选表包含其他义务")
    directory = {}
    for key in records.get("directory", ()):
        address, value = read_directory_value(key, entities)
        if address in directory or address in facts:
            raise ValueError("目录属性缺少唯一值")
        directory[address] = value
    if directory and ((DETAIL_PARTIAL,) not in presentation
                      or any((DETAIL_INTRO, key[1]) not in presentation for key in directory)):
        raise ValueError("目录属性缺少输出词形")
    available = {(entities[entity][0], detail_field) for entity, detail_field in chain(facts, directory)}
    available.update((0, detail_field) for _, detail_field in tuple(available))
    detail_keys = records.get("detail_turn", ())
    compound_keys = records.get("compound_detail", ())
    if any(key[:1] == (COMPOUND_DETAIL,) for key in detail_keys) or any(
            key[:1] != (COMPOUND_DETAIL,) for key in compound_keys):
        raise ValueError("并列目录布局必须按类型分表")
    detail_turns = index_detail_turns(detail_keys, available)
    compound_details = index_detail_turns(compound_keys, available)
    clause_keys, clause_links = records.get("property_clause", ()), records.get("property_link", ())
    if bool(clause_keys) != bool(clause_links):
        raise ValueError("分句与连接须共同挂载")
    property_clauses = index_property_clauses(clause_keys, clause_links, available) if clause_keys else None
    directory_keys, directory_links = records.get("directory_clause", ()), records.get("directory_link", ())
    directory_clauses = index_property_clauses(tuple(sorted(set(clause_keys + directory_keys))),
                                               tuple(sorted(set(clause_links + directory_links))), available) if (
                                                   directory_keys or directory_links) else None
    attribute_keys = records.get("attribute_clause", ())
    attribute_links = records.get("attribute_link", ())
    attribute_openings = index_attribute_openings(records.get("attribute_opening", ()))
    if not attribute_keys and (attribute_links or attribute_openings):
        raise ValueError("属性问式增量缺少分句")
    attribute_clauses = index_property_clauses(attribute_keys, attribute_links, available) if attribute_keys else None
    subject_keys, subject_links = records.get("attribute_subject_clause", ()), records.get("attribute_subject_link", ())
    descriptions, introductions = records.get("attribute_description", ()), records.get("attribute_introduction", ())
    subject_clauses = attribute_subjects = None
    if descriptions or introductions:
        if not attribute_keys:
            raise ValueError("对象关系增量缺少父属性分句")
        subject_clauses = index_property_clauses(
            tuple(sorted(set(clause_keys + directory_keys + attribute_keys + subject_keys))),
            tuple(sorted(set(clause_links + directory_links + attribute_links + subject_links))), available)
        attribute_subjects = subject_clauses, index_attribute_subjects(
            descriptions, introductions, subject_clauses, {domain for domain, _ in entities.values()})
    elif subject_keys or subject_links:
        raise ValueError("同轮对象分句缺少绑定关系")
    nearby_keys = records.get("nearby_turn", ())
    if any(key[:1] != (NEARBY_TURN,) for key in nearby_keys):
        raise ValueError("邻接筛选表包含其他义务")
    nearby_turns = tuple(read_turn(key, forms, postings) for key in nearby_keys)
    displayed_keys = records.get("displayed_turn", ())
    if any(key[:1] != (DISPLAYED_TURN,) for key in displayed_keys):
        raise ValueError("展示集合筛选表包含其他义务")
    displayed_turns = tuple(read_turn(key, forms, postings) for key in displayed_keys)
    extension_keys = records.get("displayed_extension", ())
    if any(key[:1] != (DISPLAYED_TURN,) for key in extension_keys):
        raise ValueError("集合扩展表包含其他义务")
    extensions = tuple(read_turn(key, forms, postings) for key in extension_keys)
    extended_groups = read_condition_bindings(
        tuple(zip(extension_keys, extensions, strict=True)), records.get("displayed_condition_group", ()),
        records.get("displayed_condition_binding", ()), forms, postings)
    domains = {domain for domain, _ in entities.values()}
    if any(domain not in NEARBY_FIELDS or source not in ({0} | domains) for domain, _, _, _, source in nearby_turns):
        raise ValueError("邻接筛选缺少来源域或目标域")
    if any(domain not in NEARBY_FIELDS for domain, *_ in chain(displayed_turns, extensions)):
        raise ValueError("展示集合筛选缺少目标域")
    base_keys = chain(records.get("turns", ()), nearby_keys, displayed_keys)
    base_turns = (*turns, *nearby_turns, *displayed_turns)
    condition_turns = read_condition_bindings(tuple(zip(base_keys, base_turns, strict=True)),
                                              records.get("condition_group", ()),
                                              records.get("condition_binding", ()), forms, postings)
    group_fields = {field for entries in chain(detail_turns.values(), compound_details.values())
                    for _, fields, _, _ in entries
                    if isinstance(fields, tuple) for field in fields}
    for clauses in (property_clauses, directory_clauses, attribute_clauses, subject_clauses):
        if clauses is not None:
            group_fields.update(clause.field for entries in clauses.starts.values() for clause in entries)
    if group_fields and not ({(DETAIL_UNKNOWN,), (DETAIL_FIELD_SEPARATOR,)}
                             | {(DETAIL_FIELD_LABEL, field) for field in group_fields}) <= presentation.keys():
        raise ValueError("多属性续问缺少完整输出词形")
    path_frames, path_steps = records.get("request_frame", ()), records.get("request_step", ())
    if bool(path_frames) != bool(path_steps):
        raise ValueError("局部请求的框架和连接须共同挂载")
    request_paths = index_request_paths(path_frames, path_steps, forms) if path_frames else None
    extension_frames = records.get("request_extension_frame", ())
    extension_steps = records.get("request_extension_step", ())
    if bool(extension_frames) != bool(extension_steps) or (extension_frames and not path_frames):
        raise ValueError("局部请求增量须保留原路径与完整增量关系")
    request_extensions = (index_request_paths(extension_frames, extension_steps, forms, extended=True)
                          if extension_frames else None)
    if request_paths is not None and (PREFERENCE_INTRO,) not in presentation:
        raise ValueError("局部请求缺少偏好输出词形")
    return TrainedSelectionGraph(identity, dict(forms), rules, entities, facts,
                                 {key: tuple(sorted(rows)) for key, rows in postings.items()},
                                 presentation, composed, turns, directory, detail_turns, typed_witnesses,
                                 frozenset(available), nearby_turns, displayed_turns, condition_turns,
                                 compound_details, property_clauses, tuple(dict.fromkeys((*extensions, *extended_groups))),
                                 directory_clauses, request_paths, request_extensions, attribute_clauses, attribute_openings,
                                 attribute_subjects)
