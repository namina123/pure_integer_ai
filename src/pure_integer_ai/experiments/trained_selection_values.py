"""筛选用类型值与来源命题的规范读法和派生索引。"""

from collections import defaultdict
from dataclasses import dataclass, field

from pure_integer_ai.cognition.shared.selection_program import CATEGORY, DURATION_IS, MAX_VALUE, MEMBER_OF, Condition
from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import unpack_record


TYPED_VALUE, TYPED_FACT = 93431, 93432
TYPED_FORM, TYPED_ALIAS = 93433, 93434
MAX_MEMBER_WIDTH = 24
FACILITIES = 15


@dataclass(frozen=True, slots=True)
class TypedConditionForm:
    """带域、字段、作用域边界和独立值词形的整数条件槽。"""

    domain: int
    field: int
    operation: int
    continuation: int
    prefix: tuple
    suffix: tuple
    lexemes: dict = field(repr=False, compare=False)
    width: int
    initials: tuple

    def starts(self):
        """有请求连接时以连接为起点，否则使用词形的首标量。"""
        return (self.prefix,) if self.prefix else self.initials

    def matches(self, units, start, previous=None):
        """只在边界完整时匹配值，保留同一表面的所有义项。"""
        cursor = start + len(self.prefix)
        if (units[start:cursor] != self.prefix
                or (self.continuation and (previous is None or previous.field != self.field
                                           or previous.operation != self.operation))):
            return ()
        limit = min(len(units) - len(self.suffix), cursor + self.width)
        return tuple((end + len(self.suffix), Condition(self.field, self.operation, value))
                     for end in range(cursor + 1, limit + 1)
                     if units[end:end + len(self.suffix)] == self.suffix
                     for value in self.lexemes.get(units[cursor:end], ()))


def read_typed_forms(form_rows, alias_rows, values):
    """将词形绑定到已获证的同域值，分开重建词形和条件作用域。"""
    surfaces = defaultdict(lambda: defaultdict(set))
    for key in alias_rows:
        (value,), word = unpack_record(key, TYPED_ALIAS)
        if value not in values or not 1 <= len(word) <= MAX_MEMBER_WIDTH:
            raise ValueError("类型词形缺少可查值或合法跨度")
        validate_unicode_scalars(word)
        surfaces[values[value][:3]][word].add(value)
    lexicons = {
        scope: ({word: tuple(sorted(ids)) for word, ids in words.items()},
                max(map(len, words)), tuple(sorted({word[:1] for word in words})))
        for scope, words in surfaces.items()}
    forms = defaultdict(list)
    for key in form_rows:
        (domain, field_id, operation, continuation), prefix, suffix = unpack_record(key, TYPED_FORM)
        scope = domain, field_id, operation
        if (scope not in lexicons or len(prefix) + len(suffix) > MAX_MEMBER_WIDTH
                or (operation == MEMBER_OF and not prefix)
                or continuation not in (0, 1) or (continuation and operation != MEMBER_OF)):
            raise ValueError("类型条件缺少值词形或合法的成员约束")
        for boundary in (prefix, suffix):
            if boundary:
                validate_unicode_scalars(boundary)
        forms[domain, field_id].append(TypedConditionForm(*scope, continuation, prefix, suffix, *lexicons[scope]))
    return forms


def read_typed_values(value_rows, fact_rows, entities, scalar_postings):
    """恢复值身份和带源行及成员位置的命题，按域与字段派生求交候选。"""
    values, scopes, identities = {}, {}, set()
    for row in value_rows:
        (value, domain, field, operation), units = unpack_record(row, TYPED_VALUE)
        scope = domain, field
        identity = (*scope, operation, units)
        if (not 1 <= value <= MAX_VALUE or min(scope) < 1 or not units
                or value in values or identity in identities or scope in scalar_postings
                or scopes.get(scope, operation) != operation):
            raise ValueError("类型值身份或作用域不唯一")
        if operation == DURATION_IS:
            if len(units) != 2 or not 0 < units[0] <= units[1] <= MAX_VALUE:
                raise ValueError("时长区间超出整数边界")
        elif operation in (CATEGORY, MEMBER_OF):
            validate_unicode_scalars(units)
        else:
            raise ValueError("类型值缺少可执行原语")
        values[value] = identity
        scopes[scope] = operation
        identities.add(identity)

    witnesses, postings, groups, present = {}, defaultdict(list), {}, set()
    for row in fact_rows:
        (entity, field, value, line, position), source = unpack_record(row, TYPED_FACT)
        domain = entities.get(entity, (0,))[0]
        address = entity, field, value
        scoped = values.get(value, ())
        if (not domain or scoped[:2] != (domain, field) or min(line, position) < 1
                or len(source) != 32 or any(byte > 255 for byte in source) or address in witnesses):
            raise ValueError("类型命题缺少值、同域对象或来源位置")
        source_line, positions = groups.setdefault((entity, field), ((source, line), set()))
        if ((source, line) != source_line or position in positions
                or (scoped[2] != MEMBER_OF and position != 1)):
            raise ValueError("类型命题的来源或成员位置冲突")
        positions.add(position)
        witnesses[address] = row
        postings[domain, field].append((value, entity))
        present.add(value)
    if present != values.keys():
        raise ValueError("类型值缺少可追溯事实")
    return values, witnesses, postings
