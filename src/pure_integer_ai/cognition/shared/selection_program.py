"""用有类型的整数属性执行条件交集、条件替换与有序投影。"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace


FIND, REVISE, ORDER, DETAIL = range(1, 5)
EQ, LE, GE, BETWEEN, LT, GT, NE = range(1, 8)
CATEGORY, MEMBER_OF, DURATION_IS = range(8, 11)
ASCENDING, DESCENDING = 1, 2
SCALE = 100
MAX_VALUE = 1_000_000_000
MAX_RESULTS = 8
MAX_CONDITIONS = 4
PREFERENCE_POSITIONS = 93456


def fixed_spans(units, start):
    """从原字符序数读取非负百分定点数，返回有边界的候选末端。"""
    end = start
    whole = 0
    while end < len(units) and 48 <= units[end] <= 57 and end - start < 8:
        whole = whole * 10 + units[end] - 48
        end += 1
    if end == start or whole * SCALE > MAX_VALUE:
        return ()
    choices = [(end, whole * SCALE)]
    if end < len(units) and units[end] == 46:
        for offset in (1, 2):
            if end + offset >= len(units) or not 48 <= units[end + offset] <= 57:
                break
            whole = whole * 10 + units[end + offset] - 48
            value = whole * (10 if offset == 1 else 1)
            if value <= MAX_VALUE:
                choices.append((end + offset + 1, value))
    return tuple(choices)


def fixed_units(value):
    """用公用十进制字符输出定点值，省去末尾零。"""
    whole, fraction = divmod(value, SCALE)
    text = str(whole)
    if fraction:
        text += "." + (str(fraction // 10) if fraction % 10 == 0 else f"{fraction:02d}")
    return tuple(map(ord, text))


@dataclass(frozen=True, slots=True)
class Condition:
    """属性坐标、比较原语以及数值端点或分型值身份。"""

    field: int
    operation: int
    lower: int
    upper: int = 0

    def __post_init__(self):
        if (self.field < 1 or self.operation not in range(EQ, DURATION_IS + 1)
                or not 0 <= self.lower <= MAX_VALUE or not 0 <= self.upper <= MAX_VALUE
                or (self.operation >= CATEGORY and not self.lower)
                or (self.upper < self.lower if self.operation == BETWEEN else self.upper != 0)):
            raise ValueError("属性条件超出规范")

    def key(self):
        """以固定角色顺序记录条件。"""
        return self.field, self.operation, self.lower, self.upper

    def postings(self, rows):
        """从值、对象对的有序索引选择满足条件的见证。"""
        left = bisect_left(rows, (self.lower, 0))
        right = bisect_right(rows, (self.lower + 1, 0))
        match self.operation:
            case 1 | 8 | 9 | 10:
                return rows[left:right]
            case 2:
                return rows[:right]
            case 3:
                return rows[left:]
            case 4:
                return rows[left:bisect_right(rows, (self.upper + 1, 0))]
            case 5:
                return rows[:left]
            case 6:
                return rows[right:]
            case 7:
                return rows[:left] + rows[right:]


@dataclass(frozen=True, slots=True)
class Selection:
    """一次筛选的确定域、界限及按输入原序排列的条件。"""

    domain: int
    limit: int
    conditions: tuple[Condition, ...]
    anchor: int = 0
    pool: tuple[int, ...] = ()
    pool_source: int = 0
    preferred: tuple[int, ...] = ()

    def __post_init__(self):
        if (self.domain < 1 or not 1 <= self.limit <= MAX_RESULTS
                or not 1 <= len(self.conditions) <= MAX_CONDITIONS or self.anchor < 0
                or self.pool_source < 0 or (self.pool_source and not self.pool)
                or (self.anchor and self.pool) or len(self.pool) > MAX_RESULTS
                or len(set(self.pool)) != len(self.pool) or any(node < 1 for node in self.pool)
                or self.preferred != tuple(sorted(set(self.preferred)))
                or any(not 0 <= index < len(self.conditions) for index in self.preferred)):
            raise ValueError("筛选缺域、界限或条件")

    def revise(self, condition):
        """在原位置替换一个已存在的属性，保存其它约束和顺序。"""
        matches = tuple(item for item in self.conditions if item.field == condition.field)
        if len(matches) != 1:
            return None
        old = matches[0]
        if max(old.operation, condition.operation) >= CATEGORY and old.operation != condition.operation:
            return None
        return replace(self, conditions=tuple(
            condition if item.field == condition.field else item for item in self.conditions))


def normalize_conditions(conditions, preferred):
    """重复条件保留首次出现位置，任一必需出现确定其必要性。"""
    unique = tuple(dict.fromkeys(conditions))
    required = {item for index, item in enumerate(conditions) if index not in preferred}
    optional = tuple(index for index, item in enumerate(unique) if item not in required)
    return unique, optional


def intersect_conditions(selection, indexes, max_reads, *, universe=()):
    """有界求交，缺失字段不产生正见证，保留证明所需读取数。"""
    sides = tuple(condition.postings(indexes.get((selection.domain, condition.field), ()))
                  for condition in selection.conditions)
    reads = sum(len(side) for side in sides)
    if reads > max_reads:
        return None
    members = tuple({entity for _, entity in side} for side in sides)
    required = tuple(side for index, side in enumerate(members) if index not in selection.preferred)
    matching = set.intersection(*required) if required else set(universe)
    ordered = tuple(sorted(matching))
    if selection.preferred:
        reads += len(ordered) * len(selection.preferred)
        if reads > max_reads:
            return None
        ordered = tuple(sorted(ordered, key=lambda node: -sum(node in members[index]
                              for index in selection.preferred)))
    return ordered[:selection.limit], reads


def order_entities(entities, values, field, direction):
    """只重排指定对象。有未知值时保留未决，相同值按对象整数身份排序。"""
    if not entities or any((entity, field) not in values for entity in entities):
        return None
    weight = 1 if direction == ASCENDING else -1
    return tuple(sorted(entities, key=lambda entity: (weight * values[entity, field][0], entity)))
