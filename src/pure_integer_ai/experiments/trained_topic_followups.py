"""读取可保留主题的完整属性续问。"""

from dataclasses import dataclass

from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_property_context import _read_members, _valid_units


TOPIC_FOLLOWUP = 93302
MAX_FOLLOWUP_WIDTH = 85
MAX_LEADING_CLAUSES = 3


def followup_clauses(values, grammar):
    """枚举由已训练中性分句引出的单一疑问分句，保留有序前段。"""
    if (not 2 <= len(values) <= 256 or grammar.has_title_brackets(values)
            or any(values[i:i + len(word)] == word for word in grammar.blocked
                   for i in range(len(values) - len(word) + 1))):
        return ()
    results = []
    starts = ((0, ()),)
    for depth in range(MAX_LEADING_CLAUSES + 1):
        following = []
        for start, prefix in starts:
            tail = values[start:]
            stops = tuple(stop for stop in grammar.stops if tail[-len(stop):] == stop)
            if stops and 2 <= len(tail) <= MAX_FOLLOWUP_WIDTH:
                body = tail[:-max(map(len, stops))]
                marks = (*grammar.clause_boundaries, *grammar.stops)
                if not any(body[i:i + len(mark)] == mark for i in range(len(body)) for mark in marks):
                    results.append((prefix, tail))
            if depth == MAX_LEADING_CLAUSES:
                continue
            for clause in grammar.neutral_clauses:
                if tail[:len(clause)] != clause:
                    continue
                for boundary in grammar.clause_boundaries:
                    member = (*clause, *boundary)
                    if tail[:len(member)] == member and len(tail) > len(member):
                        following.append((start + len(member), (*prefix, member)))
        starts = tuple(following)
        if not starts:
            break
    return tuple(sorted(set(results)))


@dataclass(frozen=True, slots=True)
class TrainedTopicFollowups:
    """域、属性与有序词形成员，只可授权主题延续。"""

    identity: tuple[int, ...]
    members: tuple[tuple[tuple[int, ...], ...], ...]

    def readings(self, values, grammar):
        """用完整前缀和疑问分句组成带精确属性跨度的整数读法。"""
        readings = set()
        for prefix, tail in followup_clauses(values, grammar):
            start = sum(map(len, prefix))
            for member in self.members:
                _, _, left, word, right = member
                if tail != (*left, *word, *right):
                    continue
                span = (start, start + len(left), start + len(left) + len(word), len(values))
                readings.add(pack_record(TOPIC_FOLLOWUP, self.identity, span,
                                         pack_record(TOPIC_FOLLOWUP, *member), *prefix))
        return tuple(sorted(readings))

    def domains(self, form, span, grammar):
        """核对已记录的原序、授权前段和现行图身份。"""
        model, _, key, *prefix = unpack_record(form, TOPIC_FOLLOWUP)
        member = unpack_record(key, TOPIC_FOLLOWUP)
        if model != self.identity or member not in self.members or len(prefix) > MAX_LEADING_CLAUSES:
            return set()
        (domain,), _, left, word, right = member
        values = (*(unit for part in prefix for unit in part), *left, *word, *right)
        return {domain} if span == (0, len(values)) and self.readings(values, grammar) == (form,) else set()


def read_topic_followups(db, parent, grammar):
    """加载绑定父问式与主题图的可选结构。"""
    identity, members = _read_members(db, "topic_followup", TOPIC_FOLLOWUP, parent)
    if not identity:
        return None
    for (domain,), prop, left, word, right in members:
        if (domain < 1 or not all(map(_valid_units, (prop, word, right)))
                or (left and not _valid_units(left)) or len(prop) > 24
                or max(len(left), len(word), len(right)) > 24
                or followup_clauses((*left, *word, *right), grammar) != (((), (*left, *word, *right)),)):
            raise ValueError("无效的主题续问成员")
    return TrainedTopicFollowups(identity, members)
