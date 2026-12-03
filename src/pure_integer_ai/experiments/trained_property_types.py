"""按已绑定的实体身份复验训练所得的类型证据。"""

from bisect import bisect_left
from dataclasses import dataclass, replace
from itertools import groupby

from pure_integer_ai.cognition.understanding.query_open_roles import pack_record
from pure_integer_ai.experiments.trained_property_context import _read_members, _valid_units, topic_in_domain


SUBJECT_TYPE, TYPE_PROOF, TYPED_TOPIC = 93304, 93305, 93306
REFERENCE_HEAD, REFERENCE_HEAD_USE = 93307, 93308


@dataclass(frozen=True, slots=True)
class TrainedSubjectTypes:
    """以完整主体键索引类型关系，保留每条结构见证。"""

    identity: tuple[int, ...]
    subjects: tuple

    def proof(self, subject, domain, required, attribute):
        """以两种独立关系支持所需类型，保留其它类型的竞争。"""
        index = bisect_left(self.subjects, (subject,))
        if index == len(self.subjects) or self.subjects[index][0] != subject:
            return ()
        _, members = self.subjects[index]
        witnesses = tuple(row for row in members if row[0][0] == domain and row[2] != attribute)
        if ({kind for (_, kind), *_ in witnesses} != {required}
                or len({prop for _, _, prop, _ in witnesses}) < 2):
            return ()
        return pack_record(TYPE_PROOF, self.identity, subject, (domain, required), attribute,
                           *(pack_record(SUBJECT_TYPE, *witness) for witness in witnesses))


def read_subject_types(db, parent):
    """恢复整数类型边并核对主体域与结构见证。"""
    identity, members = _read_members(db, "subject_type", SUBJECT_TYPE, parent)
    if not identity:
        return None
    for (domain, kind), subject, prop, (ordinal,) in members:
        if domain < 1 or kind < 1 or ordinal < 1 or not _valid_units(prop) or not topic_in_domain(subject, domain):
            raise ValueError("主体类型成员或证据非法")
    ordered = sorted(members, key=lambda row: (row[1], row))
    return TrainedSubjectTypes(identity, tuple((subject, tuple(rows))
                               for subject, rows in groupby(ordered, key=lambda row: row[1])))


def typed_topic_signal(graph, request):
    """绑定有类型续问的规范属性、指称类型、构造身份和原文跨度。"""
    return pack_record(TYPED_TOPIC, graph.subject_types.identity, request.attribute,
                       (request.topic_domain, request.reference_type), request.construction_key, *request.layout)


@dataclass(frozen=True, slots=True)
class TrainedReferenceHeads:
    """保留独立归纳的句首位置关系及其来源。"""

    identity: tuple[int, ...]
    members: tuple

    def constrain(self, values, request):
        """把完整旧问式首段内的类型指称投影到其原始跨度。"""
        from pure_integer_ai.experiments.trained_property_construction import LITERAL, TYPED_HEAD

        if request.subject or request.reference_type or not request.layout:
            return request
        end = 0
        for role, start, right in request.layout:
            if role != LITERAL or start != end:
                break
            end = right
        if not end:
            return request
        candidates = tuple(member for member in self.members
                           if len(member[1]) + len(member[2]) <= end
                           and values[:len(member[1]) + len(member[2])] == (*member[1], *member[2]))
        if not candidates:
            return request
        scopes = {(member[0], len(member[1])) for member in candidates}
        if len(scopes) != 1:
            return None
        member = max(candidates, key=lambda row: len(row[2]))
        (domain, kind), prefix, head = member
        if request.topic_domain not in (0, domain):
            return None
        left, right = len(prefix), len(prefix) + len(head)
        pieces = ((LITERAL, 0, left), (TYPED_HEAD, left, right), (LITERAL, right, end))
        span = tuple(item for item in pieces if item[1] < item[2])
        use = pack_record(REFERENCE_HEAD_USE, self.identity, pack_record(REFERENCE_HEAD, *member),
                          request.construction_key)
        return replace(request, topic_domain=domain, reference_type=kind, construction_key=use,
                       layout=(*span, *(row for row in request.layout if row[1] >= end)))


def read_reference_heads(db, parent):
    """核对类型指称的位置、长度及挂载关系身份。"""
    identity, members = _read_members(db, "property_reference_head", REFERENCE_HEAD, parent)
    if not identity:
        return None
    for (domain, kind), prefix, head in members:
        if (domain < 1 or kind < 1 or len(prefix) > 16 or not 1 <= len(head) <= 20
                or (prefix and not _valid_units(prefix)) or not _valid_units(head)):
            raise ValueError("属性指称头的整数成员非法")
    return TrainedReferenceHeads(identity, members)
