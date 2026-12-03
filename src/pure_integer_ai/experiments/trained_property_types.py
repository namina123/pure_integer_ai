"""按已绑定的实体身份复验训练所得的类型证据。"""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import groupby

from pure_integer_ai.cognition.understanding.query_open_roles import pack_record
from pure_integer_ai.experiments.trained_property_context import _read_members, _valid_units, topic_in_domain


SUBJECT_TYPE, TYPE_PROOF, TYPED_TOPIC = 93304, 93305, 93306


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
