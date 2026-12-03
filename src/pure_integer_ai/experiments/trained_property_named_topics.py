"""从当前完整点名问式登记可供后续采用的主体证据。"""

from dataclasses import dataclass

from pure_integer_ai.cognition.understanding.query_open_roles import pack_record
from pure_integer_ai.experiments.trained_property_construction import SUBJECT, _contains
from pure_integer_ai.experiments.trained_property_context import _read_members, _valid_units, topic_in_domain


NAMED_PROPERTY_TOPIC = 93309


@dataclass(frozen=True, slots=True)
class TrainedNamedPropertyTopics:
    """保存点名问式与同主体续问的已训练关系。"""

    identity: tuple[int, ...]
    relations: tuple


def read_named_property_topics(db, parent):
    """校验关系的父图、域及属性标识。"""
    identity, members = _read_members(db, "named_property_topic", NAMED_PROPERTY_TOPIC, parent)
    if not identity:
        return None
    for (domain,), attribute in members:
        if domain < 1 or not _valid_units(attribute):
            raise ValueError("点名问式的主题授权关系非法")
    return TrainedNamedPropertyTopics(identity, members)


def named_property_topic(graph, runtime, values, subjects):
    """用当前原文和完整身份授权主题，所问属性值无需存在。"""
    from pure_integer_ai.experiments.trained_property_question_graph import bind_property_subject, subject_binding

    model = graph.named_topics
    if model is None or any(_contains(values, word) for word in graph.topic_grammar.blocked):
        return None
    request = graph.match(values, subjects)
    if request is None or not request.subject:
        return None
    binding = bind_property_subject(runtime, request)
    if binding is None:
        return None
    subject, facts = binding
    if not any(subject_binding(fact).filler.stable_key() == subject for fact in facts):
        return None
    if not any(prop == request.attribute and topic_in_domain(subject, domain)
               for (domain,), prop in model.relations):
        return None
    aliases = graph.aliases
    if aliases is not None and aliases.competes(subject) and not aliases.subject_proof(request.subject, subject):
        return None
    if request.reference_type and not graph.subject_types.proof(
            subject, request.topic_domain, request.reference_type, request.attribute):
        return None
    span, = ((left, right) for role, left, right in request.layout if role == SUBJECT)
    proof = pack_record(NAMED_PROPERTY_TOPIC, model.identity, request.attribute, request.construction_key,
                        (request.topic_domain, request.reference_type), *request.layout)
    return subject, span, proof
