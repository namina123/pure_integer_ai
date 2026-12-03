"""读取有序属性陈述，以已授权主题及 Core 事实核验本轮作用域。"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pure_integer_ai.cognition.shared.hypothesis import EVIDENCE_UNKNOWN
from pure_integer_ai.cognition.shared.memory_record_identity import observation_reference_source
from pure_integer_ai.cognition.shared.query_state import EvidenceEntry
from pure_integer_ai.cognition.understanding.memory_intake import HypothesisIntakeDraft
from pure_integer_ai.cognition.understanding.query_memory_candidates import (
    MEMORY_CANDIDATE_VERSION, MEMORY_CATEGORY_PROPERTY_STATEMENT,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record
from pure_integer_ai.experiments.kdconv_structure_bridge import NAMESPACE, ROLE_SUBJECT
from pure_integer_ai.experiments.trained_property_context import _read_members, _valid_units
from pure_integer_ai.experiments.trained_property_repair import missing_subject_hypothesis, repair_scope
from pure_integer_ai.experiments.trained_property_topic import recover_topic
from pure_integer_ai.experiments.trained_response_context import (
    DeliveredFactualResponseContext, restore_response_contexts,
)
from pure_integer_ai.experiments.trained_topic_actions import bound_statement_fact, read_topic_action

if TYPE_CHECKING:
    from pure_integer_ai.experiments.trained_property_question_graph import PropertyQuestion


PROPERTY_STATEMENT, STATEMENT_OBSERVATION, STATEMENT_PROOF = 93299, 93300, 93301


@dataclass(frozen=True, slots=True)
class TrainedPropertyStatements:
    """保留来源身份以及带值槽和终止符的整数陈述成员。"""

    identity: tuple[int, ...]
    members: tuple[tuple[tuple[int, ...], ...], ...]


def read_property_statements(db, parent):
    """回读仅含可复用局部成分的有序成员。"""
    identity, members = _read_members(db, "property_statement", PROPERTY_STATEMENT, parent)
    if not identity:
        return None
    for (domain,), prop, left, right, stop in members:
        if (domain < 1 or not _valid_units(prop) or not 1 <= len(left) + len(right) <= 24
                or any(part and not _valid_units(part) for part in (left, right))
                or not 1 <= len(stop) <= 2 or not _valid_units(stop)):
            raise ValueError("属性陈述成员非法")
    return TrainedPropertyStatements(identity, members)


@dataclass(frozen=True, slots=True)
class StatementQuestion:
    """陈述成员、闭合的值槽和后置问句在原轮中的有序投影。"""

    model: tuple[int, ...]
    member: tuple[tuple[int, ...], ...]
    span: tuple[int, int, int]
    request: "PropertyQuestion"

    def signal(self, source):
        """用源身份绑定模型成员和两段实际跨度。"""
        return pack_record(STATEMENT_OBSERVATION, source, self.model,
                           pack_record(PROPERTY_STATEMENT, *self.member), self.span,
                           self.request.attribute, (self.request.topic_domain,),
                           self.request.construction_key, *self.request.layout)


def read_statement_question(graph, runtime, structure):
    """在主体未绑定时读取恰好覆盖本轮的前句和后句。"""
    from pure_integer_ai.experiments.trained_property_question_graph import (
        covers_subjectless_request, has_property_subject_mention,
    )

    if graph.statements is None or not repair_scope(structure):
        return None
    values = structure.token_values
    if len(values) > 256 or graph.match(values, ()) is not None:
        return None
    matches = set()
    for member in graph.statements.members:
        (domain,), prop, left, right, stop = member
        if values[:len(left)] != left:
            continue
        ending = (*right, *stop)
        for end in range(len(left) + 2, len(values) - len(ending)):
            split = end + len(ending)
            if values[end:split] != ending:
                continue
            tail = values[split:]
            question = graph.match(tail, ())
            if (question is None or question.subject or question.attribute == prop
                    or question.topic_domain not in (0, domain)
                    or not covers_subjectless_request(question.layout, len(tail))
                    or has_property_subject_mention(graph, runtime, tail)):
                continue
            matches.add(StatementQuestion(graph.statements.identity, member, (len(left), end, split),
                                          next(graph._offset((question,), split))))
    if matches:
        return next(iter(matches)) if len(matches) == 1 else None
    action = read_topic_action(graph, runtime, values)
    if action is None or action.request is None:
        return None
    return StatementQuestion(action.origin or graph.topic_actions.identity, action.statement_member(),
                             action.span[1:], action.request)


def property_context_hypothesis(graph, runtime, structure, source):
    """记录本轮未绑定的陈述问句，保留现有缺主体入口。"""
    reading = read_statement_question(graph, runtime, structure)
    if reading is None:
        return missing_subject_hypothesis(graph, runtime, structure, source) if graph.repair is not None else None
    signal = reading.signal(source.stable_key())
    candidate = pack_record(MEMORY_CANDIDATE_VERSION, (MEMORY_CATEGORY_PROPERTY_STATEMENT,), signal)
    return HypothesisIntakeDraft(signal, (STATEMENT_OBSERVATION,), candidate, signal,
                                 EVIDENCE_UNKNOWN, reason_key=(STATEMENT_OBSERVATION,), detail=signal)


def statement_dependencies(memory, current, values, signal):
    """只取与当前原文和挂载图重新匹配的唯一陈述 O/H/E。"""
    from pure_integer_ai.experiments.trained_dialogue_memory_graph import MemoryActiveStructures

    active = memory.active_structures(candidate_keys=(), observation_refs=(current,), context_depth_limit=0)
    observations = tuple(row for row in active.observations
                         if row.observation_key == current.stable_key() and row.speaker_kind == 1)
    hypotheses = tuple(row for row in active.hypotheses
                       if row.observation_key == current.stable_key() and row.hypothesis_kind == (STATEMENT_OBSERVATION,))
    if len(observations) != 1 or len(hypotheses) != 1:
        return None
    observed, = observations
    hypothesis, = hypotheses
    record = memory.intake.source_intake.repository.read(observed.source_hash)
    if (record.source_key != observation_reference_source(current).stable_key()
            or tuple(map(ord, record.raw_text)) != values):
        return None
    evidence = tuple(row for row in active.evidence if row.hypothesis_key == hypothesis.hypothesis_key)
    if (hypothesis.candidate_key != pack_record(
            MEMORY_CANDIDATE_VERSION, (MEMORY_CATEGORY_PROPERTY_STATEMENT,), signal)
            or hypothesis.hypothesis_key not in observed.hypothesis_keys or len(evidence) != 1
            or evidence[0].source_ref != observed.source_ref or evidence[0].stance != EVIDENCE_UNKNOWN
            or evidence[0].detail != signal):
        return None
    return MemoryActiveStructures((replace(observed, hypothesis_keys=(hypothesis.hypothesis_key,)),),
                                  hypotheses, evidence)


def statement_topic(memory, current, graph, *, runtime=None):
    """用已授权用户引入或紧邻事实交付绑定主体，竞争时保持未决。"""
    from pure_integer_ai.experiments.trained_dialogue_memory_graph import MemoryActiveStructures
    from pure_integer_ai.experiments.trained_property_history import allows_delivered_property_subject

    user = recover_topic(memory, current, graph.topic_grammar, property_graph=graph, runtime=runtime)
    before = observation_reference_source(current).document_id
    refs = tuple(ref for ref in memory._preceding_response_refs()
                 if observation_reference_source(ref).document_id == before - 1)
    if not refs:
        return user
    active = memory.active_structures(candidate_keys=(), observation_refs=refs, context_depth_limit=0)
    delivered = tuple(context for context in restore_response_contexts(memory, active)
                      if isinstance(context, DeliveredFactualResponseContext) and context.observation in refs)
    if not delivered:
        return user
    subjects = {slot.filler.stable_key() for context in delivered for slot in context.slots
                if slot.role.components[-2:] == (NAMESPACE, ROLE_SUBJECT)}
    if len(delivered) != 1 or len(subjects) != 1:
        return None
    topic, = subjects
    if user is not None:
        return user if user[0] == topic else None
    context, = delivered
    if not allows_delivered_property_subject(
            memory, context, graph.topic_grammar, topic, property_graph=graph, runtime=runtime):
        return None
    key = context.hypothesis.stable_key()
    observations = tuple(replace(row, hypothesis_keys=(key,)) for row in active.observations
                         if row.observation_key == context.observation.stable_key() and key in row.hypothesis_keys)
    hypotheses = tuple(row for row in active.hypotheses if row.hypothesis_key == key)
    evidence = tuple(row for row in active.evidence if row.hypothesis_key == key
                     and row.evidence_key in context.evidence_keys)
    if len(observations) != 1 or len(hypotheses) != 1 or not evidence:
        return None
    return topic, MemoryActiveStructures(observations, hypotheses, evidence)


def check_statement_fact(runtime, topic, structure, reading, signal):
    """先按主体和属性独立选取唯一 Core 命题，再比对原值区间。"""
    start, end, _ = reading.span
    premise = bound_statement_fact(runtime, topic, reading.member, structure.token_values[start:end])
    if premise is None:
        return None
    fact, binding = premise
    proposition = fact.proposition.stable_key()
    source = (fact.source_hash,)
    proof = pack_record(STATEMENT_PROOF, signal, topic, proposition, source,
                        binding.role.stable_key(), binding.filler.stable_key())
    return EvidenceEntry(source, proposition, scope_key=structure.source_ref, payload_key=proof)
