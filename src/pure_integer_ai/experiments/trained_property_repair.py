"""把已交付的属性澄清连接到下轮明确提供的唯一主体。"""

from dataclasses import dataclass, replace
from hashlib import sha256

from pure_integer_ai.cognition.shared.hypothesis import EVIDENCE_UNKNOWN
from pure_integer_ai.cognition.shared.memory_event import MemoryObjectRef
from pure_integer_ai.cognition.shared.memory_record_identity import observation_reference_source
from pure_integer_ai.cognition.shared.query_state import SPACE_MEMORY
from pure_integer_ai.cognition.understanding.memory_intake import HypothesisIntakeDraft
from pure_integer_ai.cognition.understanding.query_memory_candidates import (
    MEMORY_CANDIDATE_VERSION, MEMORY_CATEGORY_PROPERTY_SUBJECT,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_property_types import TYPED_TOPIC, typed_topic_signal
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


REPAIR_GRAPH, REPAIR_FRAME, MISSING_SUBJECT = 93287, 93288, 93289


def repair_graph_digest(source, frames):
    """绑定训练来源、父问式和有序主体补足框架。"""
    return tuple(sha256(encode_integer_tuple(pack_record(REPAIR_GRAPH, source, *frames))).digest())


@dataclass(frozen=True, slots=True)
class PropertyRepairGrammar:
    identity: tuple[int, ...]
    frames: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]

    def subject_span(self, values, subjects):
        """读出唯一覆盖全输入的主体及其原始区间。"""
        matches = set()
        for prefix, suffix in self.frames:
            start = len(prefix)
            end = len(values) - len(suffix)
            if start < end and values[:start] == prefix and values[end:] == suffix:
                name = values[start:end]
                if name in subjects:
                    matches.add((name, start, end))
        return next(iter(matches)) if len(matches) == 1 else None


def read_property_repair(db, property_digest):
    """校验补足课程的整数成员与挂载的属性语法身份。"""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='property_repair_owner'").fetchone() is None:
        return None
    source, digest = (decode_integer_tuple(row) for row in db.execute(
        "SELECT provenance,digest FROM property_repair_owner").fetchone())
    keys = tuple(sorted(decode_integer_tuple(row) for row, in db.execute("SELECT key FROM property_repair")))
    frames = tuple(unpack_record(key, REPAIR_FRAME) for key in keys)
    if (len(source) <= len(property_digest) or source[:len(property_digest)] != tuple(property_digest)
            or not keys or digest != repair_graph_digest(source, keys)
            or any(len(parts) != 2 or any(len(part) > 64 or any(
                value > 0x10FFFF or 0xD800 <= value <= 0xDFFF for value in part) for part in parts)
                   for parts in frames)):
        raise ValueError("属性主体补足图与挂载的问式身份不符")
    return PropertyRepairGrammar(digest, frames)


def repair_scope(structure):
    """将当前操作、断言、关系问句等独立请求与属性补足区分开。"""
    return (structure is not None and bool(structure.token_values)
            and not (structure.graph_object_keys or structure.operation_keys
                     or structure.operation_request_bindings or structure.assertion_scope_bindings
                     or structure.relation_question_bindings or structure.discourse_compositions
                     or structure.pending_relation_composition_bindings))


def missing_subject_hypothesis(graph, runtime, structure, source):
    """只为已经完整读出、缺明确主体的属性请求生成开放假设。"""
    from pure_integer_ai.experiments.trained_property_question_graph import has_property_subject_mention

    if not repair_scope(structure):
        return None
    values = structure.token_values
    if has_property_subject_mention(graph, runtime, values):
        return None
    request = graph.match(values, ())
    if request is None or request.subject:
        return None
    domain = ((request.topic_domain,),) if request.topic_domain else ()
    scope = (typed_topic_signal(graph, request),) if request.reference_type else domain
    signal = pack_record(MISSING_SUBJECT, graph.repair.identity, source.stable_key(), request.attribute,
                         pack_record(REPAIR_FRAME, *request.layout), (len(values),), *scope)
    candidate = pack_record(MEMORY_CANDIDATE_VERSION, (MEMORY_CATEGORY_PROPERTY_SUBJECT,), signal)
    return HypothesisIntakeDraft(signal, (MISSING_SUBJECT,), candidate, signal, EVIDENCE_UNKNOWN,
                                 reason_key=(MISSING_SUBJECT,), detail=signal)


def pending_property(memory, observation, grammar, *, active=None, property_graph=None):
    """从一个已声明用户话轮恢复唯一属性和精确 O/H/E。"""
    result = _pending_property(memory, observation, grammar, active=active, property_graph=property_graph)
    return result[:2] if result is not None else None


def _pending_property(memory, observation, grammar, *, active=None, property_graph=None):
    """恢复待补属性、域和类型，并从原输入重读带类型的问式。"""
    from pure_integer_ai.experiments.trained_dialogue_memory_graph import MemoryActiveStructures
    from pure_integer_ai.experiments.trained_property_question_graph import TYPED_HEAD, covers_subjectless_request

    key = observation.stable_key()
    if active is None:
        active = memory.active_structures(candidate_keys=(), observation_refs=(observation,), context_depth_limit=0)
    matches = tuple(item for item in active.hypotheses
                    if item.observation_key == key and item.hypothesis_kind == (MISSING_SUBJECT,))
    rows = tuple(item for item in active.observations if item.observation_key == key and item.speaker_kind == 1)
    if len(matches) != 1 or len(rows) != 1:
        return None
    hypothesis, = matches
    observed, = rows
    category, signal = unpack_record(hypothesis.candidate_key, MEMORY_CANDIDATE_VERSION)
    identity, source, attribute, layout_key, (width,), *scope = unpack_record(signal, MISSING_SUBJECT)
    layout = unpack_record(layout_key, REPAIR_FRAME)
    witnesses = tuple(item for item in active.evidence if item.hypothesis_key == hypothesis.hypothesis_key)
    if (category != (MEMORY_CATEGORY_PROPERTY_SUBJECT,) or identity != grammar.identity or not attribute
            or source != observation_reference_source(observation).stable_key()
            or len(witnesses) != 1 or witnesses[0].detail != signal or witnesses[0].stance != EVIDENCE_UNKNOWN
            or witnesses[0].source_ref != observed.source_ref or not covers_subjectless_request(layout, width)):
        return None
    domain = reference_type = 0
    if any(row[0] == TYPED_HEAD for row in layout):
        if (len(scope) != 1 or scope[0][:1] != (TYPED_TOPIC,)
                or property_graph is None or property_graph.subject_types is None):
            return None
        record = memory.intake.source_intake.repository.read(observed.source_hash)
        if record.source_key != source or len(record.raw_text) != width:
            return None
        request = property_graph.match(tuple(map(ord, record.raw_text)), ())
        if (request is None or not request.reference_type or request.subject or request.layout != tuple(layout)
                or request.attribute != attribute or scope[0] != typed_topic_signal(property_graph, request)):
            return None
        domain, reference_type = request.topic_domain, request.reference_type
    elif scope:
        if len(scope) != 1 or len(scope[0]) != 1 or scope[0][0] < 1:
            return None
        domain = scope[0][0]
    if not reference_type and property_graph is not None and property_graph.reference_heads is not None:
        record = memory.intake.source_intake.repository.read(observed.source_hash)
        if record.source_key != source or len(record.raw_text) != width:
            return None
        request = property_graph.match(tuple(map(ord, record.raw_text)), ())
        if (request is None or request.subject or request.attribute != attribute
                or (domain and request.topic_domain not in (0, domain))):
            return None
        domain = request.topic_domain or domain
        reference_type = request.reference_type
    dependencies = MemoryActiveStructures(
        (replace(observed, hypothesis_keys=(hypothesis.hypothesis_key,)),), matches, witnesses)
    return attribute, dependencies, domain, reference_type


def evidence_keys(dependencies):
    """按 O/H/E 角色得到一次补足所需的完整引用集合。"""
    return {*(row.observation_key for row in dependencies.observations),
            *(row.hypothesis_key for row in dependencies.hypotheses),
            *(row.evidence_key for row in dependencies.evidence)}


def adopt_property_clarification(plan, state, dependencies):
    """为已选澄清附加当前查询实际消费的属性缺槽证据。"""
    keys = evidence_keys(dependencies)
    used = {row.root_key for row in state.roots if row.owner_space == SPACE_MEMORY}
    used.update(key for item in state.evidence if item.space == SPACE_MEMORY
                for key in (item.hypothesis_key, item.evidence_key) if key)
    if not keys.issubset(used):
        return plan
    refs = {*plan.memory_refs, *(MemoryObjectRef.from_stable_key(key) for key in keys)}
    return replace(plan, memory_refs=tuple(sorted(refs, key=MemoryObjectRef.stable_key)))


def recover_delivered_property(memory, current, grammar):
    """恢复一次已实际交付的主体澄清及其属性证据。"""
    restored = _recover_delivered_property(memory, current, grammar)
    return restored[:2] if restored is not None else None


def _recover_delivered_property(memory, current, grammar, *, property_graph=None):
    """紧邻澄清必须有同一问题的真实交付及实际采用的 O/H/E。"""
    from pure_integer_ai.experiments.trained_response_delivery import DELIVERY_PROOF_IDENTITY, read_delivery_proof

    sequence = observation_reference_source(current).document_id
    if sequence <= 2:
        return None
    preceding = memory.preceding_user_observations(current, history_turns=1)
    if len(preceding) != 1 or observation_reference_source(preceding[0]).document_id != sequence - 2:
        return None
    original, = preceding
    recovered = _pending_property(memory, original, grammar, property_graph=property_graph)
    if recovered is None:
        return None
    outputs = tuple(ref for ref in memory._preceding_response_refs()
                    if observation_reference_source(ref).document_id == sequence - 1)
    if len(outputs) != 1:
        return None
    episodes = memory.response_episodes_for(outputs[0])
    if (len(episodes) != 1 or episodes[0].input_observation_ref != original
            or episodes[0].selected_path_ref is None):
        return None
    episode, = episodes
    proof = unpack_record(read_delivery_proof(memory, episode.selected_path_ref.value()), DELIVERY_PROOF_IDENTITY)
    adopted = tuple(ref.stable_key() for ref in episode.used_memory_refs)
    if (proof[0] != (3,) or proof[1] != observation_reference_source(original).stable_key()
            or proof[2] != original.stable_key() or episode.intent_ref is None
            or proof[3] != episode.intent_ref.value().stable_key()
            or unpack_record(proof[4], 1) != adopted or not evidence_keys(recovered[1]).issubset(adopted)):
        return None
    return recovered


def repaired_property(graph, runtime, memory, current, structure):
    """用本轮已授权的主体跨度补足前轮属性，避免跨域同名择一。"""
    from pure_integer_ai.experiments.trained_property_question_graph import (
        LITERAL, SUBJECT, PropertyQuestion, matching_subjects, subject_binding,
    )

    if current is None or not repair_scope(structure):
        return None
    values = structure.token_values
    names = set(matching_subjects(runtime, values))
    aliases = graph.aliases
    proposals = dict(aliases.matching(values)) if aliases is not None else {}
    if aliases is not None:
        names.update(aliases.conflicting_mentions(values))
    span = graph.repair.subject_span(values, names | proposals.keys())
    if span is None:
        return None
    name, start, end = span
    target = proposals.get(name, ())
    if (aliases is not None and aliases.conflicted(name)) or (name in names and target):
        return None
    restored = _recover_delivered_property(memory, current, graph.repair, property_graph=graph)
    if restored is None:
        return None
    if not target:
        entities = {subject_binding(fact).filler.stable_key() for fact in runtime.page_in_for_values(name)
                    if tuple(map(ord, subject_binding(fact).surface)) == name}
        if len(entities) != 1:
            return None
    attribute, dependencies, domain, reference_type = restored
    layout = tuple(row for row in ((LITERAL, 0, start), (SUBJECT, start, end), (LITERAL, end, len(values)))
                   if row[1] < row[2])
    request = PropertyQuestion(name, attribute, layout, target, aliases.identity if target else (),
                               domain, reference_type=reference_type)
    return request, dependencies
