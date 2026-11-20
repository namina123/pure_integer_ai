"""挂载操作构造图，并续接 Companion 中实际交付的当前请求。"""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import sqlite3

from pure_integer_ai.cognition.shared.identity import ObjectIdentity
from pure_integer_ai.cognition.shared.memory_record_identity import observation_reference_source
from pure_integer_ai.cognition.shared.memory_event import MemoryObjectRef
from pure_integer_ai.cognition.understanding.operation_goal_syntax import (
    FOCUS, GoalReading, GoalRule, recognize_goal, projection_from_key,
)
from pure_integer_ai.cognition.understanding.query_input_structure import InputSemanticCandidate, InputSpan
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.cognition.understanding.query_operation_requests import OperationRequestFrame
from pure_integer_ai.storage import discipline as disc
from pure_integer_ai.storage.backend import TYPE_INT, register_extension_table
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


FOCUS_ENTRY = 93214
GRAPH = 93216
TABLE = "operation_goal_focus"


def grammar_identity(provenance, words, rules):
    """承诺词形、结构、父框架及训练证据身份。"""
    return tuple(sha256(encode_integer_tuple(pack_record(
        GRAPH, provenance, pack_record(GRAPH, *((symbol, *units) for symbol, units in words)),
        pack_record(GRAPH, *rules)))).digest())


@dataclass(frozen=True, slots=True)
class OperationGoalGraph:
    """读取现役图许可，无训练正文的局部构造。"""

    words: dict
    rules: tuple
    frames: dict
    graph_key: tuple
    context_frames: dict

    def project(self, structure, memory, observation):
        """完整覆盖后交给原程序，未决项继续由已有澄清链处理。"""
        if (structure.assertion_scope_bindings or structure.relation_question_bindings
                or structure.pending_relation_composition_bindings or structure.graph_object_keys
                or structure.operation_keys):
            return structure, None
        prior = previous_focus(memory, observation) if memory is not None else None
        if prior is not None:
            prior = (self.context_frames.get(prior[0], prior[0]), *prior[1:])
        goal = recognize_goal(structure, self.words, self.rules, self.frames, self.graph_key, prior)
        if goal is None:
            return structure, None
        binding = goal.binding()
        adopted_members = {item for group in goal.targets for item in group}
        # 组合的完整覆盖表明句内各局部关系是同一个请求的材料。
        projected = replace(
            structure, spans=tuple(sorted(set((*structure.spans, *goal.spans)), key=InputSpan.stable_key)),
            semantic_candidates=tuple(sorted(adopted_members, key=InputSemanticCandidate.stable_key)),
            carrier_candidates=(), relation_candidates=(), open_relations=(), concept_links=(),
            concept_routes=(), discourse_compositions=(), discourse_gaps=(),
            operation_keys=(binding.operation_key,) if binding else (),
            operation_request_bindings=(binding,) if binding else (),
        )
        return projected, goal


def _reader_contract(frame):
    """同操作的自然变体共享语义身份，来源许可和有序角色保持一致。"""
    return (frame.operation_key, frame.readers, frame.source_identity, frame.license_identity,
            frame.source.owner, frame.source.versions)


def read_goal_graph(path, allowed_frames, result_frames=()):
    """冷验证全部有序成员，程序和作用域只能来自实际挂载父框架。"""
    file = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)) as db:
        provenance, offered = (decode_integer_tuple(value) for value in
                               db.execute("SELECT provenance,key FROM owner").fetchone())
        words = tuple(sorted((symbol, decode_integer_tuple(value)) for symbol, value in
                             db.execute("SELECT symbol,units FROM lexeme")))
        rules = tuple(sorted(decode_integer_tuple(value) for value, in db.execute("SELECT key FROM rule")))
    if not provenance or not words or not rules or offered != grammar_identity(provenance, words, rules):
        raise ValueError("goal graph identity does not cover the mounted grammar")
    by_symbol = defaultdict(list)
    for symbol, units in words:
        if symbol < 1 or not 1 <= len(units) <= 64 or any(
                value > 0x10FFFF or 0xD800 <= value <= 0xDFFF for value in units):
            raise ValueError("invalid goal lexeme scalar span")
        by_symbol[symbol].append(units)
    frames = {frame.stable_key(): frame for frame in allowed_frames}
    roster = tuple(GoalRule.from_key(key) for key in rules)
    for rule in roster:
        if (not {rule.frame_key, *rule.context_frames} <= frames.keys()
                or any(symbol and symbol not in by_symbol for _, _, symbol in rule.steps)):
            raise ValueError("goal graph has an unmounted parent or language member")
    result_set = set(result_frames)
    targets = defaultdict(set)
    for rule in roster:
        for frame_key in rule.context_frames:
            if frame_key not in result_set:
                targets[_reader_contract(frames[frame_key])].add(frame_key)
    same_context = {}
    for frame_key, frame in frames.items():
        options = targets.get(_reader_contract(frame), ())
        if frame_key not in result_set and len(options) == 1:
            same_context[frame_key] = next(iter(options))
    return OperationGoalGraph({symbol: tuple(forms) for symbol, forms in by_symbol.items()},
                              roster, frames, offered, same_context)


def exact_focus(structure):
    """已有精确请求也可供下一轮指代，保留所有实际 role 投影。"""
    if len(structure.operation_request_bindings) != 1:
        return None
    binding, = structure.operation_request_bindings
    members = {item.stable_key(): item for item in structure.semantic_candidates}
    return GoalReading(
        OperationRequestFrame.from_stable_key(binding.frame_key), binding.source_ref,
        tuple(tuple(members[key] for key in row[3]) for row in binding.readings), (), binding.syntax,
    )


def _focus_table(memory):
    """用当前 Companion 中的逻辑轮次索引完整证据。"""
    register_extension_table(memory.backend, TABLE, (("turn", TYPE_INT), ("entry", TYPE_INT)),
                             discipline=disc.DISC_APPEND_ONLY, recovery_key=("turn",))


def _declared_scope(memory, observation):
    """只消费当前 owner 的已写入观察。"""
    if (not isinstance(observation, MemoryObjectRef)
            or observation.owner != memory.owner
            or observation.memory_space != memory.intake.event_log.memory_space_identity):
        raise ValueError("goal context crossed Companion owner")
    source = observation_reference_source(observation)
    actual = memory.intake.result_for_source(source).observation_ref
    if source.owner != memory.owner or actual != observation:
        raise ValueError("goal context does not name a declared observation")
    return source


def record_goal_focus(memory, goal, observation, proof_ref, output):
    """与回复采用共用事务，只保存可证角色与当前交付来源。"""
    source = _declared_scope(memory, observation)
    if output.source.owner != memory.owner or output.turn_seq != source.document_id + 1:
        raise ValueError("goal focus must belong to the current response")
    entry = pack_record(FOCUS_ENTRY, goal.focus_key(), observation.stable_key(), proof_ref.stable_key())
    _focus_table(memory)
    registry = memory.intake.event_log.scoped_identities.registry
    identity = registry.register(FOCUS_ENTRY, entry)
    memory.backend.insert(TABLE, {"turn": output.turn_seq, "entry": identity})


def previous_focus(memory, current):
    """从同会话紧邻的已交付步骤恢复对象，读取范围与候选身份固定。"""
    from pure_integer_ai.experiments.trained_response_delivery import DELIVERY_PROOF_IDENTITY, read_delivery_proof

    before = memory._next_turn_seq if current is None else _declared_scope(memory, current).document_id
    if before <= 2:
        return None
    _focus_table(memory)
    rows = memory.backend.select(TABLE, where={"turn": before - 1}, limit=2)
    if not rows:
        return None
    row, = rows
    registry = memory.intake.event_log.scoped_identities.registry
    focus, previous, delivery = unpack_record(registry.read_key(FOCUS_ENTRY, row["entry"]), FOCUS_ENTRY)
    proof = unpack_record(read_delivery_proof(memory, ObjectIdentity.from_stable_key(delivery)),
                          DELIVERY_PROOF_IDENTITY)
    previous_ref = MemoryObjectRef.from_stable_key(previous)
    source = _declared_scope(memory, previous_ref)
    if (source.document_id != before - 2 or proof[0] not in ((3,), (4,), (5,)) or proof[2] != previous):
        raise ValueError("goal focus no longer links to its exact delivery")
    frame, _, members = unpack_record(focus, FOCUS)
    groups = tuple(tuple(projection_from_key(key) for key in unpack_record(group, FOCUS))
                   for group in unpack_record(members, FOCUS))
    return frame, delivery, groups
