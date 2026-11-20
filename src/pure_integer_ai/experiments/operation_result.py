"""有来源的操作结论和取消目标。沿用当前查询、真实证据与 Companion 交付。"""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sqlite3

from pure_integer_ai.cognition.shared.identity import OBJECT_STRUCTURE_CONCEPT, ObjectIdentity
from pure_integer_ai.cognition.shared.integer_operation_execution import READY, UNKNOWN, OperationExecution, request_environment
from pure_integer_ai.cognition.shared.integer_operation_context_join import bind_operation_atom
from pure_integer_ai.cognition.shared.integer_operation_verifier import verify_integer_operation
from pure_integer_ai.cognition.shared.memory_event import MemoryObjectRef
from pure_integer_ai.cognition.shared.query_driver import unvisited_frontier
from pure_integer_ai.cognition.shared.query_state import (
    BindingEntry, ROOT_PENDING, TERMINATION_BUDGET_EXHAUSTED, TERMINATION_DIALOGUE_UNKNOWN,
    TERMINATION_OPERATION_RESULT, TERMINATION_REQUEST_CANCELLED,
)
from pure_integer_ai.cognition.shared.response_plan import ResponsePlan, ResponseRealization, ResponseSlot, response_act_identity
from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.observed_request_protocol import program_digest
from pure_integer_ai.cognition.understanding.query_memory_candidates import _parts, memory_operation_request_binding
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.cognition.understanding.query_operation_requests import InputOperationRequestBinding, OperationRequestFrame
from pure_integer_ai.experiments.operation_companion_query import operation_companion_consumed
from pure_integer_ai.experiments.operation_core_context import read_operation_core_context
from pure_integer_ai.experiments.operation_output_query import consumed_request_key, execution_proof_consumed
from pure_integer_ai.experiments.trained_response_delivery import DELIVERY_PROOF_IDENTITY, GenericResponseGeneration
from pure_integer_ai.storage import discipline as disc
from pure_integer_ai.storage.backend import TYPE_INT, register_extension_table
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


MODE, PROOF, TASK, WORDS = range(93100, 93104)
COMPARE, CANCEL = 1, 2
DIFFERENT, SAME, CANCELLED, INACTIVE, UNDETERMINED = range(5)
TABLE = 'operation_result_adoption'


@dataclass(frozen=True, slots=True)
class ResultMode:
    """精确读者框架、程序身份、两端计算坐标和许可输出词形。"""
    kind: int
    frame_key: tuple
    program_sha: tuple
    operands: tuple
    words: tuple
    source_sha: tuple

    def __post_init__(self):
        if (self.kind not in (COMPARE, CANCEL) or len(self.operands) != 2
                or len(set(self.operands)) != 2 or min(self.operands) < 1
                or len(self.words) != (3 if self.kind == COMPARE else 2)
                or len(set(self.words)) != len(self.words)
                or any(not value or len(value) > 32 for value in self.words)
                or any(len(value) != 32 or any(i > 255 for i in value) for value in
                       (self.program_sha, self.source_sha))):
            raise ValueError('incomplete result mode')
        for value in self.words:
            validate_unicode_scalars(value)

    def stable_key(self):
        """以整数成员保留授权及实际词形。"""
        return pack_record(MODE, (self.kind,), self.frame_key, self.program_sha, self.operands,
                           pack_record(WORDS, *self.words), self.source_sha)

    @classmethod
    def from_key(cls, key):
        """冷恢复，不补默认值。"""
        kind, frame, digest, operands, words, source = unpack_record(key, MODE)
        mode = cls(*kind, frame, digest, operands, unpack_record(words, WORDS), source)
        if mode.stable_key() != key:
            raise ValueError('result mode encoding changed')
        return mode


def read_modes(path, frames, witnesses):
    """只读当前训练后组件，逐元复核实际程序和读者资格。"""
    path = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)) as db:
        modes = tuple(ResultMode.from_key(decode_integer_tuple(raw)) for raw, in
                      db.execute('SELECT key FROM mode ORDER BY key'))
    mounted_shapes = {(frame.readers, frame.gaps) for frame in frames}
    programs = {program_digest(w):w for w in witnesses}
    choices = {}
    for mode in modes:
        frame = OperationRequestFrame.from_stable_key(mode.frame_key)
        witness = programs.get(mode.program_sha)
        if witness is None or frame.operation_key != witness.program.operation_key or frame.composition_key:
            raise ValueError('result mode is missing its exact mounted frame/program')
        program = witness.program
        output_variables = {v for p in program.projections for role,v in program.atoms[p.atom-1].role_variables if role in p.roles}
        if (program.path_query is not None or len(frame.readers) != 2
                or set(mode.operands) & set(program.external_variables)
                or not set(mode.operands) <= output_variables or (frame.readers, frame.gaps) in mounted_shapes):
            raise ValueError('result operands do not map to internal projected graph variables')
        choices[mode.frame_key] = mode
        mounted_shapes.add((frame.readers, frame.gaps))
    return choices


def comparison_values(execution, facts, operands):
    """同一次唯一执行中按声明坐标读两个结果，保留各自完整身份。"""
    if execution.status != READY or len(execution.matches) != 1:
        raise ValueError('comparison evidence is incomplete')
    match, = execution.matches
    by_key = {fact.proposition_key:fact for fact in facts}
    env = request_environment(execution.witness.program, execution.variables)
    for atom, key in zip(execution.witness.program.atoms, match, strict=True):
        env = bind_operation_atom(atom, by_key[key], env)
        if env is None:
            raise ValueError('comparison operands changed')
    return tuple(env[index].stable_key() for index in operands)


def register_result_table(memory):
    """把索引放入同一包外 Companion 事务。"""
    register_extension_table(memory.backend, TABLE, [('task',TYPE_INT),('turn',TYPE_INT),('proof',TYPE_INT)],
        discipline=disc.DISC_APPEND_ONLY, indexes=[('task','turn')], recovery_key=('task','turn'))


def task_key(memory, mode, request):
    """同一会话内的比较目标由权限、坐标和两个实体决定。"""
    return pack_record(TASK, memory.owner.stable_key(), mode.program_sha, mode.operands,
                       *sorted(row[1] for row in request.readings))


def result_terminal(answer):
    """未知、成功及取消在 QueryState 中拥有各自的终止语义。"""
    if answer in (DIFFERENT, SAME):
        return TERMINATION_OPERATION_RESULT
    if answer == UNDETERMINED:
        return TERMINATION_DIALOGUE_UNKNOWN
    return TERMINATION_REQUEST_CANCELLED


def latest_task(memory, task):
    """只读最新已交付的同一目标，冷恢复完整证明而非复用旧回答。"""
    register_result_table(memory)
    registry = memory.intake.event_log.scoped_identities.registry
    identity = registry.identity_hash(TASK, task)
    rows = memory.backend.select(TABLE, where={'task':identity}, order_by='turn', descending=True, limit=1)
    if not rows:
        return ()
    row, = rows
    fields = _parts(registry.read_key(DELIVERY_PROOF_IDENTITY, row['proof']), DELIVERY_PROOF_IDENTITY)
    if len(fields) != 7 or fields[0] != (5,):
        raise ValueError('result task points outside the typed delivery ledger')
    outcome, _, full_task, *_ = unpack_record(fields[-1], PROOF)
    if full_task != task:
        raise ValueError('result task digest collides with another task')
    return (row['proof'], *outcome)


def record_result_task(memory, key, output_turn, proof_hash):
    """登记同一交付事务中产生的任务状态。"""
    _, _, task, *_ = unpack_record(key, PROOF)
    register_result_table(memory)
    registry = memory.intake.event_log.scoped_identities.registry
    memory.backend.insert(TABLE, {'task':registry.identity_hash(TASK,task), 'turn':output_turn, 'proof':proof_hash})


def verify_result_delivery(memory, state, generation):
    """交付只采用同次 QueryState 中已授权的输出及取消对象。"""
    outcome, current, task, mode_key, observation, *details = unpack_record(generation.result_proof, PROOF)
    kind, answer = outcome
    mode = ResultMode.from_key(mode_key)
    request = InputOperationRequestBinding.from_stable_key(current)
    response = generation.response_plan
    valid_answers = (DIFFERENT, SAME, UNDETERMINED) if kind == COMPARE else (CANCELLED, INACTIVE)
    if (kind != mode.kind or answer not in valid_answers or request.source_ref != state.query_key
            or request.frame_key != mode.frame_key
            or task != task_key(memory, mode, request) or observation != generation.input_observation.stable_key()
            or response.evidence_refs != (generation.result_proof,)
            or response.scope_and_time != (PROOF, kind, answer)
            or state.termination != result_terminal(answer)
            or BindingEntry((PROOF,kind),generation.result_proof,space=3,scope_key=state.query_key) not in state.bindings):
        raise ValueError('result delivery differs from the current proof')
    if kind == COMPARE:
        execution = OperationExecution.from_stable_key(details[0])
        if (execution.query_key != state.query_key
                or program_digest(execution.witness) != mode.program_sha
                or tuple((v,f.stable_key()) for v,f in execution.variables) !=
                    tuple(sorted((v,f) for v,f,*_ in request.readings))):
            raise ValueError('result execution differs from its current request')
        if answer == UNDETERMINED:
            if len(details) != 1 or execution.status != UNKNOWN or execution.outputs:
                raise ValueError('unknown result lacks current incomplete execution')
            word = mode.words[2]
        elif (len(details) != 3 or answer != int(details[1] == details[2])
              or not execution_proof_consumed(execution,state) or not operation_companion_consumed(execution,state)):
            raise ValueError('delivered comparison has inconsistent operands')
        else:
            word = mode.words[answer]
    else:
        prior = latest_task(memory, task)
        if details != [prior] or answer != (CANCELLED if prior and prior[2] in (DIFFERENT,SAME) else INACTIVE):
            raise ValueError('cancellation target changed before delivery')
        word = mode.words[answer-CANCELLED]
    if generation.emitted_units != word:
        raise ValueError('realization differs from the trained result form')


def build_result(bridge, mode, structure, state, execution, *, logical_conflict):
    """消费同次读者与证据。取消只更新目标，比较才查询实际类别。"""
    obs = bridge._input_observation_ref
    if (obs is None or logical_conflict or state.termination == TERMINATION_BUDGET_EXHAUSTED
            or {root.owner_space for root in state.roots} != {1,2,3}
            or any(root.status == ROOT_PENDING for root in state.roots)
            or unvisited_frontier(state.frontier, state.visited)):
        return state, None, None
    request, = structure.operation_request_bindings
    current = consumed_request_key(request.operation_key, state, bridge._memory_hypotheses, obs.stable_key())
    if current != request.stable_key() or request.frame_key != mode.frame_key:
        return state, None, None
    hypotheses = tuple(MemoryObjectRef.from_stable_key(item.hypothesis_key)
                       for item in bridge._memory_hypotheses if item.observation_key == obs.stable_key()
                       and memory_operation_request_binding(item.candidate_key) == request)
    if len(hypotheses) != 1:
        return state, None, None
    task = task_key(bridge.memory, mode, request)
    if mode.kind == COMPARE:
        if execution is None or state.conflict_open or execution.status not in (READY,UNKNOWN):
            return state, None, None
        facts = read_operation_core_context(bridge.core_runtime, witness=execution.witness, variables=execution.variables)
        if state.read_count + len(facts) > state.budget.max_reads:
            return state, None, None
        verify_integer_operation(execution, facts, bridge.operation_program_witnesses)
        if execution.status == READY:
            if (state.required_slots_open or not execution_proof_consumed(execution,state)
                    or not operation_companion_consumed(execution,state)):
                return state, None, None
            left, right = comparison_values(execution, facts, mode.operands)
            answer = int(left == right)
            word = mode.words[answer]
            details = (execution.stable_key(), left, right)
        else:
            answer, word = UNDETERMINED, mode.words[2]
            details = (execution.stable_key(),)
        key = pack_record(PROOF, (mode.kind, answer), current, task, mode.stable_key(), obs.stable_key(), *details)
        state = state.with_(read_count=state.read_count+len(facts))
    else:
        prior = latest_task(bridge.memory, task)
        answer = CANCELLED if prior and prior[2] in (DIFFERENT,SAME) else INACTIVE
        word = mode.words[answer-CANCELLED]
        key = pack_record(PROOF, (mode.kind, answer), current, task, mode.stable_key(), obs.stable_key(), prior)
    value = ObjectIdentity(OBJECT_STRUCTURE_CONCEPT,(PROOF,answer))
    role = ObjectIdentity(OBJECT_STRUCTURE_CONCEPT,(PROOF,WORDS))
    act = response_act_identity((PROOF,mode.kind,answer))
    source = (int.from_bytes(bytes(mode.source_sha[:8]),'big') & ((1<<63)-1)) or 1
    text = ''.join(map(chr,word))
    plan = ResponsePlan(act, (), (ResponseSlot(role,value,text,True,source,allowed_node_kinds=(OBJECT_STRUCTURE_CONCEPT,)),),
                        (ResponseRealization(text,value,source,1),), (key,),
                        scope_and_time=(PROOF,mode.kind,answer), memory_refs=hypotheses)
    binding = BindingEntry((PROOF,mode.kind),key,space=3,scope_key=state.query_key)
    state = state.with_(termination=result_terminal(answer), generation_ready=1,
                        evidence_closed=int(answer in (DIFFERENT,SAME)),
                        bindings=tuple(sorted(set((*state.bindings,binding)),key=BindingEntry.stable_key)),
                        required_slots_open=0, conflict_open=0, best_candidate_key=(), second_candidate_key=(),
                        best_score=0, second_score=0)
    response = GenericResponseGeneration(plan, obs, (PROOF, mode.kind, answer), word, result_proof=key)
    generation = {'kind':12, 'operation_result_proof':list(key), 'result_code':answer, 'mode':mode.kind,
                  'surface_values':list(word)}
    return state, response, generation
