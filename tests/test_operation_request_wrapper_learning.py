"""请求组合须实际经过完整输入匹配、来源冷恢复及原reader歧义门。"""
from dataclasses import replace
import sqlite3

import pytest

from pure_integer_ai.cognition.understanding.operation_request_composition import (
    REQUEST_COMPOSITION, WRAPPER_INSTRUCTION, compose_operation_request,
    read_request_wrapper_instruction,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.cognition.understanding.query_operation_requests import OperationRequestFrame, match_operation_request_frames
from pure_integer_ai.cognition.understanding.query_operation_request_scope import match_pending_operation_request_scopes
from pure_integer_ai.experiments.operation_request_course import materialize_operation_request_graph, read_operation_request_graph
from pure_integer_ai.experiments.operation_request_gap_learning import compile_train_operation_request_gap_record
from pure_integer_ai.experiments.operation_request_wrapper_learning import compile_train_operation_request_wrapper_record
from pure_integer_ai.experiments.trained_relation_question_graph import _hash
from test_pending_operation_request_scope import _fixture
from test_query_input_provenance import _project, _structure


def _record(prefix=(5,), suffix=(6,)):
    """纯语法教师记录没有例句、命题、端点或输出。"""
    return dict(owner="teacher", split="train", license_id="CC0-1.0",
                prefix_values=list(prefix), suffix_values=list(suffix))


def _learn(parent, record=None):
    """共用真实编译器，保留完整父frame作为模型成员。"""
    frame, = compile_train_operation_request_wrapper_record(_record() if record is None else record, (parent,))
    return frame


def test_complete_wrapped_request_reaches_original_readers_and_cold_model(tmp_path):
    """同一组合用于当前绑定、整数持久图与完整来源冷恢复，输入不裁剪。"""
    parent, original = _fixture(42)
    frame = _learn(parent)
    projected = _project(_structure(101), values=(5, *original.token_values, 6))
    binding, = match_operation_request_frames((parent, frame), projected)
    assert binding.frame_key == frame.stable_key()
    assert binding.operation_key == parent.operation_key
    assert tuple(row[0] for row in binding.readings) == (1, 2, 3)
    assert projected.token_values == (5, *original.token_values, 6)
    parent_key, instruction_key = unpack_record(frame.composition_key, REQUEST_COMPOSITION)
    assert parent_key == parent.stable_key()
    assert read_request_wrapper_instruction(instruction_key)[:2] == ((5,), (6,))
    database = tmp_path / "requests.sqlite3"
    materialize_operation_request_graph((parent, frame), database)
    restored = read_operation_request_graph(database)
    assert match_operation_request_frames(restored, projected) == (binding,)
    assert OperationRequestFrame.from_stable_key(frame.stable_key()) == frame
    assert len(unpack_record(parent.stable_key(), 92320)) == 7


@pytest.mark.parametrize("values", [(5, 9, 41, 43, 42, 7, 42, 8),
                                   (9, 41, 43, 42, 7, 42, 8, 6),
                                   (5, 9, 41, 43, 42, 7, 42, 8, 6, 88)])
def test_wrapper_cannot_ignore_missing_or_unlicensed_outer_input(values):
    """首尾必须与已学指令精确相同，额外语言不能被裁掉。"""
    parent, _ = _fixture(42)
    assert not match_operation_request_frames((_learn(parent),), _project(_structure(101), values=values))


def test_wrapper_does_not_supply_unknown_reader_or_resolve_identity_ambiguity():
    """已知完整语言仍保留未知槽与同名完整对象竞争，不能凭组合指令放行。"""
    parent, original = _fixture()
    frame = _learn(parent)
    unknown = _project(_structure(101), values=(5, *original.token_values, 6))
    assert not match_operation_request_frames((frame,), unknown)
    pending, = match_pending_operation_request_scopes((frame,), unknown)
    assert not pending.readings[-1][3]
    _, original = _fixture(42)
    projected = _project(_structure(101), values=(5, *original.token_values, 6))
    member = next(item for item in projected.semantic_candidates if item.projection_kind == 1)
    competing = replace(member, candidate_key=(*member.candidate_key[:-1], member.candidate_key[-1] + 1))
    changed = replace(projected, semantic_candidates=tuple(sorted(
        (*projected.semantic_candidates, competing), key=lambda item: item.stable_key())))
    assert not match_operation_request_frames((frame,), changed)


@pytest.mark.parametrize("field,value", [("operation_key", (800,)), ("source_identity", (801,)),
                                        ("license_identity", (802,)),
                                        ("gaps", ((99,), (43,), (7,), (8,))),
                                        ("readers", ((1, (3,), (4,), (16,)),))])
def test_derived_frame_rejects_operation_source_reader_or_gap_substitution(field, value):
    """保留组合来源却替换任一授权成员必须在值对象构造时拒绝。"""
    parent, _ = _fixture(42)
    with pytest.raises(ValueError):
        replace(_learn(parent), **{field: value})


@pytest.mark.parametrize("field,value", [("owner", "evaluator"), ("split", "held_out"),
                                        ("license_id", "UNKNOWN"), ("prefix_values", [True]),
                                        ("prefix_values", [0xD800]), ("suffix_values", [0x110000])])
def test_wrapper_learning_requires_licensed_train_and_valid_integer_language(field, value):
    """课程身份、Unicode和严格整数在编译边界核验，不能运行时猜测。"""
    parent, _ = _fixture(42)
    record = _record()
    record[field] = value
    with pytest.raises(ValueError):
        _learn(parent, record)


def test_wrapper_rejects_recursive_or_corrupted_instruction():
    """组合不得递归扩权，指令完整digest与来源成员必须共同恢复。"""
    parent, _ = _fixture(42)
    frame = _learn(parent)
    with pytest.raises(ValueError, match="original"):
        _learn(frame)
    _, instruction = unpack_record(frame.composition_key, REQUEST_COMPOSITION)
    source, digest, payload = unpack_record(instruction, WRAPPER_INSTRUCTION)
    changed = pack_record(WRAPPER_INSTRUCTION, source, (digest[0] ^ 1, *digest[1:]), payload)
    with pytest.raises(ValueError, match="source"):
        compose_operation_request(parent, changed)


def test_cold_graph_rejects_missing_physical_parent(tmp_path):
    """嵌入的父成员仅用于完整身份，模型必须同时保有真实父frame。"""
    parent, _ = _fixture(42)
    frame = _learn(parent)
    with pytest.raises(ValueError, match="parent is not mounted"):
        materialize_operation_request_graph((frame,), tmp_path / "orphan.sqlite3")
    database = tmp_path / "requests.sqlite3"
    materialize_operation_request_graph((parent, frame), database)
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM operation_request_part WHERE frame_hash=?", (_hash(parent.stable_key()),))
        db.execute("DELETE FROM operation_request_frame WHERE frame_hash=?", (_hash(parent.stable_key()),))
    with pytest.raises(ValueError, match="parent is not mounted"):
        read_operation_request_graph(database)


def test_wrapper_instruction_uses_frozen_integer_bytes_and_sha_vector():
    """固定整数payload及SHA向量定义跨语言字节合同，不依赖当前编译器自证。"""
    parent, _ = _fixture(42)
    _, instruction = unpack_record(_learn(parent).composition_key, REQUEST_COMPOSITION)
    _source, digest, payload = unpack_record(instruction, WRAPPER_INSTRUCTION)
    assert payload == (92830, 3, 1, 1, 1, 7, 67, 67, 48, 45, 49, 46, 48, 1, 5, 1, 6)
    assert bytes(digest).hex() == "5899e489bdf295199e59fa1754140a49c781afcd69758aee9881fc849ca0cd58"


def test_legacy_gap_compiler_cannot_erase_wrapper_provenance():
    """另一训练入口不能把八字段组合重新写成缺少父本体的普通frame。"""
    parent, _ = _fixture(42)
    row = dict(owner="teacher", split="train", license_id="CC0-1.0",
               parent_frame_keys=[list(parent.stable_key()), list(_learn(parent).stable_key())],
               base_parent_ordinal=0, authorized_gap_ordinals=[0], gap_parent_ordinals=[1, 0, 0, 0])
    with pytest.raises(ValueError, match="noncomposed"):
        compile_train_operation_request_gap_record(row)
