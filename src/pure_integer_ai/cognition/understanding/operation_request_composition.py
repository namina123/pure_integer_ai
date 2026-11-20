"""来源化请求首尾组合；完整父frame和指令共同定义解析权限。"""
from __future__ import annotations

import hashlib

from pure_integer_ai.cognition.shared.identity import SourceRef
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record


WRAPPER_PAYLOAD = 92830
WRAPPER_INSTRUCTION = 92831
REQUEST_COMPOSITION = 92832
CC0_LICENSE = tuple(map(ord, "CC0-1.0"))


def _digest(key):
    """冻结逐整数八字节无符号大端SHA，不依赖宿主容器或文本序列化。"""
    if (type(key) is not tuple or not key
            or any(type(value) is not int or not 0 <= value < 1 << 64 for value in key)):
        raise ValueError("request composition requires bounded canonical integers")
    return tuple(hashlib.sha256(b"".join(value.to_bytes(8, "big") for value in key)).digest())


def _source_id(digest):
    """来源短键仅作索引，完整指令与SHA仍是身份成员。"""
    return (int.from_bytes(bytes(digest[:8]), "big") & ((1 << 63) - 1)) or 1


def _surface(values):
    """首尾语言片段保持整数Unicode标量及原有有界语法预算。"""
    if (type(values) is not tuple or len(values) > 128
            or any(type(value) is not int or not 0 <= value <= 0x10FFFF
                   or 0xD800 <= value <= 0xDFFF for value in values)):
        raise ValueError("request wrapper needs bounded Unicode scalar members")


def make_request_wrapper_instruction(prefix, suffix, *, owner, versions):
    """编译器核验teacher/train后，构造含许可、完整语言成员和来源的整数对象。"""
    _surface(prefix); _surface(suffix)
    if not prefix and not suffix:
        raise ValueError("request wrapper cannot be empty")
    payload = pack_record(WRAPPER_PAYLOAD, (1, 1, 1), CC0_LICENSE, prefix, suffix)
    digest = _digest(payload)
    source = SourceRef(WRAPPER_PAYLOAD, _source_id(digest), 0, owner, versions)
    return pack_record(WRAPPER_INSTRUCTION, source.stable_key(), digest, payload)


def read_request_wrapper_instruction(key):
    """冷恢复并重算完整指令，不从自然语言推断teacher身份或补足缺失来源。"""
    parts = unpack_record(key, WRAPPER_INSTRUCTION)
    if len(parts) != 3:
        raise ValueError("request wrapper instruction is truncated")
    source_key, digest, payload = parts
    fields = unpack_record(payload, WRAPPER_PAYLOAD)
    if len(fields) != 4 or fields[:2] != ((1, 1, 1), CC0_LICENSE):
        raise ValueError("request wrapper lacks licensed teacher train provenance")
    prefix, suffix = fields[2:]
    _surface(prefix); _surface(suffix)
    source = SourceRef.from_stable_key(source_key)
    if (not prefix and not suffix or digest != _digest(payload)
            or source.source_kind != WRAPPER_PAYLOAD or source.document_id != 0
            or source.source_id != _source_id(digest)
            or pack_record(WRAPPER_INSTRUCTION, source.stable_key(), digest, payload) != key):
        raise ValueError("request wrapper physical source or canonical identity drifted")
    return prefix, suffix, source


def _members(parent, instruction_key):
    """首尾组合只改变首尾间隔，父operation/reader/领域许可均不变。"""
    from pure_integer_ai.cognition.understanding.query_operation_requests import FRAME

    if parent.composition_key:
        raise ValueError("recursive request composition is not authorized")
    prefix, suffix, instruction_source = read_request_wrapper_instruction(instruction_key)
    if (instruction_source.owner != parent.source.owner
            or instruction_source.versions != parent.source.versions):
        raise ValueError("request wrapper owner or versions differ from its parent")
    key = pack_record(REQUEST_COMPOSITION, parent.stable_key(), instruction_key)
    digest = _digest(key)
    source = SourceRef(FRAME, _source_id(digest), 0, parent.source.owner, parent.source.versions)
    gaps = (prefix + parent.gaps[0], *parent.gaps[1:-1], parent.gaps[-1] + suffix)
    return key, digest, source, gaps


def compose_operation_request(parent, instruction_key):
    """形成保留完整父frame及通用语言指令的一层组合请求。"""
    from pure_integer_ai.cognition.understanding.query_operation_requests import OperationRequestFrame

    key, digest, source, gaps = _members(parent, instruction_key)
    return OperationRequestFrame(parent.operation_key, source, digest, parent.source_identity,
                                 parent.license_identity, parent.readers, gaps, key)


def validate_operation_request_composition(frame):
    """逐字段重算组合对象，拒绝递归、来源替换与任何reader/程序权限漂移。"""
    from pure_integer_ai.cognition.understanding.query_operation_requests import FRAME, OperationRequestFrame

    from pure_integer_ai.cognition.understanding.observed_request_protocol import (
        OBSERVED_REQUEST, verify_observed_frame,
    )
    if frame.composition_key[0] == OBSERVED_REQUEST:
        parent_key, _ = verify_observed_frame(frame)
        return parent_key
    parts = unpack_record(frame.composition_key, REQUEST_COMPOSITION)
    if len(parts) != 2 or len(unpack_record(parts[0], FRAME)) != 7:
        raise ValueError("request composition requires one original complete parent")
    parent = OperationRequestFrame.from_stable_key(parts[0])
    key, digest, source, gaps = _members(parent, parts[1])
    if ((frame.operation_key, frame.readers, frame.source_identity, frame.license_identity)
            != (parent.operation_key, parent.readers, parent.source_identity, parent.license_identity)
            or (frame.composition_key, frame.source_sha256, frame.source, frame.gaps)
            != (key, digest, source, gaps)):
        raise ValueError("request composition differs from its complete parent and instruction")

    return parent.stable_key()


def require_request_composition_parents(frames):
    """写图与冷挂载均要求父frame实际存在，嵌入副本不能代替当前模型成员。"""
    keys = {frame.stable_key() for frame in frames}
    for frame in frames:
        if frame.composition_key:
            parent_key = validate_operation_request_composition(frame)
            if parent_key not in keys:
                raise ValueError("request composition parent is not mounted in the current graph")
