"""研究快照的观察构造证明。使用原生请求，训练正文只留在实验档案。"""
import hashlib

from pure_integer_ai.cognition.understanding.operation_request_composition import CC0_LICENSE, _digest, _source_id, _surface
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.cognition.understanding.query_operation_requests import FRAME, SEQUENCE, OperationRequestFrame
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


OBSERVED_REQUEST = 93050
OBSERVATION_PROOF = 93051
# 有许可观察、训练材料、已学语言中的改述证据、两个有序成员关系输出。
OBSERVATION_CONTRACT = (2, 1, 1, 1)


def program_digest(witness):
    """绑定完整程序实现、输出顺序和事实许可。"""
    return tuple(hashlib.sha256(encode_integer_tuple(witness.stable_key())).digest())


def layout_gaps(layout):
    """把两个局部问句和连接成分恢复为原生请求的三个间隔。"""
    if len(layout) != 6 or not layout[2] or not layout[5]:
        raise ValueError('incomplete ordered-question construction')
    for part in layout:
        _surface(part)
    start1, end1, join, start2, end2, terminal = layout
    return start1, end1 + join + start2, end2 + terminal


def make_proof(source_digest, lesson_digest, discourse_digest, operation_digest, layout, rows):
    """保存许可训练档案的身份和不同观察的摘要，角色值和原句不进入证明。"""
    return pack_record(OBSERVATION_PROOF, OBSERVATION_CONTRACT, CC0_LICENSE, source_digest,
                       lesson_digest, discourse_digest, operation_digest, pack_record(SEQUENCE, *layout),
                       pack_record(SEQUENCE, *rows))


def read_proof(key):
    """冷恢复完整构造、训练来源摘要和独立计数所需的分组身份。"""
    fields = unpack_record(key, OBSERVATION_PROOF)
    if len(fields) != 8 or fields[:2] != (OBSERVATION_CONTRACT, CC0_LICENSE):
        raise ValueError('expected licensed observation proof')
    if any(len(digest) != 32 or any(i > 255 for i in digest) for digest in fields[2:6]):
        raise ValueError('observation proof has malformed source identity')
    layout = unpack_record(fields[6], SEQUENCE)
    rows = unpack_record(fields[7], SEQUENCE)
    if (not 2 <= len(rows) <= 16 or rows != tuple(sorted(rows))
            or any(len(row) != 34 or min(row[:2]) <= 0 or any(i > 255 for i in row[2:]) for row in rows)
            or any(len({row[i] for row in rows}) != len(rows) for i in (0, 1))
            or len({row[2:] for row in rows}) != len(rows)):
        raise ValueError('observation proof needs distinct scoped support')
    return fields[5], layout_gaps(layout)


def compose_observed_request(parent, proof):
    """由只读训练证明生成可独立恢复的请求构造。"""
    if parent.composition_key or len(parent.readers) != 2:
        raise ValueError('observation requires original two-reader request')
    _, gaps = read_proof(proof)
    key = pack_record(OBSERVED_REQUEST, parent.stable_key(), proof)
    digest = _digest(key)
    source = type(parent.source)(FRAME, _source_id(digest), 0, parent.source.owner, parent.source.versions)
    return OperationRequestFrame(parent.operation_key, source, digest, parent.source_identity,
                                 parent.license_identity, parent.readers, gaps, key)


def verify_observed_frame(frame):
    """共享冷恢复门检查完整父来源、读者和组合源码。"""
    fields = unpack_record(frame.composition_key, OBSERVED_REQUEST)
    if len(fields) != 2 or len(unpack_record(fields[0], FRAME)) != 7:
        raise ValueError('observation requires one original request parent')
    parent = OperationRequestFrame.from_stable_key(fields[0])
    if len(parent.readers) != 2:
        raise ValueError('observation parent reader count changed')
    operation_digest, gaps = read_proof(fields[1])
    digest = _digest(frame.composition_key)
    if ((frame.operation_key, frame.readers, frame.source_identity, frame.license_identity)
            != (parent.operation_key, parent.readers, parent.source_identity, parent.license_identity)
            or (frame.gaps, frame.source_sha256, frame.source.source_id, frame.source.document_id,
                frame.source.owner, frame.source.versions)
            != (gaps, digest, _source_id(digest), 0, parent.source.owner, parent.source.versions)):
        raise ValueError('observation construction differs from its proof')
    return fields[0], operation_digest
