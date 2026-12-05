"""读取整数条件组、问式绑定及可交付的派生布局。"""

from hashlib import sha256

from pure_integer_ai.cognition.shared.selection_program import MAX_CONDITIONS
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_selection_turns import (
    CONNECTOR, MAX_LITERAL_WIDTH, MAX_TURN_PARTS, MEMBER, OPENING, read_turn,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


CONDITION_GROUP, CONDITION_BINDING = 93447, 93448


def condition_span(parts):
    """找出一个可整体替换的连续条件组，范围内保留条件及合取连接。"""
    positions = tuple(index for index, (role, _) in enumerate(parts) if 0 < role < OPENING)
    if not positions:
        return None
    first, end = positions[0], positions[-1] + 1
    if any(not (0 < role < OPENING or role == CONNECTOR) for role, _ in parts[first:end]):
        return None
    return first, end


def condition_group_key(domain, parts):
    """将有序槽和连接保存为可单独引用的图记录。"""
    return pack_record(CONDITION_GROUP, (domain,), *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def condition_binding_key(turn_identity, group_identity):
    """在同一作用域的已知问式中引用条件组。"""
    return pack_record(CONDITION_BINDING, turn_identity, group_identity)


def relation_digest(key):
    """通过规范整数编码派生关系的引用身份。"""
    return tuple(sha256(encode_integer_tuple(key)).digest())


def _group_parts(key):
    """拒绝越域或形状不完整的条件组，具体词形由整轮合同核验。"""
    (domain,), *members = unpack_record(key, CONDITION_GROUP)
    parts = tuple((role, tuple(words)) for (role,), *words in (unpack_record(row, MEMBER) for row in members))
    if (domain < 1 or condition_span(parts) != (0, len(parts))
            or not 1 <= sum(role < OPENING for role, _ in parts) <= MAX_CONDITIONS
            or any(bool(words) != (role == CONNECTOR) for role, words in parts)):
        raise ValueError("条件组缺少合法的原序字段或合取连接")
    return domain, parts


def bind_condition_group(base, parts, block):
    """将条件组放回原位置，保持问式的域及其余成员。"""
    first, end = block
    header, *members = unpack_record(base, base[0])
    return pack_record(base[0], header, *members[:first],
                       *(pack_record(MEMBER, (role,), *words) for role, words in parts), *members[end:])


def binding_fits(base_parts, parts, block):
    """为训练和挂载核对替换后的规范结构预算。"""
    first, end = block
    combined = (*base_parts[:first], *parts, *base_parts[end:])
    return (len(combined) <= MAX_TURN_PARTS
            and sum(max(map(len, words), default=0) for _, words in combined) <= MAX_LITERAL_WIDTH)


def read_condition_bindings(turns, group_keys, bindings, forms, postings):
    """按显式引用展开派生布局，重新核对作用域、字段及原序。"""
    if not group_keys and not bindings:
        return ()
    groups = {relation_digest(key): _group_parts(key) for key in group_keys}
    if len(groups) != len(group_keys):
        raise ValueError("条件组身份重复")
    bases = {read[3]: (key, read) for key, read in turns}
    if len(bases) != len(turns):
        raise ValueError("条件组基问式身份重复")
    derived, used = set(), set()
    for binding in bindings:
        turn_id, group_id = unpack_record(binding, CONDITION_BINDING)
        if turn_id not in bases or group_id not in groups:
            raise ValueError("条件组绑定缺少基问式或组身份")
        base, read = bases[turn_id]
        domain, parts = groups[group_id]
        block = condition_span(read[2])
        if (domain != read[0] or block is None or not binding_fits(read[2], parts, block)
                or read[2][block[0]:block[1]] == parts):
            raise ValueError("条件组绑定缺少同域的连续替换位置")
        used.add(group_id)
        derived.add(bind_condition_group(base, parts, block))
    if used != groups.keys():
        raise ValueError("条件组缺少实际问式绑定")
    return tuple(read_turn(key, forms, postings) for key in sorted(derived))
