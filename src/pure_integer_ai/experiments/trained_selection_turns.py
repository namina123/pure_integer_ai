"""完整筛选话轮的整数角色、原序和可替换词形成员。"""

from hashlib import sha256

from pure_integer_ai.cognition.shared.selection_program import MAX_RESULTS
from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


TURN, MEMBER = 93413, 93414
OPENING, CONTEXT, REQUEST_CUE, DOMAIN_NAME, CONNECTOR, PREFERENCE, QUANTITY, CLOSING = range(93415, 93423)
SURFACE_ROLES = range(OPENING, CLOSING + 1)


def turn_key(domain, limit, parts):
    """为每段显式保存角色及字面候选，空候选组的角色是数值字段。"""
    return pack_record(TURN, (domain, limit), *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def read_turn(key, forms, postings):
    """核对完整请求所需的域名、算子、可查询字段和规范有序词形。"""
    (domain, limit), *members = unpack_record(key, TURN)
    parts = []
    for member in members:
        (role,), *choices = unpack_record(member, MEMBER)
        if choices:
            if (role not in SURFACE_ROLES or tuple(choices) != tuple(sorted(set(choices)))
                    or any(not 1 <= len(choice) <= 24 for choice in choices)):
                raise ValueError("筛选话轮成员词形不规范")
            for choice in choices:
                validate_unicode_scalars(choice)
        elif role in SURFACE_ROLES or (domain, role) not in forms or (domain, role) not in postings:
            raise ValueError("筛选话轮条件字段不可用")
        parts.append((role, tuple(choices)))
    roles = {role for role, choices in parts if choices}
    if (domain < 1 or not 1 <= limit <= MAX_RESULTS or not 1 <= sum(not words for _, words in parts) <= 3
            or not {DOMAIN_NAME, REQUEST_CUE} <= roles or len(parts) > 24
            or sum(max(map(len, words), default=0) for _, words in parts) > 96):
        raise ValueError("筛选话轮缺少完整义务或超出结构宽度")
    return domain, limit, tuple(parts), tuple(sha256(encode_integer_tuple(key)).digest())
