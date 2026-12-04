"""完整筛选话轮的整数角色、原序和可替换词形成员。"""

from collections import defaultdict
from hashlib import sha256

from pure_integer_ai.cognition.shared.selection_program import MAX_RESULTS
from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


TURN, MEMBER = 93413, 93414
OPENING, CONTEXT, REQUEST_CUE, DOMAIN_NAME, CONNECTOR, PREFERENCE, QUANTITY, CLOSING = range(93415, 93423)
LEADING_CLAUSE, TRAILING_CLAUSE = 93423, 93424
SURFACE_ROLES = range(OPENING, TRAILING_CLAUSE + 1)
MAX_TURN_PARTS = 24
MAX_PART_WIDTH = 24
MAX_LITERAL_WIDTH = 96


def index_turn_starts(turns, forms):
    """从每个布局的首个非空成员派生字面索引，保留可省略的开场和数值起点。"""
    postings = defaultdict(list)
    for ordinal, (domain, _, parts, _) in enumerate(turns):
        starts = set()
        for role, words in parts:
            if not words:
                for form in forms[domain, role]:
                    starts.update((form.prefix,) if form.prefix else ((digit,) for digit in range(48, 58)))
                break
            starts.update(word for word in words if word)
            if () not in words:
                break
        for word in sorted(starts):
            postings[word].append(ordinal)
    return max(map(len, postings), default=0), dict(postings)


def starting_turns(turns, index, units):
    """只返回起点相容的布局，按原顺序去重以保留竞争裁决。"""
    width, postings = index
    ordinals = {ordinal for size in range(1, min(width, len(units)) + 1)
                for ordinal in postings.get(units[:size], ())}
    return (turns[ordinal] for ordinal in sorted(ordinals))


def turn_key(domain, limit, parts):
    """为每段显式保存角色及字面候选，空候选组的角色是数值字段。"""
    return pack_record(TURN, (domain, limit), *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def read_turn(key, forms, postings):
    """核对完整请求所需的域名、算子、可查询字段和规范有序词形。"""
    (domain, limit), *members = unpack_record(key, TURN)
    parts = []
    edge_positions = {LEADING_CLAUSE: 0, TRAILING_CLAUSE: len(members) - 1}
    for index, member in enumerate(members):
        (role,), *choices = unpack_record(member, MEMBER)
        if choices:
            edge = role in edge_positions
            minimum = 0 if edge else 1
            if (role not in SURFACE_ROLES or tuple(choices) != tuple(sorted(set(choices)))
                    or not any(choices) or any(not minimum <= len(choice) <= MAX_PART_WIDTH for choice in choices)
                    or (edge and index != edge_positions[role])):
                raise ValueError("筛选话轮成员词形不规范")
            for choice in choices:
                if choice:
                    validate_unicode_scalars(choice)
        elif role in SURFACE_ROLES or (domain, role) not in forms or (domain, role) not in postings:
            raise ValueError("筛选话轮条件字段不可用")
        parts.append((role, tuple(choices)))
    roles = {role for role, choices in parts if choices}
    if (domain < 1 or not 1 <= limit <= MAX_RESULTS or not 1 <= sum(not words for _, words in parts) <= 3
            or not {DOMAIN_NAME, REQUEST_CUE} <= roles or len(parts) > MAX_TURN_PARTS
            or sum(max(map(len, words), default=0) for _, words in parts) > MAX_LITERAL_WIDTH):
        raise ValueError("筛选话轮缺少完整义务或超出结构宽度")
    return domain, limit, tuple(parts), tuple(sha256(encode_integer_tuple(key)).digest())
