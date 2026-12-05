"""完整筛选话轮的整数角色、原序和可替换词形成员。"""

from collections import defaultdict
from hashlib import sha256

from pure_integer_ai.cognition.shared.selection_program import MAX_CONDITIONS, MAX_RESULTS
from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


TURN, MEMBER = 93413, 93414
OPENING, CONTEXT, REQUEST_CUE, DOMAIN_NAME, CONNECTOR, PREFERENCE, QUANTITY, CLOSING = range(93415, 93423)
LEADING_CLAUSE, TRAILING_CLAUSE = 93423, 93424
SURFACE_ROLES = range(OPENING, TRAILING_CLAUSE + 1)
NEARBY_TURN, NEARBY_CUE, ANCHOR_NAME, ANCHOR_REFERENCE, NEARBY_SCOPE = range(93437, 93442)
NEARBY_ROLES = frozenset((NEARBY_CUE, ANCHOR_NAME, ANCHOR_REFERENCE))
DISPLAYED_TURN, DISPLAYED_REFERENCE, DISPLAYED_SCOPE = range(93443, 93446)
MAX_TURN_PARTS = 24
MAX_PART_WIDTH = 24
MAX_LITERAL_WIDTH = 96


def index_turn_starts(turns, forms, name_initials=()):
    """从每个布局的首个非空成员派生字面索引，保留可省略的开场和数值起点。"""
    postings = defaultdict(list)
    for ordinal, (domain, _, parts, *_) in enumerate(turns):
        starts = set()
        for role, words in parts:
            if role == ANCHOR_NAME:
                starts.update(name_initials)
                break
            if not words:
                for form in forms[domain, role]:
                    starts.update(form.starts())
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
    """为每段显式保存角色及字面候选，空候选组的角色是条件字段。"""
    return pack_record(TURN, (domain, limit), *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def nearby_turn_key(domain, limit, source_domain, parts):
    """另存目标筛选和来源域，具名角色由图内实体填充。"""
    return pack_record(NEARBY_TURN, (domain, limit, source_domain),
                       *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def displayed_turn_key(domain, limit, relation, count, parts):
    """保存对上轮展示集合的引用义务、显式数量和原序条件。"""
    return pack_record(DISPLAYED_TURN, (domain, limit, relation, count),
                       *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def read_turn(key, forms, postings):
    """核对完整请求所需的域名、算子、可查询字段和规范有序词形。"""
    tag = key[0] if key else 0
    nearby, displayed = tag == NEARBY_TURN, tag == DISPLAYED_TURN
    if tag not in (TURN, NEARBY_TURN, DISPLAYED_TURN):
        raise ValueError("筛选话轮身份不合法")
    header, *members = unpack_record(key, tag)
    domain, limit, *source = header
    if len(source) != int(nearby) + 2 * int(displayed):
        raise ValueError("筛选话轮缺少合法的来源域")
    surface_roles = frozenset(SURFACE_ROLES)
    if nearby:
        surface_roles |= NEARBY_ROLES
    if displayed:
        surface_roles |= {DISPLAYED_REFERENCE}
    parts = []
    edge_positions = {LEADING_CLAUSE: 0, TRAILING_CLAUSE: len(members) - 1}
    for index, member in enumerate(members):
        (role,), *choices = unpack_record(member, MEMBER)
        if choices:
            edge = role in edge_positions
            minimum = 0 if edge else 1
            if (role not in surface_roles or role == ANCHOR_NAME or tuple(choices) != tuple(sorted(set(choices)))
                    or not any(choices) or any(not minimum <= len(choice) <= MAX_PART_WIDTH for choice in choices)
                    or (edge and index != edge_positions[role])):
                raise ValueError("筛选话轮成员词形不规范")
            for choice in choices:
                if choice:
                    validate_unicode_scalars(choice)
        elif role != ANCHOR_NAME or not nearby:
            if role in surface_roles or (domain, role) not in forms or (domain, role) not in postings:
                raise ValueError("筛选话轮条件字段不可用")
        parts.append((role, tuple(choices)))
    roles = {role for role, choices in parts if choices}
    if (domain < 1 or not 1 <= limit <= MAX_RESULTS
            or not 1 <= sum(not words and role != ANCHOR_NAME for role, words in parts) <= MAX_CONDITIONS
            or not {DISPLAYED_REFERENCE if displayed else DOMAIN_NAME, REQUEST_CUE} <= roles
            or len(parts) > MAX_TURN_PARTS
            or sum(max(map(len, words), default=0) for _, words in parts) > MAX_LITERAL_WIDTH):
        raise ValueError("筛选话轮缺少完整义务或超出结构宽度")
    if nearby:
        sequence = tuple(role for role, _ in parts)
        anchors = tuple(index for index, role in enumerate(sequence) if role in (ANCHOR_NAME, ANCHOR_REFERENCE))
        if (sequence.count(NEARBY_CUE) != 1 or len(anchors) > 1
                or (anchors and anchors[0] + 1 != sequence.index(NEARBY_CUE))
                or (source[0] and ANCHOR_REFERENCE not in roles)):
            raise ValueError("筛选话轮缺少唯一邻接义务或相邻来源角色")
    if displayed and (source[0] not in (0, 1) or not 0 <= source[1] <= MAX_RESULTS
                      or sum(role == DISPLAYED_REFERENCE for role, _ in parts) != 1):
        raise ValueError("已展示集合缺少唯一引用或合法约束")
    return domain, limit, tuple(parts), tuple(sha256(encode_integer_tuple(key)).digest()), *source
