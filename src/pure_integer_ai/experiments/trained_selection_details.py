"""筛选后属性续问的有序角色和目录值。"""

from dataclasses import dataclass
from collections import defaultdict
from hashlib import sha256

from pure_integer_ai.cognition.shared.selection_program import MAX_RESULTS
from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, CLOSING, CONNECTOR, DOMAIN_NAME, MAX_LITERAL_WIDTH, MAX_TURN_PARTS, MEMBER, OPENING, REQUEST_CUE,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


DETAIL_TURN, DIRECTORY_VALUE, REFERENCE, PROPERTY, QUESTION, VICINITY = range(93425, 93431)
DETAIL_GROUP, DETAIL_JOIN = 93435, 93436
NAMED_DETAIL, DISPLAYED_LIST = 93442, 93446
COMPOUND_DETAIL = 93449
MAX_DETAIL_FIELDS = 4
ADDRESS, TELEPHONE, HOURS, HOTEL_TYPE, DISHES, NEARBY_ATTRACTION, NEARBY_HOTEL, NEARBY_RESTAURANT, DURATION, SUBWAY = range(5, 15)
TEXT, IDENTIFIER, WORD_LIST, ENTITY_LIST = range(1, 5)
TARGET_DOMAINS = {NEARBY_ATTRACTION: 1, NEARBY_HOTEL: 2, NEARBY_RESTAURANT: 3}
NEARBY_FIELDS = {domain: field for field, domain in TARGET_DOMAINS.items()}
VALUE_KINDS = {ADDRESS: TEXT, TELEPHONE: IDENTIFIER, HOURS: TEXT, HOTEL_TYPE: TEXT,
               DISHES: WORD_LIST, DURATION: TEXT, SUBWAY: TEXT,
               **dict.fromkeys(TARGET_DOMAINS, ENTITY_LIST)}
DETAIL_ROLES = frozenset((OPENING, REQUEST_CUE, DOMAIN_NAME, REFERENCE, CONNECTOR,
                          VICINITY, QUESTION, PROPERTY, CLOSING))


def detail_turn_key(domain, field, parts):
    """按观察到的次序保存属性、指称、疑问和其它表层成员。"""
    return pack_record(DETAIL_TURN, (domain, field),
                       *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def detail_group_key(domain, fields, parts):
    """保存多属性请求的有序字段身份和完整的逐位置词形。"""
    return pack_record(DETAIL_GROUP, (domain, *fields),
                       *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def named_detail_key(domain, fields, parts):
    """把具名来源及逐字段义务写入整数读法。"""
    return pack_record(NAMED_DETAIL, (domain, *fields),
                       *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def compound_detail_key(domain, fields, parts):
    """保存同对象的并列目录义务及具名、回指或省略的角色位置。"""
    return pack_record(COMPOUND_DETAIL, (domain, *fields),
                       *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def named_detail_scope(roles, fields, property_roles=(PROPERTY,)):
    """具名来源必须在首个字段分句中完整出现。"""
    return (roles.count(ANCHOR_NAME) == 1
            and ANCHOR_NAME in roles[:roles.index(DETAIL_JOIN) if DETAIL_JOIN in roles else len(roles)]
            and _list_clauses(roles, fields, property_roles))


def compound_detail_scope(roles, fields, domain, property_roles=(PROPERTY,), *, allow_single=False, require_list=True):
    """核对唯一来源角色、领域约束及各列表分句的邻接作用域。"""
    source_roles = sum(roles.count(role) for role in (ANCHOR_NAME, DOMAIN_NAME, REFERENCE))
    if (source_roles > 1 or bool(domain) != (ANCHOR_NAME in roles or DOMAIN_NAME in roles)
            or not (1 if allow_single else 2) <= len(fields) <= MAX_DETAIL_FIELDS or len(set(fields)) != len(fields)
            or (require_list and not any(field in TARGET_DOMAINS for field in fields))):
        return False
    if ANCHOR_NAME in roles:
        return named_detail_scope(roles, fields, property_roles)
    return _list_clauses(roles, fields, property_roles)


def _list_clauses(roles, fields, property_roles):
    """列表由本分句或紧邻列表的邻接词授权，各分句恰有一个字段。"""
    clauses, start = [], 0
    for index, role in enumerate((*roles, DETAIL_JOIN)):
        if role == DETAIL_JOIN:
            clauses.append(roles[start:index])
            start = index + 1
    if len(clauses) != len(fields) or any(sum(role in property_roles for role in clause) != 1 for clause in clauses):
        return False
    nearby = False
    for clause, field in zip(clauses, fields, strict=True):
        is_list = field in TARGET_DOMAINS
        cues = clause.count(VICINITY)
        if cues > 1 or (cues and not is_list) or (is_list and not (cues or nearby)):
            return False
        nearby = is_list
    return True


def joined_properties(roles, property_roles):
    """检查连接成员恰好分隔属性，且每对连续属性都有连接。"""
    positions = tuple(index for index, role in enumerate(roles) if role in property_roles)
    joins = tuple(index for index, role in enumerate(roles) if role == DETAIL_JOIN)
    return (len(positions) >= 2 and len(joins) == len(positions) - 1
            and all(left < join < right for left, join, right in zip(positions[:-1], joins, positions[1:], strict=True)))


def read_detail_members(members, roles_allowed, *, allow_anchor=False):
    """校验字段读法的字面成员及唯一的动态名称槽类型。"""
    parts = []
    for member in members:
        (role,), *words = unpack_record(member, MEMBER)
        if allow_anchor and role == ANCHOR_NAME and not words:
            parts.append((role, ()))
            continue
        if (role not in roles_allowed or not words or words != sorted(set(words))
                or any(not 1 <= len(word) <= MAX_LITERAL_WIDTH for word in words)):
            raise ValueError("续问布局词形不规范")
        for word in words:
            validate_unicode_scalars(word)
        parts.append((role, tuple(words)))
    return tuple(parts)


def read_detail_turn(key, available):
    """读取原有单字段布局或带显式连接的多字段布局。"""
    group = key[:1] == (DETAIL_GROUP,)
    named = key[:1] == (NAMED_DETAIL,)
    compound = key[:1] == (COMPOUND_DETAIL,)
    tag = key[0] if group or named or compound else DETAIL_TURN
    (domain, *fields), *members = unpack_record(key, tag)
    roles_allowed = DETAIL_ROLES | {DETAIL_JOIN} if group or named or compound else DETAIL_ROLES
    parts = read_detail_members(members, roles_allowed, allow_anchor=named or compound)
    roles = tuple(role for role, _ in parts)
    valid_fields = (2 <= len(fields) <= MAX_DETAIL_FIELDS and len(set(fields)) == len(fields)
                    and not set(fields).intersection(TARGET_DOMAINS)
                    and joined_properties(roles, (PROPERTY,))) if group else len(fields) == 1
    if named:
        valid_fields = (domain > 0 and 1 <= len(fields) <= MAX_DETAIL_FIELDS and len(set(fields)) == len(fields)
                        and bool(set(fields).intersection(TARGET_DOMAINS)) and named_detail_scope(roles, fields))
    if compound:
        valid_fields = len(parts) <= MAX_TURN_PARTS and compound_detail_scope(roles, fields, domain)
    if (not valid_fields or any((domain, field) not in available for field in fields)
            or roles.count(PROPERTY) != len(fields)
            or (group and VICINITY in roles)
            or (not compound and roles.count(DOMAIN_NAME) != (bool(domain) and not named))
            or roles.count(REFERENCE) + roles.count(DOMAIN_NAME) > 1
            or sum(max(map(len, words), default=0) for _, words in parts) > MAX_LITERAL_WIDTH):
        raise ValueError("续问缺少独立属性或合法作用域")
    return domain, tuple(fields) if len(fields) > 1 else fields[0], parts, tuple(sha256(encode_integer_tuple(key)).digest())


def index_detail_turns(keys, available):
    """为挂载与留出测量构造相同的首字符索引。"""
    index = defaultdict(list)
    for key in keys:
        detail = read_detail_turn(key, available)
        role, words = detail[2][0]
        initials = (0,) if role == ANCHOR_NAME else {word[0] for word in words}
        for first in sorted(initials):
            index[first].append(detail)
    return dict(index)


@dataclass(frozen=True, slots=True)
class DirectoryValue:
    """一个有来源行身份的值，以及按目录位置投影的可交付成员。"""

    key: tuple
    units: tuple
    partial: bool
    targets: tuple = ()

    def presented_targets(self):
        """按生成器采用的序和数量恢复实际可展示的目录节点。"""
        return tuple(node for node in self.targets if node)[:len(self.units)]


def read_directory_value(key, entities):
    """核对类型、来源和目标域，按有效目录成员的原序投影。"""
    (entity, field, kind, line), source, *members = unpack_record(key, DIRECTORY_VALUE)
    if (entity not in entities or kind != VALUE_KINDS.get(field) or line < 1
            or len(source) != 32 or any(byte > 255 for byte in source)
            or not members or (kind != WORD_LIST and len(members) != 1)):
        raise ValueError("目录属性缺少类型、唯一对象或来源")
    targets = ()
    if kind == ENTITY_LIST:
        targets, = members
        domain = TARGET_DOMAINS[field]
        known = tuple(target for target in targets if target)
        if (len(set(known)) != len(known) or entity in known
                or any(entities.get(target, (0,))[0] != domain for target in known)):
            raise ValueError("周边关系含重复目标或异域身份")
        values = tuple(entities[target][1] for target in known[:MAX_RESULTS])
        length = len(targets)
    else:
        for member in members:
            if not member:
                raise ValueError("目录属性含空值")
            validate_unicode_scalars(member)
        if kind == IDENTIFIER and not any(48 <= unit <= 57 for unit in members[0]):
            raise ValueError("电话标识缺少数字")
        if kind == WORD_LIST and len(set(members)) != len(members):
            raise ValueError("目录列举成员重复")
        values, length = tuple(members[:MAX_RESULTS]), len(members)
    if not values:
        raise ValueError("目录属性无可解析成员")
    return (entity, field), DirectoryValue(key, values, len(values) < length, targets)
