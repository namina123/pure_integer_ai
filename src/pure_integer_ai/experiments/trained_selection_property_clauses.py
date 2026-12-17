"""同一目录对象的字段分句、连接证据和有界整轮组合。"""

from collections import defaultdict
from hashlib import sha256
from typing import NamedTuple

from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_selection_details import (
    DETAIL_JOIN, DETAIL_ROLES, MAX_DETAIL_FIELDS, PROPERTY, REFERENCE, TARGET_DOMAINS, VICINITY,
    compound_detail_scope, read_detail_members,
)
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, CLOSING, DOMAIN_NAME, MAX_LITERAL_WIDTH, MAX_PART_WIDTH, MAX_TURN_PARTS, MEMBER, OPENING,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


PROPERTY_CLAUSE, PROPERTY_LINK, PROPERTY_CHAIN = range(93450, 93453)
SOURCE_ROLES = (ANCHOR_NAME, DOMAIN_NAME, REFERENCE)


def property_clause_key(domain, field, asks, parts):
    """记录一个有类型字段和局部询问证据，不保存答复。"""
    return pack_record(PROPERTY_CLAUSE, (domain, field, asks),
                       *(pack_record(MEMBER, (role,), *words) for role, words in parts))


def property_signature(field, nearby, asks):
    """连接保留字段类别、局部邻接授权及询问状态。"""
    return int(field in TARGET_DOMAINS), nearby, asks


def property_link_key(left, right, asks, word):
    """保存有方向的连接身份和其两侧的语义约束。"""
    return pack_record(PROPERTY_LINK, left, right, (asks,), word)


def _identity(key):
    """返回整数记录的稳定证据身份。"""
    return tuple(sha256(encode_integer_tuple(key)).digest())


class PropertyClause(NamedTuple):
    """编译后仍保有字段、来源和成员原序的分句。"""

    domain: int
    field: int
    source: int
    signature: tuple
    parts: tuple
    identity: tuple


class PropertyClauses(NamedTuple):
    """已验证的分句和连接，可由图记录重建首字索引。"""

    starts: dict
    links: dict


def index_property_clauses(keys, links, available):
    """重建分句及连接索引，并联查引用类型与可用字段。"""
    starts, joins = defaultdict(list), defaultdict(list)
    signatures = set()
    for key in keys:
        (domain, field, asks), *members = unpack_record(key, PROPERTY_CLAUSE)
        parts = read_detail_members(members, DETAIL_ROLES, allow_anchor=True)
        roles = tuple(role for role, _ in parts)
        sources = tuple(role for role in roles if role in SOURCE_ROLES)
        typed = any(role in (ANCHOR_NAME, DOMAIN_NAME) for role in sources)
        nearby = roles.count(VICINITY)
        if (asks not in (0, 1) or (domain, field) not in available or len(sources) > 1
                or bool(domain) != typed or roles.count(PROPERTY) != 1 or nearby > 1 or CLOSING in roles[:-1]
                or (nearby and field not in TARGET_DOMAINS) or len(parts) > MAX_TURN_PARTS
                or sum(max(map(len, words), default=0) for _, words in parts) > MAX_LITERAL_WIDTH):
            raise ValueError("分句字段、来源或邻接约束不完整")
        source = sources[0] if sources else 0
        signature = property_signature(field, nearby, asks)
        signatures.add(signature)
        clause = PropertyClause(domain, field, source, signature, parts, _identity(key))
        first, words = parts[0]
        initials = (0,) if first == ANCHOR_NAME else sorted({word[0] for word in words})
        for initial in initials:
            starts[initial].append(clause)
    for key in links:
        left, right, (asks,), word = unpack_record(key, PROPERTY_LINK)
        if (left not in signatures or right not in signatures or asks not in (0, 1)
                or not 1 <= len(word) <= MAX_PART_WIDTH
                or (right[0] and not right[1] and not left[0])):
            raise ValueError("分句连接类型与图内分句不符")
        validate_unicode_scalars(word)
        joins[left, word[0]].append((word, right, asks, _identity(key)))
    return PropertyClauses(dict(starts), dict(joins))


def _clause_matches(clauses, units, start, names, widths, entities, remaining, *, signature=()):
    """沿分句原序匹配字面或唯一全名，同一预算覆盖每个展开状态。"""
    candidates = clauses.starts.get(units[start], ())
    if not signature and units[start:start + 1] in widths:
        candidates = (*candidates, *clauses.starts.get(0, ()))
    matches = []
    for clause in candidates:
        if signature and (clause.source or clause.signature != signature):
            continue
        stack = [(0, start, (), 0)]
        while stack:
            if remaining <= 0:
                return (), 0
            remaining -= 1
            pos, cursor, spans, subject = stack.pop()
            if pos == len(clause.parts):
                matches.append((cursor, clause, spans, subject))
                continue
            role, words = clause.parts[pos]
            if role == ANCHOR_NAME:
                for width in widths.get(units[cursor:cursor + 1], ()):
                    end = cursor + width
                    anchors = names.get(units[cursor:end], ()) if end <= len(units) else ()
                    if len(anchors) == 1 and entities[anchors[0]][0] == clause.domain:
                        stack.append((pos + 1, end, (*spans, (role, cursor, end)), anchors[0]))
            else:
                for word in words:
                    end = cursor + len(word)
                    if units[cursor:end] == word:
                        stack.append((pos + 1, end, (*spans, (role, cursor, end)), subject))
    return tuple(matches), remaining


def match_property_clauses(graph, clauses, units, remaining, *, allow_single=False, require_list=True):
    """拼接已获证的分句及连接，竞争时返回零预算以结束整轮读取。"""
    source = graph._anchor_names, graph._anchor_widths, graph.entities
    heads, remaining = _clause_matches(clauses, units, 0, *source, remaining)
    agenda = [(end, clause.domain, subject, (clause.field,), clause.signature, clause.signature[2], spans,
               (clause.identity,)) for end, clause, spans, subject in heads if not (
                   clause.signature[0] and not clause.signature[1])]
    result = None
    continuations = {}
    while agenda:
        if remaining <= 0:
            return None, 0
        remaining -= 1
        end, domain, subject, fields, signature, asks, spans, proof = agenda.pop()
        if end == len(units):
            roles = tuple(role for role, _, _ in spans)
            literal = sum(right - left for role, left, right in spans if role != PROPERTY)
            if (asks and literal <= MAX_LITERAL_WIDTH and len(spans) <= MAX_TURN_PARTS
                    and compound_detail_scope(roles, fields, domain, allow_single=allow_single,
                                              require_list=require_list)):
                semantic = domain, subject, fields
                candidate = semantic, spans, pack_record(PROPERTY_CHAIN, *proof)
                if result and result[0] != semantic:
                    return None, 0
                if result is None or candidate < result:
                    result = candidate
            continue
        if len(fields) >= MAX_DETAIL_FIELDS:
            continue
        for word, following, question, bridge in clauses.links.get((signature, units[end]), ()):
            start = end + len(word)
            if start >= len(units) or units[end:start] != word:
                continue
            address = start, following
            if address not in continuations:
                continuations[address], remaining = _clause_matches(
                    clauses, units, start, *source, remaining, signature=following)
                if remaining <= 0:
                    return None, 0
            for stop, clause, tail, _ in continuations[address]:
                if clause.field not in fields and (domain, clause.field) in graph.detail_availability:
                    agenda.append((stop, domain, subject, (*fields, clause.field), following,
                                   asks or question or following[2], (*spans, (DETAIL_JOIN, end, start), *tail),
                                   (*proof, bridge, clause.identity)))
    return result, remaining


def match_attribute_clauses(graph, clauses, openings, units, remaining):
    """在同一预算中消费有序开场和属性请求，保留完整原跨度。"""
    starts = [(0, (), ())]
    if openings:
        for word, identity in openings.get(units[0], ()):
            if not remaining:
                return None, 0
            remaining -= 1
            end = len(word)
            if end < len(units) and units[:end] == word:
                starts.append((end, ((OPENING, 0, end),), (identity,)))
    result = None
    for start, head, identities in starts:
        read, remaining = match_property_clauses(
            graph, clauses, units[start:], remaining, allow_single=True, require_list=False)
        if not remaining:
            return None, 0
        if read is None:
            continue
        semantic, spans, proof = read
        layout = (*head, *((role, start + left, start + right) for role, left, right in spans))
        if (len(layout) > MAX_TURN_PARTS
                or sum(right - left for role, left, right in layout if role != PROPERTY) > MAX_LITERAL_WIDTH):
            continue
        if result and result[0] != semantic:
            return None, 0
        candidate = semantic, layout, pack_record(PROPERTY_CHAIN, *identities, *unpack_record(proof, PROPERTY_CHAIN))
        if result is None or candidate < result:
            result = candidate
    return result, remaining


def index_attribute_openings(keys):
    """回读有边界的前置分句，恢复其整数图身份。"""
    starts = defaultdict(list)
    for key in keys:
        word, = unpack_record(key, OPENING)
        if not 1 <= len(word) <= MAX_PART_WIDTH:
            raise ValueError("属性问式的前置分句长度无效")
        validate_unicode_scalars(word)
        starts[word[0]].append((word, _identity(key)))
    return dict(starts)
