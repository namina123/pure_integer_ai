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
from pure_integer_ai.experiments.trained_selection_subject_clauses import (
    SUBJECT_DESCRIPTION, full_name, subject_introductions,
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


def _clause_matches(graph, clauses, units, start, remaining, *, signature=(), descriptions=None, focus=()):
    """沿分句原序匹配字面或唯一全名，同一预算覆盖每个展开状态。"""
    names, widths, entities = graph._anchor_names, graph._anchor_widths, graph.entities
    candidates = clauses.starts.get(units[start], ())
    if not signature and units[start:start + 1] in widths:
        candidates = (*candidates, *clauses.starts.get(0, ()))
    matches = []
    for clause in candidates:
        if signature and (clause.source or clause.signature != signature):
            continue
        if focus and (clause.source != focus[2] or clause.domain not in (0, focus[0])):
            continue
        if descriptions is not None and clause.source != ANCHOR_NAME:
            continue
        stack = [(0, start, (), 0, ())]
        while stack:
            if remaining <= 0:
                return (), 0
            remaining -= 1
            pos, cursor, spans, subject, links = stack.pop()
            if pos == len(clause.parts):
                matches.append((cursor, clause, spans, subject, links))
                continue
            role, words = clause.parts[pos]
            if role == ANCHOR_NAME:
                if descriptions is not None:
                    end, node = full_name(graph, units, cursor)
                    if node and end < len(units) and pos + 1 < len(clause.parts) and entities[node][0] == clause.domain:
                        following = clause.parts[pos + 1][0]
                        for word, identity in descriptions.get((clause.domain, following, units[end]), ()):
                            if not remaining:
                                return (), 0
                            remaining -= 1
                            after = end + len(word)
                            if units[end:after] == word:
                                layout = (*spans, (role, cursor, end), (SUBJECT_DESCRIPTION, end, after))
                                stack.append((pos + 1, after, layout, node, (identity,)))
                    continue
                for width in widths.get(units[cursor:cursor + 1], ()):
                    end = cursor + width
                    anchors = names.get(units[cursor:end], ()) if end <= len(units) else ()
                    if len(anchors) == 1 and entities[anchors[0]][0] == clause.domain:
                        stack.append((pos + 1, end, (*spans, (role, cursor, end)), anchors[0], links))
            else:
                for word in words:
                    end = cursor + len(word)
                    if units[cursor:end] == word:
                        stack.append((pos + 1, end, (*spans, (role, cursor, end)), subject, links))
    return tuple(matches), remaining


def match_property_clauses(graph, clauses, units, remaining, *, allow_single=False, require_list=True,
                           descriptions=None, focus=()):
    """拼接已获证的分句及连接，竞争时返回零预算以结束整轮读取。"""
    heads, remaining = _clause_matches(graph, clauses, units, 0, remaining, descriptions=descriptions, focus=focus)
    agenda = [(end, clause.domain, subject, (clause.field,), clause.signature, clause.signature[2], spans,
               (*links, clause.identity)) for end, clause, spans, subject, links in heads
              if not (clause.signature[0] and not clause.signature[1])
              and (not focus or (focus[0], clause.field) in graph.detail_availability)]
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
                semantic = (focus[0], focus[1], fields) if focus else (domain, subject, fields)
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
                    graph, clauses, units, start, remaining, signature=following)
                if remaining <= 0:
                    return None, 0
            for stop, clause, tail, _, _ in continuations[address]:
                subject_domain = focus[0] if focus else domain
                if clause.field not in fields and (subject_domain, clause.field) in graph.detail_availability:
                    agenda.append((stop, domain, subject, (*fields, clause.field), following,
                                   asks or question or following[2], (*spans, (DETAIL_JOIN, end, start), *tail),
                                   (*proof, bridge, clause.identity)))
    return result, remaining


def match_attribute_clauses(graph, clauses, openings, units, remaining, *, subjects=None):
    """在同一预算中消费有序开场和属性请求，保留完整原跨度。"""
    starts = [(0, (), (), ())]
    if openings:
        for word, identity in openings.get(units[0], ()):
            if not remaining:
                return None, 0
            remaining -= 1
            end = len(word)
            if end < len(units) and units[:end] == word:
                starts.append((end, ((OPENING, 0, end),), (identity,), ()))
    if subjects is not None:
        for start, head, identities, _ in tuple(starts):
            introduced, remaining = subject_introductions(graph, subjects, units, start, remaining)
            starts.extend((end, (*head, *layout), (*identities, identity), focus)
                          for end, layout, identity, focus in introduced)
            if not remaining:
                return None, 0
    result = None
    for start, head, identities, focus in starts:
        descriptions = None
        if subjects is not None and not focus:
            if not subjects.descriptions:
                continue
            descriptions = subjects.descriptions
        read, remaining = match_property_clauses(
            graph, clauses, units[start:], remaining, allow_single=True, require_list=False,
            descriptions=descriptions, focus=focus)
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


def has_attribute_subject_prefix(graph, subjects, openings, units):
    """识别已训练的唯一具名对象修饰或同轮引入前缀。"""
    starts = [0]
    if openings:
        starts.extend(len(word) for word, _ in openings.get(units[0], ())
                      if len(word) < len(units) and units[:len(word)] == word)
    for start in starts:
        if start >= len(units):
            continue
        for domain, _, cue, boundary, _ in subjects.introductions.get(units[start], ()):
            name_start = start + len(cue)
            if units[start:name_start] != cue:
                continue
            name_end, node = full_name(graph, units, name_start)
            boundary_end = name_end + len(boundary)
            if (node and graph.entities[node][0] == domain and boundary_end < len(units)
                    and units[name_end:boundary_end] == boundary):
                return True
        name_end, node = full_name(graph, units, start)
        if not node or name_end >= len(units):
            continue
        domain = graph.entities[node][0]
        following = units[name_end]
        for (subject_domain, _, first), choices in subjects.descriptions.items():
            if subject_domain == domain and first == following and any(
                    units[name_end:name_end + len(word)] == word for word, _ in choices):
                return True
    return False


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
