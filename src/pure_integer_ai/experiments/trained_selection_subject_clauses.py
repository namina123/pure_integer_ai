"""属性请求中具名对象的同指修饰和同轮引入关系。"""

from collections import defaultdict
from hashlib import sha256
from typing import NamedTuple

from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_selection_details import DETAIL_ROLES, REFERENCE
from pure_integer_ai.experiments.trained_selection_turns import ANCHOR_NAME, DOMAIN_NAME, MAX_PART_WIDTH
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


SUBJECT_DESCRIPTION, SUBJECT_INTRODUCTION, INTRODUCTION_CUE, INTRODUCTION_BOUNDARY = range(93461, 93465)


class AttributeSubjects(NamedTuple):
    """从有类型的绑定关系重建起点索引。"""

    descriptions: dict
    introductions: dict


def description_key(domain, following, word):
    """限定名称后修饰的对象域与紧邻请求角色。"""
    return pack_record(SUBJECT_DESCRIPTION, (domain, following), word)


def introduction_key(domain, reference, cue, boundary):
    """保留引入语、具名位置、分句边界及后问的回指角色。"""
    return pack_record(SUBJECT_INTRODUCTION, (domain, reference), cue, boundary)


def subject_clause_roles(clauses):
    """提取分句支持的具名后继角色与回指方式。"""
    followers, references = set(), set()
    for group in clauses.starts.values():
        for clause in group:
            roles = tuple(role for role, _ in clause.parts)
            followers.update((clause.domain, right) for left, right in zip(roles, roles[1:]) if left == ANCHOR_NAME)
            references.add((clause.domain, clause.source))
    return followers, references


def index_attribute_subjects(descriptions, introductions, clauses, domains):
    """每条同指关系至少有一条同域相容的属性分句可以消费。"""
    followers, references = subject_clause_roles(clauses)
    modifiers, leads = defaultdict(list), defaultdict(list)
    for key in descriptions:
        (domain, following), word = unpack_record(key, SUBJECT_DESCRIPTION)
        if (domain not in domains or (domain, following) not in followers
                or following not in DETAIL_ROLES - {DOMAIN_NAME, REFERENCE} or not 1 <= len(word) <= MAX_PART_WIDTH):
            raise ValueError("具名修饰关系缺少同域相邻角色")
        validate_unicode_scalars(word)
        modifiers[domain, following, word[0]].append((word, tuple(sha256(encode_integer_tuple(key)).digest())))
    for key in introductions:
        (domain, reference), cue, boundary = unpack_record(key, SUBJECT_INTRODUCTION)
        scope = domain if reference == DOMAIN_NAME else 0
        if (domain not in domains or reference not in (0, DOMAIN_NAME, REFERENCE) or (scope, reference) not in references
                or any(not 1 <= len(part) <= MAX_PART_WIDTH for part in (cue, boundary))):
            raise ValueError("主题引入关系缺少边界或相容的回指角色")
        for part in cue, boundary:
            validate_unicode_scalars(part)
        leads[cue[0]].append((domain, reference, cue, boundary, tuple(sha256(encode_integer_tuple(key)).digest())))
    return AttributeSubjects(dict(modifiers), dict(leads))


def full_name(graph, units, start):
    """同指增量只绑定起点处的最长完整名称，并拒绝同表面争用。"""
    for width in reversed(graph._anchor_widths.get(units[start:start + 1], ())):
        end = start + width
        if end <= len(units) and (nodes := graph._anchor_names.get(units[start:end])):
            return (end, nodes[0]) if len(nodes) == 1 else (0, 0)
    return 0, 0


def subject_introductions(graph, subjects, units, start, remaining):
    """从当前文本建立同轮对象，返回保留原位置的前置分句及义务。"""
    readings = []
    for domain, reference, cue, boundary, identity in subjects.introductions.get(units[start], ()):
        if not remaining:
            return (), 0
        remaining -= 1
        name = start + len(cue)
        if units[start:name] != cue:
            continue
        end, node = full_name(graph, units, name)
        after = end + len(boundary)
        if not node or graph.entities[node][0] != domain or after >= len(units) or units[end:after] != boundary:
            continue
        layout = ((INTRODUCTION_CUE, start, name), (ANCHOR_NAME, name, end), (INTRODUCTION_BOUNDARY, end, after))
        readings.append((after, layout, identity, (domain, node, reference)))
    return tuple(readings), remaining
