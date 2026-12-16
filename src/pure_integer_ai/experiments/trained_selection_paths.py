"""由获证局部角色关系组合完整筛选请求。"""

from collections import defaultdict
from hashlib import sha256
from typing import NamedTuple

from pure_integer_ai.cognition.shared.selection_program import MAX_CONDITIONS, MAX_RESULTS, normalize_conditions
from pure_integer_ai.cognition.shared.unicode_representation import validate_unicode_scalars
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, ANCHOR_REFERENCE, CLOSING, CONNECTOR, DISPLAYED_REFERENCE, DOMAIN_NAME, MAX_LITERAL_WIDTH,
    MAX_PART_WIDTH, MAX_TURN_PARTS, NEARBY_CUE, PREFERENCE, QUANTITY, REQUEST_CUE, SURFACE_ROLES,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


PATH_FRAME, PATH_STEP, PATH_CHAIN = range(93453, 93456)
REQUIRED = 93457
CONDITION_ROLE, CONDITION_BOUNDARY, TARGET_CONTINUATION = range(93458, 93461)
COUNTED_ROLES = (REQUEST_CUE, DOMAIN_NAME, QUANTITY, PREFERENCE, REQUIRED,
                 NEARBY_CUE, ANCHOR_NAME, ANCHOR_REFERENCE, DISPLAYED_REFERENCE)
PATH_ROLES = frozenset((*SURFACE_ROLES, REQUIRED, NEARBY_CUE, ANCHOR_NAME,
                        ANCHOR_REFERENCE, DISPLAYED_REFERENCE, CONDITION_BOUNDARY, TARGET_CONTINUATION))
CONTINUATION_ROLES = frozenset((CONNECTOR, CLOSING, PREFERENCE, REQUIRED, TARGET_CONTINUATION))


def path_frame_key(group, counts):
    """保存请求域、数量、来源范围和各义务的出现次数。"""
    return pack_record(PATH_FRAME, group, counts)


def path_step_key(group, neighbors, word):
    """记录相邻角色的有向关系，条件和值另从现役图读取。"""
    return pack_record(PATH_STEP, group, neighbors, word)


def role_counts(roles):
    """以固定角色顺序记录可复算的整轮义务。"""
    return tuple(roles.count(role) for role in COUNTED_ROLES)


def valid_request_frame(group, counts):
    """验证筛选框架的范围、角色计数和目标约束。"""
    domain, limit, kind, *scope = group
    return not (
        domain < 1 or not 1 <= limit <= MAX_RESULTS or kind not in (0, 1, 2)
        or len(scope) != kind or any(value < 0 for value in scope)
        or (kind == 2 and (scope[0] not in (0, 1) or scope[1] > MAX_RESULTS))
        or len(counts) != len(COUNTED_ROLES)
        or any(not 0 <= value <= MAX_TURN_PARTS for value in counts)
        or sum(counts) >= MAX_TURN_PARTS or not counts[0]
        or (counts[1] != 1 if kind != 2 else counts[-1] != 1 or counts[1] != 0)
        or (kind != 1 and any(counts[5:8])) or (kind != 2 and counts[-1])
        or (kind == 1 and (counts[5] != 1 or sum(counts[6:8]) > 1)))


def valid_condition_continuation(roles, displayed):
    """后段只补同一请求的条件，不能重开请求或切换目标和来源。"""
    if CONDITION_BOUNDARY not in roles:
        return TARGET_CONTINUATION not in roles
    boundary = roles.index(CONDITION_BOUNDARY)
    before, after = roles[:boundary], roles[boundary + 1:]
    goal = DISPLAYED_REFERENCE if displayed else DOMAIN_NAME
    if REQUEST_CUE not in before or goal not in before or TARGET_CONTINUATION in before:
        return False
    first_field = next((index for index, role in enumerate(after) if role not in PATH_ROLES), len(after))
    closing = after.index(CLOSING) if CLOSING in after else len(after)
    return (first_field < closing and after.count(TARGET_CONTINUATION) <= 1
            and TARGET_CONTINUATION not in after[first_field:]
            and all(role not in PATH_ROLES or role in CONTINUATION_ROLES for role in after)
            and all(role in (CLOSING, CONNECTOR) for role in after[closing:]))


def _identity(key):
    return tuple(sha256(encode_integer_tuple(key)).digest())


class RequestPaths(NamedTuple):
    """按域和前后角色编译的字面及条件连接。"""

    frames: dict
    starts: dict
    preferences: tuple
    markers: dict


def index_request_paths(frames, steps, forms, *, extended=False):
    """重建有限索引，同时核对目标、范围、词形与字段身份。"""
    goals, starts, preferences, markers = defaultdict(list), defaultdict(list), set(), defaultdict(set)
    for key in frames:
        group, counts = unpack_record(key, PATH_FRAME)
        if not valid_request_frame(group, counts):
            raise ValueError("局部筛选框架的请求或范围不完整")
        goals[group].append((counts, _identity(key)))
    for key in steps:
        group, (left, role, right), word = unpack_record(key, PATH_STEP)
        domain = group[0]
        neighbors = tuple(tag for tag in (left, right) if tag != CONDITION_ROLE)
        if (group not in goals or role < 1 or role == CONDITION_ROLE or len(word) > MAX_PART_WIDTH
                or (not extended and any(tag in (CONDITION_ROLE, CONDITION_BOUNDARY, TARGET_CONTINUATION)
                                          for tag in (left, role, right)))
                or any(tag and tag not in PATH_ROLES and (domain, tag) not in forms for tag in (*neighbors, role))
                or bool(word) != (role in PATH_ROLES and role != ANCHOR_NAME)):
            raise ValueError("局部筛选连接缺少范围、角色或字段")
        if word:
            validate_unicode_scalars(word)
            initials = (word[0],)
            if role == PREFERENCE:
                preferences.add(word)
            if role in (PREFERENCE, REQUIRED):
                markers[domain, word[0]].add((word, role, _identity(key)))
        elif role == ANCHOR_NAME:
            initials = (0,)
        else:
            initials = sorted({first for form in forms[domain, role] for start in form.starts() for first in start[:1]})
        for first in initials:
            starts[group, left, first].append((role, right, word, _identity(key)))
    return RequestPaths(dict(goals), dict(starts), tuple(sorted(preferences)),
                        {key: tuple(sorted(rows)) for key, rows in markers.items()})


def preference_markers(paths, domain, units, occupied, remaining):
    """在完整既有读法的非条件区间定位已获证的必要性切换。"""
    found = []
    for start, first in enumerate(units):
        for word, role, identity in paths.markers.get((domain, first), ()):
            if remaining <= 0:
                return (), 0
            remaining -= 1
            end = start + len(word)
            if (units[start:end] == word
                    and all(end <= left or start >= right for left, right in occupied)):
                found.append((start, end, role, identity))
    maximal = tuple(row for row in sorted(found) if not any(
        left <= row[0] and row[1] <= right and (left, right) != row[:2] for left, right, _, _ in found))
    chosen = []
    for left, right, role, identity in maximal:
        if chosen and chosen[-1][:2] == (left, right):
            if chosen[-1][2] != role:
                return (), 0
        elif chosen and left < chosen[-1][1]:
            return (), 0
        else:
            chosen.append((left, right, role, identity))
    return tuple(chosen), remaining


def match_request_paths(graph, paths, units, remaining):
    """共享预算消费全轮，保留局部原序、必要性和来源绑定。"""
    result, parsed = None, {}
    for group, goals in paths.frames.items():
        domain, limit, kind, *scope = group
        agenda = [(0, 0, 0, (), (), (), (), 0, 0)]
        while agenda:
            if remaining <= 0:
                return None, 0
            remaining -= 1
            start, left, expected, conditions, preferred, layout, proof, anchor, soft = agenda.pop()
            if start == len(units):
                if expected or not conditions:
                    continue
                roles = tuple(role for role, _, _ in layout)
                if not valid_condition_continuation(roles, kind == 2):
                    continue
                counts = role_counts(roles)
                frames = tuple(identity for count, identity in goals if count == counts)
                if not frames:
                    continue
                positions = tuple(index for index, role in enumerate(roles) if role in (ANCHOR_NAME, ANCHOR_REFERENCE))
                if kind == 1 and positions and positions[0] + 1 != roles.index(NEARBY_CUE):
                    continue
                normalized, optional = normalize_conditions(conditions, preferred)
                semantic = group, normalized, optional, anchor
                candidate = semantic, layout, pack_record(PATH_CHAIN, min(frames), *proof)
                if result and result[0] != semantic:
                    return None, 0
                if result is None or candidate < result:
                    result = candidate
                continue
            if len(layout) >= MAX_TURN_PARTS or (layout and not expected):
                continue
            left_roles = (left, CONDITION_ROLE) if left and left not in PATH_ROLES else (left,)
            initials = (units[start], 0) if units[start:start + 1] in graph._anchor_widths else (units[start],)
            candidates = (candidate for previous in left_roles for first in initials
                          for candidate in paths.starts.get((group, previous, first), ()))
            for role, following, word, identity in candidates:
                if expected and not (role == expected or (expected == CONDITION_ROLE and role not in PATH_ROLES)):
                    continue
                if word:
                    end = start + len(word)
                    if units[start:end] != word:
                        continue
                    roles = tuple(item[0] for item in layout) + (role,)
                    counts = role_counts(roles)
                    if not any(all(actual <= maximum for actual, maximum in zip(counts, target, strict=True))
                               for target, _ in goals):
                        continue
                    literal = sum(right - left for tag, left, right in layout if tag in PATH_ROLES) + len(word)
                    if literal <= MAX_LITERAL_WIDTH:
                        optional = 1 if role == PREFERENCE else 0 if role == REQUIRED else soft
                        agenda.append((end, role, following, conditions, preferred, (*layout, (role, start, end)),
                                       (*proof, identity), anchor, optional))
                elif role == ANCHOR_NAME:
                    for width in graph._anchor_widths.get(units[start:start + 1], ()):
                        end = start + width
                        nodes = graph._anchor_names.get(units[start:end], ()) if end <= len(units) else ()
                        if len(nodes) == 1 and not anchor:
                            agenda.append((end, role, following, conditions, preferred, (*layout, (role, start, end)),
                                           (*proof, identity), nodes[0], soft))
                elif len(conditions) < MAX_CONDITIONS:
                    previous = conditions[-1] if conditions and left == conditions[-1].field else None
                    address = domain, role, start, previous
                    if address not in parsed:
                        parsed[address] = tuple(sorted({(end, condition)
                            for form in graph._forms_by_first.get((domain, role, units[start]), ())
                            for end, condition in form.matches(units, start, previous)},
                            key=lambda item: (item[0], item[1].key())))
                    for end, condition in parsed[address]:
                        preference = (*preferred, len(conditions)) if soft else preferred
                        agenda.append((end, role, following, (*conditions, condition), preference,
                                       (*layout, (role, start, end)), (*proof, identity), anchor, soft))
    return result, remaining
