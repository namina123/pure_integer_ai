"""按图内成分、真实跨度和前一任务读取操作请求。"""

from collections import defaultdict
from dataclasses import dataclass, replace

from pure_integer_ai.cognition.understanding.query_input_structure import (
    InputSemanticCandidate, InputSpan, PROJECTION_FILLER, SPAN_TRAINED,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.cognition.understanding.query_operation_requests import (
    InputOperationRequestBinding, OperationRequestFrame,
)


WORD, NAME, GROUP, CARRY, OPEN = range(1, 6)
RULE, LAYOUT, PIECE, FOCUS = range(93210, 93214)
MAX_VISITS = 4096


@dataclass(frozen=True, slots=True)
class GoalRule:
    """词形或角色坐标组成的有序结构，继承现役程序和输出义务。"""

    frame_key: tuple[int, ...]
    steps: tuple[tuple[int, int, int], ...]
    context_frames: tuple[tuple[int, ...], ...] = ()

    def stable_key(self):
        """序列、依据和适用前轮共同进入规则身份。"""
        return pack_record(RULE, self.frame_key, pack_record(RULE, *self.steps),
                           pack_record(RULE, *self.context_frames))

    @classmethod
    def from_key(cls, key):
        """冷读结构并区分原文槽、组指代与沿用槽。"""
        frame_key, steps, context = unpack_record(key, RULE)
        result = cls(frame_key, unpack_record(steps, RULE), unpack_record(context, RULE))
        width = len(OperationRequestFrame.from_stable_key(frame_key).readers)
        locations = []
        for kind, position, symbol in result.steps:
            if (kind not in (WORD, NAME, GROUP, CARRY, OPEN)
                    or (kind == NAME) != (symbol == 0)
                    or not 0 <= position <= width
                    or bool(position) != (kind in (NAME, CARRY, OPEN))):
                raise ValueError("invalid goal recipe member")
            locations.extend(range(1, width + 1) if kind == GROUP else (position,) if position else ())
        needs_context = any(kind in (GROUP, CARRY) for kind, _, _ in result.steps)
        if (not 1 <= len(result.steps) <= 16 or sorted(locations) != list(range(1, width + 1))
                or not any(kind == WORD for kind, _, _ in result.steps)
                or needs_context != bool(result.context_frames)
                or sum(kind == OPEN for kind, _, _ in result.steps) >= width
                or result.stable_key() != key):
            raise ValueError("goal recipe does not cover a licensed reader")
        return result


@dataclass(frozen=True, slots=True)
class GoalReading:
    """可含未决对象的局部请求，完整时才转为程序读取。"""

    frame: OperationRequestFrame
    source: tuple[int, ...]
    targets: tuple[tuple[InputSemanticCandidate, ...], ...]
    spans: tuple[InputSpan, ...]
    layout: tuple[int, ...]

    def binding(self):
        """保持变量的声明顺序及其全部当前投影响应。"""
        rows = tuple((reader[0], group[0].candidate_key, group[0].span_ref,
                      tuple(item.stable_key() for item in group))
                     for reader, group in zip(self.frame.readers, self.targets, strict=True) if group)
        if len(rows) != len(self.frame.readers):
            return None
        return InputOperationRequestBinding(self.frame.stable_key(), self.frame.operation_key, self.source,
                                            rows, self.layout)

    def focus_key(self):
        """保存语义槽与来源引用，历史文本无需重新读取。"""
        return pack_record(FOCUS, self.frame.stable_key(), self.source,
                           pack_record(FOCUS, *(pack_record(FOCUS, *(x.stable_key() for x in group))
                                                for group in self.targets)))


def projection_from_key(key):
    """恢复已声明角色投影的规范整数成员。"""
    projection, kind, ordinal, *_ = key
    values, cursor = [], 3
    for _ in range(7):
        width = key[cursor]
        values.append(key[cursor + 1:cursor + 1 + width])
        cursor += 1 + width
    target, span, proposition, predicate, role, source, route = values
    result = InputSemanticCandidate(target, kind, projection, span, proposition, predicate, role,
                                    source, ordinal, route)
    if result.stable_key() != key:
        raise ValueError("role projection identity changed")
    return result


def eligible_projection(item, reader):
    """已观测候选须符合父程序的角色、谓词与类型义务。"""
    _, predicate, role, kinds = reader
    return (item.projection_kind == PROJECTION_FILLER and item.object_kind in kinds
            and item.predicate_key == predicate and item.role_key == role)


def named_members(structure, readers):
    """按角色和原文位置索引候选，仍保留同形不同对象。"""
    spans = {span.ref_key: span for span in structure.spans}
    groups = []
    for reader in readers:
        readings = defaultdict(list)
        for item in structure.semantic_candidates:
            if eligible_projection(item, reader):
                span = spans[item.span_ref]
                readings[(span, item.candidate_key)].append(item)
        starts = defaultdict(list)
        for (span, _), members in readings.items():
            starts[span.start].append((span, tuple(sorted(set(members), key=InputSemanticCandidate.stable_key))))
        groups.append(starts)
    return tuple(groups)


def context_slots(prior, readers, positions, span):
    """显式的指代跨度引用已验证的同会话对象，继承全部 Core 角色来源。"""
    if len(prior) != len(readers):
        return ()
    groups = []
    for pos in positions:
        members = tuple(sorted({replace(item, span_ref=span.ref_key, concept_route_key=())
                                for item in prior[pos] if eligible_projection(item, readers[pos])},
                               key=InputSemanticCandidate.stable_key))
        if not members or len({item.candidate_key for item in members}) != 1:
            return ()
        groups.append((pos, members))
    return tuple(groups)


def recognize_goal(structure, lexemes, rules, parent_frames, graph_key, previous):
    """从完整局部覆盖形成可执行或未决请求，竞争保留未采用。"""
    values = structure.token_values
    if not values or len(values) > 512:
        return None
    found = set()
    visits = 0
    names = {}
    for rule in rules:
        frame = parent_frames[rule.frame_key]
        width = len(frame.readers)
        use_prior = bool(rule.context_frames)
        if use_prior and (previous is None or previous[0] not in rule.context_frames):
            continue
        if frame.readers not in names:
            names[frame.readers] = named_members(structure, frame.readers)
        by_reader = names[frame.readers]
        paths = [(0, ((),) * width, (), ())]
        for kind, position, symbol in rule.steps:
            following = []
            for cursor, targets, spans, pieces in paths:
                choices = []
                if kind == NAME:
                    choices.extend((span, ((position - 1, group),))
                                   for span, group in by_reader[position - 1].get(cursor, ()))
                else:
                    for word in lexemes[symbol]:
                        if values[cursor:cursor + len(word)] != word:
                            continue
                        span = InputSpan(structure.source_ref, cursor, cursor + len(word), SPAN_TRAINED, word)
                        groups = ()
                        if kind in (GROUP, CARRY):
                            positions = range(width) if kind == GROUP else (position - 1,)
                            groups = context_slots(previous[2], frame.readers, positions, span)
                            if not groups:
                                continue
                        choices.append((span, groups))
                for span, groups in choices:
                    visits += 1
                    if visits > MAX_VISITS:
                        return None
                    targets_list = list(targets)
                    for index, group in groups:
                        targets_list[index] = group
                    piece = pack_record(PIECE, (kind, position, symbol), (span.start, span.end), span.values)
                    following.append((span.end, tuple(targets_list),
                                      (*spans, span) if groups else spans, (*pieces, piece)))
            paths = following
            if not paths:
                break
        for end, targets, spans, pieces in paths:
            if end != len(values):
                continue
            ids = tuple(group[0].candidate_key for group in targets if group)
            if len(set(ids)) != len(ids):
                continue
            layout = pack_record(LAYOUT, graph_key, rule.stable_key(),
                                 previous[1] if use_prior else (), *pieces)
            found.add(GoalReading(frame, structure.source_ref, targets, spans, layout))
            if len(found) > 1:
                return None
    return next(iter(found)) if found else None


def validate_goal_layout(frame, binding, structure):
    """重验本轮词形覆盖与角色跨度，挂载和语境在桥接边界重放。"""
    _, rule_key, prior, *pieces = unpack_record(binding.syntax, LAYOUT)
    rule = GoalRule.from_key(rule_key)
    if (rule.frame_key != frame.stable_key() or len(pieces) != len(rule.steps)
            or bool(prior) != bool(rule.context_frames) or binding.source_ref != structure.source_ref):
        return False
    spans = {span.ref_key: span for span in structure.spans}
    values = structure.token_values
    cursor = 0
    for recorded, step in zip(pieces, rule.steps, strict=True):
        spec, (start, end), units = unpack_record(recorded, PIECE)
        if spec != step or cursor != start or end <= start or values[start:end] != units:
            return False
        cursor = end
        kind, position, _ = step
        if kind == OPEN:
            return False
        slots = range(len(binding.readings)) if kind == GROUP else (position - 1,) if position else ()
        for index in slots:
            span = spans[binding.readings[index][2]]
            if (span.start, span.end, span.values) != (start, end, units):
                return False
    return cursor == len(values)
