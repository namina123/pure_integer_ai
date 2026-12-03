"""Project grounded statements and polar questions as ordered topic actions."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pure_integer_ai.cognition.understanding.query_open_roles import pack_record
from pure_integer_ai.experiments.kdconv_structure_bridge import NAMESPACE, ROLE_VALUE
from pure_integer_ai.experiments.trained_property_context import _read_members, _valid_units
from pure_integer_ai.experiments.trained_topic_followups import MAX_LEADING_CLAUSES, followup_clauses

if TYPE_CHECKING:
    from pure_integer_ai.experiments.trained_property_question_graph import PropertyQuestion


TOPIC_ACTION = 93303
TOPIC_STATEMENT_EXTENSION = 93310
STATEMENT, POLAR, VALUE_REQUEST = 1, 2, 3


@dataclass(frozen=True, slots=True)
class TrainedTopicActions:
    identity: tuple[int, ...]
    statements: tuple
    polar_questions: tuple
    statement_identity: tuple[int, ...] = ()
    additional_statements: tuple = ()


@dataclass(frozen=True, slots=True)
class TopicAction:
    member: tuple
    span: tuple[int, int, int, int]
    value: tuple[int, ...] = ()
    ending: tuple = ()
    request: "PropertyQuestion | None" = None
    origin: tuple[int, ...] = ()

    def signal(self, model):
        """Bind the ordered spans and optional trailing obligation to a graph."""
        return pack_record(TOPIC_ACTION, self.origin or model, pack_record(TOPIC_ACTION, *self.member),
                           self.span, *self.ending)

    def statement_member(self):
        (_, domain), prop, left, right, stop = self.member
        return (domain,), prop, left, right, stop


def read_topic_actions(db, parent, grammar):
    identity, members = _read_members(db, "topic_action", TOPIC_ACTION, parent)
    if not identity:
        return None
    statements, polar_questions = [], []
    for (kind, domain), prop, left, middle, right in members:
        if (domain < 1 or not _valid_units(prop)
                or (left and not _valid_units(left))
                or (middle and not _valid_units(middle))
                or not _valid_units(right)):
            raise ValueError("invalid topic action member")
        if kind == STATEMENT and 1 <= len(left) + len(middle) <= 24 and right in grammar.clause_boundaries:
            statements.append(((kind, domain), prop, left, middle, right))
        elif kind == POLAR and middle and max(len(left), len(middle), len(right)) <= 24:
            tail = (*left, *middle, *right)
            if followup_clauses(tail, grammar) != (((), tail),):
                raise ValueError("polar action does not cover a complete clause")
            polar_questions.append(((kind, domain), prop, left, middle, right))
        else:
            raise ValueError("invalid topic action kind or layout")
    return TrainedTopicActions(identity, tuple(statements), tuple(polar_questions))


def read_topic_statement_extension(db, parent, model, grammar):
    """追加局部陈述关系，旧成员继续引用各自的原训练身份。"""
    identity, members = _read_members(db, "topic_statement_extension", TOPIC_STATEMENT_EXTENSION, parent)
    if not identity:
        return model
    for (kind, domain), prop, left, right, stop in members:
        if (kind != STATEMENT or domain < 1 or not _valid_units(prop)
                or not 1 <= len(left) + len(right) <= 24 or stop not in grammar.clause_boundaries
                or any(part and not _valid_units(part) for part in (left, right))):
            raise ValueError("话轮陈述增量成员非法")
    if set(members).intersection(model.statements):
        raise ValueError("话轮陈述增量与原训练成员重复")
    return replace(model, statement_identity=identity, additional_statements=members)


def _statement_starts(values, grammar):
    """Return offsets after up to three licensed neutral clauses."""
    frontier = {0}
    starts = {0}
    for _ in range(MAX_LEADING_CLAUSES):
        frontier = {start + len(clause) + len(mark)
                    for start in frontier for clause in grammar.neutral_clauses
                    if values[start:start + len(clause)] == clause
                    for mark in grammar.clause_boundaries
                    if values[start + len(clause):start + len(clause) + len(mark)] == mark}
        starts.update(frontier)
        if not frontier:
            break
    return tuple(sorted(starts))


def _polar_matches(model, values, start):
    """Keep competing ordered readings visible to the caller."""
    for member in model.polar_questions:
        _, _, left, word, right = member
        if values == (*left, *word, *right):
            begin = start + len(left)
            yield TopicAction(member, (start, begin, begin + len(word), start + len(values)))


def _trailing_actions(graph, runtime, values, start):
    """Read the complete remainder, preserving its source-relative position."""
    from pure_integer_ai.experiments.trained_property_question_graph import (
        covers_subjectless_request, has_property_subject_mention,
    )

    if has_property_subject_mention(graph, runtime, values):
        return ()
    rows = tuple((item.member[0][1], ((POLAR,), pack_record(TOPIC_ACTION, *item.member), item.span), None)
                 for item in _polar_matches(graph.topic_actions, values, start))
    request = graph.match(values, ())
    if request is None or request.subject or not covers_subjectless_request(request.layout, len(values)):
        return rows
    request = next(graph._offset((request,), start))
    proof = ((VALUE_REQUEST, request.topic_domain), request.attribute, request.construction_key, *request.layout)
    return (*rows, (request.topic_domain, proof, request))


def _maximal_statement_spans(matches):
    """仅在动作、属性和后问一致时采用覆盖更多连接词的值边界。"""
    by_scope = {}
    for item in matches:
        scope = item.member[:2], item.span[0], item.span[-1], item.ending
        by_scope.setdefault(scope, []).append(item)
    for rows in by_scope.values():
        if not any(item.origin for item in rows):
            yield from rows
            continue
        for item in rows:
            _, left, right, _ = item.span
            if not any(other.span[1] >= left and other.span[2] <= right
                       and other.span[1:3] != (left, right) for other in rows):
                yield item


def topic_action_readings(graph, runtime, values):
    """Read one whole turn without using a value to identify its subject."""
    from pure_integer_ai.experiments.trained_property_question_graph import has_property_subject_mention

    model, grammar = graph.topic_actions, graph.topic_grammar
    if (model is None or not 2 <= len(values) <= 256 or grammar.has_title_brackets(values)
            or any(values[i:i + len(word)] == word for word in grammar.blocked
                   for i in range(len(values) - len(word) + 1))):
        return ()

    matches = set()
    if model.polar_questions and not has_property_subject_mention(graph, runtime, values):
        for prefix, tail in followup_clauses(values, grammar):
            matches.update(_polar_matches(model, tail, sum(map(len, prefix))))
    trailing = {len(values): ((0, (), None),)}
    statements = (*((member, ()) for member in model.statements),
                  *((member, model.statement_identity) for member in model.additional_statements))
    for start in _statement_starts(values, grammar):
        for member, origin in statements:
            (_, domain), prop, left, right, stop = member
            begin = start + len(left)
            if values[start:begin] != left:
                continue
            if has_property_subject_mention(graph, runtime, values[:begin]):
                continue
            ending = (*right, *stop)
            for end in range(begin + 1, min(begin + 96, len(values) - len(ending)) + 1):
                split = end + len(ending)
                if values[end:split] != ending:
                    continue
                if has_property_subject_mention(graph, runtime, values[end:split]):
                    continue
                if split not in trailing:
                    trailing[split] = _trailing_actions(graph, runtime, values[split:], split)
                for other, proof, request in trailing[split]:
                    if other not in (0, domain) or (request is not None and request.attribute == prop):
                        continue
                    matches.add(TopicAction(member, (start, begin, end, split), values[begin:end],
                                            proof, request, origin))

    if not matches or graph.match(values, ()) is not None:
        return ()
    return tuple(sorted(_maximal_statement_spans(matches), key=lambda item: item.signal(model.identity)))


def read_topic_action(graph, runtime, values):
    """Use the action only when its ordered reading is unique."""
    readings = topic_action_readings(graph, runtime, values)
    return readings[0] if len(readings) == 1 else None


def bound_statement_fact(runtime, topic, member, value):
    """Select by independently bound subject and property, then check the value."""
    from pure_integer_ai.experiments.trained_property_question_graph import PropertyQuestion, select_property_fact

    (domain,), prop, *_ = member
    fact = select_property_fact(runtime, PropertyQuestion((), prop, (), topic_domain=domain), topic)
    if fact is None:
        return None
    binding, = (part for part in fact.bindings if part.role.components[-2:] == (NAMESPACE, ROLE_VALUE))
    return (fact, binding) if value == tuple(map(ord, binding.surface)) else None
