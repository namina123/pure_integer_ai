"""Induce ordered goal rules from same-speaker restatements of licensed requests."""

from collections import defaultdict
from dataclasses import dataclass

from pure_integer_ai.cognition.understanding.operation_goal_syntax import (
    NAME, WORD, GoalRule, named_members, recognize_goal,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record


@dataclass(frozen=True, slots=True)
class GoalObservation:
    cluster: int
    turn: int
    surface: tuple[int, ...]
    restatement: tuple[int, ...]


def _observed_shape(structure, goal, stops, delimiters, max_fragment):
    """Align each known identity at a unique span in the order of the restatement."""
    values = structure.token_values
    targets = tuple(group[0].candidate_key for group in goal.targets)
    slots = []
    for target, spans in zip(targets, named_members(structure, goal.frame.readers), strict=True):
        matches = {(span.start, span.end) for members in spans.values() for span, group in members
                   if group[0].candidate_key == target}
        if len(matches) != 1:
            return (), "missing_or_repeated_role"
        slots.append(next(iter(matches)))

    ending = next((stop for stop in stops if values[-len(stop):] == stop), ())
    if not ending:
        return (), "no_end_boundary"
    stop_at = len(values) - len(ending)
    cursor = 0
    parts = []
    for position, (start, end) in enumerate((*slots, (stop_at, stop_at)), 1):
        if start < cursor:
            return (), "role_order"
        fragment = values[cursor:start]
        if len(fragment) > max_fragment or any(unit in delimiters for unit in fragment):
            return (), "scope_or_fragment"
        if fragment:
            parts.append(pack_record(WORD, fragment))
        if position <= len(slots):
            parts.append(pack_record(NAME, (position,)))
        cursor = end
    if not any(part[0] == WORD for part in parts):
        return (), "unmarked_goal"
    return tuple(parts), "supported"


def learn_goal_observations(graph, projector, observations, *, stop_symbol, scope_delimiters,
                            min_clusters, max_fragment):
    """Admit one reading per surface shape, supported by distinct clusters and role tuples."""
    stops = tuple(sorted(graph.words[stop_symbol], key=lambda word: (-len(word), word)))
    support = defaultdict(lambda: defaultdict(list))
    evidence = []
    for item in observations:
        later = recognize_goal(projector.project(item.restatement), graph.words, graph.rules,
                               graph.frames, graph.graph_key, None)
        if later is None or not all(later.targets):
            evidence.append((item.cluster, item.turn, "no_grounded_restatement", (), (), ()))
            continue
        source = projector.project(item.surface)
        first = recognize_goal(source, graph.words, graph.rules, graph.frames, graph.graph_key, None)
        frame = later.frame.stable_key()
        targets = tuple(group[0].candidate_key for group in later.targets)
        if first is not None:
            evidence.append((item.cluster, item.turn, "already_readable", (), frame, targets))
            continue
        shape, reason = _observed_shape(source, later, stops, scope_delimiters, max_fragment)
        if shape:
            support[shape][frame].append((item.cluster, targets))
        evidence.append((item.cluster, item.turn, reason, shape, frame, targets))

    accepted = {}
    decisions = []
    for shape, frames in sorted(support.items()):
        for frame, rows in sorted(frames.items()):
            clusters = len({cluster for cluster, _ in rows})
            examples = len({targets for _, targets in rows})
            status = "competing_goals" if len(frames) > 1 else "insufficient_support"
            if len(frames) == 1 and min(clusters, examples) >= min_clusters:
                accepted[shape] = frame
                status = "adopted"
            decisions.append((shape, frame, clusters, examples, status))

    fragments = sorted({unpack_record(part, WORD)[0] for shape in accepted
                        for part in shape if part[0] == WORD})
    symbols = {units: symbol for symbol, units in enumerate(fragments, max(graph.words) + 1)}
    rules = []
    for shape, frame in sorted(accepted.items()):
        steps = []
        for part in shape:
            kind = part[0]
            units, = unpack_record(part, kind)
            steps.append((WORD, 0, symbols[units]) if kind == WORD else (NAME, units[0], 0))
        rule = GoalRule(frame, (*steps, (WORD, 0, stop_symbol)))
        rules.append(GoalRule.from_key(rule.stable_key()))
    return tuple(sorted((symbol, units) for units, symbol in symbols.items())), tuple(rules), tuple(evidence), tuple(decisions)
