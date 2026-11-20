"""Project learned topic acts and recover their authorized user O/H/E chain."""

from dataclasses import dataclass, replace
from hashlib import sha256

from pure_integer_ai.cognition.shared.hypothesis import EVIDENCE_UNKNOWN
from pure_integer_ai.cognition.shared.identity import SourceRef
from pure_integer_ai.cognition.shared.memory_event import MemoryObjectRef
from pure_integer_ai.cognition.shared.memory_record_identity import observation_reference_source
from pure_integer_ai.cognition.understanding.memory_intake import HypothesisIntakeDraft
from pure_integer_ai.cognition.understanding.query_memory_candidates import (
    MEMORY_CANDIDATE_VERSION, MEMORY_CATEGORY_USER_TOPIC,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_property_aliases import ALIAS_EDGE, TrainedPropertyAliases, read_property_aliases
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


TOPIC_GRAPH, TOPIC_SIGNAL = 93282, 93283
INTRODUCE, CONTINUE = 1, 2
HISTORY_TURNS = 6


def topic_graph_digest(source_key, rules):
    return tuple(sha256(encode_integer_tuple(pack_record(TOPIC_GRAPH, source_key, *rules))).digest())


def _contains(values, units):
    return any(values[i:i + len(units)] == units for i in range(len(values) - len(units) + 1))


@dataclass(frozen=True, slots=True)
class TrainedTopicGrammar:
    identity: tuple[int, ...]
    brackets: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    introductions: tuple[tuple[int, ...], ...]
    endings: tuple[tuple[int, ...], ...]
    demonstratives: tuple[tuple[int, ...], ...]
    interrogatives: tuple[tuple[int, ...], ...]
    stops: tuple[tuple[int, ...], ...]
    blocked: tuple[tuple[int, ...], ...]
    observed_pairs: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()
    clause_boundaries: tuple[tuple[int, ...], ...] = ()
    request_heads: tuple[tuple[int, ...], ...] = ()
    neutral_clauses: tuple[tuple[int, ...], ...] = ()
    aliases: TrainedPropertyAliases | None = None

    def bracketed_aliases(self, values):
        """只把完整标题括号里的别名作为主题引入候选。"""
        if self.aliases is None:
            return {}
        return {surface: target for surface, target in self.aliases.matching(values)
                if any(_contains(values, (*opening, *surface, *closing)) for opening, closing in self.brackets)}

    def _covers_introduction(self, prefix, cue, *, observed):
        """核对标题前的独立承接分句和发起短语是否完整覆盖输入。"""
        if prefix[-len(cue):] != cue:
            return False
        head = prefix[:-len(cue)]
        if not self.request_heads and not self.neutral_clauses:
            return not observed or not head or any(head[-len(mark):] == mark for mark in self.clause_boundaries)
        offsets = {0}
        for start in range(len(head) + 1):
            if start not in offsets:
                continue
            if start == len(head) or head[start:] in self.request_heads:
                return True
            for clause in self.neutral_clauses:
                end = start + len(clause)
                if head[start:end] == clause:
                    offsets.update(end + len(mark) for mark in self.clause_boundaries
                                   if head[end:end + len(mark)] == mark)
        return False

    def read(self, values, subjects):
        """Return an explicit topic span or a referential question act."""
        if not values or len(values) > 256:
            return None
        titles = set()
        for opening, closing in self.brackets:
            for start in range(len(values)):
                if values[start:start + len(opening)] != opening:
                    continue
                name_start = start + len(opening)
                for name in subjects:
                    end = name_start + len(name)
                    if (values[name_start:end] == name
                            and values[end:end + len(closing)] == closing):
                        titles.add((name, start, name_start, end, end + len(closing)))
        if len(titles) == 1:
            name, start, name_start, end, after = next(iter(titles))
            prefix, ending = values[:start], values[after:]
            introduced = ending in self.endings and any(
                self._covers_introduction(prefix, cue, observed=False) for cue in self.introductions)
            observed = any(ending == tail and self._covers_introduction(prefix, cue, observed=True)
                           for cue, tail in self.observed_pairs)
            if (all(_contains(name, member) for member in subjects)
                    and not any(_contains(prefix, word) for word in self.blocked)
                    and (introduced or observed)):
                return INTRODUCE, name, (name_start, end)
        if subjects or any(_contains(values, marker) for pair in self.brackets for marker in pair):
            return None
        if any(values[-len(stop):] == stop for stop in self.stops):
            end = len(values) - min(len(stop) for stop in self.stops if values[-len(stop):] == stop)
            stem = values[:end]
            if (not any(_contains(stem, stop) for stop in (*self.stops, *self.blocked, *self.clause_boundaries))
                    and any(stem[:len(word)] == word for word in self.demonstratives)
                    and any(_contains(stem, word) for word in self.interrogatives)):
                return CONTINUE, (), (0, len(values))
        return None


def read_topic_grammar(db):
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='topic_owner'").fetchone() is None:
        return None
    source, key = (decode_integer_tuple(values) for values in db.execute("SELECT provenance,key FROM topic_owner").fetchone())
    rules = tuple(sorted(decode_integer_tuple(values) for values, in db.execute("SELECT key FROM topic_rule")))
    if not source or key != topic_graph_digest(source, rules):
        raise ValueError("property topic graph identity changed")
    members = {kind: [] for kind in range(1, 12)}
    for rule in rules:
        kind, *parts = unpack_record(rule, TOPIC_GRAPH)
        index, = kind
        if (index not in members or len(parts) != (2 if index in (1, 8) else 1)
                or any(not part for part in parts)
                or any(unit > 0x10FFFF or 0xD800 <= unit <= 0xDFFF for part in parts for unit in part)):
            raise ValueError("invalid property topic grammar member")
        members[index].append(tuple(parts) if index in (1, 8) else parts[0])
    if any(not members[kind] for kind in range(1, 8)):
        raise ValueError("incomplete property topic grammar")
    if (members[10] or members[11]) and not all(members[kind] for kind in (9, 10, 11)):
        raise ValueError("incomplete property topic scope")
    return TrainedTopicGrammar(key, *(tuple(rows) for rows in members.values()), aliases=read_property_aliases(db))


def topic_hypothesis(grammar, runtime, structure, source):
    """Record the topic act in the same Memory intake as the actual user input."""
    from pure_integer_ai.experiments.trained_property_question_graph import matching_subjects, subject_binding

    if (structure is None or structure.graph_object_keys or structure.assertion_scope_bindings
            or structure.relation_question_bindings or structure.operation_request_bindings):
        return None
    values = structure.token_values
    names = matching_subjects(runtime, values)
    aliases = grammar.bracketed_aliases(values)
    recognized = grammar.read(values, tuple(sorted(set(names) | aliases.keys())))
    if recognized is None:
        return None
    kind, name, span = recognized
    subject = ()
    alias_edge = ()
    if kind == INTRODUCE:
        target = aliases.get(name)
        if target and name in names:
            return None
        if target:
            candidates = {target for fact in runtime.page_in_for_graph_object_keys((target,))
                          if subject_binding(fact).filler.stable_key() == target}
            alias_edge = (pack_record(ALIAS_EDGE, grammar.aliases.identity, name),)
        else:
            candidates = {subject_binding(fact).filler.stable_key() for fact in runtime.page_in_for_values(name)
                          if tuple(map(ord, subject_binding(fact).surface)) == name}
        if len(candidates) != 1:
            return None
        subject, = candidates
    signal = pack_record(TOPIC_SIGNAL, (kind,), grammar.identity, source.stable_key(), subject, span, *alias_edge)
    candidate = pack_record(MEMORY_CANDIDATE_VERSION, (MEMORY_CATEGORY_USER_TOPIC,), signal)
    return HypothesisIntakeDraft(signal, (TOPIC_SIGNAL, kind), candidate, signal, EVIDENCE_UNKNOWN,
                                 reason_key=(TOPIC_SIGNAL, kind), detail=signal)


def recover_topic(memory, current, grammar):
    """Follow consecutive admitted user acts back to an explicit, unique introduction."""
    from pure_integer_ai.experiments.trained_dialogue_memory_graph import MemoryActiveStructures

    refs = memory.preceding_user_observations(current, history_turns=HISTORY_TURNS)
    if not refs:
        return None
    active = memory.active_structures(candidate_keys=(), observation_refs=refs, context_depth_limit=0)
    if {row.observation_key for row in active.observations} != {ref.stable_key() for ref in refs}:
        return None
    hypotheses = {row.hypothesis_key: row for row in active.hypotheses if row.hypothesis_kind[0] == TOPIC_SIGNAL}
    evidence = {row.evidence_key: row for row in active.evidence if row.hypothesis_key in hypotheses}
    observations, admitted, supports = [], [], []
    for observed in reversed(active.observations):
        candidates = tuple(hypotheses[key] for key in observed.hypothesis_keys if key in hypotheses)
        if len(candidates) != 1 or observed.speaker_kind != 1:
            return None
        item, = candidates
        category, signal = unpack_record(item.candidate_key, MEMORY_CANDIDATE_VERSION)
        (kind,), graph, source, subject, span, *alias_edges = unpack_record(signal, TOPIC_SIGNAL)
        ref = MemoryObjectRef.from_stable_key(observed.observation_key)
        witnesses = tuple(evidence[key] for key in item.evidence_keys if key in evidence)
        if (category != (MEMORY_CATEGORY_USER_TOPIC,) or graph != grammar.identity
                or SourceRef.from_stable_key(source) != observation_reference_source(ref)
                or item.hypothesis_kind != (TOPIC_SIGNAL, kind) or kind not in (INTRODUCE, CONTINUE)
                or bool(subject) != (kind == INTRODUCE) or len(span) != 2 or span[0] >= span[1]
                or len(witnesses) != 1 or witnesses[0].source_ref != observed.source_ref
                or witnesses[0].detail != signal or witnesses[0].stance != EVIDENCE_UNKNOWN):
            return None
        if alias_edges:
            if len(alias_edges) != 1 or grammar.aliases is None or kind != INTRODUCE:
                return None
            model, surface = unpack_record(alias_edges[0], ALIAS_EDGE)
            if (model != grammar.aliases.identity or grammar.aliases.target(surface) != subject
                    or span[1] - span[0] != len(surface)):
                return None
        observations.append(replace(observed, hypothesis_keys=(item.hypothesis_key,)))
        admitted.append(item)
        supports.extend(witnesses)
        if kind == INTRODUCE:
            return subject, MemoryActiveStructures(tuple(reversed(observations)),
                tuple(sorted(admitted, key=lambda row: row.hypothesis_key)),
                tuple(sorted(supports, key=lambda row: row.evidence_key)))
    return None
