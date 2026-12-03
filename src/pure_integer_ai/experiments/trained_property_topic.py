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
from pure_integer_ai.experiments.trained_property_aliases import (
    ALIAS_EDGE, SUBJECT_USE, TrainedPropertyAliases, read_property_aliases,
)
from pure_integer_ai.experiments.trained_property_context import (
    TOPIC_PROPERTY, TOPIC_REFERENCE, TrainedPropertyTopicContinuations, TrainedTopicReferences,
    read_topic_references, topic_in_domain,
)
from pure_integer_ai.experiments.trained_topic_followups import TOPIC_FOLLOWUP, TrainedTopicFollowups
from pure_integer_ai.experiments.trained_property_named_topics import NAMED_PROPERTY_TOPIC, named_property_topic
from pure_integer_ai.experiments.trained_property_types import TYPED_TOPIC, typed_topic_signal
from pure_integer_ai.experiments.trained_topic_actions import (
    TOPIC_ACTION, bound_statement_fact, read_topic_action, topic_action_readings,
)
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


TOPIC_GRAPH, TOPIC_SIGNAL, BARE_TOPIC_GRAPH = 93282, 93283, 93290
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
    bare_identity: tuple[int, ...] = ()
    bare_pairs: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()
    references: TrainedTopicReferences | None = None
    property_continuations: TrainedPropertyTopicContinuations | None = None
    followups: TrainedTopicFollowups | None = None

    def bracketed_aliases(self, values):
        """只把完整标题括号里的别名作为主题引入候选。"""
        return {surface: target for surface, target in self._alias_mentions(values).items()
                if any(_contains(values, (*opening, *surface, *closing)) for opening, closing in self.brackets)}

    def _alias_mentions(self, values):
        """让冲突简称参与主题跨度识别，保留空绑定。"""
        if self.aliases is None:
            return {}
        return {**dict(self.aliases.matching(values)),
                **dict.fromkeys(self.aliases.conflicting_mentions(values), ())}

    def introduction_aliases(self, values):
        """依据已挂载的样式选择候选，已知标题竞争仍交给原语法。"""
        if self.aliases is None:
            return {}
        if self.bare_pairs and not self.has_title_brackets(values):
            return self._alias_mentions(values)
        return self.bracketed_aliases(values)

    def has_title_brackets(self, values):
        """区分明确标题边界和无括号构造。"""
        return any(_contains(values, mark) for pair in self.brackets for mark in pair)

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

    def bare_introduction(self, values, subjects):
        """读取完整的无括号主题构造及当前实体跨度。"""
        if not self.bare_pairs or len(values) > 256 or self.has_title_brackets(values):
            return None
        matches = set()
        for left, right in self.bare_pairs:
            if values[-len(right):] != right:
                continue
            end = len(values) - len(right)
            for subject in subjects:
                start = end - len(subject)
                if start < len(left) or values[start:end] != subject:
                    continue
                prefix = values[:start]
                if (self._covers_introduction(prefix, left, observed=True)
                        and not any(_contains(prefix, word) for word in self.blocked)
                        and all(_contains(subject, other) for other in subjects)):
                    matches.add((INTRODUCE, subject, (start, end)))
        return next(iter(matches)) if len(matches) == 1 else None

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
        bare = self.bare_introduction(values, subjects)
        if bare is not None:
            return bare
        if subjects or self.has_title_brackets(values):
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
    bare, pairs = read_bare_topic_pairs(db, key)
    return TrainedTopicGrammar(key, *(tuple(rows) for rows in members.values()), aliases=read_property_aliases(db),
                               bare_identity=bare, bare_pairs=pairs,
                               references=read_topic_references(db, (*key, *bare)))


def read_bare_topic_pairs(db, topic_identity):
    """冷校验有序词形、来源和父作用域图。"""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='bare_topic_owner'").fetchone() is None:
        return (), ()
    source, key = (decode_integer_tuple(raw) for raw in db.execute("SELECT provenance,key FROM bare_topic_owner").fetchone())
    rules = tuple(sorted(decode_integer_tuple(raw) for raw, in db.execute("SELECT key FROM bare_topic_pair")))
    if (not rules or len(source) <= len(topic_identity) or source[:len(topic_identity)] != topic_identity
            or key != topic_graph_digest(source, rules)):
        raise ValueError("无括号主题图或父主题身份不一致")
    pairs = tuple(unpack_record(rule, BARE_TOPIC_GRAPH) for rule in rules)
    if any(len(parts) != 2 or any(not 1 <= len(part) <= 32 or any(
            value > 0x10FFFF or 0xD800 <= value <= 0xDFFF for value in part)
                                  for part in parts) for parts in pairs):
        raise ValueError("无括号主题图的词形成员非法")
    return key, pairs


def topic_hypothesis(grammar, runtime, structure, source, *, property_graph=None):
    """在本轮用户观察中记录有完整语法证据的主题动作。"""
    from pure_integer_ai.experiments.trained_property_question_graph import matching_subjects, subject_binding
    from pure_integer_ai.experiments.trained_property_repair import repair_scope

    if (structure is None or structure.graph_object_keys or structure.assertion_scope_bindings
            or structure.relation_question_bindings or structure.operation_request_bindings):
        return None
    values = structure.token_values
    names = matching_subjects(runtime, values)
    aliases = grammar.introduction_aliases(values)
    recognized = grammar.read(values, tuple(sorted(set(names) | aliases.keys())))
    named = None
    if (property_graph is not None and property_graph.named_topics is not None and repair_scope(structure)
            and (recognized is None or recognized[0] == CONTINUE)):
        named = named_property_topic(property_graph, runtime, values, names)
    reference = None
    if (grammar.references is not None and not names and not aliases and not grammar.has_title_brackets(values)
            and not any(_contains(values, word) for word in grammar.blocked)):
        reference = grammar.references.match(values)
    typed = None
    if (named is None and property_graph is not None and property_graph.typed_constructions is not None
            and not names and not grammar._alias_mentions(values) and repair_scope(structure)
            and (recognized is None or recognized[0] == CONTINUE)):
        request = property_graph.match(values, ())
        if request is not None and request.reference_type:
            typed = request
    subject = ()
    forms = ()
    extra = ()
    if (named is None and typed is None and reference is None and grammar.followups is not None
            and (recognized is None or recognized[0] == CONTINUE)
            and not names and not grammar._alias_mentions(values) and repair_scope(structure)):
        extra = grammar.followups.readings(values, grammar)
        if len(extra) > 1:
            return None
    actions = ()
    if (named is None and typed is None and reference is None and not extra and property_graph is not None
            and property_graph.topic_actions is not None
            and (recognized is None or recognized[0] == CONTINUE) and repair_scope(structure)):
        actions = topic_action_readings(property_graph, runtime, values)
        if len(actions) > 1:
            return None
    if named is not None:
        kind = INTRODUCE
        subject, span, proof = named
        forms = (proof,)
    elif typed is not None:
        kind, span = CONTINUE, (0, len(values))
        forms = (typed_topic_signal(property_graph, typed),)
    elif reference is not None:
        domain, head, tail = reference
        kind, span = CONTINUE, (0, len(head))
        forms = (pack_record(TOPIC_REFERENCE, grammar.references.identity, (domain,), head, tail),)
    elif extra:
        if property_graph is not None:
            request = property_graph.match(values, ())
            _, _, member, *_ = unpack_record(extra[0], TOPIC_FOLLOWUP)
            (domain,), attribute, *_ = unpack_record(member, TOPIC_FOLLOWUP)
            if request is not None and (request.subject or request.attribute != attribute
                                        or request.topic_domain not in (0, domain)):
                return None
        kind, span, forms = CONTINUE, (0, len(values)), extra
    elif actions:
        kind, span = CONTINUE, (0, len(values))
        forms = (actions[0].signal(property_graph.topic_actions.identity),)
    elif recognized is not None:
        kind, name, span = recognized
    else:
        continuations = grammar.property_continuations
        if (property_graph is None or continuations is None or not repair_scope(structure)
                or len(values) > 256 or names or grammar._alias_mentions(values)
                or grammar.has_title_brackets(values) or any(_contains(values, word) for word in grammar.blocked)):
            return None
        request = property_graph.match(values, ())
        if request is None or request.subject or not continuations.domains(request.attribute, request.topic_domain):
            return None
        kind, span = CONTINUE, (0, len(values))
        forms = (pack_record(TOPIC_PROPERTY, continuations.identity, request.attribute, (request.topic_domain,),
                             *request.layout),)
    if kind == INTRODUCE and named is None:
        target = aliases.get(name)
        if (grammar.aliases is not None and grammar.aliases.conflicted(name)) or (target and name in names):
            return None
        if target:
            candidates = {target for fact in runtime.page_in_for_graph_object_keys((target,))
                          if subject_binding(fact).filler.stable_key() == target}
            forms = (pack_record(ALIAS_EDGE, grammar.aliases.identity, name),)
        else:
            candidates = {subject_binding(fact).filler.stable_key() for fact in runtime.page_in_for_values(name)
                          if tuple(map(ord, subject_binding(fact).surface)) == name}
        if len(candidates) != 1:
            return None
        subject, = candidates
        if not grammar.has_title_brackets(values):
            forms += (pack_record(BARE_TOPIC_GRAPH, grammar.bare_identity),)
        if grammar.aliases is not None and grammar.aliases.competes(subject):
            proof = grammar.aliases.subject_proof(name, subject)
            if not proof:
                return None
            forms += (proof,)
    signal = pack_record(TOPIC_SIGNAL, (kind,), grammar.identity, source.stable_key(), subject, span, *forms)
    candidate = pack_record(MEMORY_CANDIDATE_VERSION, (MEMORY_CATEGORY_USER_TOPIC,), signal)
    return HypothesisIntakeDraft(signal, (TOPIC_SIGNAL, kind), candidate, signal, EVIDENCE_UNKNOWN,
                                 reason_key=(TOPIC_SIGNAL, kind), detail=signal)


def _continuation_domains(grammar, form, span):
    """按主题证据的类型恢复当前图授权的域集合。"""
    if form and form[0] == TOPIC_FOLLOWUP and grammar.followups is not None:
        return grammar.followups.domains(form, span, grammar)
    if form and form[0] == TOPIC_REFERENCE and grammar.references is not None:
        model, (domain,), head, tail = unpack_record(form, TOPIC_REFERENCE)
        if (model == grammar.references.identity and span == (0, len(head))
                and grammar.references.licenses(domain, head, tail)):
            return {domain}
    if form and form[0] == TOPIC_PROPERTY and grammar.property_continuations is not None:
        from pure_integer_ai.experiments.trained_property_question_graph import covers_subjectless_request

        model, attribute, (required,), *layout = unpack_record(form, TOPIC_PROPERTY)
        continuations = grammar.property_continuations
        if (model == continuations.identity and span[0] == 0 and 2 <= span[1] <= 256
                and covers_subjectless_request(layout, span[1])):
            return set(continuations.domains(attribute, required))
    return set()


def recover_topic(memory, current, grammar, *, property_graph=None, runtime=None):
    """Follow consecutive admitted user acts back to an explicit, unique introduction."""
    from pure_integer_ai.experiments.trained_dialogue_memory_graph import MemoryActiveStructures
    from pure_integer_ai.experiments.trained_property_question_graph import matching_subjects

    refs = memory.preceding_user_observations(current, history_turns=HISTORY_TURNS)
    if not refs:
        return None
    active = memory.active_structures(candidate_keys=(), observation_refs=refs, context_depth_limit=0)
    if {row.observation_key for row in active.observations} != {ref.stable_key() for ref in refs}:
        return None
    hypotheses = {row.hypothesis_key: row for row in active.hypotheses if row.hypothesis_kind[0] == TOPIC_SIGNAL}
    evidence = {row.evidence_key: row for row in active.evidence if row.hypothesis_key in hypotheses}
    observations, admitted, supports = [], [], []
    premises = []
    typed_requests = []
    domains = None
    for observed in sorted(active.observations, key=lambda row: row.turn_seq, reverse=True):
        candidates = tuple(hypotheses[key] for key in observed.hypothesis_keys if key in hypotheses)
        if len(candidates) != 1 or observed.speaker_kind != 1:
            return None
        item, = candidates
        category, signal = unpack_record(item.candidate_key, MEMORY_CANDIDATE_VERSION)
        (kind,), graph, source, subject, span, *forms = unpack_record(signal, TOPIC_SIGNAL)
        ref = MemoryObjectRef.from_stable_key(observed.observation_key)
        witnesses = tuple(evidence[key] for key in item.evidence_keys if key in evidence)
        if (category != (MEMORY_CATEGORY_USER_TOPIC,) or graph != grammar.identity
                or SourceRef.from_stable_key(source) != observation_reference_source(ref)
                or item.hypothesis_kind != (TOPIC_SIGNAL, kind) or kind not in (INTRODUCE, CONTINUE)
                or bool(subject) != (kind == INTRODUCE) or len(span) != 2 or span[0] >= span[1]
                or len(witnesses) != 1 or witnesses[0].source_ref != observed.source_ref
                or witnesses[0].detail != signal or witnesses[0].stance != EVIDENCE_UNKNOWN):
            return None
        if forms and kind == CONTINUE:
            if len(forms) != 1:
                return None
            form = forms[0]
            if form and form[0] in (TOPIC_ACTION, TYPED_TOPIC):
                if property_graph is None or runtime is None:
                    return None
                record = memory.intake.source_intake.repository.read(observed.source_hash)
                if record.source_key != source or len(record.raw_text) != span[1] or span[0] != 0:
                    return None
                values = tuple(map(ord, record.raw_text))
                if form[0] == TOPIC_ACTION:
                    action = read_topic_action(property_graph, runtime, values)
                    if action is None or action.signal(property_graph.topic_actions.identity) != form:
                        return None
                    allowed = {action.member[0][1]}
                    if action.value:
                        premises.append(action)
                    if action.request is not None and action.request.reference_type:
                        typed_requests.append(action.request)
                else:
                    request = property_graph.match(values, ())
                    if (request is None or not request.reference_type or request.subject
                            or typed_topic_signal(property_graph, request) != form):
                        return None
                    allowed = {request.topic_domain}
                    typed_requests.append(request)
            else:
                allowed = _continuation_domains(grammar, form, span)
            domains = allowed if domains is None else domains.intersection(allowed)
            if not domains:
                return None
        elif kind == INTRODUCE and forms and forms[0][:1] == (NAMED_PROPERTY_TOPIC,):
            if property_graph is None or runtime is None or len(forms) != 1:
                return None
            record = memory.intake.source_intake.repository.read(observed.source_hash)
            values = tuple(map(ord, record.raw_text))
            if record.source_key != source or named_property_topic(
                    property_graph, runtime, values, matching_subjects(runtime, values)) != (subject, span, forms[0]):
                return None
        elif kind == INTRODUCE:
            if any(not member for member in forms):
                return None
            aliases = grammar.aliases
            proof = forms.pop() if forms and forms[-1][0] == SUBJECT_USE else ()
            surface = ()
            if forms and forms[0][0] == ALIAS_EDGE:
                model, surface = unpack_record(forms.pop(0), ALIAS_EDGE)
                if (aliases is None or model != aliases.identity
                        or aliases.target(surface) != subject or span[1] - span[0] != len(surface)):
                    return None
            if proof:
                if (aliases is None or not aliases.licenses_subject_proof(proof, subject, width=span[1] - span[0])
                        or (surface and proof != aliases.subject_proof(surface, subject))):
                    return None
            elif not surface and aliases is not None and aliases.competes(subject):
                return None
            if forms and (not grammar.bare_identity or forms != [
                    pack_record(BARE_TOPIC_GRAPH, grammar.bare_identity)]):
                return None
        if (kind == CONTINUE and property_graph is not None and property_graph.reference_heads is not None
                and (not forms or forms[0][:1] not in ((TOPIC_ACTION,), (TYPED_TOPIC,)))):
            record = memory.intake.source_intake.repository.read(observed.source_hash)
            if record.source_key != source:
                return None
            request = property_graph.match(tuple(map(ord, record.raw_text)), ())
            if request is not None and request.reference_type:
                typed_requests.append(request)
        observations.append(replace(observed, hypothesis_keys=(item.hypothesis_key,)))
        admitted.append(item)
        supports.extend(witnesses)
        if kind == INTRODUCE:
            if domains is not None and not any(topic_in_domain(subject, domain) for domain in domains):
                return None
            if any(not property_graph.subject_types.proof(
                    subject, request.topic_domain, request.reference_type, request.attribute)
                    for request in typed_requests):
                return None
            if any(bound_statement_fact(runtime, subject, action.statement_member(), action.value) is None
                   for action in reversed(premises)):
                return None
            return subject, MemoryActiveStructures(tuple(reversed(observations)),
                tuple(sorted(admitted, key=lambda row: row.hypothesis_key)),
                tuple(sorted(supports, key=lambda row: row.evidence_key)))
    return None
