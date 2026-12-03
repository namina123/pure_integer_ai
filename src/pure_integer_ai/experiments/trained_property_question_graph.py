"""Read trained property questions and select their precise Core relation."""

from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import sqlite3

from pure_integer_ai.cognition.understanding.query_input_structure import (
    PROJECTION_FILLER,
    SPAN_TRAINED,
    STRUCTURE_CLOSED,
    InputRelationCandidate,
    InputSemanticCandidate,
    InputSpan,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.kdconv_structure_bridge import NAMESPACE, ROLE_SUBJECT
from pure_integer_ai.experiments.trained_property_aliases import ALIAS_EDGE
from pure_integer_ai.experiments.trained_property_construction import (
    ATTRIBUTE, LITERAL, SUBJECT, TYPED_HEAD, TrainedPropertyConstructions, read_property_constructions,
)
from pure_integer_ai.experiments.trained_property_context import (
    read_property_leads, read_property_topic_continuations, topic_in_domain,
)
from pure_integer_ai.experiments.trained_property_named_topics import (
    TrainedNamedPropertyTopics, read_named_property_topics,
)
from pure_integer_ai.experiments.trained_property_repair import PropertyRepairGrammar, read_property_repair
from pure_integer_ai.experiments.trained_property_statement import TrainedPropertyStatements, read_property_statements
from pure_integer_ai.experiments.trained_property_topic import INTRODUCE, TrainedTopicGrammar, read_topic_grammar
from pure_integer_ai.experiments.trained_property_types import (
    TrainedReferenceHeads, TrainedSubjectTypes, read_reference_heads, read_subject_types,
)
from pure_integer_ai.experiments.trained_topic_actions import (
    TrainedTopicActions, read_topic_actions, read_topic_statement_extension,
)
from pure_integer_ai.experiments.trained_topic_followups import read_topic_followups
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


FRAME, PROGRAM, JOIN = 93280, 93281, 93286


def graph_digest(provenance, rules):
    return sha256(encode_integer_tuple(pack_record(PROGRAM, provenance, *rules))).digest()


def property_join_digest(provenance, marks):
    """记录允许的有序分句连接及其独立课程身份。"""
    return sha256(encode_integer_tuple(pack_record(JOIN, provenance, *marks))).digest()


@dataclass(frozen=True, slots=True)
class PropertyQuestion:
    subject: tuple[int, ...]
    attribute: tuple[int, ...]
    layout: tuple[tuple[int, int, int], ...]
    subject_key: tuple[int, ...] = ()
    alias_graph: tuple[int, ...] = ()
    topic_domain: int = 0
    construction_key: tuple[int, ...] = ()
    reference_type: int = 0


def _read_frame(key):
    """恢复包含规范属性及可选表面词形的有序问式。"""
    attribute, *parts = unpack_record(key, FRAME)
    slots = tuple(part[0] for part in parts if part and part[0] in (SUBJECT, ATTRIBUTE))
    if (not attribute or slots not in ((ATTRIBUTE,), (SUBJECT, ATTRIBUTE), (ATTRIBUTE, SUBJECT))
            or not any(len(part) > 1 for part in parts) or len(parts) > 7
            or any(not part or part[0] not in (LITERAL, SUBJECT, ATTRIBUTE)
                   or (part[0] == LITERAL and len(part) == 1)
                   or (part[0] == SUBJECT and len(part) != 1) for part in parts)
            or any(unit > 0x10FFFF or 0xD800 <= unit <= 0xDFFF
                   for unit in (*attribute, *(unit for part in parts for unit in part[1:])))):
        raise ValueError("invalid trained property question")
    return attribute, tuple(parts)


@dataclass(frozen=True, slots=True)
class TrainedPropertyQuestionGraph:
    frames: tuple
    topic_grammar: TrainedTopicGrammar | None = None
    request_joins: tuple[tuple[int, ...], ...] = ()
    repair: PropertyRepairGrammar | None = None
    request_leads: tuple[tuple[int, ...], ...] = ()
    constructions: TrainedPropertyConstructions | None = None
    statements: TrainedPropertyStatements | None = None
    topic_actions: TrainedTopicActions | None = None
    subject_types: TrainedSubjectTypes | None = None
    typed_constructions: TrainedPropertyConstructions | None = None
    role_compositions: TrainedPropertyConstructions | None = None
    reference_heads: TrainedReferenceHeads | None = None
    named_topics: TrainedNamedPropertyTopics | None = None

    @property
    def aliases(self):
        """取当前主题图挂载的主体别名和竞争关系。"""
        return self.topic_grammar.aliases if self.topic_grammar is not None else None

    def match(self, values, subjects):
        """匹配完整有序跨度，区分可观察词形与实际属性身份。"""
        grammar = self.topic_grammar
        joins = grammar is not None and self.request_joins and len(values) <= 256
        readers = [(None, None)]
        if self.constructions is not None:
            readers.append((self.constructions, None))
        if self.role_compositions is not None:
            readers.insert(0, (self.role_compositions, True))
            readers.append((self.role_compositions, False))
        if self.typed_constructions is not None:
            readers.insert(0, (self.typed_constructions, None))
        for constructions, typed in readers:
            matches = self._in_scope(values, subjects, constructions, typed=typed)
            if joins:
                matches.update(self._match_joined_request(values, subjects, grammar, constructions, typed=typed))
            if matches:
                break
        if self.aliases is not None and any(self.aliases.conflicted(item.subject) for item in matches):
            return None
        references = grammar.references if grammar is not None else None
        if matches and references is not None:
            offsets = {0, *(len(lead) for lead in self.request_leads if values[:len(lead)] == lead)}
            domains = {reference[0] for start in offsets if (reference := references.match(values[start:]))}
            if len(domains) > 1:
                return None
            if domains:
                domain, = domains
                matches = {replace(request, topic_domain=domain) if not request.subject else request
                           for request in matches if request.subject or request.topic_domain in (0, domain)}
        if len(matches) == 1:
            return next(iter(matches))
        scopes = {(match.subject, match.subject_key, match.alias_graph, match.attribute, match.topic_domain,
                   match.reference_type, tuple((kind, start, start if kind == ATTRIBUTE else end)
                         for kind, start, end in match.layout if kind in (SUBJECT, ATTRIBUTE, TYPED_HEAD)))
                  for match in matches}
        if len(scopes) == 1:
            # 规范属性和其扩展词形可共用起点。保留有序跨度最大的属性读法。
            return min(matches, key=lambda match: (
                -sum(end - start for kind, start, end in match.layout if kind == ATTRIBUTE),
                match.layout, match.construction_key))
        return None

    def _subject_choices(self, values, subjects):
        """保留显式实体和别名两种来源，交给同一候选裁决。"""
        aliases = self.aliases
        if aliases is None:
            return tuple((subject, (), ()) for subject in subjects)
        surfaces = set(subjects).union(aliases.conflicting_mentions(values))
        return (tuple((surface, (), ()) for surface in sorted(surfaces))
                + tuple((surface, target, aliases.identity) for surface, target in aliases.matching(values)))

    def _in_scope(self, values, subjects, constructions=None, *, typed=None):
        """读取当前句及带已许可承接的单一局部问句。"""
        matches = set()
        blocked = self.topic_grammar.blocked if self.topic_grammar is not None else ()
        offsets = {0}
        if len(values) <= 256:
            offsets.update(len(lead) for lead in self.request_leads if values[:len(lead)] == lead)
        for offset in sorted(offsets):
            body = values[offset:]
            if constructions is not None:
                local = (PropertyQuestion(*match) for match in constructions.matches(
                    body, self._subject_choices(body, subjects), blocked, typed=typed))
            else:
                local = self._match_frames(body, subjects)
            local = self._bind_reference_heads(body, local)
            matches.update(self._offset(local, offset) if offset else local)
        return matches

    def _bind_reference_heads(self, values, requests):
        """以同段有序头部约束完整旧问式，冲突读法保持未决。"""
        if self.reference_heads is None:
            return requests
        return (bound for request in requests if (bound := self.reference_heads.constrain(values, request)) is not None)

    @staticmethod
    def _offset(requests, offset):
        """保留独立承接和其后问句在原输入中的全部跨度。"""
        return (replace(request, layout=((LITERAL, 0, offset), *((kind, offset + left, offset + right)
                         for kind, left, right in request.layout))) for request in requests)

    def _match_frames(self, values, subjects):
        """返回对整段输入具有完整覆盖的属性框架。"""
        matches = set()
        choices_with_subject = self._subject_choices(values, subjects)
        seen_units = set(values)
        for attribute, parts in self.frames:
            attribute_part, = (part for part in parts if part[0] == ATTRIBUTE)
            surface_attribute = attribute_part[1:] or attribute
            if surface_attribute[0] not in seen_units:
                continue
            choices = choices_with_subject if (SUBJECT,) in parts else (((), (), ()),)
            for subject, target, graph in choices:
                cursor = 0
                layout = []
                for kind, *literal in parts:
                    units = (subject if kind == SUBJECT else surface_attribute if kind == ATTRIBUTE else tuple(literal))
                    end = cursor + len(units)
                    if values[cursor:end] != units:
                        break
                    layout.append((kind, cursor, end))
                    cursor = end
                else:
                    if cursor == len(values):
                        matches.add(PropertyQuestion(subject, attribute, tuple(layout), target, graph))
        return matches

    def _match_joined_request(self, values, subjects, grammar, constructions=None, *, typed=None):
        """从前段引入主体，以后段限定属性和指称域。"""
        matches = set()
        boundaries = {start + len(mark) for mark in self.request_joins
                      for start in range(len(values) - len(mark))
                      if values[start:start + len(mark)] == mark}
        for split in sorted(boundaries):
            first, last = values[:split], values[split:]
            leading_subjects = {name for name in subjects if any(
                first[start:start + len(name)] == name for start in range(len(first) - len(name) + 1))}
            explicit_aliases = grammar.introduction_aliases(first)
            act = grammar.read(first, tuple(sorted(leading_subjects | explicit_aliases.keys())))
            if not act or act[0] != INTRODUCE:
                continue
            _, subject, (start, end) = act
            alias = explicit_aliases.get(subject, ())
            if alias and subject in leading_subjects:
                continue
            rest_subjects = tuple(name for name in subjects if any(
                last[pos:pos + len(name)] == name for pos in range(len(last) - len(name) + 1)))
            references = grammar.references
            reference = references.match(last) if references is not None else None
            local = (self._in_scope(last, rest_subjects, constructions, typed=typed) if constructions is not None else
                     self._bind_reference_heads(last, self._match_frames(last, rest_subjects)))
            for request in local:
                if request.subject:
                    continue
                joined = ((LITERAL, 0, start), (SUBJECT, start, end), (LITERAL, end, split),
                          *((kind, split + left, split + right) for kind, left, right in request.layout))
                identity = grammar.aliases.identity if alias else ()
                domain = reference[0] if reference is not None else request.topic_domain
                if request.topic_domain in (0, domain):
                    matches.add(replace(request, subject=subject, layout=joined, subject_key=alias,
                                        alias_graph=identity, topic_domain=domain))
        return matches


def read_property_question_graph(path):
    """回读属性框架、主题规则和可选的有序分句课程。"""
    path = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        provenance, digest = db.execute("SELECT provenance,digest FROM owner").fetchone()
        keys = tuple(sorted(decode_integer_tuple(key) for key, in db.execute("SELECT key FROM frame")))
        topic_grammar = read_topic_grammar(db)
        joins = _read_property_joins(db, topic_grammar)
        leads = read_property_leads(db, tuple(digest))
        constructions = read_property_constructions(db, tuple(digest))
        repair_parent = (*digest, *constructions.identity) if constructions is not None else digest
        repair = read_property_repair(db, repair_parent)
        continuations = read_property_topic_continuations(db, tuple(repair_parent))
        statement_parent = (*repair_parent, *topic_grammar.identity) if topic_grammar is not None else ()
        statements = read_property_statements(db, statement_parent)
        followups = read_topic_followups(db, statement_parent, topic_grammar)
        if followups is not None:
            topic_grammar = replace(topic_grammar, followups=followups)
        action_parent = (*statement_parent, *statements.identity, *followups.identity) if statements and followups else ()
        actions = read_topic_actions(db, action_parent, topic_grammar)
        type_parent = (*action_parent, *actions.identity) if actions is not None else ()
        subject_types = read_subject_types(db, type_parent)
        typed_constructions = read_property_constructions(
            db, (*type_parent, *subject_types.identity) if subject_types is not None else (), typed=True)
        composition_parent = (*type_parent, *subject_types.identity, *typed_constructions.identity
                              ) if typed_constructions is not None else ()
        role_compositions = read_property_constructions(db, composition_parent, composed=True)
        turn_parent = (*composition_parent, *role_compositions.identity) if role_compositions is not None else ()
        heads = read_reference_heads(db, turn_parent)
        named_topics = read_named_property_topics(db, (*turn_parent, *heads.identity) if heads is not None else ())
        actions = read_topic_statement_extension(db, turn_parent, actions, topic_grammar)
        if continuations is not None:
            if topic_grammar is None:
                raise ValueError("属性追问语境缺少父主题图")
            topic_grammar = replace(topic_grammar, property_continuations=continuations)
    identity = decode_integer_tuple(provenance)
    if not identity or not keys or digest != graph_digest(identity, keys):
        raise ValueError("trained property question graph identity differs")
    return TrainedPropertyQuestionGraph(
        tuple(_read_frame(key) for key in keys), topic_grammar, joins, repair, leads, constructions, statements,
        actions, subject_types, typed_constructions, role_compositions, heads, named_topics)


def _read_property_joins(db, grammar):
    """只采用写入模型且可闭合为完整问句边界的分句成员。"""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='property_join_owner'").fetchone() is None:
        return ()
    provenance, digest = db.execute("SELECT provenance,digest FROM property_join_owner").fetchone()
    source = decode_integer_tuple(provenance)
    marks = tuple(sorted(decode_integer_tuple(key) for key, in db.execute("SELECT key FROM property_join")))
    if (not source or not marks or digest != property_join_digest(source, marks) or grammar is None
            or not grammar.request_heads or not set(marks).issubset(grammar.stops)):
        raise ValueError("主题到请求的分句边界与独立课程身份不符")
    return marks


def matching_subjects(runtime, values):
    subjects = {name for i, value in enumerate(values)
                for name in runtime._subject_postings.get(value, ())
                if len(name) >= 2 and values[i:i + len(name)] == name}
    return tuple(sorted(subjects))


def has_property_subject_mention(graph, runtime, values):
    """避免把已知实体或别名错误地交给省略主体的恢复路径。"""
    aliases = graph.aliases
    return bool(matching_subjects(runtime, values) or (aliases is not None and (
        aliases.matching(values) or aliases.conflicting_mentions(values))))


def without_property_facts(structure, fact_keys):
    """Remove unlicensed property candidates from a warm projector."""
    if not fact_keys:
        return structure
    relations = tuple(row for row in structure.relation_candidates if row.proposition_key not in fact_keys)
    keep = {row.stable_key() for row in relations}
    return replace(structure,
        relation_candidates=relations,
        semantic_candidates=tuple(row for row in structure.semantic_candidates if row.proposition_key not in fact_keys),
        open_relations=tuple(row for row in structure.open_relations if row.frame.proposition not in fact_keys),
        discourse_compositions=tuple(row for row in structure.discourse_compositions
                                     if all(key in keep for group in row.operand_relation_keys for key in group)),
        discourse_gaps=tuple(row for row in structure.discourse_gaps
                             if all(key in keep for key in (*row.left_relation_keys, *row.right_relation_keys))))


def subject_binding(fact):
    return next(binding for binding in fact.bindings if binding.role.components[-2:] == (NAMESPACE, ROLE_SUBJECT))


def covers_subjectless_request(layout, width):
    """核对无主体问式从首字到末字的有序属性和连接跨度。"""
    return (bool(layout)
            and all(len(row) == 3 and row[0] in (ATTRIBUTE, LITERAL, TYPED_HEAD) and row[1] < row[2] for row in layout)
            and layout[0][1] == 0 and layout[-1][2] == width
            and all(left[2] == right[1] for left, right in zip(layout, layout[1:]))
            and sum(row[0] == ATTRIBUTE for row in layout) == 1
            and sum(row[0] == TYPED_HEAD for row in layout) <= 1)


def select_property_fact(runtime, request, topic=(), *, subject_types=None):
    """为属性查询保留旧的单命题接口，由同一裁决核对类型。"""
    selected = resolve_property_fact(runtime, request, topic, subject_types=subject_types)
    return selected[0] if selected is not None else None


def bind_property_subject(runtime, request, topic=()):
    """获取独立主体及其图邻接关系，属性值不参与消歧。"""
    if topic and request.subject_key and topic != request.subject_key:
        return None
    topic = topic or request.subject_key
    if topic:
        if request.topic_domain and not topic_in_domain(topic, request.topic_domain):
            return None
        available = runtime.page_in_for_graph_object_keys((topic,))
    elif request.subject:
        available = tuple(fact for fact in runtime.page_in_for_values(request.subject)
                          if tuple(map(ord, subject_binding(fact).surface)) == request.subject)
        subjects = {subject_binding(fact).filler.stable_key() for fact in available}
        if len(subjects) != 1:
            return None
        topic, = subjects
        if request.topic_domain and not topic_in_domain(topic, request.topic_domain):
            return None
    else:
        return None
    return topic, available


def resolve_property_fact(runtime, request, topic=(), *, subject_types=None):
    """先确定唯一主体，核对类型约束，再选取唯一 Core 属性。"""
    bound = bind_property_subject(runtime, request, topic)
    if bound is None:
        return None
    topic, available = bound
    proof = ()
    if request.reference_type:
        if subject_types is None:
            return None
        proof = subject_types.proof(topic, request.topic_domain, request.reference_type, request.attribute)
        if not proof:
            return None
    matching = []
    for fact in available:
        if tuple(map(ord, fact.cue)) != request.attribute:
            continue
        binding = subject_binding(fact)
        if binding.filler.stable_key() != topic:
            continue
        matching.append(fact)
    if len(matching) == 1:
        return matching[0], proof
    return None


def property_input_view(structure, projector, fact, request, *, subject_proof=(), statement_proof=(), type_proof=()):
    """Bind the fact and preserve the trained syntax's entire scope."""
    key = fact.proposition.stable_key()
    projected = projector.project(structure.token_values)
    relation = next(item for item in projector.structures if item.proposition_key == key)
    spans = tuple(InputSpan(projected.source_ref, start, end, SPAN_TRAINED,
                            projected.token_values[start:end]) for _, start, end in request.layout)
    span_layout = request.layout
    candidates = tuple(row for row in projected.semantic_candidates
                       if row.proposition_key == key and not row.concept_route_key)
    if request.subject_key:
        member, = (row for row in relation.members if row.candidate_key == request.subject_key
                   and row.projection_kind == PROJECTION_FILLER
                   and row.role_key == subject_binding(fact).role.stable_key())
        span, = (span for (kind, _, _), span in zip(request.layout, spans) if kind == SUBJECT)
        candidates += (InputSemanticCandidate(member.candidate_key, member.object_kind, member.projection_kind,
                       span.ref_key, member.proposition_key, member.predicate_key, member.role_key,
                       member.source_ref, member.member_ordinal),)
        span_layout += (pack_record(ALIAS_EDGE, request.alias_graph, request.subject, request.subject_key),)
    if request.construction_key:
        span_layout += (request.construction_key,)
    if subject_proof:
        span_layout += (subject_proof,)
    if statement_proof:
        span_layout += (statement_proof,)
    if type_proof:
        span_layout += (type_proof,)
    carrier = pack_record(FRAME, (NAMESPACE, 1 if request.subject else 3), request.attribute, *span_layout)
    selected = InputRelationCandidate(key, fact.predicate.stable_key(),
        relation.relation_structure_key(), carrier,
        relation.source_ref, tuple(sorted({span.ref_key for span in spans})), 2, 2, 1, 1, 0, STRUCTURE_CLOSED, 0)
    return replace(projected, relation_candidates=(selected,),
        spans=tuple(sorted(set((*projected.spans, *spans)), key=InputSpan.stable_key)),
        semantic_candidates=tuple(sorted(set(candidates), key=InputSemanticCandidate.stable_key)),
        carrier_candidates=(), open_relations=(), concept_routes=(), concept_links=(),
        discourse_compositions=(), discourse_gaps=())
