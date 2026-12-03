from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import json
from functools import partial
import sqlite3

import pytest

from pure_integer_ai.cognition.shared.identity import (
    GLOBAL_OWNER_SCOPE,
    SourceRef,
    VersionBundle,
    concept_identity,
)
from pure_integer_ai.cognition.shared.memory_event import MemoryObjectRef
from pure_integer_ai.cognition.shared.query_state import ROOT_EMPTY, ROOT_EXPANDED, QueryRoot, QueryState
from pure_integer_ai.cognition.shared.response_plan import (
    ResponsePlan, ResponseRealization, ResponseSlot, response_act_identity,
)
from pure_integer_ai.cognition.shared.semantic_object import entity_identity, role_identity
from pure_integer_ai.cognition.understanding.query_input_structure import (
    PROJECTION_FILLER,
    TrainedInputStructureProjector,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record
from pure_integer_ai.cognition.understanding.query_relation_coverage import has_uncovered_closed_relation_modifier
from pure_integer_ai.cognition.understanding.query_structure_adapter import RelationSurfaceStructureAdapter
from pure_integer_ai.experiments.kdconv_structure_bridge import (
    NAMESPACE,
    SOURCE_KIND,
    KdConvStructure,
    KdConvStructureRuntime,
    _positive,
)
from pure_integer_ai.experiments.train_context import make_train_context
from pure_integer_ai.experiments.trained_dialogue_memory_graph import TrainedDialogueMemoryGraph
from pure_integer_ai.experiments.trained_property_aliases import TrainedPropertyAliases
from pure_integer_ai.experiments.trained_property_context import (
    TrainedPropertyTopicContinuations, TrainedTopicReferences, context_graph_digest,
)
from pure_integer_ai.experiments.trained_property_construction import (
    CONNECTOR, CONSTRUCTION, CONSTRUCTION_GRAPH, ENDING, INTERROGATIVE, PROPERTY_WORD, TYPED_HEAD,
    VALUE_REQUEST, WORD,
    PropertyConstruction, TrainedPropertyConstructions, read_property_constructions,
)
from pure_integer_ai.experiments.trained_property_question_graph import (
    ATTRIBUTE,
    LITERAL,
    SUBJECT,
    PropertyQuestion,
    TrainedPropertyQuestionGraph,
    matching_subjects,
    property_input_view,
    resolve_property_fact,
    select_property_fact,
)
from pure_integer_ai.experiments.trained_property_repair import (
    PropertyRepairGrammar,
    evidence_keys,
    missing_subject_hypothesis,
    pending_property,
    recover_delivered_property,
    repaired_property,
)
from pure_integer_ai.experiments.trained_property_statement import (
    TrainedPropertyStatements,
    check_statement_fact,
    property_context_hypothesis,
    read_statement_question,
    statement_dependencies,
)
from pure_integer_ai.experiments.trained_property_named_topics import TrainedNamedPropertyTopics
from pure_integer_ai.experiments.trained_property_topic import (
    INTRODUCE,
    TrainedTopicGrammar,
    recover_topic,
    topic_hypothesis,
)
from pure_integer_ai.experiments.trained_property_types import (
    SUBJECT_TYPE, TYPE_PROOF, TrainedReferenceHeads, TrainedSubjectTypes, read_subject_types,
)
from pure_integer_ai.experiments.trained_response_delivery import (
    GenericResponseGeneration, record_generic_response_delivery,
)
from pure_integer_ai.experiments.trained_topic_actions import POLAR, STATEMENT, TrainedTopicActions
from pure_integer_ai.experiments.trained_topic_followups import TrainedTopicFollowups
from pure_integer_ai.storage.integer_codec import encode_integer_tuple
from pure_integer_ai.storage.backend import SQLiteBackend


def _codes(value: str) -> tuple[int, ...]:
    return tuple(map(ord, value))


def test_lazy_runtime_pages_in_complete_graph_object_identities(tmp_path) -> None:
    subject = _codes("同一主题")
    first_value = _codes("第一个值")
    rows = (
        KdConvStructure(1, subject, _codes("属性甲"), first_value, 2),
        KdConvStructure(1, subject, _codes("属性乙"), _codes("第二个值"), 1),
    )
    course = tmp_path / "kdconv.int.jsonl"
    course.write_text("".join(
        json.dumps(
            item.to_dict(), ensure_ascii=True, sort_keys=True,
            separators=(",", ":")) + "\n"
        for item in rows
    ), encoding="ascii")

    backend = SQLiteBackend(":memory:")
    try:
        context = make_train_context(backend)
        KdConvStructureRuntime(context, course)
        runtime = KdConvStructureRuntime(context, None, materialize=False)

        entity = entity_identity(
            SourceRef(
                SOURCE_KIND, 1, 1,
                GLOBAL_OWNER_SCOPE, VersionBundle()),
            (1, _positive(subject)),
        )
        concept = concept_identity((
            NAMESPACE, 2, 1, _positive(first_value)))

        assert runtime.facts == ()
        entity_facts = runtime.page_in_for_graph_object_keys(
            (entity.stable_key(),))
        assert len(entity_facts) == 2
        assert all(any(
            binding.filler == entity for binding in fact.bindings)
                   for fact in entity_facts)

        concept_facts = runtime.page_in_for_graph_object_keys(
            (concept.stable_key(),))
        assert len(concept_facts) == 1
        assert any(
            binding.filler == concept
            for binding in concept_facts[0].bindings)
    finally:
        backend.close()


def test_property_question_keeps_complete_scope_and_rejects_competing_values() -> None:
    subject = _codes("同一主题")
    known, ambiguous = _codes("属性甲"), _codes("属性乙")
    rows = (
        KdConvStructure(1, subject, known, _codes("确定值"), 3),
        KdConvStructure(1, subject, ambiguous, _codes("备选甲"), 3),
        KdConvStructure(1, subject, ambiguous, _codes("备选乙"), 1),
    )
    parts = ((LITERAL, *_codes("请问，")), (SUBJECT,), (LITERAL, ord("的")),
             (ATTRIBUTE,), (LITERAL, *_codes("是什么？")))
    graph = TrainedPropertyQuestionGraph(((known, parts), (ambiguous, parts)))
    backend = SQLiteBackend(":memory:")
    try:
        context = make_train_context(backend)
        KdConvStructureRuntime(context, course_rows=rows)
        runtime = KdConvStructureRuntime(context, materialize=False)
        values = _codes("请问，同一主题的属性甲是什么？")
        request = graph.match(values, matching_subjects(runtime, values))
        assert request is not None
        fact = select_property_fact(runtime, request)
        assert fact is not None
        projector = TrainedInputStructureProjector(RelationSurfaceStructureAdapter.from_facts((fact,)))
        view = property_input_view(projector.project(values), projector, fact, request)
        assert view.relation_candidates[0].proposition_key == fact.proposition.stable_key()
        assert not has_uncovered_closed_relation_modifier(view)
        assert graph.match((*values, *_codes("别执行。")), (subject,)) is None
        competing = graph.match(_codes("请问，同一主题的属性乙是什么？"), (subject,))
        assert competing is not None
        assert select_property_fact(runtime, competing) is None
    finally:
        backend.close()


def test_user_topic_restores_in_order_and_stops_at_graph_only_input(tmp_path) -> None:
    name = _codes("同一主题")
    grammar = TrainedTopicGrammar(
        (1,) * 32, ((_codes("《"), _codes("》")),), (_codes("谈谈"),), (_codes("好吗？"),),
        (_codes("这"),), (_codes("哪年"),), (_codes("？"),), (_codes("如果"),),
        ((_codes("了解"), _codes("吗？")),), (_codes("，"),))
    assert grammar.read(_codes("好，了解《同一主题》吗？"), (name,))[0] == INTRODUCE
    assert grammar.read(_codes("如果了解《同一主题》吗？"), (name,)) is None
    backend = SQLiteBackend(":memory:")
    try:
        ctx = make_train_context(backend)
        KdConvStructureRuntime(ctx, course_rows=(KdConvStructure(1, name, _codes("属性"), _codes("取值"), 1),))
        runtime = KdConvStructureRuntime(ctx, materialize=False)
        path = tmp_path / "user-topic.sqlite3"
        projector = TrainedInputStructureProjector(())
        with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
            memory.user_topic_hypothesis = partial(topic_hypothesis, grammar, runtime)
            memory.append("了解《同一主题》吗？", speaker_kind=1)
            memory.append("它的资料还不足。", speaker_kind=2)
            memory.append("这是哪年发布的？", speaker_kind=1)
        with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
            memory.user_topic_hypothesis = partial(topic_hypothesis, grammar, runtime)
            request = memory.append("属性是什么？", speaker_kind=1)
            current = memory.intake.result_for_source(request.source).observation_ref
            topic, evidence = recover_topic(memory, current, grammar)
            assert [row.turn_seq for row in evidence.observations] == [1, 3]
            assert len(evidence.hypotheses) == len(evidence.evidence) == 2
            memory.append("谈谈《同一主题》好吗？", speaker_kind=1)
            memory.append_graph_input((topic,), speaker_kind=1)
            request = memory.append("属性是什么呢？", speaker_kind=1)
            current = memory.intake.result_for_source(request.source).observation_ref
            assert recover_topic(memory, current, grammar) is None
    finally:
        backend.close()


def test_property_topic_scope_requires_complete_ordered_introduction() -> None:
    grammar = TrainedTopicGrammar(
        (1,) * 32, ((_codes("《"), _codes("》")),), (_codes("谈谈"),), (_codes("好吗？"),),
        (_codes("这"),), (_codes("哪年"),), (_codes("？"),), (_codes("如果"),),
        ((_codes("了解"), _codes("吗？")),), (_codes("，"),))
    scoped = replace(grammar, request_heads=(_codes("我想"),), neutral_clauses=(_codes("好"), _codes("你好")))
    subject = (_codes("同一主题"),)
    for text in ("我想谈谈《同一主题》好吗？", "你好，好，我想了解《同一主题》吗？"):
        assert scoped.read(_codes(text), subject)[0] == INTRODUCE
    for text in ("他说想谈谈《同一主题》好吗？", "她问过我，了解《同一主题》吗？",
                 "我想，好，了解《同一主题》吗？", "好，我想，了解《同一主题》吗？"):
        assert scoped.read(_codes(text), subject) is None


def test_property_alias_uses_original_span_and_revalidates_after_reopen(tmp_path) -> None:
    """相同别名关系可填入显式主体槽或承接前文，更新关系后须重验。"""
    short, subject, attribute = map(_codes, ("同一主题", "同一主题（有类型全名）", "属性"))
    source = SourceRef(SOURCE_KIND, 1, 1, GLOBAL_OWNER_SCOPE, VersionBundle())
    entity = entity_identity(source, (1, _positive(subject))).stable_key()
    aliases = TrainedPropertyAliases((2,) * 32, ((short, entity),))
    grammar = TrainedTopicGrammar(
        (1,) * 32, ((_codes("《"), _codes("》")),), (_codes("谈谈"),), (_codes("好吗？"),),
        (_codes("这"),), (_codes("哪年"),), (_codes("？"),), (_codes("如果"),), aliases=aliases)
    graph = TrainedPropertyQuestionGraph(((attribute, (
        (SUBJECT,), (LITERAL, ord("的")), (ATTRIBUTE,), (LITERAL, *_codes("是什么？")))),), grammar)
    backend = SQLiteBackend(":memory:")
    try:
        context = make_train_context(backend)
        KdConvStructureRuntime(context, course_rows=(KdConvStructure(1, subject, attribute, _codes("取值"), 1),))
        runtime = KdConvStructureRuntime(context, materialize=False)
        values = _codes("同一主题的属性是什么？")
        request = graph.match(values, ())
        assert (request.subject, request.subject_key) == (short, entity)
        assert graph.match(values, (short,)) is None
        fact = select_property_fact(runtime, request)
        projector = TrainedInputStructureProjector(RelationSurfaceStructureAdapter.from_facts((fact,)))
        view = property_input_view(projector.project(values), projector, fact, request)
        filler, = (candidate for candidate in view.semantic_candidates if candidate.projection_kind == PROJECTION_FILLER)
        span, = (item for item in view.spans if item.ref_key == filler.span_ref)
        assert (span.start, span.end, span.values, filler.candidate_key) == (0, len(short), short, entity)
        assert not has_uncovered_closed_relation_modifier(view)

        path = tmp_path / "alias-companion.sqlite3"
        memory_projector = TrainedInputStructureProjector(())
        with TrainedDialogueMemoryGraph(path, input_projector=memory_projector) as memory:
            memory.user_topic_hypothesis = partial(topic_hypothesis, grammar, runtime)
            memory.append("谈谈《同一主题》好吗？", speaker_kind=1)
        with TrainedDialogueMemoryGraph(path, input_projector=memory_projector) as memory:
            current = memory.append("属性是什么？", speaker_kind=1)
            current_ref = memory.intake.result_for_source(current.source).observation_ref
            bound, uses = recover_topic(memory, current_ref, grammar)
            assert bound == entity
            assert [item.turn_seq for item in uses.observations] == [1]
            assert recover_topic(memory, current_ref, replace(grammar, aliases=None)) is None
    finally:
        backend.close()


def test_property_forms_agree_on_scope_for_overlapping_attribute_words() -> None:
    """同一主体和属性的嵌套词形可合并，两个谓词竞争仍未闭合。"""
    attribute, alternate = _codes("属性"), _codes("不同属性")
    subject = _codes("同一主题")
    lexical = ((SUBJECT,), (ATTRIBUTE, *_codes("属性是什么")), (LITERAL, ord("？")))
    canonical = ((SUBJECT,), (ATTRIBUTE,), (LITERAL, *_codes("是什么？")))
    goal = _codes("同一主题属性是什么？")
    graph = TrainedPropertyQuestionGraph(((attribute, lexical), (attribute, canonical)))
    match = graph.match(goal, (subject,))
    assert match.attribute == attribute
    assert match.layout[1] == (ATTRIBUTE, len(subject), len(goal) - 1)
    competing = replace(graph, frames=(*graph.frames, (alternate, lexical)))
    assert competing.match(goal, (subject,)) is None


def test_property_request_can_bind_preceding_explicit_title_in_same_turn() -> None:
    """连接许可保留顺序和角色范围，转述或反序无法绑定。"""
    subject = _codes("同一主题")
    property_role = _codes("属性")
    grammar = TrainedTopicGrammar(
        (1,) * 32, ((_codes("《"), _codes("》")),), (_codes("谈谈"),), (_codes("好吗？"),),
        (_codes("这"),), (_codes("哪年"),), (_codes("？"),), (_codes("如果"),),
        clause_boundaries=(_codes("，"),), request_heads=(_codes("我想"),), neutral_clauses=(_codes("好"),))
    frame = ((ATTRIBUTE,), (LITERAL, *_codes("是什么？")))
    original = TrainedPropertyQuestionGraph(((property_role, frame),), grammar)
    graph = replace(original, request_joins=(_codes("？"),))
    text = _codes("好，我想谈谈《同一主题》好吗？属性是什么？")
    assert original.match(text, (subject,)) is None
    request = graph.match(text, (subject,))
    assert (request.subject, request.attribute) == (subject, property_role)
    assert tuple(value for _, start, end in request.layout for value in text[start:end]) == text
    for unsafe in ("她说过想谈谈《同一主题》好吗？属性是什么？", "属性是什么？谈谈《同一主题》好吗？"):
        assert graph.match(_codes(unsafe), (subject,)) is None


def test_pending_property_requires_a_real_delivery_after_cold_reopen(tmp_path) -> None:
    """历史问题本身只记录缺槽，续轮须有真实交付采用。"""
    units = _codes("属性")
    grammar = PropertyRepairGrammar((1,) * 32, ((_codes("是"), _codes("。")),))
    graph = TrainedPropertyQuestionGraph(((units, ((ATTRIBUTE,), (LITERAL, *_codes("是什么？")))),), repair=grammar)
    backend = SQLiteBackend(":memory:")
    try:
        context = make_train_context(backend)
        runtime = KdConvStructureRuntime(context, course_rows=(
            KdConvStructure(1, _codes("同一主题"), units, _codes("取值"), 1),))
        database = tmp_path / "property-repair.sqlite3"
        projector = TrainedInputStructureProjector(())
        with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
            memory.user_property_hypothesis = partial(missing_subject_hypothesis, graph, runtime)
            question = memory.append("属性是什么？", speaker_kind=1)
            first = memory.intake.result_for_source(question.source).observation_ref
            assert pending_property(memory, first, grammar)[0] == units
            memory.append("补充对象。", speaker_kind=2)
        with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
            reply = memory.append("是同一主题。", speaker_kind=1)
            last = memory.intake.result_for_source(reply.source).observation_ref
            assert grammar.subject_span(_codes("是同一主题。"), (_codes("同一主题"),))
            assert recover_delivered_property(memory, last, grammar) is None
    finally:
        backend.close()


@pytest.mark.parametrize("mode", ("domain", "typed", "upgraded"))
def test_delivered_property_repair_preserves_original_scope(tmp_path, mode) -> None:
    """重开后沿实际交付取回待补主体的域和类型约束。"""
    typed = mode != "domain"
    attribute, first, second = map(_codes, ("属性", "甲项地点", "乙项作品"))
    later_domain = 3 if typed else 1
    raw = "知道这处地点的属性吗？" if typed else "知道属性吗？"
    question, operator, ending = map(_codes, (raw, "知道", "吗？"))
    words = (((VALUE_REQUEST, 1), (operator,)), ((ENDING, 1), (ending,)))
    head = ()
    if typed:
        words += (((TYPED_HEAD, 1), (_codes("这处地点"),)),)
        head = ((TYPED_HEAD, 1), (LITERAL, ord("的")))
    constructions = TrainedPropertyConstructions(
        (2,), words,
        (PropertyConstruction(attribute, 3, ((VALUE_REQUEST, 1), *head, (ATTRIBUTE, *attribute), (ENDING, 1)), (1,)),))
    grammar = PropertyRepairGrammar((1,) * 32, ((_codes("是"), _codes("。")),))
    graph = TrainedPropertyQuestionGraph((), repair=grammar, constructions=constructions)
    backend = SQLiteBackend(":memory:")
    try:
        runtime = KdConvStructureRuntime(make_train_context(backend), course_rows=(
            KdConvStructure(3, first, attribute, _codes("取值甲"), 1),
            KdConvStructure(later_domain, second, attribute, _codes("取值乙"), 1),
        ))
        if typed:
            source = SourceRef(SOURCE_KIND, 3, 1, GLOBAL_OWNER_SCOPE, VersionBundle())
            predicates = (_codes("类型特征甲"), _codes("类型特征乙"))
            subjects = []
            for kind, name in enumerate((first, second), 1):
                subject = entity_identity(source, (1, _positive(name))).stable_key()
                members = tuple(((3, kind), subject, prop, (ordinal,))
                                for ordinal, prop in enumerate(predicates, 1))
                subjects.append((subject, members))
            graph = replace(graph, constructions=None, typed_constructions=constructions,
                            subject_types=TrainedSubjectTypes((3,) * 32, tuple(sorted(subjects))))
        initial = graph
        if mode == "upgraded":
            prefix, form = _codes("知道"), _codes("这处地点")
            frames = ((attribute, ((LITERAL, *prefix, *form, ord("的")), (ATTRIBUTE,), (LITERAL, *ending))),)
            initial = replace(graph, frames=frames, typed_constructions=None, subject_types=None)
            heads = TrainedReferenceHeads((4,) * 32, (((3, 1), prefix, form),))
            graph = replace(initial, subject_types=graph.subject_types, reference_heads=heads)
        projector = TrainedInputStructureProjector(())
        database = tmp_path / "scoped-property-repair.sqlite3"
        surface = "请补充对象。"
        act, filler = response_act_identity((1,)), concept_identity((1,))
        slot = ResponseSlot(role_identity((1,)), filler, surface, True, 1,
                            allowed_node_kinds=(filler.object_kind,))
        for session, subject in enumerate((first, second), 1):
            with TrainedDialogueMemoryGraph(database, session_id=session, input_projector=projector) as memory:
                memory.user_property_hypothesis = partial(missing_subject_hypothesis, initial, runtime)
                user = memory.append(raw, speaker_kind=1)
                observation = memory.intake.result_for_source(user.source).observation_ref
                prop, dependencies = pending_property(memory, observation, grammar, property_graph=initial)
                assert prop == attribute
                refs = tuple(MemoryObjectRef.from_stable_key(key) for key in sorted(evidence_keys(dependencies)))
                state = QueryState(question, roots=(
                    QueryRoot(1, (1,), ROOT_EMPTY, 1),
                    *(QueryRoot(2, ref.stable_key(), ROOT_EXPANDED, 1) for ref in refs),
                    QueryRoot(3, (3,), ROOT_EMPTY, 1),
                ))
                plan = ResponsePlan(act, (), (slot,), (ResponseRealization(surface, act, 1, 1),),
                                    (), memory_refs=refs)
                record_generic_response_delivery(memory, state, GenericResponseGeneration(
                    plan, observation, (1,), _codes(surface)))
            with TrainedDialogueMemoryGraph(database, session_id=session, input_projector=projector) as memory:
                values = (*_codes("是"), *subject, *_codes("。"))
                appended = memory.append("".join(map(chr, values)), speaker_kind=1)
                current = memory.intake.result_for_source(appended.source).observation_ref
                request, recovered = repaired_property(graph, runtime, memory, current, projector.project(values))
                assert (request.attribute, request.topic_domain, request.reference_type, request.subject) == (
                    attribute, 3, int(typed), subject)
                assert evidence_keys(recovered) == {ref.stable_key() for ref in refs}
                assert (select_property_fact(runtime, request, subject_types=graph.subject_types) is not None) == (
                    subject == first)
                if mode == "typed":
                    changed = replace(graph, subject_types=replace(graph.subject_types, identity=(4,) * 32))
                    assert repaired_property(changed, runtime, memory, current, projector.project(values)) is None
    finally:
        backend.close()


def test_type_resolution_requires_independent_subject_and_predicates() -> None:
    """类型证明须来自已确认的主体及至少两种适用的独立谓词。"""
    name, prop, detail_a, detail_b = map(_codes, ("同一名字", "所问属性", "结构甲", "结构乙"))
    subject, other = (entity_identity(SourceRef(SOURCE_KIND, domain, 1, GLOBAL_OWNER_SCOPE, VersionBundle()),
                                      (1, _positive(name))).stable_key() for domain in (1, 2))
    parent = (5,) * 32
    provenance = (*parent, 1)
    good = tuple(sorted(pack_record(SUBJECT_TYPE, (1, 1), subject, predicate, (n,))
                        for n, predicate in enumerate((prop, detail_a, detail_b), 1)))
    rival = pack_record(SUBJECT_TYPE, (1, 2), subject, detail_a, (4,))
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("CREATE TABLE subject_type_owner(provenance BLOB,identity BLOB);"
                         "CREATE TABLE subject_type(key BLOB);")
        db.execute("INSERT INTO subject_type_owner VALUES(?,?)",
                   (encode_integer_tuple(provenance),
                    encode_integer_tuple(context_graph_digest(SUBJECT_TYPE, provenance, good))))
        db.executemany("INSERT INTO subject_type VALUES(?)", ((encode_integer_tuple(row),) for row in good))
        model = read_subject_types(db, parent)
        db.execute("INSERT INTO subject_type VALUES(?)", (encode_integer_tuple(rival),))
        identity = context_graph_digest(SUBJECT_TYPE, provenance, tuple(sorted((*good, rival))))
        db.execute("UPDATE subject_type_owner SET identity=?", (encode_integer_tuple(identity),))
        conflicting = read_subject_types(db, parent)
    with closing(SQLiteBackend(":memory:")) as backend:
        rows = tuple(KdConvStructure(domain, name, prop, _codes("确定值"), 1) for domain in (1, 2))
        runtime = KdConvStructureRuntime(make_train_context(backend), course_rows=rows)
        request = PropertyQuestion(name, prop, (), topic_domain=1, reference_type=1)
        assert resolve_property_fact(runtime, request, subject_types=model) is None
        assert resolve_property_fact(runtime, request, other, subject_types=model) is None
        result = resolve_property_fact(runtime, request, subject, subject_types=model)
        assert result is not None and result[1][0] == TYPE_PROOF
        weak = replace(model, subjects=((subject, tuple(row for row in model.subjects[0][1]
                                                        if row[2] != detail_b)),))
        assert not weak.proof(subject, 1, 1, prop)
        assert resolve_property_fact(runtime, request, subject, subject_types=conflicting) is None


def test_bare_topic_is_scoped_and_requires_its_trained_identity(tmp_path) -> None:
    """无括号开场有独立的可回读来源，转述和切题后不能取用。"""
    name = _codes("同一主题")
    grammar = TrainedTopicGrammar(
        (1,) * 32, ((_codes("《"), _codes("》")),), (_codes("谈谈"),), (_codes("好吗？"),),
        (_codes("这"),), (_codes("哪年"),), (_codes("？"),), (_codes("如果"),),
        clause_boundaries=(_codes("，"),), request_heads=(_codes("我想"),), neutral_clauses=(_codes("好"),),
        bare_identity=(2,) * 32, bare_pairs=((_codes("看过"), _codes("吗？")),))
    for text in ("她问过我看过同一主题吗？", "如果看过同一主题吗？"):
        assert grammar.read(_codes(text), (name,)) is None
    backend = SQLiteBackend(":memory:")
    try:
        context = make_train_context(backend)
        runtime = KdConvStructureRuntime(context, course_rows=(
            KdConvStructure(1, name, _codes("属性"), _codes("取值"), 1),))
        path = tmp_path / "bare-topic.sqlite3"
        projector = TrainedInputStructureProjector(())
        with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
            memory.user_topic_hypothesis = partial(topic_hypothesis, grammar, runtime)
            memory.append("好，看过同一主题吗？", speaker_kind=1)
            memory.append("继续。", speaker_kind=2)
        with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
            question = memory.append("属性是什么？", speaker_kind=1)
            observation = memory.intake.result_for_source(question.source).observation_ref
            assert recover_topic(memory, observation, grammar) is not None
            changed = replace(grammar, bare_identity=(3,) * 32)
            assert recover_topic(memory, observation, changed) is None
    finally:
        backend.close()


def test_property_lead_covers_only_a_complete_following_question() -> None:
    """承接分句只在前侧消费，重复整句可与局部组合读法同解。"""
    prop = _codes("属性")
    lead = _codes("收到，")
    body = ((ATTRIBUTE,), (LITERAL, *_codes("是什么？")))
    graph = TrainedPropertyQuestionGraph(((prop, body), (prop, ((LITERAL, *lead), *body))),
                                         request_leads=(lead,))
    units = _codes("收到，属性是什么？")
    result = graph.match(units, ())
    assert result.layout == ((LITERAL, 0, len(lead)), (ATTRIBUTE, len(lead), len(lead) + len(prop)),
                             (LITERAL, len(lead) + len(prop), len(units)))
    for text in ("如果收到，属性是什么？", "属性是什么？收到，", "收到，属性"):
        assert graph.match(_codes(text), ()) is None


def test_trained_property_construction_keeps_roles_scope_and_exact_precedence() -> None:
    """可替换的疑问词和语气必须遵守同一个有序角色结构。"""
    prop, name = map(_codes, ("门票", "公园甲"))
    parts = ((SUBJECT,), (PROPERTY_WORD, 1), (LITERAL, ord("要")), (INTERROGATIVE, 1), (ENDING, 1))
    words = (
        ((PROPERTY_WORD, 1), (_codes("票价"),)),
        ((INTERROGATIVE, 1), tuple(map(_codes, ("多少元", "多少钱")))),
        ((ENDING, 1), tuple(map(_codes, ("呢？", "啊？")))),
    )
    construction = PropertyConstruction(prop, 3, parts, (7,))
    learned = TrainedPropertyConstructions((4,), words, (construction,))
    graph = TrainedPropertyQuestionGraph((), request_leads=(_codes("哦，"),), constructions=learned)
    text = "哦，公园甲票价要多少元啊？"
    units = _codes(text)
    request = graph.match(units, (name,))
    assert (request.subject, request.attribute, request.topic_domain) == (name, prop, 3)
    assert request.construction_key and request.layout[2] == (ATTRIBUTE, 5, 7)
    assert tuple(value for _, a, b in request.layout for value in units[a:b]) == units
    for invalid in ("公园甲要多少元票价啊？", "公园甲票价要多少元", "她问公园甲票价要多少元啊？"):
        assert graph.match(_codes(invalid), (name,)) is None
    competing = replace(construction, attribute=_codes("另一属性"), key=(8,))
    ambiguous = replace(graph, constructions=replace(learned, rules=(construction, competing)))
    assert ambiguous.match(units, (name,)) is None
    exact = ((prop, ((SUBJECT,), (ATTRIBUTE, *_codes("票价")), (LITERAL, *_codes("要多少元啊？")))),)
    trusted = replace(ambiguous, frames=exact)
    assert trusted.match(units, (name,)).construction_key == ()


def test_composed_property_roles_reuse_words_only_at_ordered_positions() -> None:
    """归纳的词形可重组，前段、指称、属性和结尾仍需完整按序。"""
    prop = _codes("类别")
    parent = (3,) * 32
    parts = ((TYPED_HEAD, 1), (CONNECTOR, 12), (INTERROGATIVE, 13), (PROPERTY_WORD, 14), (ENDING, 1))
    rule = pack_record(CONSTRUCTION_GRAPH, (CONSTRUCTION,), (2,), prop, *parts)
    members = tuple(sorted((rule, *(pack_record(CONSTRUCTION_GRAPH, (WORD,), (role, family), _codes(word))
                                   for (role, family), words in zip(parts, (
                                       ("这件作品", "该作品"), ("是", "属于"), ("哪种", "什么"),
                                       ("类别",), ("？", "呢？"),
                                   ), strict=True) for word in words))))
    source = (*parent, 1)
    identity = context_graph_digest(CONSTRUCTION_GRAPH, source, members)
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(
            "CREATE TABLE property_role_composition_owner(provenance BLOB,identity BLOB);"
            "CREATE TABLE property_role_composition(key BLOB PRIMARY KEY);")
        db.execute("INSERT INTO property_role_composition_owner VALUES(?,?)",
                   (encode_integer_tuple(source), encode_integer_tuple(identity)))
        db.executemany("INSERT INTO property_role_composition VALUES(?)",
                       ((encode_integer_tuple(key),) for key in members))
        compositions = read_property_constructions(db, parent, composed=True)
    graph = TrainedPropertyQuestionGraph((), role_compositions=compositions)
    for raw, head in (("这件作品是什么类别？", "这件作品"), ("该作品属于哪种类别呢？", "该作品")):
        request = graph.match(_codes(raw), ())
        assert request is not None and (request.topic_domain, request.reference_type, request.attribute) == (2, 1, prop)
        assert request.layout[0] == (TYPED_HEAD, 0, len(head))
        assert request.layout[-1][2] == len(raw)
    for raw in ("属于该作品哪种类别？", "该作品接近什么类别？", "该作品属于哪种类别？接着聊。"):
        assert graph.match(_codes(raw), ()) is None


def test_reference_head_constrains_legacy_request_at_its_original_position() -> None:
    """旧问式应保存已归纳的类型、原跨度及独立的域限制。"""
    attr = _codes("数量")
    head = _codes("该专辑")
    prefix = _codes("请问")
    frames = (
        (attr, ((LITERAL, *prefix, *head, ord("的")), (ATTRIBUTE,), (LITERAL, ord("？")))),
        (attr, ((ATTRIBUTE,), (LITERAL, *head, ord("？")))),
    )
    model = TrainedReferenceHeads((3,) * 32, (((2, 1), prefix, head), ((2, 1), (), head)))
    graph = TrainedPropertyQuestionGraph(frames, reference_heads=model)
    parsed = graph.match(_codes("请问该专辑的数量？"), ())
    assert (parsed.topic_domain, parsed.reference_type, parsed.attribute) == (2, 1, attr)
    assert parsed.layout[1] == (TYPED_HEAD, len(prefix), len(prefix) + len(head))
    assert graph.match(_codes("数量该专辑？"), ()).reference_type == 0
    conflicted = replace(graph, reference_heads=replace(model, members=(
        *model.members, ((2, 2), prefix, head))))
    assert conflicted.match(_codes("请问该专辑的数量？"), ()) is None


def test_named_property_topic_recovers_even_when_named_value_is_missing(tmp_path) -> None:
    """完整点名可续接唯一主题，跨进程恢复须回读现行关系身份。"""
    name, first, second = map(_codes, ("测试地点", "时间", "地址"))
    grammar = TrainedTopicGrammar(
        (7,) * 32, ((_codes("《"), _codes("》")),), (_codes("说说"),), (_codes("好吗？"),),
        (_codes("这里"),), (_codes("什么"),), (_codes("？"),), (_codes("「"),))
    graph = TrainedPropertyQuestionGraph(
        ((first, ((SUBJECT,), (ATTRIBUTE,), (LITERAL, ord("？")))),), grammar,
        named_topics=TrainedNamedPropertyTopics((8,) * 32, (((3,), first),)))
    projector = TrainedInputStructureProjector(())
    with closing(SQLiteBackend(":memory:")) as db:
        runtime = KdConvStructureRuntime(make_train_context(db), course_rows=(
            KdConvStructure(3, name, second, _codes("东路"), 1),))
        hook = partial(topic_hypothesis, grammar, runtime, property_graph=graph)
        database = tmp_path / "named-topic.sqlite3"
        with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
            memory.user_topic_hypothesis = hook
            memory.append("测试地点时间？", speaker_kind=1)
        with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
            memory.user_topic_hypothesis = hook
            current = memory.append("这里地址是什么？", speaker_kind=1)
            observation = memory.intake.result_for_source(current.source).observation_ref
            subject = entity_identity(SourceRef(SOURCE_KIND, 3, 1, GLOBAL_OWNER_SCOPE, VersionBundle()),
                                      (1, _positive(name))).stable_key()
            recovered, evidence = recover_topic(memory, observation, grammar, property_graph=graph, runtime=runtime)
            assert recovered == subject and len(evidence_keys(evidence)) == 3
            without = replace(graph, named_topics=None)
            assert recover_topic(memory, observation, grammar, property_graph=without, runtime=runtime) is None


def test_indirect_property_request_keeps_value_scope_and_order() -> None:
    """间接请求的图成员需要完整的属性、算子与句末作用域。"""
    prop, name = map(_codes, ("地址", "公园甲"))
    layout = ((VALUE_REQUEST, 1), (SUBJECT,), (LITERAL, ord("的")), (PROPERTY_WORD, 1), (ENDING, 1))
    key = pack_record(CONSTRUCTION_GRAPH, (CONSTRUCTION,), (3,), prop, *layout)
    members = tuple(sorted((key, *(
        pack_record(CONSTRUCTION_GRAPH, (WORD,), (role, 1), _codes(surface))
        for role, surface in ((VALUE_REQUEST, "你知道"), (VALUE_REQUEST, "能告知"),
                              (ENDING, "吗？"), (PROPERTY_WORD, "地址"))))))
    parent, source = (11,), (11, 12)
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(
            "CREATE TABLE property_construction_owner(provenance BLOB, identity BLOB);"
            "CREATE TABLE property_construction(key BLOB PRIMARY KEY);")
        connection.execute("INSERT INTO property_construction_owner VALUES(?,?)", (
            encode_integer_tuple(source), encode_integer_tuple(context_graph_digest(CONSTRUCTION_GRAPH, source, members))))
        connection.executemany("INSERT INTO property_construction VALUES(?)",
                               ((encode_integer_tuple(row),) for row in members))
        constructions = read_property_constructions(connection, parent)
    finally:
        connection.close()
    graph = TrainedPropertyQuestionGraph((), constructions=constructions)
    for verb in ("你知道", "能告知"):
        units = _codes(f"{verb}公园甲的地址吗？")
        request = graph.match(units, (name,))
        assert (request.subject, request.attribute, request.topic_domain) == (name, prop, 3)
        assert request.layout[-2] == (ATTRIBUTE, len(verb) + len(name) + 1, len(units) - 2)
    for invalid in ("公园甲的地址你知道吗？", "你知道公园甲吗？", "你知道公园甲的地址是乙路吗？",
                    "你知道公园甲的地址远吗？", "他说你知道公园甲的地址吗？"):
        assert graph.match(_codes(invalid), (name,)) is None


def test_domain_reference_requires_compatible_ordered_topic_after_reopen(tmp_path) -> None:
    """已训练的指称头尾可复用，域冲突、换题、引述及身份变化阻断恢复。"""
    first, second, prop = map(_codes, ("第一个主题", "另一个主题", "属性"))
    head, tail = map(_codes, ("此作品", "说的是什么？"))
    references = TrainedTopicReferences((3,) * 32, ((1, head),), ((1, tail),))
    grammar = TrainedTopicGrammar(
        (1,) * 32, ((_codes("《"), _codes("》")),), (_codes("谈谈"),), (_codes("好吗？"),),
        (_codes("这"),), (_codes("什么"),), (_codes("？"),), (_codes("「"),),
        clause_boundaries=(_codes("，"),), request_heads=(_codes("先"),), neutral_clauses=(_codes("好"),),
        references=references)
    backend = SQLiteBackend(":memory:")
    try:
        context = make_train_context(backend)
        KdConvStructureRuntime(context, course_rows=(
            KdConvStructure(1, first, prop, _codes("取值甲"), 1),
            KdConvStructure(2, second, prop, _codes("取值乙"), 1)))
        runtime = KdConvStructureRuntime(context, materialize=False)
        db = tmp_path / "domain-reference.sqlite3"
        projector = TrainedInputStructureProjector(())
        bridge = partial(topic_hypothesis, grammar, runtime)
        with TrainedDialogueMemoryGraph(db, input_projector=projector) as memory:
            memory.user_topic_hypothesis = bridge
            memory.append("谈谈《第一个主题》好吗？", speaker_kind=1)
            memory.append("此作品说的是什么？", speaker_kind=1)
        with TrainedDialogueMemoryGraph(db, input_projector=projector) as memory:
            memory.user_topic_hypothesis = bridge
            question = memory.append("属性是什么？", speaker_kind=1)
            obs = memory.intake.result_for_source(question.source).observation_ref
            topic, use = recover_topic(memory, obs, grammar)
            assert [row.turn_seq for row in use.observations] == [1, 2]
            assert len(use.hypotheses) == len(use.evidence) == 2
            assert recover_topic(memory, obs, replace(grammar, references=replace(references, identity=(4,) * 32))) is None
            field = ((LITERAL, *head), (ATTRIBUTE, *tail))
            graph = TrainedPropertyQuestionGraph(((prop, field),), grammar, request_joins=(_codes("？"),))
            matched = graph.match((*head, *tail), ())
            assert matched.topic_domain == 1
            assert select_property_fact(runtime, matched, topic) is not None
            for name, compatible in ((first, True), (second, False)):
                title = "".join(map(chr, name))
                values = _codes(f"谈谈《{title}》好吗？此作品说的是什么？")
                joined = graph.match(values, (name,))
                assert (joined.subject, joined.topic_domain) == (name, 1)
                assert (select_property_fact(runtime, joined) is not None) == compatible

            for introduction, middle in (("第一个主题", "「此作品说的是什么？」"),
                                         ("第一个主题", "此作品和另一个主题说的是什么？"),
                                         ("另一个主题", "此作品说的是什么？")):
                memory.append(f"谈谈《{introduction}》好吗？", speaker_kind=1)
                memory.append(middle, speaker_kind=1)
                question = memory.append("属性是什么？", speaker_kind=1)
                obs = memory.intake.result_for_source(question.source).observation_ref
                assert recover_topic(memory, obs, grammar) is None
    finally:
        backend.close()


def test_property_question_continuation_preserves_topic_after_cold_reopen(tmp_path) -> None:
    """缺值问句可保留有域主题，撤去授权、换域或插入引述会中断。"""
    name, other, prop, missing = map(_codes, ("甲项地点", "乙项作品", "地址", "票价"))
    continuations = TrainedPropertyTopicContinuations((2,) * 32, ((3, missing),))
    grammar = TrainedTopicGrammar(
        (1,) * 32, ((_codes("《"), _codes("》")),), (_codes("谈谈"),), (_codes("好吗？"),),
        (_codes("这"),), (_codes("什么"),), (_codes("？"),), (_codes("「"),),
        property_continuations=continuations,
    )
    frames = ((missing, ((ATTRIBUTE,), (LITERAL, *_codes("如何？")))),)
    graph = TrainedPropertyQuestionGraph(frames, grammar)
    backend = SQLiteBackend(":memory:")
    try:
        context = make_train_context(backend)
        KdConvStructureRuntime(context, course_rows=(
            KdConvStructure(3, name, prop, _codes("值甲"), 1),
            KdConvStructure(1, other, prop, _codes("值乙"), 1),
        ))
        runtime = KdConvStructureRuntime(context, materialize=False)
        bridge = partial(topic_hypothesis, grammar, runtime, property_graph=graph)
        projector = TrainedInputStructureProjector(())
        db = tmp_path / "property-topic-continuation.sqlite3"
        with TrainedDialogueMemoryGraph(db, input_projector=projector) as memory:
            memory.user_topic_hypothesis = bridge
            memory.append("谈谈《甲项地点》好吗？", speaker_kind=1)
            memory.append("票价如何？", speaker_kind=1)
        with TrainedDialogueMemoryGraph(db, input_projector=projector) as memory:
            memory.user_topic_hypothesis = bridge
            request = memory.append("地址是什么？", speaker_kind=1)
            ref = memory.intake.result_for_source(request.source).observation_ref
            subject, uses = recover_topic(memory, ref, grammar)
            assert [row.turn_seq for row in uses.observations] == [1, 2]
            assert len(uses.hypotheses) == len(uses.evidence) == 2
            assert select_property_fact(runtime, graph.match(_codes("票价如何？"), ()), subject) is None
            assert recover_topic(memory, ref, replace(grammar, property_continuations=None)) is None
            for title, middle in (("乙项作品", "票价如何？"), ("甲项地点", "「票价如何？」"),
                                  ("甲项地点", "票价如何？换一个话题。")):
                memory.append(f"谈谈《{title}》好吗？", speaker_kind=1)
                memory.append(middle, speaker_kind=1)
                request = memory.append("地址是什么？", speaker_kind=1)
                ref = memory.intake.result_for_source(request.source).observation_ref
                assert recover_topic(memory, ref, grammar) is None
    finally:
        backend.close()


def test_ordered_followup_keeps_topic_without_answering_the_intermediate_question(tmp_path) -> None:
    location, work, address, ticket = map(_codes, ("甲项地点", "乙项作品", "地址", "票价"))
    member = ((3,), ticket, (), ticket, _codes("如何？"))
    followups = TrainedTopicFollowups((2,) * 32, (member,))
    grammar = TrainedTopicGrammar(
        (1,) * 32, ((_codes("《"), _codes("》")),), (_codes("谈谈"),), (_codes("好吗？"),),
        (_codes("这"),), (_codes("什么"),), (_codes("？"),), (_codes("「"),),
        clause_boundaries=(_codes("，"),), neutral_clauses=(_codes("嗯"), _codes("好")),
        followups=followups,
    )
    graph = TrainedPropertyQuestionGraph(((ticket, ((ATTRIBUTE,), (LITERAL, *_codes("如何？")))),), grammar)
    opening, middle = "谈谈《甲项地点》好吗？", "嗯，好，票价如何？"
    backend = SQLiteBackend(":memory:")
    try:
        context = make_train_context(backend)
        KdConvStructureRuntime(context, course_rows=(
            KdConvStructure(3, location, address, _codes("值甲"), 1),
            KdConvStructure(1, work, address, _codes("值乙"), 1),
        ))
        runtime = KdConvStructureRuntime(context, materialize=False)
        bridge = partial(topic_hypothesis, grammar, runtime, property_graph=graph)
        projector = TrainedInputStructureProjector(())
        database = tmp_path / "ordered-followup.sqlite3"
        assert graph.match(_codes(middle), ()) is None
        assert len(followups.readings(_codes(middle), grammar)) == 1
        with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
            memory.user_topic_hypothesis = bridge
            memory.append(opening, speaker_kind=1)
            memory.append(middle, speaker_kind=1)
        with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
            memory.user_topic_hypothesis = bridge
            request = memory.append("地址是什么？", speaker_kind=1)
            current = memory.intake.result_for_source(request.source).observation_ref
            subject, uses = recover_topic(memory, current, grammar)
            assert [row.turn_seq for row in uses.observations] == [1, 2]
            assert len(uses.hypotheses) == len(uses.evidence) == 2
            assert select_property_fact(runtime, graph.match(_codes("票价如何？"), ()), subject) is None
            assert recover_topic(memory, current, replace(grammar, followups=None)) is None

            competing = replace(grammar, followups=replace(followups, members=(member, ((1,), *member[1:]))))
            for active, introduction, intermediate in (
                (competing, opening, middle),
                (grammar, "谈谈《乙项作品》好吗？", middle),
                (grammar, opening, "「嗯，好，票价如何？」"),
                (grammar, opening, "票价如何？嗯，好。"),
                (grammar, opening, "嗯，好，甲项地点和乙项作品的票价如何？"),
                (grammar, opening, "嗯，好，票价如何？我们换个话题。"),
            ):
                memory.user_topic_hypothesis = partial(topic_hypothesis, active, runtime, property_graph=graph)
                memory.append(introduction, speaker_kind=1)
                memory.append(intermediate, speaker_kind=1)
                request = memory.append("地址是什么？", speaker_kind=1)
                current = memory.intake.result_for_source(request.source).observation_ref
                assert recover_topic(memory, current, active) is None
    finally:
        backend.close()


def test_topic_action_rechecks_statement_value_after_reopen(tmp_path) -> None:
    first, second, address, hours = map(_codes, ("甲项地点", "乙项地点", "地址", "开放时间"))
    actions = TrainedTopicActions(
        (2,) * 32,
        tuple(((STATEMENT, 3), address, _codes("地址是"), (), _codes(mark)) for mark in ("。", "，")),
        (((POLAR, 3), hours, _codes("这里对外"), _codes("开放"), _codes("吗？")),),
    )
    grammar = TrainedTopicGrammar(
        (1,) * 32, ((_codes("《"), _codes("》")),), (_codes("谈谈"),), (_codes("好吗？"),),
        (_codes("这"),), (_codes("什么"),), (_codes("？"),), (_codes("「"),),
        clause_boundaries=(_codes("，"), _codes("。")), neutral_clauses=(_codes("嗯"),),
    )
    graph = TrainedPropertyQuestionGraph(
        ((hours, ((ATTRIBUTE,), (LITERAL, *_codes("是什么？")))),),
        grammar, statements=TrainedPropertyStatements((3,) * 32, ()), topic_actions=actions,
    )
    projector = TrainedInputStructureProjector(())
    with closing(SQLiteBackend(":memory:")) as backend:
        context = make_train_context(backend)
        KdConvStructureRuntime(context, course_rows=(
            KdConvStructure(3, first, address, _codes("东门，甲区"), 1),
            KdConvStructure(3, first, hours, _codes("午后"), 1),
            KdConvStructure(3, second, address, _codes("西门，乙区"), 1),
            KdConvStructure(3, second, hours, _codes("上午"), 1),
        ))
        runtime = KdConvStructureRuntime(context, materialize=False)
        bridge = partial(topic_hypothesis, grammar, runtime, property_graph=graph)
        database = tmp_path / "topic-actions.sqlite3"
        opening = "谈谈《甲项地点》好吗？"
        question = "开放时间是什么？"
        with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
            memory.user_topic_hypothesis = bridge
            memory.append(opening, speaker_kind=1)
            memory.append("嗯，地址是东门，甲区，这里对外开放吗？", speaker_kind=1)
        with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
            memory.user_topic_hypothesis = bridge
            request = memory.append(question, speaker_kind=1)
            current = memory.intake.result_for_source(request.source).observation_ref
            subject, uses = recover_topic(memory, current, grammar, property_graph=graph, runtime=runtime)
            assert [row.turn_seq for row in uses.observations] == [1, 2]
            assert len(evidence_keys(uses)) == 6
            assert select_property_fact(runtime, graph.match(_codes(question), ()), subject) is not None
            changed = replace(graph, topic_actions=replace(actions, identity=(4,) * 32))
            assert recover_topic(memory, current, grammar, property_graph=changed, runtime=runtime) is None

            for middle in ("地址是西门，乙区。", "「地址是东门，甲区。」",
                           "这里对外开放吗？地址是东门，甲区。", "地址是东门，甲区，乙项地点开放吗？"):
                memory.append(opening, speaker_kind=1)
                memory.append(middle, speaker_kind=1)
                request = memory.append(question, speaker_kind=1)
                current = memory.intake.result_for_source(request.source).observation_ref
                assert recover_topic(memory, current, grammar, property_graph=graph, runtime=runtime) is None

        values = _codes("嗯，地址是东门，甲区，开放时间是什么？")
        structure = projector.project(values)
        reading = read_statement_question(graph, runtime, structure)
        assert reading is not None and values[reading.span[0]:reading.span[1]] == _codes("东门，甲区")
        assert reading.request.layout[0] == (LITERAL, 0, reading.span[2])
        assert check_statement_fact(runtime, subject, structure, reading, reading.signal((9,))) is not None


def test_statement_checks_a_unique_property_of_the_independently_selected_subject():
    """命中值不能解除主体、属域或同属性命题竞争。"""
    first, second, unique, conflict, address, hours = map(
        _codes, ("甲项地点", "乙项地点", "地点甲", "地点乙", "地址", "开放时间"))
    shape = ((3,), address, _codes("地址是"), (), _codes("，"))
    graph = TrainedPropertyQuestionGraph(
        ((hours, ((ATTRIBUTE,), (LITERAL, *_codes("是什么？")))),),
        statements=TrainedPropertyStatements((1,) * 32, (shape,)),
    )
    projector = TrainedInputStructureProjector(())
    with closing(SQLiteBackend(":memory:")) as backend:
        context = make_train_context(backend)
        KdConvStructureRuntime(context, course_rows=(
            KdConvStructure(3, first, address, unique, 1),
            KdConvStructure(3, first, hours, _codes("午后"), 1),
            KdConvStructure(3, second, address, unique, 1),
            KdConvStructure(3, second, address, conflict, 1),
            KdConvStructure(1, first, address, unique, 1),
        ))
        runtime = KdConvStructureRuntime(context, materialize=False)
        structure = projector.project(_codes("地址是地点甲，开放时间是什么？"))
        reading = read_statement_question(graph, runtime, structure)
        assert reading is not None
        assert reading.span == (3, 6, 7)
        assert reading.request.layout[0] == (LITERAL, 0, 7)
        assert reading.request.layout[-1][-1] == len(structure.token_values)

        first_topic, second_topic, wrong_domain = (
            entity_identity(SourceRef(SOURCE_KIND, domain, 1, GLOBAL_OWNER_SCOPE, VersionBundle()),
                            (1, _positive(name))).stable_key()
            for domain, name in ((3, first), (3, second), (1, first))
        )
        signal = reading.signal((9,))
        proof = check_statement_fact(runtime, first_topic, structure, reading, signal)
        assert proof is not None
        assert check_statement_fact(runtime, second_topic, structure, reading, signal) is None
        assert check_statement_fact(runtime, wrong_domain, structure, reading, signal) is None
        wrong = projector.project(_codes("地址是地点乙，开放时间是什么？"))
        assert check_statement_fact(runtime, first_topic, wrong, reading, signal) is None
        for raw in ("开放时间是什么？地址是地点甲。", "「地址是地点甲，开放时间是什么？」",
                    "地址是地点甲，乙项地点的开放时间是什么？"):
            assert read_statement_question(graph, runtime, projector.project(_codes(raw))) is None


def test_statement_observation_requires_the_current_source_after_reopen(tmp_path):
    """等长值的另一输入不能采用同结构的原用户 O/H/E。"""
    address, hours = map(_codes, ("地址", "开放时间"))
    shape = ((3,), address, _codes("地址是"), (), _codes("，"))
    graph = TrainedPropertyQuestionGraph(
        ((hours, ((ATTRIBUTE,), (LITERAL, *_codes("是什么？")))),),
        statements=TrainedPropertyStatements((1,) * 32, (shape,)),
    )
    projector = TrainedInputStructureProjector(())
    database = tmp_path / "statement-current.sqlite3"
    original = "地址是地点甲，开放时间是什么？"
    changed = _codes("地址是地点乙，开放时间是什么？")
    original_values = _codes(original)
    with closing(SQLiteBackend(":memory:")) as backend:
        runtime = KdConvStructureRuntime(make_train_context(backend), materialize=False)
        with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
            memory.user_property_hypothesis = partial(property_context_hypothesis, graph, runtime)
            appended = memory.append(original, speaker_kind=1)
            observation = memory.intake.result_for_source(appended.source).observation_ref
        reading = read_statement_question(graph, runtime, projector.project(original_values))
        assert reading is not None and reading == read_statement_question(graph, runtime, projector.project(changed))
    signal = reading.signal(appended.source.stable_key())
    with TrainedDialogueMemoryGraph(database, input_projector=projector) as memory:
        found = statement_dependencies(memory, observation, original_values, signal)
        assert found is not None and len(evidence_keys(found)) == 3
        assert statement_dependencies(memory, observation, changed, signal) is None
