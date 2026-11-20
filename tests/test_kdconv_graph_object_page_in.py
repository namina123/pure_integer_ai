from __future__ import annotations

from dataclasses import replace
import json
from functools import partial

from pure_integer_ai.cognition.shared.identity import (
    GLOBAL_OWNER_SCOPE,
    SourceRef,
    VersionBundle,
    concept_identity,
)
from pure_integer_ai.cognition.shared.semantic_object import entity_identity
from pure_integer_ai.cognition.understanding.query_input_structure import (
    PROJECTION_FILLER,
    TrainedInputStructureProjector,
)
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
from pure_integer_ai.experiments.trained_property_question_graph import (
    ATTRIBUTE,
    LITERAL,
    SUBJECT,
    TrainedPropertyQuestionGraph,
    matching_subjects,
    property_input_view,
    select_property_fact,
)
from pure_integer_ai.experiments.trained_property_topic import (
    INTRODUCE,
    TrainedTopicGrammar,
    recover_topic,
    topic_hypothesis,
)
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
