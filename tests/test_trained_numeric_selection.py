"""验证筛选读法与条件、排序及事实证据的绑定。"""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest

from pure_integer_ai.cognition.shared.query_state import ROOT_EMPTY, SPACE_MEMORY, EvidenceEntry, QueryRoot, QueryState

from pure_integer_ai.cognition.shared.selection_program import (
    ASCENDING, BETWEEN, DETAIL, EQ, FIND, GE, LE, MEMBER_OF, ORDER, REVISE, Condition, Selection,
    fixed_spans, fixed_units, intersect_conditions, normalize_conditions, order_entities,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.cognition.understanding.query_input_structure import TrainedInputStructureProjector
from pure_integer_ai.experiments import trained_selection_graph
from pure_integer_ai.experiments.trained_dialogue_memory_graph import TrainedDialogueMemoryGraph
from pure_integer_ai.experiments.trained_response_delivery import record_generic_response_delivery
from pure_integer_ai.experiments.trained_selection_details import (
    ADDRESS, DETAIL_JOIN, DIRECTORY_VALUE, ENTITY_LIST, IDENTIFIER, NEARBY_ATTRACTION, NEARBY_HOTEL,
    NEARBY_RESTAURANT, PROPERTY, REFERENCE, TEXT,
    TELEPHONE, VICINITY, compound_detail_key, detail_group_key, index_detail_turns, named_detail_key,
    read_detail_turn, read_directory_value,
)
from pure_integer_ai.experiments.trained_selection_condition_groups import (
    condition_binding_key, condition_group_key, read_condition_bindings, relation_digest,
)
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, DETAIL_FIELD_SEPARATOR, DETAIL_INTRO, DETAIL_PARTIAL, DETAIL_UNKNOWN, EMPTY, FACT, INTRO,
    SEPARATOR,
    ConditionForm, SelectionRule, TrainedSelectionGraph,
)
from pure_integer_ai.experiments.trained_selection_runtime import (
    _calculate, _detail_group_surface, _read_input, _single_surface, build_selection, previous_selection,
    selection_hypothesis,
)
from pure_integer_ai.experiments.trained_selection_property_clauses import (
    PROPERTY_CHAIN, index_attribute_openings, index_property_clauses, match_attribute_clauses, property_clause_key, property_link_key,
    property_signature,
)
from pure_integer_ai.experiments.trained_selection_subject_clauses import (
    INTRODUCTION_BOUNDARY, INTRODUCTION_CUE, SUBJECT_DESCRIPTION, description_key, index_attribute_subjects,
    introduction_key,
)
from pure_integer_ai.experiments.trained_selection_paths import (
    CONDITION_BOUNDARY, CONDITION_ROLE, REQUIRED, TARGET_CONTINUATION,
    index_request_paths, path_frame_key, path_step_key, role_counts,
)
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, ANCHOR_REFERENCE, CLOSING, CONNECTOR, DISPLAYED_REFERENCE, DOMAIN_NAME, LEADING_CLAUSE,
    NEARBY_CUE, OPENING, PREFERENCE, REQUEST_CUE, TRAILING_CLAUSE, displayed_turn_key, nearby_turn_key, read_turn, turn_key,
)
from pure_integer_ai.experiments.trained_selection_values import (
    FACILITIES, TYPED_ALIAS, TYPED_FACT, TYPED_FORM, TYPED_VALUE, read_typed_forms, read_typed_values,
)


def _units(text):
    return tuple(map(ord, text))


def _path_graph(examples, *, extended=False):
    source, group = (6,) * 32, (2, 2, 0)
    forms = {(2, 1): (ConditionForm(2, 1, LE, _units("价格"), (), _units("元以下")),),
             (2, 2): (ConditionForm(2, 2, GE, _units("评分"), (), _units("分以上")),)}
    frames, steps = set(), set()
    for parts in examples:
        roles = tuple(role for role, _ in parts)
        frames.add(path_frame_key(group, role_counts(roles)))
        sequence = (0, *roles, 0)
        steps.update(path_step_key(group, sequence[index:index + 3], _units(word))
                     for index, (_, word) in enumerate(parts))
    values = {(1, 1): 1500, (1, 2): 450, (2, 1): 900, (2, 2): 450, (3, 1): 800, (3, 2): 350}
    facts = {key: (value, pack_record(FACT, (*key, value, key[0]), source)) for key, value in values.items()}
    from pure_integer_ai.experiments.trained_selection_graph import PREFERENCE_INTRO
    return TrainedSelectionGraph(
        source, forms, (), {node: (2, _units(name)) for node, name in ((1, "甲"), (2, "乙"), (3, "丙"))},
        facts, {(2, field): tuple(sorted((value, node) for (node, coordinate), value in values.items() if coordinate == field))
                for field in (1, 2)},
        {(INTRO,): _units("结果 "), (PREFERENCE_INTRO,): _units("偏好排序 "), (SEPARATOR,): _units("、"),
         (EMPTY,): _units("暂无"), (DETAIL_INTRO,): _units("数值 ")},
        request_paths=index_request_paths(sorted(frames), sorted(steps), forms, extended=extended))


def test_request_paths_reuse_local_order_and_share_the_terminal_budget(monkeypatch):
    first = ((REQUEST_CUE, "找"), (DOMAIN_NAME, "酒店"), (2, ""), (CONNECTOR, "，"), (1, ""), (CLOSING, "。"))
    second = ((OPENING, "你好"), (REQUEST_CUE, "找"), (DOMAIN_NAME, "酒店"),
              (1, ""), (CONNECTOR, "，"), (2, ""), (CLOSING, "。"))
    repeated_parts = (*first[:-1], (CONNECTOR, "，"), (2, ""), (CLOSING, "。"))
    graph = _path_graph((first, second, repeated_parts))
    raw = "找酒店价格10元以下，评分4分以上。"
    request = graph.match(_units(raw))
    assert request.rule.slots == (1, 2) and request.preferred == ()
    assert _calculate(graph, request, None, 100)[1] == (2,)
    assert graph.match(_units("你好" + raw)).conditions == request.conditions
    for invalid in (raw + "电话？", raw.replace("酒店", "餐馆"), raw.replace("，", "或者")):
        assert graph.match(_units(invalid)) is None
    repeated = "找酒店评分4分以上，价格10元以下，评分4分以上。"
    repeated_read = graph.match(_units(repeated))
    assert repeated_read.conditions == (Condition(2, GE, 400), Condition(1, LE, 1000))
    assert repeated_read.rule.slots == (2, 1, 2)
    from fit_crosswoz_request_paths import condition_occurrences
    spans, occurrences = condition_occurrences(graph, _units(repeated), 2, repeated_read.conditions)
    assert len(spans) == 3 and occurrences == (*repeated_read.conditions, repeated_read.conditions[0])
    conflict = replace(graph, forms={**graph.forms, (2, 2): (
        *graph.forms[2, 2], replace(graph.forms[2, 2][0], operation=LE))})
    assert conflict.match(_units(raw)) is None
    monkeypatch.setattr(trained_selection_graph, "MAX_VISITS", 1)
    assert graph.match(_units(raw)) is None
    legacy = replace(graph, rules=(SelectionRule(FIND, 2, 2, 0, 0, (1, 2),
                    (_units("找酒店"), _units("，"), _units("。"))),))
    assert legacy.match(_units(raw)) is None


def test_request_preferences_rank_after_required_conditions_and_survive_cold_restore(tmp_path):
    parts = ((REQUEST_CUE, "找"), (DOMAIN_NAME, "酒店"), (2, ""), (CONNECTOR, "，"),
             (PREFERENCE, "最好"), (1, ""), (CLOSING, "。"))
    graph = _path_graph((parts,))
    raw = "找酒店评分4分以上，最好价格10元以下。"
    request = graph.match(_units(raw))
    assert request.preferred == (1,)
    legacy = replace(graph, rules=(request.rule,))
    assert legacy.match(_units(raw)).preferred == (1,)
    result = _calculate(graph, request, None, 100)
    assert result[1] == (2, 1) and result[0].preferred == (1,)
    assert _calculate(graph, replace(request, preferred=()), None, 100)[1] == (2,)
    assert _calculate(graph, request, None, 1) is None
    pool = SimpleNamespace(lists=(SimpleNamespace(domain=2, field=0, source=0, members=(1,)),))
    assert _calculate(graph, replace(request, displayed=(0, 0)), pool, 100)[1] == (1,)
    rank = SelectionRule(ORDER, 0, 0, 1, ASCENDING, (), (_units("升序。"),))
    graph = replace(graph, rules=(rank,))
    path = tmp_path / "preferred-session.sqlite3"
    projector = TrainedInputStructureProjector(())
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _selection_turn(graph, memory, raw, "偏好排序 乙、甲")
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _, prior = _selection_turn(graph, memory, "升序。", "结果 乙、甲", resume=True)
        assert prior.selection.preferred == (1,) and prior.entities == (2, 1)


def test_request_required_marker_ends_preference_and_all_soft_uses_the_domain():
    soft = ((REQUEST_CUE, "找"), (DOMAIN_NAME, "酒店"), (PREFERENCE, "最好"), (1, ""), (CLOSING, "。"))
    required = (*soft[:-1], (CONNECTOR, "，"), (REQUIRED, "必须"), (2, ""), (CLOSING, "。"))
    graph = _path_graph((soft, required))
    query = graph.match(_units("找酒店最好价格5元以下。"))
    assert query.preferred == (0,) and _calculate(graph, query, None, 100)[1] == (1, 2)
    missing = replace(graph, facts={key: value for key, value in graph.facts.items() if key != (1, 1)},
                      postings={**graph.postings, (2, 1): tuple(row for row in graph.postings[2, 1] if row[1] != 1)})
    assert _calculate(missing, query, None, 100)[1] == (1, 2)
    query = graph.match(_units("找酒店最好价格10元以下，必须评分4分以上。"))
    assert query.preferred == (0,) and _calculate(graph, query, None, 100)[1] == (2, 1)
    with pytest.raises(ValueError):
        replace(_calculate(graph, query, None, 100)[0], preferred=(1, 0))
    repeated = (Condition(1, LE, 1000), Condition(2, GE, 400), Condition(1, LE, 1000))
    assert normalize_conditions(repeated, (0,)) == (repeated[:2], ())
    assert normalize_conditions(repeated, (0, 2)) == (repeated[:2], (0,))


def test_condition_positions_use_field_diversity_and_keep_the_original_read():
    """字段位置须由不同字段取证，且继承模型的已读请求键保持一致。"""
    from fit_crosswoz_request_extensions import fit_extended
    from fit_crosswoz_request_paths import PathObservation

    group = (2, 2, 0)
    head = ((REQUEST_CUE, "找"), (DOMAIN_NAME, "酒店"))
    known = (*head, (1, ""), (CONNECTOR, "，"), (2, ""), (CLOSING, "。"))
    graph = _path_graph((known,))
    swapped = (*head, (2, ""), (CONNECTOR, "，"), (1, ""), (CLOSING, "。"))
    observations = tuple(
        PathObservation(str(index), 0, group, index, index, (),
                        tuple((role, 0, 1, _units(word)) for role, word in parts))
        for index, parts in enumerate((known, swapped, known, swapped, known, swapped), 1)
    )
    _, steps = fit_extended(observations[0]._replace(family=str(index), subject=index) for index in range(1, 4))
    assert steps and not any(CONDITION_ROLE in unpack_record(key, key[0])[1] for key in steps)
    frames, steps = fit_extended(observations)
    assert path_step_key(group, (CONDITION_ROLE, CONNECTOR, CONDITION_ROLE), _units("，")) in steps
    extended = replace(graph, request_extensions=index_request_paths(sorted(frames), sorted(steps), graph.forms,
                                                                     extended=True))
    raw = _units("找酒店价格10元以下，评分4分以上。")
    assert extended.match(raw).key() == graph.match(raw).key()
    read = extended.match(_units("找酒店评分4分以上，评分4分以上。"))
    assert read.rule.slots == (2, 2) and read.conditions == (Condition(2, GE, 400),)


def test_request_path_support_threshold_is_explicit_and_strict():
    """单条连接可供消融验证，非法请求形状仍被学习器排除。"""
    from fit_crosswoz_request_extensions import fit_extended
    from fit_crosswoz_request_paths import PathObservation

    group = (2, 2, 0)
    parts = ((REQUEST_CUE, 0, 1, _units("找")), (DOMAIN_NAME, 1, 3, _units("酒店")),
             (1, 3, 3, ()), (CLOSING, 3, 4, _units("。")))
    observation = PathObservation("one-family", 0, group, 1, 1, (), parts)

    assert fit_extended((observation,)) == ({}, {})
    frames, steps = fit_extended((observation,), minimum_support=1)
    assert frames and steps
    with pytest.raises(ValueError):
        fit_extended((observation,), minimum_support=0)
    with pytest.raises(ValueError):
        fit_extended((observation,), minimum_support=True)

    invalid_parts = (
        (REQUEST_CUE, 0, 1, _units("找")), (DOMAIN_NAME, 1, 3, _units("餐馆")),
        (NEARBY_CUE, 3, 5, _units("周边")), (ANCHOR_NAME, 5, 5, ()),
        (ANCHOR_REFERENCE, 5, 6, _units("它")), (1, 6, 6, ()),
    )
    invalid = observation._replace(group=(3, 1, 1, 0), parts=invalid_parts)
    assert fit_extended((invalid,), minimum_support=1) == ({}, {})


def test_condition_continuation_links_same_target_and_rejects_a_second_request():
    """问式边界只续接同一目标的条件，并重新核对真实筛选结果。"""
    from fit_crosswoz_request_paths import align_path, path_course

    body = ((REQUEST_CUE, "帮我找"), (DOMAIN_NAME, "酒店"), (CLOSING, "吗"), (CONDITION_BOUNDARY, "？"),
            (TARGET_CONTINUATION, "酒店"), (2, ""), (PREFERENCE, "最好"), (1, ""), (CLOSING, "。"))
    original = _path_graph(())
    variant = _path_graph((body, (*body[:4], (REQUEST_CUE, "帮我找"), *body[4:])), extended=True)
    graph = replace(original, request_extensions=variant.request_paths)
    raw = "帮我找酒店吗？酒店评分4分以上最好价格10元以下。"
    conditions = (Condition(2, GE, 400), Condition(1, LE, 1000))
    alignment = align_path(graph, raw, 2, 0, "", conditions, path_course(2, 0, continuations=True),
                           continuations=True)
    assert alignment and tuple(role for role, *_ in alignment[-1]) == tuple(role for role, _ in body)
    request = graph.match(_units(raw))
    assert request.conditions == conditions and request.preferred == (1,)
    assert _calculate(graph, request, None, 100)[1] == (2, 1)
    assert graph.match(_units(raw.replace("？酒店", "？帮我找酒店"))) is None
    assert graph.match(_units(raw.replace("？酒店", "？餐馆"))) is None


def test_property_clauses_compose_ordered_fields_and_share_only_observed_scope():
    """分句拼接须整轮消费、字段独立、来源唯一且词序稳定。"""
    source = (8,) * 32
    facts = {(1, 1): (450, pack_record(FACT, (1, 1, 450, 1), source))}
    entities = {1: (2, _units("甲酒店")), 2: (3, _units("乙餐馆")), 3: (1, _units("丙景点"))}
    directory = dict(read_directory_value(key, entities) for key in (
        pack_record(DIRECTORY_VALUE, (1, NEARBY_RESTAURANT, ENTITY_LIST, 1), source, (2,)),
        pack_record(DIRECTORY_VALUE, (1, NEARBY_ATTRACTION, ENTITY_LIST, 1), source, (3,)),
    ))
    clauses = (
        property_clause_key(2, 1, 1, ((ANCHOR_NAME, ()), (PROPERTY, (_units("评分多少"),)))),
        property_clause_key(0, 1, 1, ((PROPERTY, (_units("评分多少"),)),)),
        property_clause_key(0, NEARBY_RESTAURANT, 1, (
            (VICINITY, (_units("周边"),)), (PROPERTY, (_units("餐馆"),)), (CLOSING, (_units("呢"),)))),
        property_clause_key(0, NEARBY_ATTRACTION, 0, ((PROPERTY, (_units("景点"),)),)),
    )
    scalar = property_signature(1, 0, 1)
    list_with_scope = property_signature(NEARBY_RESTAURANT, 1, 1)
    shared_scope = property_signature(NEARBY_ATTRACTION, 0, 0)
    join = _units("、")
    links = (
        property_link_key(scalar, list_with_scope, 0, join),
        property_link_key(list_with_scope, shared_scope, 0, join),
    )
    fields = frozenset((scope, field) for scope in (0, 2) for field in (1, NEARBY_RESTAURANT, NEARBY_ATTRACTION))
    graph = TrainedSelectionGraph(source, {}, (), entities, facts, {}, {}, directory=directory,
                                  detail_availability=fields,
                                  property_clauses=index_property_clauses(clauses, links, fields))
    raw = "甲酒店评分多少、周边餐馆呢、景点"
    request = graph.match(_units(raw))
    assert request.subject == 1 and request.rule.domain == 2
    assert request.rule.detail_fields() == (1, NEARBY_RESTAURANT, NEARBY_ATTRACTION)
    assert len(unpack_record(request.links, PROPERTY_CHAIN)) == 5
    assert tuple(left for _, left, _ in request.layout) == (0, *(right for _, _, right in request.layout[:-1]))
    assert request.layout[-1][-1] == len(raw)
    assert _calculate(graph, request, None, 20)[2] == (
        facts[1, 1][1], directory[1, NEARBY_RESTAURANT].key, directory[1, NEARBY_ATTRACTION].key)
    carried = graph.match(_units(raw.removeprefix("甲酒店")))
    assert carried.needs_previous() and carried.subject == 0
    assert _calculate(graph, carried, None, 20) is None
    for invalid in ("甲酒店评分多少、景点", raw + "呀", raw + "、景点", "甲酒店评分多少、乙餐馆"):
        assert graph.match(_units(invalid)) is None
    competing = property_clause_key(0, NEARBY_HOTEL, 0, ((PROPERTY, (_units("景点"),)),))
    available = fields | {(0, NEARBY_HOTEL), (2, NEARBY_HOTEL)}
    assert replace(graph, detail_availability=available, property_clauses=index_property_clauses(
        (*clauses, competing), links, available)).match(_units(raw)) is None
    forms = {(2, 1): (ConditionForm(2, 1, GE, _units("评分多少"), (), (), (450,)),)}
    postings = {(2, 1): ((450, 1),)}
    extension = displayed_turn_key(2, 1, 0, 0, (
        (DISPLAYED_REFERENCE, (_units("甲酒店"),)), (1, ()), (REQUEST_CUE, (_units("、周边餐馆呢、景点"),)),
    ))
    extended = replace(graph, forms=forms, postings=postings,
                       displayed_extensions=(read_turn(extension, forms, postings),))
    assert replace(extended, property_clauses=None).match(_units(raw)).displayed == (0, 0)
    assert extended.match(_units(raw)).key() == request.key()
    assert replace(extended, detail_availability=available, property_clauses=index_property_clauses(
        (*clauses, competing), links, available)).match(_units(raw)) is None
    duplicate = replace(graph, entities={**entities, 10: (3, _units("甲酒店"))})
    assert duplicate.match(_units(raw)) is None


def test_condition_joins_preserve_inclusive_endpoints_and_missing_values():
    selection = Selection(1, 3, (Condition(1, BETWEEN, 200, 300), Condition(2, GE, 450)))
    postings = {(1, 1): ((100, 1), (200, 2), (250, 3), (300, 4)),
                (1, 2): ((400, 2), (450, 4), (500, 1))}
    assert intersect_conditions(selection, postings, 5) == ((4,), 5)
    assert intersect_conditions(selection, postings, 4) is None
    assert selection.revise(Condition(1, LE, 100)).conditions == (
        Condition(1, LE, 100), selection.conditions[1])
    assert selection.revise(Condition(3, EQ, 0)) is None
    assert fixed_spans(_units("4.50分"), 0)[-1] == (4, 450)
    assert fixed_units(410) == _units("4.1")
    assert fixed_units(405) == _units("4.05")


def test_complete_ordered_layout_rejects_quoted_or_competing_conditions():
    bounds = ConditionForm(1, 1, BETWEEN, _units("票价"), _units("-"), _units("元"))
    score = ConditionForm(1, 2, GE, _units("评分"), (), _units("分以上"))
    rule = SelectionRule(FIND, 1, 3, 0, 0, (1, 2), (_units("求"), _units("、"), _units("的景点。")))
    graph = TrainedSelectionGraph((), {(1, 1): (bounds,), (1, 2): (score,)}, (rule,), {}, {}, {}, {})
    request = graph.match(_units("求票价2-3元、评分4.5分以上的景点。"))
    assert request.conditions == (Condition(1, BETWEEN, 200, 300), Condition(2, GE, 450))
    assert request.layout == ((0, 0, 1), (1, 1, 7), (0, 7, 8), (2, 8, 16), (0, 16, 20))
    assert graph.match(_units("「求票价2-3元、评分4.5分以上的景点。」")) is None
    assert graph.match(_units("求评分4.5分以上、票价2-3元的景点。")) is None
    conflicting = ConditionForm(1, 2, LE, score.prefix, (), score.suffix)
    competition = TrainedSelectionGraph((), {(1, 1): (bounds,), (1, 2): (score, conflicting)},
                                        (rule,), {}, {}, {}, {})
    assert competition.match(_units("求票价2-3元、评分4.5分以上的景点。")) is None


def test_rank_keeps_delivered_members_and_revision_recomputes_conjunction():
    facts = {(1, 1): (200, ()), (2, 1): (200, ()), (3, 1): (300, ()),
             (1, 2): (500, ()), (2, 2): (450, ()), (3, 2): (400, ())}
    facts = {key: (value, pack_record(FACT, (*key, value, 1), (3,))) for key, (value, _) in facts.items()}
    selection = Selection(1, 2, (Condition(1, EQ, 200), Condition(2, GE, 450)))
    graph = SimpleNamespace(facts=facts, postings={
        (1, 1): ((200, 1), (200, 2), (300, 3)), (1, 2): ((400, 3), (450, 2), (500, 1))})
    prior = SimpleNamespace(selection=selection, entities=(1, 2))
    rank = SimpleNamespace(rule=SelectionRule(ORDER, 0, 0, 2, ASCENDING, (), ((),)), conditions=())
    assert _calculate(graph, rank, prior, 50)[1] == (2, 1)
    assert order_entities((2, 1), facts, 1, ASCENDING) == (1, 2)
    assert order_entities((2, 1), facts, 3, ASCENDING) is None
    correction = SimpleNamespace(rule=SelectionRule(REVISE, 0, 0, 0, 0, (1,), ((), ())),
                                 conditions=(Condition(1, EQ, 300),))
    revised = _calculate(graph, correction, prior, 50)
    assert revised[0].conditions == (Condition(1, EQ, 300), Condition(2, GE, 450))
    assert revised[1] == ()
    detail = SimpleNamespace(rule=SelectionRule(DETAIL, 0, 0, 2, 0, (), ((),)), conditions=())
    assert _calculate(graph, detail, prior, 50) is None
    assert _calculate(graph, detail, None, 50) is None


def test_ordered_details_preserve_missing_slot_and_legacy_numeric_unit():
    """同一对象按原序交付，读法竞争或对象未定时维持未决。"""
    score, source, phone_source = 4, (5,) * 32, (9,) * 32
    entities = {1: (3, _units("甲")), 2: (3, _units("乙")), 3: (3, _units("丙"))}
    number = pack_record(FACT, (1, score, 8500, 1), source)
    phone = pack_record(DIRECTORY_VALUE, (1, TELEPHONE, IDENTIFIER, 1), phone_source, _units("010-123456"))
    available = frozenset((domain, field) for domain in (0, 3) for field in (score, ADDRESS, TELEPHONE))
    words = {score: "人均", ADDRESS: "地址", TELEPHONE: "电话"}
    orders = ((score, ADDRESS, TELEPHONE), (TELEPHONE, ADDRESS, score))

    def group(fields, surface_order):
        """构造原序关系，保留相同表面对应多读法的对照。"""
        parts = [(DOMAIN_NAME, (_units("这家餐馆的"),))]
        for index, field in enumerate(surface_order):
            if index:
                parts.append((DETAIL_JOIN, (_units("和"),)))
            parts.append((PROPERTY, (_units(words[field]),)))
        parts.append((CLOSING, (_units("？"),)))
        return detail_group_key(3, fields, parts)

    keys = tuple(group(order, order) for order in orders)
    single = SelectionRule(DETAIL, 0, 0, score, 0, (), (_units("人均多少？"),))
    graph = TrainedSelectionGraph(
        source, {}, (single,), entities, {(1, score): (8500, number)}, {},
        {(score, DETAIL): _units("元"), (DETAIL_INTRO,): _units("已知数值为："), (SEPARATOR,): _units("、"),
         (DETAIL_UNKNOWN,): _units("暂无可靠信息"), (DETAIL_FIELD_SEPARATOR,): _units("。"),
         **{(DETAIL_FIELD_LABEL, field): _units(word + "：") for field, word in words.items()}},
        directory=dict((read_directory_value(phone, entities),)), detail_turns=index_detail_turns(keys, available),
        detail_availability=available,
    )
    prior = SimpleNamespace(selection=Selection(3, 3, (Condition(score, GE, 5000),)), entities=(1,))
    expected = (("85元", "暂无可靠信息", "010-123456"), ("010-123456", "暂无可靠信息", "85元"))
    texts = tuple(_units("这家餐馆的" + "和".join(words[field] for field in order) + "？") for order in orders)
    for raw, order, values, witnesses in zip(texts, orders, expected, ((number, phone), (phone, number)), strict=True):
        request = graph.match(raw)
        assert SelectionRule.from_key(request.rule.key()).detail_fields() == order
        assert _calculate(graph, request, prior, 7) == (prior.selection, (1,), witnesses, 7)
        assert _calculate(graph, request, prior, 6) is None
        slots, surface = _detail_group_surface(graph, 1, order, witnesses, 1)
        assert tuple(slot.filler_surface for slot in slots) == values
        assert slots[0].source_hash != slots[2].source_hash and slots[1].source_hash == 1
        assert surface == "。".join(words[field] + "：" + value for field, value in zip(order, values, strict=True))
        for objects in ((1, 2), (3,)):
            assert _calculate(graph, request, SimpleNamespace(selection=prior.selection, entities=objects), 7) is None
        assert _calculate(graph, request, None, 7) is None
    conflict = group(orders[1], orders[0])
    assert replace(graph, detail_turns=index_detail_turns((*keys, conflict), available)).match(texts[0]) is None
    assert graph.match(_units("「") + texts[0] + _units("」")) is None
    assert graph.match(_units("人均多少？")).rule == single
    assert _single_surface(graph, single, (1,), slots[-1].role, 1)[1] == "已知数值为：85元"


def test_turn_members_preserve_postposed_request_and_disagree_with_conflicting_legacy_reading():
    forms = {(1, 1): (ConditionForm(1, 1, LE, _units("票价"), (), _units("元以下")),),
             (1, 2): (ConditionForm(1, 2, GE, _units("评分"), (), _units("分以上")),)}
    postings = {(1, 1): ((1000, 1),), (1, 2): ((450, 1),)}
    parts = ((OPENING, tuple(sorted((_units("你好"), _units("您好"))))),
             (CONNECTOR, (_units("，"),)), (DOMAIN_NAME, (_units("景点"),)),
             (CONNECTOR, (_units("，"),)), (1, ()), (CONNECTOR, (_units("、"),)), (2, ()),
             (CONNECTOR, (_units("，"),)), (REQUEST_CUE, (_units("请推荐一个"),)),
             (CLOSING, (_units("。"),)))
    turn = read_turn(turn_key(1, 1, parts), forms, postings)
    graph = TrainedSelectionGraph((), forms, (), {}, {}, postings, {}, turns=(turn,))
    raw = _units("您好，景点，票价10元以下、评分4.5分以上，请推荐一个。")
    request = graph.match(raw)
    assert request.conditions == (Condition(1, LE, 1000), Condition(2, GE, 450))
    assert request.links == turn[-1]
    assert tuple(role for role, _, _ in request.layout) == tuple(role for role, _ in parts)
    assert request.layout[0][1] == 0 and request.layout[-1][2] == len(raw)
    assert all(left[2] == right[1] for left, right in zip(request.layout, request.layout[1:]))
    assert graph.match(_units("你好，景点，票价10元以下、评分4.5分以上。")) is None
    assert graph.match(_units("你好，景点，评分4.5分以上、票价10元以下，请推荐一个。")) is None
    assert graph.match(_units("有人说：") + raw) is None
    assert graph.match(raw + _units("不要推荐。")) is None
    legacy = SelectionRule(FIND, 1, 2, 0, 0, request.rule.slots, request.rule.gaps)
    conflict = TrainedSelectionGraph((), forms, (legacy,), {}, {}, postings, {}, turns=(turn,))
    assert conflict.match(raw) is None


def test_learned_outer_clauses_cover_text_without_changing_the_request():
    forms = {(1, 1): (ConditionForm(1, 1, LE, _units("票价"), (), _units("元以下")),)}
    postings = {(1, 1): ((1000, 1),)}
    prefix = LEADING_CLAUSE, ((), _units("您好，"))
    suffix = TRAILING_CLAUSE, ((), _units("，谢谢。"))
    body = ((REQUEST_CUE, (_units("请推荐一个"),)), (1, ()), (DOMAIN_NAME, (_units("的景点"),)))
    turn = read_turn(turn_key(1, 1, (prefix, *body, suffix)), forms, postings)
    graph = TrainedSelectionGraph((), forms, (), {}, {}, postings, {}, turns=(turn,))
    plain = "请推荐一个票价10元以下的景点"
    for raw in (plain, "您好，" + plain, plain + "，谢谢。", "您好，" + plain + "，谢谢。"):
        request = graph.match(_units(raw))
        assert request.conditions == (Condition(1, LE, 1000),)
        assert request.layout[0][1] == 0 and request.layout[-1][2] == len(raw)
        assert all(left[2] == right[1] for left, right in zip(request.layout, request.layout[1:]))
        assert all(start < end for _, start, end in request.layout)
    assert graph.match(_units("您好，" + "据说" + plain)) is None
    assert graph.match(_units("您好，票价10元以下的景点，谢谢。")) is None
    with pytest.raises(ValueError, match="成员词形"):
        read_turn(turn_key(1, 1, (*body, prefix, suffix)), forms, postings)
    with pytest.raises(ValueError, match="成员词形"):
        read_turn(turn_key(1, 1, ((REQUEST_CUE, ((), _units("请推荐一个"))), *body[1:])), forms, postings)


def test_turn_start_index_keeps_optional_opening_and_competing_numeric_reads(monkeypatch):
    form = ConditionForm(1, 2, GE, (), (), _units("分以上"))
    forms, postings = {(1, 2): (form,)}, {(1, 2): ((450, 1),)}
    core = ((2, ()), (DOMAIN_NAME, (_units("的景点"),)), (REQUEST_CUE, (_units("请推荐"),)))
    greeting = LEADING_CLAUSE, ((), _units("您好，"))
    control = OPENING, (_units("再问一下，"),)
    unrelated = tuple(read_turn(turn_key(1, 1, (control, *core, (CLOSING, ((mark,),)))),
                                forms, postings) for mark in range(65, 81))
    absent_suffix = tuple(read_turn(turn_key(1, 1, (*core, (CLOSING, ((mark,),)))),
                                    forms, postings) for mark in range(65, 81))
    supported = read_turn(turn_key(1, 1, (greeting, *core)), forms, postings)
    graph = TrainedSelectionGraph((), forms, (), {}, {}, postings, {},
                                  turns=(*unrelated, *absent_suffix, supported))
    monkeypatch.setattr(trained_selection_graph, "MAX_VISITS", 12)

    bare = _units("4.5分以上的景点请推荐")
    greeted = greeting[1][1] + bare
    for raw in (bare, greeted):
        request = graph.match(raw)
        assert request.conditions == (Condition(2, GE, 450),)
        assert request.layout[-1][2] == len(raw)
    assert graph.match(_units("据说") + bare) is None

    competing = read_turn(turn_key(1, 3, core), forms, postings)
    ambiguous = TrainedSelectionGraph((), forms, (), {}, {}, postings, {}, turns=(*graph.turns, competing))
    assert ambiguous.match(bare) is None
    assert ambiguous.match(greeted).rule.limit == 1


def test_condition_group_binding_reuses_an_ordered_integer_subsequence():
    """条件组跨问式挂载时保留字段次序并重新通过整轮校验。"""
    forms = {
        (1, 1): (ConditionForm(1, 1, GE, _units("评分"), (), _units("分以上")),),
        (1, 2): (ConditionForm(1, 2, LE, _units("门票"), (), _units("元以下")),),
    }
    postings = {(1, 1): ((450, 1),), (1, 2): ((1000, 1),)}
    cue, domain, end = ((REQUEST_CUE, (_units("找"),)), (DOMAIN_NAME, (_units("的景点"),)),
                        (CLOSING, (_units("。"),)))
    body = (cue, (1, ()), domain, end)
    reference = DISPLAYED_REFERENCE, (_units("这些景点中"),)
    nearby = (ANCHOR_NAME, ()), (NEARBY_CUE, (_units("附近"),))
    keys = (turn_key(1, 1, body), nearby_turn_key(1, 1, 0, (*nearby, *body)),
            displayed_turn_key(1, 1, 0, 0, (reference, *body)))
    bases = tuple(read_turn(key, forms, postings) for key in keys)
    group_key = condition_group_key(1, (
        (2, ()), (CONNECTOR, (_units("且"),)), (1, ()),
    ))
    bindings = tuple(condition_binding_key(base[3], relation_digest(group_key)) for base in bases)
    derived = read_condition_bindings(tuple(zip(keys, bases, strict=True)), (group_key,), bindings, forms, postings)
    parent = TrainedSelectionGraph((), forms, (), {9: (2, _units("甲酒店"))}, {}, postings, {},
                                   turns=bases[:1], nearby_turns=bases[1:2], displayed_turns=bases[2:])
    graph = replace(parent, condition_turns=derived)
    old = _units("找评分4分以上的景点。")
    assert graph.match(old).key() == parent.match(old).key()
    for prefix, scoped, displayed in (("", (), ()), ("甲酒店附近", (0, 9), ()),
                                      ("这些景点中", (), (0, 0))):
        raw = _units(prefix + "找门票20元以下且评分4分以上的景点。")
        assert parent.match(raw) is None
        request = graph.match(raw)
        assert request.conditions == (Condition(2, LE, 2000), Condition(1, GE, 400))
        assert (request.nearby, request.displayed) == (scoped, displayed)
    assert graph.match(_units("找评分4分以上且门票20元以下的景点。")) is None

    foreign = condition_group_key(2, ((2, ()),))
    bad = condition_binding_key(bases[0][3], relation_digest(foreign))
    with pytest.raises(ValueError, match="同域"):
        read_condition_bindings(((keys[0], bases[0]),), (foreign,), (bad,), forms, postings)


def test_mixed_turn_preserves_membership_order_and_skips_impossible_layouts(monkeypatch):
    domain, field = 2, FACILITIES
    source = (5,) * 32
    entities = {entity: (domain, _units(name)) for entity, name in ((1, "甲"), (2, "乙"))}
    values = tuple(pack_record(TYPED_VALUE, (index, domain, field, MEMBER_OF), _units(word))
                   for index, word in ((1, "设施甲"), (2, "设施乙")))
    rows = tuple(pack_record(TYPED_FACT, (entity, field, member, entity, position), source)
                 for entity, member, position in ((1, 1, 2), (1, 2, 1), (2, 2, 1)))
    forms, facts = {}, {(1, 1): (460, pack_record(FACT, (1, 1, 460, 1), source)),
                        (2, 1): (500, pack_record(FACT, (2, 1, 500, 2), source))}
    postings = {(domain, 1): ((460, 1), (500, 2))}
    identities, witnesses, typed_index = read_typed_values(values, rows, entities, postings)
    postings.update((scope, tuple(sorted(items))) for scope, items in typed_index.items())
    boundaries = tuple(pack_record(TYPED_FORM, (domain, field, MEMBER_OF, position), _units(prefix), ())
                       for position, prefix in enumerate(("有", "和")))
    aliases = tuple(pack_record(TYPED_ALIAS, (index,), _units(word))
                    for index, word in ((1, "设施甲"), (2, "设施乙")))
    forms.update(read_typed_forms(boundaries, aliases, identities))
    forms[domain, 1] = (ConditionForm(domain, 1, GE, _units("评分"), (), _units("分以上")),)
    head = (REQUEST_CUE, (_units("找"),)), (1, ())
    hotel = DOMAIN_NAME, (_units("酒店"),)
    members = (field, ()), (field, ())
    mixed = read_turn(turn_key(domain, 1, (*head, *members, hotel)), forms, postings)
    extras = tuple(read_turn(turn_key(domain, 1, (*head, *members, hotel, (CLOSING, ((mark,),)))),
                             forms, postings) for mark in range(65, 97))
    plain = read_turn(turn_key(domain, 1, (*head, hotel)), forms, postings)
    graph = TrainedSelectionGraph(source, forms, (), entities, facts, postings, {},
                                  turns=(mixed, *extras, plain), typed_witnesses=witnesses)
    with monkeypatch.context() as limits:
        limits.setattr(trained_selection_graph, "MAX_VISITS", 8)
        assert graph.match(_units("找评分4分以上酒店")).conditions == (Condition(1, GE, 400),)
    raw = _units("找评分4分以上有设施甲和设施乙酒店")
    request = graph.match(raw)
    assert tuple(item.field for item in request.conditions) == (1, field, field)
    result = _calculate(graph, request, None, 20)
    assert result[1:3] == ((1,), (facts[1, 1][1], *rows[:2]))
    assert result[0].revise(Condition(field, MEMBER_OF, 1)) is None
    assert result[0].revise(Condition(1, GE, 480)).conditions[1:] == request.conditions[1:]
    assert graph.match(_units("找评分4分以上和设施甲有设施乙酒店")) is None


def test_nearby_uses_full_ordered_relation_and_keeps_revision_inside_it():
    """邻接筛选先查完整边，保留原序并拒绝缺失或竞争的来源。"""
    source = (7,) * 32
    entities = {1: (2, _units("甲酒店")), **{node: (3, (20000 + node,)) for node in range(2, 13)}}
    scores = {2: 500, 3: 480, 4: 490, **dict.fromkeys(range(5, 13), 300)}
    facts = {(node, 1): (value, pack_record(FACT, (node, 1, value, node), source))
             for node, value in scores.items()}
    postings = {(3, 1): tuple(sorted((value, node) for node, value in scores.items()))}
    forms = {(3, 1): (ConditionForm(3, 1, GE, _units("评分"), (), _units("分以上")),)}
    tail = ((NEARBY_CUE, (_units("附近"),)), (REQUEST_CUE, (_units("找"),)), (1, ()),
            (DOMAIN_NAME, (_units("的餐馆"),)))
    named = nearby_turn_key(3, 2, 0, ((ANCHOR_NAME, ()), *tail))
    reference = nearby_turn_key(3, 2, 2, ((ANCHOR_REFERENCE, (_units("这家酒店"),)), *tail))
    edge = pack_record(DIRECTORY_VALUE, (1, NEARBY_RESTAURANT, ENTITY_LIST, 1),
                       source, (*range(5, 13), 4, 3))
    directory = dict((read_directory_value(edge, entities),))
    graph = TrainedSelectionGraph(source, forms, (), entities, facts, postings, {}, directory=directory,
                                  nearby_turns=tuple(read_turn(key, forms, postings) for key in (named, reference)))
    query = graph.match(_units("甲酒店附近找评分4分以上的餐馆"))
    selection, objects, evidence, reads = _calculate(graph, query, None, 30)
    assert query.nearby == (0, 1) and not query.needs_previous()
    assert selection.anchor == 1 and objects == (4, 3)
    assert evidence == (edge, facts[4, 1][1], facts[3, 1][1]) and reads == 25
    assert _calculate(graph, query, None, reads - 1) is None
    mention = graph.match(_units("这家酒店附近找评分4分以上的餐馆"))
    assert mention.needs_previous() and mention.nearby == (2, 0)
    assert _calculate(graph, mention, SimpleNamespace(entities=(1,)), 30)[1] == objects
    for previous in (None, SimpleNamespace(entities=(1, 2)), SimpleNamespace(entities=(2,))):
        assert _calculate(graph, mention, previous, 30) is None
    assert graph.match(_units("「甲酒店附近找评分4分以上的餐馆」")) is None
    duplicate = replace(graph, entities={**entities, 20: (1, _units("甲酒店"))})
    assert duplicate.match(_units("甲酒店附近找评分4分以上的餐馆")) is None
    revision = SimpleNamespace(rule=SelectionRule(REVISE, 0, 0, 0, 0, (1,), ((), ())),
                               conditions=(Condition(1, GE, 490),))
    prior = SimpleNamespace(selection=selection, entities=objects)
    revised = _calculate(graph, revision, prior, 30)
    assert revised[0].anchor == 1 and revised[1] == (4,)
    assert _calculate(replace(graph, directory={}), query, None, 30) is None
    incomplete = pack_record(DIRECTORY_VALUE, (1, NEARBY_RESTAURANT, ENTITY_LIST, 1), source, (0, 5))
    graph = replace(graph, directory=dict((read_directory_value(incomplete, entities),)))
    assert _calculate(graph, query, None, 30) is None


def _selection_turn(graph, memory, raw, expected, *, resume=False):
    """构造已消费 O/H/E 的查询，模拟实际送达后登记。"""
    memory.user_selection_hypothesis = partial(selection_hypothesis, graph)
    turn = memory.append(raw, speaker_kind=1)
    observation = memory.intake.result_for_source(turn.source).observation_ref
    request, current = _read_input(graph, memory, observation)
    prior = previous_selection(graph, memory, observation, request=request)
    assert (prior is not None) == resume
    active = (current, prior.inputs) if prior is not None else (current,)
    roots = tuple(QueryRoot(space, (space,), ROOT_EMPTY, 1) for space in (1, 3))
    roots += tuple(QueryRoot(SPACE_MEMORY, row.observation_key, ROOT_EMPTY, 1)
                   for group in active for row in group.observations)
    evidence = tuple(EvidenceEntry(row.source_ref, row.hypothesis_key, space=SPACE_MEMORY,
                                   evidence_key=row.evidence_key)
                     for group in active for row in group.evidence)
    state, generation, value = build_selection(graph, memory, observation,
                                                QueryState((7,), roots=roots, evidence=evidence))
    assert value["kind"] == 13
    assert generation.response_plan.surface() == expected
    generation.response_plan.stable_key()
    record_generic_response_delivery(memory, state, generation, selection_graph=graph)
    return request, prior


def test_delivery_reopens_same_task_with_original_user_evidence(tmp_path):
    source = (5,) * 32
    form = ConditionForm(1, 2, GE, _units("评分"), (), _units("分以上"))
    find = SelectionRule(FIND, 1, 3, 0, 0, (2,), (_units("找"), _units("的景点。")))
    rank = SelectionRule(ORDER, 0, 0, 2, ASCENDING, (), (_units("升序。"),))
    graph = TrainedSelectionGraph(
        source, {(1, 2): (form,)}, (find, rank), {1: (1, _units("乙")), 2: (1, _units("甲"))},
        {(entity, 2): (value, pack_record(FACT, (entity, 2, value, entity), source))
         for entity, value in ((1, 500), (2, 450))},
        {(1, 2): ((450, 2), (500, 1))},
        {(INTRO,): _units("结果 "), (SEPARATOR,): _units("、"), (EMPTY,): _units("暂无"),
         (DETAIL_INTRO,): _units("数值 ")},
    )
    path = tmp_path / "selection-session.sqlite3"
    projector = TrainedInputStructureProjector(())

    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _selection_turn(graph, memory, "找评分4分以上的景点。", "结果 乙、甲")
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _selection_turn(graph, memory, "升序。", "结果 甲、乙", resume=True)


def test_attribute_clauses_reopen_only_delivered_object_across_restarts(tmp_path):
    """具名事实连续承接，跨域、缺值、排序及间隔回复均无法借用对象。"""
    identity = (7,) * 32
    entities = {1: (2, _units("甲宾馆")), 2: (2, _units("乙宾馆"))}
    directory = dict(read_directory_value(pack_record(DIRECTORY_VALUE, (node, field, kind, node),
                                                     identity, _units(raw)), entities)
                     for node, field, kind, raw in ((1, TELEPHONE, IDENTIFIER, "010-12345678"),
                                                    (2, TELEPHONE, IDENTIFIER, "010-87654321"),
                                                    (1, ADDRESS, TEXT, "甲路1号")))
    score = 1
    facts = {(1, score): (475, pack_record(FACT, (1, score, 475, 1), identity))}
    words = ((TELEPHONE, "电话"), (ADDRESS, "地址"), (score, "评分"))
    available = frozenset({(domain, field) for domain in (0, 2) for field, _ in words} | {(1, ADDRESS)})
    end = ((CLOSING, (_units("？"),)),)
    clauses = tuple(property_clause_key(domain, field, 1, (*head, (PROPERTY, (_units(word),)), *end))
                    for field, word in words for domain, head in ((0, ()), (2, ((ANCHOR_NAME, ()),))))
    clauses += (property_clause_key(1, ADDRESS, 1, (
        (DOMAIN_NAME, (_units("这个景点的"),)), (PROPERTY, (_units("地址"),)), *end)),)
    graph = TrainedSelectionGraph(
        identity, {}, (SelectionRule(ORDER, 0, 0, score, ASCENDING, (), (_units("升序。"),)),),
        entities, facts, {}, {(SEPARATOR,): _units("、"), (DETAIL_FIELD_SEPARATOR,): _units("。"),
                              (DETAIL_UNKNOWN,): _units("暂无可靠信息"), (score, DETAIL): _units("分"),
                              **{(DETAIL_FIELD_LABEL, field): _units(word + "：") for field, word in words}},
        directory=directory, detail_availability=available,
        attribute_clauses=index_property_clauses(clauses, (), available),
        attribute_openings=index_attribute_openings((pack_record(OPENING, _units("好的，")),)),
    )
    raw = "好的，甲宾馆电话？"
    assert graph.match(_units(raw)).layout == ((OPENING, 0, 3), (ANCHOR_NAME, 3, 6),
                                               (PROPERTY, 6, 8), (CLOSING, 8, 9))
    for unrelated in ("‘甲宾馆电话？’", "否认甲宾馆电话？", "甲宾馆或乙宾馆电话？", "甲宾馆电话？行吗"):
        assert graph.match(_units(unrelated)) is None
    ambiguous = replace(graph, entities={**entities, 3: entities[1]})
    assert ambiguous.match(_units(raw)) is None
    path = tmp_path / "attribute-session.sqlite3"
    projector = TrainedInputStructureProjector(())
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _selection_turn(graph, memory, raw, "电话：010-12345678")
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _, prior = _selection_turn(graph, memory, "地址？", "地址：甲路1号", resume=True)
        assert prior.selection is None and prior.entities == (1,)
        assert _calculate(graph, graph.match(_units("这个景点的地址？")), prior, 50) is None
        assert _calculate(graph, graph.match(_units("升序。")), prior, 50) is None
        assert _calculate(graph, graph.match(_units("地址？")), replace(prior, entities=(2,)), 50) is None
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _selection_turn(graph, memory, "评分？", "评分：4.75分", resume=True)
        _selection_turn(graph, memory, "电话？", "电话：010-12345678", resume=True)
        memory.append("谢谢。", speaker_kind=1)
        memory.append("不客气。", speaker_kind=2)
        turn = memory.append("地址？", speaker_kind=1)
        observation = memory.intake.result_for_source(turn.source).observation_ref
        assert previous_selection(graph, memory, observation, request=graph.match(_units("地址？"))) is None


def test_named_description_and_same_turn_introduction_reuse_the_bound_object(tmp_path, monkeypatch):
    """同指部件保留原序，不能更换显式对象、跨域或授权引述。"""
    source = (7,) * 32
    entities = {1: (2, _units("甲旅店")), 2: (2, _units("乙旅店")), 3: (1, _units("丙园"))}
    values = (pack_record(DIRECTORY_VALUE, (1, ADDRESS, TEXT, 1), source, _units("甲路1号")),
              pack_record(DIRECTORY_VALUE, (1, TELEPHONE, IDENTIFIER, 1), source, _units("010-55550100")))
    directory = dict(read_directory_value(value, entities) for value in values)
    available = frozenset((domain, field) for domain in (0, 1, 2) for field in (ADDRESS, TELEPHONE))
    normal = ((PROPERTY, (_units("地址"),)), (CLOSING, (_units("？"),)))
    records = (
        property_clause_key(2, ADDRESS, 1, ((ANCHOR_NAME, ()), *normal)),
        property_clause_key(1, ADDRESS, 1, ((DOMAIN_NAME, (_units("这个景点的"),)), *normal)),
        property_clause_key(0, ADDRESS, 1, ((REFERENCE, (_units("它的"),)), *normal)),
        property_clause_key(0, TELEPHONE, 1, ((PROPERTY, (_units("电话"),)), normal[-1])),
    )
    clauses = index_property_clauses(records, (), available)
    desc = description_key(2, PROPERTY, _units("这家旅店的"))
    intro = introduction_key(2, REFERENCE, _units("就去"), _units("吧，"))
    wrong = introduction_key(2, DOMAIN_NAME, _units("就去"), _units("吧，"))
    with pytest.raises(ValueError, match="回指角色"):
        index_attribute_subjects((desc,), (wrong,), clauses, {1, 2})
    subjects = index_attribute_subjects((desc,), (intro,), clauses, {1, 2})
    graph = TrainedSelectionGraph(
        source, {}, (), entities, {}, {}, {(DETAIL_FIELD_LABEL, ADDRESS): _units("地址："),
                                           (DETAIL_FIELD_LABEL, TELEPHONE): _units("电话："),
                                           (DETAIL_FIELD_SEPARATOR,): _units("。"), (SEPARATOR,): _units("、")},
        directory=directory, detail_availability=available, attribute_clauses=clauses,
        attribute_subjects=(clauses, subjects),
    )
    described = "甲旅店这家旅店的地址？"
    introduced = "就去甲旅店吧，它的地址？"
    original_match = trained_selection_graph.match_attribute_clauses
    routes = []

    def track_match(graph, clauses, openings, units, remaining, **kwargs):
        routes.append(bool(kwargs.get("subjects")))
        return original_match(graph, clauses, openings, units, remaining, **kwargs)

    monkeypatch.setattr(trained_selection_graph, "match_attribute_clauses", track_match)
    assert graph.match(_units(described)).subject == 1
    assert routes == [True]
    monkeypatch.setattr(trained_selection_graph, "match_attribute_clauses", original_match)
    for text, roles in ((described, (ANCHOR_NAME, SUBJECT_DESCRIPTION, PROPERTY, CLOSING)),
                        (introduced, (INTRODUCTION_CUE, ANCHOR_NAME, INTRODUCTION_BOUNDARY,
                                      REFERENCE, PROPERTY, CLOSING))):
        request = graph.match(_units(text))
        assert request.subject == 1 and request.rule.detail_fields() == (ADDRESS,)
        assert tuple(role for role, *_ in request.layout) == roles
        assert len(unpack_record(request.links, PROPERTY_CHAIN)) == 2
        assert replace(graph, attribute_subjects=None).match(_units(text)) is None
    for conflicting in ("甲旅店这个景点的地址？", "丙园这家旅店的地址？", "就去甲旅店吧，这个景点的地址？",
                        "就去甲旅店吧，乙旅店地址？", "不想去甲旅店吧，它的地址？", "「就去甲旅店吧，它的地址？」",
                        "这家旅店的甲旅店地址？", "就去甲旅店吧，它的地址？还是算了。"):
        assert graph.match(_units(conflicting)) is None
    duplicate = replace(graph, entities={**entities, 4: (1, entities[1][1])})
    assert all(duplicate.match(_units(text)) is None for text in (described, introduced))
    overlapping = replace(graph, entities={**entities, 4: (1, _units("甲旅店这家"))})
    assert overlapping.match(_units(described)) is None
    assert match_attribute_clauses(graph, clauses, {}, _units(introduced), 1, subjects=subjects) == (None, 0)
    projector = TrainedInputStructureProjector(())
    session = tmp_path / "same-turn.sqlite3"
    with TrainedDialogueMemoryGraph(session, input_projector=projector) as memory:
        _selection_turn(graph, memory, introduced, "地址：甲路1号")
    with TrainedDialogueMemoryGraph(session, input_projector=projector) as memory:
        _, prior = _selection_turn(graph, memory, "电话？", "电话：010-55550100", resume=True)
        assert prior.entities == (1,)


def test_single_directory_clause_delivers_a_list_for_cold_followup(tmp_path):
    """单分句与并列请求使用同一列表证明，重启后只在展示成员中求交。"""
    source = (7,) * 32
    field = NEARBY_RESTAURANT
    utterance = "甲酒店附近有哪些餐馆呢？"
    members = (3, 2)
    entities = {node: (domain, _units(name))
                for node, domain, name in ((1, 2, "甲酒店"), (2, 3, "乙餐馆"), (3, 3, "丙餐馆"), (4, 3, "丁餐馆"))}
    directory = dict((read_directory_value(
        pack_record(DIRECTORY_VALUE, (1, field, ENTITY_LIST, 1), source, members), entities),))
    clause = property_clause_key(2, field, 1, (
        (ANCHOR_NAME, ()), (VICINITY, (_units("附近"),)), (REQUEST_CUE, (_units("有哪些"),)),
        (PROPERTY, (_units("餐馆"),)), (CLOSING, (_units("呢？"),)),
    ))
    available = frozenset({(2, field)})
    forms = {(3, 1): (ConditionForm(3, 1, GE, _units("评分"), (), _units("分以上")),)}
    postings = {(3, 1): ((420, 2), (480, 3), (500, 4))}
    facts = {(node, 1): (value, pack_record(FACT, (node, 1, value, node), source))
             for value, node in postings[3, 1]}
    displayed = displayed_turn_key(3, 2, 0, 2, (
        (DISPLAYED_REFERENCE, (_units("这两家餐馆"),)), (REQUEST_CUE, (_units("找"),)),
        (1, ()), (CLOSING, (_units("。"),)),
    ))
    graph = TrainedSelectionGraph(
        source, forms, (), entities, facts, postings,
        {(INTRO,): _units("结果 "), (SEPARATOR,): _units("、"), (EMPTY,): _units("暂无"),
         (DETAIL_FIELD_LABEL, field): _units("周边餐馆："), (DETAIL_FIELD_SEPARATOR,): _units("。")},
        directory=directory, detail_availability=available,
        displayed_turns=(read_turn(displayed, forms, postings),),
        directory_clauses=index_property_clauses((clause,), (), available),
    )
    assert replace(graph, directory_clauses=None).match(_units(utterance)) is None
    assert graph.match(_units(utterance.removeprefix("甲酒店"))) is None
    assert graph.match(_units(utterance + "电话？")) is None
    ambiguous = replace(graph, entities={**entities, 5: (3, _units("甲酒店"))})
    assert ambiguous.match(_units(utterance)) is None
    path = tmp_path / "directory-clause.sqlite3"
    projector = TrainedInputStructureProjector(())
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        request, _ = _selection_turn(graph, memory, utterance, "周边餐馆：丙餐馆、乙餐馆")
        assert request.subject == 1 and request.rule.detail_fields() == (field,)
        assert SelectionRule.from_key(request.rule.key()) == request.rule
        assert len(unpack_record(request.links, PROPERTY_CHAIN)) == 1
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _, prior = _selection_turn(graph, memory, "这两家餐馆找评分4.5分以上。", "结果 丙餐馆", resume=True)
        listing, = prior.lists
        assert (listing.source, listing.field, listing.members) == (1, field, members)


def test_displayed_selection_reopens_only_visible_ordered_members_and_revises_within_them(tmp_path):
    """核对具名列表交付、冷恢复、竞争裁决及原展示范围。"""
    source = (7,) * 32
    entities = {1: (2, _units("甲酒店")), **{node: (3, _units(f"餐{node}")) for node in range(2, 11)}}
    edge = (4, 2, 3, 5, 6, 7, 8, 9, 10)
    members = edge[:-1]
    fields = (TELEPHONE, NEARBY_RESTAURANT)
    directory_keys = (
        pack_record(DIRECTORY_VALUE, (1, TELEPHONE, IDENTIFIER, 1), source, _units("010-123456")),
        pack_record(DIRECTORY_VALUE, (1, NEARBY_RESTAURANT, ENTITY_LIST, 1), source, edge),
    )
    directory = dict(read_directory_value(key, entities) for key in directory_keys)
    scoped_detail = named_detail_key(2, fields, (
        (ANCHOR_NAME, ()), (PROPERTY, (_units("电话"),)), (DETAIL_JOIN, (_units("？"),)),
        (VICINITY, (_units("附近"),)), (PROPERTY, (_units("餐馆"),)), (CLOSING, (_units("？"),)),
    ))
    available = frozenset((2, field) for field in fields)
    forms = {(3, 1): (ConditionForm(3, 1, GE, _units("评分"), (), _units("分以上")),),
             (0, 1): (ConditionForm(0, 1, LE, _units("评分"), (), _units("分以下")),)}
    scores = {2: 470, 3: 410, 4: 500, 10: 520, **dict.fromkeys(range(5, 10), 390)}
    postings = {(3, 1): tuple(sorted((value, node) for node, value in scores.items()))}
    displayed = displayed_turn_key(3, 2, 1, 0, (
        (DISPLAYED_REFERENCE, (_units("这些附近的餐馆"),)), (REQUEST_CUE, (_units("找"),)),
        (1, ()), (CLOSING, (_units("。"),)),
    ))
    revise = SelectionRule(REVISE, 0, 0, 0, 0, (1,), (_units("改成"), _units("。")))
    graph = TrainedSelectionGraph(
        source, forms, (revise,), entities,
        {(node, 1): (value, pack_record(FACT, (node, 1, value, node), source))
         for node, value in scores.items()},
        postings,
        {(INTRO,): _units("结果 "), (SEPARATOR,): _units("、"), (EMPTY,): _units("暂无"),
         (DETAIL_FIELD_SEPARATOR,): _units("。"),
         (DETAIL_FIELD_LABEL, TELEPHONE): _units("电话："), (DETAIL_FIELD_LABEL, NEARBY_RESTAURANT): _units("周边餐馆："),
         (DETAIL_PARTIAL,): _units("（部分条目）")},
        directory=directory, detail_turns=index_detail_turns((scoped_detail,), available),
        detail_availability=available, displayed_turns=(read_turn(displayed, forms, postings),),
    )
    path = tmp_path / "displayed-session.sqlite3"
    named = "甲酒店电话？附近餐馆？"
    listed = "电话：010-123456。周边餐馆：" + "、".join(f"餐{node}" for node in members) + "（部分条目）"
    followup = "这些附近的餐馆找评分4.5分以上。"
    counted = displayed_turn_key(3, 2, 0, 2, (
        (DISPLAYED_REFERENCE, (_units("这两家餐馆"),)), (REQUEST_CUE, (_units("找"),)),
        (1, ()), (CLOSING, (_units("。"),)),
    ))
    old_read = graph.match(_units(followup))
    graph = replace(graph, displayed_extensions=(read_turn(counted, forms, postings),))
    assert graph.match(_units(followup)).key() == old_read.key()
    counted_read = graph.match(_units("这两家餐馆找评分4.5分以上。"))
    assert counted_read.displayed == (0, 2)
    assert graph.match(_units("这两家酒店找评分4.5分以上。")) is None
    assert _calculate(graph, counted_read, None, 50) is None
    projector = TrainedInputStructureProjector(())
    assert graph.match(_units("甲酒店分店电话？附近餐馆？")) is None
    ambiguous = replace(graph, entities={**entities, 11: (1, _units("甲酒店"))})
    assert ambiguous.match(_units(named)) is None
    assert _calculate(graph, graph.match(_units(followup)), None, 50) is None
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        request, _ = _selection_turn(graph, memory, named, listed)
        assert request.subject == 1 and request.rule.detail_fields() == fields
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        request, prior = _selection_turn(graph, memory, followup, "结果 餐4、餐2", resume=True)
        listing, = prior.lists
        assert (listing.source, listing.field, listing.members) == (1, NEARBY_RESTAURANT, members)
        for options in ((), (replace(listing, domain=1),), (listing, replace(listing, source=11))):
            assert _calculate(graph, request, replace(prior, lists=options), 50) is None
        assert _calculate(graph, replace(request, displayed=(1, 2)), prior, 50) is None
        assert _calculate(graph, counted_read, prior, 50) is None
        pair = replace(listing, members=(4, 2))
        assert _calculate(graph, counted_read, replace(prior, lists=(pair,)), 50)[1] == (4, 2)
        assert _calculate(graph, counted_read, replace(prior, lists=(listing, pair)), 50) is None
        omitted = graph.match(_units("这些附近的餐馆找评分5.1分以上。"))
        assert _calculate(graph, omitted, prior, 50)[1] == ()
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _, prior = _selection_turn(graph, memory, "改成评分4.2分以下。", "结果 餐3、餐5", resume=True)
        assert prior.selection.pool == members and prior.entities == (4, 2)

    # 显式回指和省略对象共用前轮唯一展示对象，地址缺值保留在原位。
    compound_fields = (ADDRESS, NEARBY_RESTAURANT)
    tail = (
        (PROPERTY, (_units("地址"),)), (DETAIL_JOIN, (_units("？"),)),
        (VICINITY, (_units("附近"),)), (PROPERTY, (_units("餐馆"),)), (CLOSING, (_units("？"),)),
    )
    available |= frozenset((scope, field) for scope in (0, 2) for field in compound_fields)
    compound = (
        compound_detail_key(0, compound_fields, tail),
        compound_detail_key(0, compound_fields, ((REFERENCE, (_units("这家"),)), *tail)),
        compound_detail_key(2, compound_fields, ((DOMAIN_NAME, (_units("这家酒店"),)), *tail)),
    )
    bad = compound_detail_key(2, compound_fields, ((REFERENCE, (_units("这家"),)), *tail))
    with pytest.raises(ValueError, match="作用域"):
        read_detail_turn(bad, available)
    hotel_fact = pack_record(FACT, (1, 1, 470, 1), source)
    hotel_find = SelectionRule(FIND, 2, 1, 0, 0, (1,), (_units("找"), _units("的酒店。")))
    graph = replace(graph, rules=(*graph.rules, hotel_find),
                    forms={**graph.forms, (2, 1): (replace(forms[3, 1][0], domain=2),)},
                    facts={**graph.facts, (1, 1): (470, hotel_fact)},
                    postings={**graph.postings, (2, 1): ((470, 1),)},
                    presentation={**graph.presentation, (DETAIL_FIELD_LABEL, ADDRESS): _units("地址："),
                                  (DETAIL_UNKNOWN,): _units("暂无可靠信息")},
                    detail_availability=available, compound_details=index_detail_turns(compound, available))
    carried = "这家酒店地址？附近餐馆？"
    for raw, domain in (("地址？附近餐馆？", 0), ("这家地址？附近餐馆？", 0), (carried, 2)):
        query = graph.match(_units(raw))
        assert query.subject == 0 and query.rule.domain == domain and query.needs_previous()
        assert query.rule.detail_fields() == compound_fields and _calculate(graph, query, None, 50) is None
        condition = (Condition(1, GE, 400),)
        for delivery in (SimpleNamespace(selection=Selection(2, 2, condition), entities=(1, 2)),
                         SimpleNamespace(selection=Selection(3, 1, condition), entities=(2,))):
            assert _calculate(graph, query, delivery, 50) is None
    assert graph.match(_units("这家酒店地址？餐馆？")) is None
    path = tmp_path / "carried-list.sqlite3"
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _selection_turn(graph, memory, "找评分4分以上的酒店。", "结果 甲酒店")
        _selection_turn(graph, memory, carried, listed.replace("电话：010-123456", "地址：暂无可靠信息"),
                        resume=True)
    with TrainedDialogueMemoryGraph(path, input_projector=projector) as memory:
        _, prior = _selection_turn(graph, memory, followup, "结果 餐4、餐2", resume=True)
        assert tuple((row.source, row.field, row.members) for row in prior.lists) == (
            (1, NEARBY_RESTAURANT, members),)
