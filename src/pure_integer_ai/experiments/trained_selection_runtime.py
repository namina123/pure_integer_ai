"""把已训练的条件图接入当前 O/H/E、求值、生成与交付。"""

from dataclasses import dataclass, replace

from pure_integer_ai.cognition.shared.hypothesis import EVIDENCE_UNKNOWN
from pure_integer_ai.cognition.shared.identity import OBJECT_STRUCTURE_CONCEPT, ObjectIdentity
from pure_integer_ai.cognition.shared.memory_event import MemoryObjectRef
from pure_integer_ai.cognition.shared.memory_record_identity import observation_reference_source
from pure_integer_ai.cognition.shared.query_driver import unvisited_frontier
from pure_integer_ai.cognition.shared.query_state import (
    ROOT_PENDING, SPACE_CORE, SPACE_MEMORY, TERMINATION_BUDGET_EXHAUSTED, TERMINATION_OPERATION_RESULT,
    BindingEntry, EvidenceEntry,
)
from pure_integer_ai.cognition.shared.response_plan import (
    ResponsePlan, ResponseRealization, ResponseSlot, response_act_identity,
)
from pure_integer_ai.cognition.shared.selection_program import (
    CATEGORY, DETAIL, FIND, ORDER, PREFERENCE_POSITIONS, REVISE, Condition, Selection,
    fixed_units, intersect_conditions, order_entities,
)
from pure_integer_ai.cognition.understanding.memory_intake import HypothesisIntakeDraft
from pure_integer_ai.cognition.understanding.query_input_structure import STRUCTURE_CLOSED
from pure_integer_ai.cognition.understanding.query_memory_candidates import (
    MEMORY_CANDIDATE_VERSION, MEMORY_CATEGORY_SELECTION,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.cognition.understanding.query_relation_coverage import has_uncovered_closed_relation_modifier
from pure_integer_ai.experiments.trained_dialogue_memory_graph import MemoryActiveStructures
from pure_integer_ai.experiments.trained_property_repair import evidence_keys, repair_scope
from pure_integer_ai.experiments.trained_response_delivery import (
    DELIVERY_PROOF_IDENTITY, GenericResponseGeneration, read_delivery_proof,
)
from pure_integer_ai.experiments.trained_selection_details import DISPLAYED_LIST, NEARBY_FIELDS, TARGET_DOMAINS
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, DETAIL_FIELD_SEPARATOR, DETAIL_INTRO, DETAIL_PARTIAL, DETAIL_UNKNOWN, EMPTY, FACT, INTRO,
    PREFERENCE_INTRO, SEPARATOR, SelectionRequest,
)
from pure_integer_ai.experiments.trained_selection_turns import DISPLAYED_SCOPE


SIGNAL, PROOF, ACTIVE, OUTPUT = range(93408, 93412)


def selection_request(graph, structure):
    """独立操作或断言已经占据完整作用域时，保留既有消费路径。"""
    return graph.match(structure.token_values) if repair_scope(structure) else None


def selection_query_view(graph, structure):
    """完整筛选读法排除局部关系投影，保留有完整作用域的独立关系。"""
    if selection_request(graph, structure) is None:
        return structure
    closed = any(item.state == STRUCTURE_CLOSED and item.required_open == 0
                 and item.required_count == item.support_count and item.role_coverage > 0
                 and item.conflict_count == 0 for item in structure.relation_candidates)
    if closed and not has_uncovered_closed_relation_modifier(structure):
        return structure
    return replace(structure, semantic_candidates=(), relation_candidates=(), carrier_candidates=(),
                   concept_links=(), concept_routes=(), open_relations=(), discourse_gaps=())


def _signal(graph, source, request):
    return pack_record(SIGNAL, graph.identity, source.stable_key(), request.key())


def _candidate(signal):
    return pack_record(MEMORY_CANDIDATE_VERSION, (MEMORY_CATEGORY_SELECTION,), signal)


def selection_hypothesis(graph, structure, source):
    """为完整条件或操作读法写入本轮有来源的开放假设。"""
    request = selection_request(graph, structure)
    if request is None:
        return None
    signal = _signal(graph, source, request)
    return HypothesisIntakeDraft(signal, (SIGNAL,), _candidate(signal), signal, EVIDENCE_UNKNOWN,
                                 reason_key=(SIGNAL,), detail=signal)


def _read_input(graph, memory, observation):
    """从原用户观察重读精确跨度和候选，并核对同源的 O/H/E。"""
    if observation is None:
        return None
    source = observation_reference_source(observation)
    if source.owner != memory.owner or source.source_id != memory.source_id:
        return None
    active = memory.active_structures(candidate_keys=(), observation_refs=(observation,), context_depth_limit=0)
    observed = tuple(row for row in active.observations
                     if row.observation_key == observation.stable_key() and row.speaker_kind == 1)
    hypotheses = tuple(row for row in active.hypotheses
                       if row.observation_key == observation.stable_key() and row.hypothesis_kind == (SIGNAL,))
    if len(observed) != 1 or len(hypotheses) != 1:
        return None
    observed, = observed
    hypothesis, = hypotheses
    evidence = tuple(row for row in active.evidence if row.hypothesis_key == hypothesis.hypothesis_key)
    record = memory.intake.source_intake.repository.read(observed.source_hash)
    if record.source_key != source.stable_key() or len(evidence) != 1:
        return None
    request = graph.match(tuple(map(ord, record.raw_text)))
    if request is None:
        return None
    signal = _signal(graph, source, request)
    if (hypothesis.candidate_key != _candidate(signal) or evidence[0].detail != signal
            or evidence[0].stance != EVIDENCE_UNKNOWN or evidence[0].source_ref != observed.source_ref):
        return None
    observed = replace(observed, hypothesis_keys=(hypothesis.hypothesis_key,))
    return request, MemoryActiveStructures((observed,), hypotheses, evidence)


@dataclass(frozen=True, slots=True)
class DisplayedList:
    """绑定实际展示的成员、目录来源和目标域。"""

    domain: int
    source: int
    field: int
    members: tuple

    def key(self):
        """以原展示顺序编码可被下一轮引用的结果。"""
        return pack_record(DISPLAYED_LIST, (self.domain, self.source, self.field), self.members)


@dataclass(frozen=True, slots=True)
class DeliveredSelection:
    """实际交付过的筛选任务及其续轮可采用的原用户证据。"""

    selection: Selection | None
    entities: tuple
    delivery: tuple
    inputs: MemoryActiveStructures
    lists: tuple[DisplayedList, ...] = ()


def _directory_lists(graph, subject, fields, witnesses):
    """从生成器使用的目录值和证明恢复每个列表的真实展示成员。"""
    result = []
    for field in fields:
        if field not in TARGET_DOMAINS:
            continue
        directory = graph.directory.get((subject, field))
        if directory is not None and directory.key in witnesses:
            result.append(DisplayedList(TARGET_DOMAINS[field], subject, field, directory.presented_targets()))
    return tuple(result)


def _active_selection(graph, active, entities):
    """重读旧筛选范围、邻接锚点或显式集合，核对当前图内身份。"""
    (domain, limit, *scope), *conditions = active
    anchor, pool, pool_source = 0, (), 0
    if scope and scope[0] == DISPLAYED_SCOPE and len(scope) > 1:
        (pool_source,), pool = unpack_record(tuple(scope), DISPLAYED_SCOPE)
        if not pool or any(node not in pool for node in entities):
            return None
    elif scope:
        if len(scope) != 1 or not scope[0]:
            return None
        anchor, = scope
    preferred = ()
    if conditions and conditions[-1][:1] == (PREFERENCE_POSITIONS,):
        preferred, = unpack_record(conditions.pop(), PREFERENCE_POSITIONS)
    selection = Selection(domain, limit, tuple(Condition(*row) for row in conditions), anchor, pool, pool_source, preferred)
    members = (*entities, *pool)
    if (len(set(entities)) != len(entities) or len(entities) > limit
            or any(graph.entities.get(node, (0,))[0] != domain for node in members)):
        return None
    if anchor or pool_source:
        edge = graph.directory.get((anchor or pool_source, NEARBY_FIELDS.get(domain)))
        if edge is None or any(node not in edge.targets for node in members):
            return None
    return selection


@dataclass(frozen=True, slots=True)
class _DeliveredRequest:
    """紧邻 Episode 内经过当前图及原输入复核的交付记录。"""

    observation: ObjectIdentity
    delivery: tuple
    request: SelectionRequest
    active: tuple
    prior: tuple
    entities: tuple
    witnesses: tuple
    reads: tuple
    listed: tuple
    adopted: frozenset
    inputs: MemoryActiveStructures


def _read_previous_delivery(graph, memory, current):
    """定位紧邻事实交付，核对同会话源、版本、图身份和原问 O/H/E。"""
    current_source = observation_reference_source(current)
    if (current_source.owner != memory.owner or current_source.source_id != memory.source_id
            or current_source.document_id <= 2):
        return None
    output_source = replace(current_source, document_id=current_source.document_id - 1)
    if memory.intake.manifest(output_source) is None:
        return None
    memory.intake.require_current_manifest(output_source)
    output = memory.intake.result_for_source(output_source).observation_ref
    if output is None:
        return None
    episodes = memory.response_episodes_for(output)
    if len(episodes) != 1:
        return None
    episode, = episodes
    original = episode.input_observation_ref
    source = observation_reference_source(original)
    if (source != replace(current_source, document_id=current_source.document_id - 2)
            or episode.selected_path_ref is None or episode.intent_ref is None
            or episode.output_ref is None or episode.output_ref.value() != output):
        return None
    delivery = episode.selected_path_ref.value()
    envelope = unpack_record(read_delivery_proof(memory, delivery), DELIVERY_PROOF_IDENTITY)
    if (envelope[0] != (5,) or envelope[-1][:1] != (PROOF,)
            or envelope[1:4] != (source.stable_key(), original.stable_key(),
                                episode.intent_ref.value().stable_key())):
        return None
    identity, observation, request, active, prior, entities, witnesses, reads, *listed = unpack_record(envelope[-1], PROOF)
    if identity != graph.identity or observation != original.stable_key():
        return None
    restored = _read_input(graph, memory, original)
    adopted = tuple(ref.stable_key() for ref in episode.used_memory_refs)
    if (restored is None or restored[0].key() != request or unpack_record(envelope[4], 1) != adopted
            or not evidence_keys(restored[1]).issubset(adopted)):
        return None
    return _DeliveredRequest(original, delivery.stable_key(), restored[0], unpack_record(active, ACTIVE), prior,
                             entities, unpack_record(witnesses, FACT), reads, tuple(listed), frozenset(adopted), restored[1])


def _attribute_focus_domain(graph, answered):
    """复核唯一对象和按原问序实际交付的非邻接属性。"""
    rule = answered.request.rule
    fields = rule.detail_fields()
    domain = graph.entities.get(answered.entities[0], (0,))[0] if len(answered.entities) == 1 else 0
    subject = answered.request.subject
    if (rule.kind != DETAIL or any(field in TARGET_DOMAINS for field in fields) or not domain
            or rule.domain not in (0, domain) or answered.active != ((domain, 1),)
            or answered.listed != (_list_proof(()) if subject else ())
            or bool(subject) == bool(answered.prior) or (subject and answered.entities != (subject,))):
        return 0
    expected, reads = _detail_evidence(graph, answered.entities[0], fields)
    return domain if expected and (answered.witnesses, answered.reads) == (expected, (reads,)) else 0


def previous_selection(graph, memory, current, *, request=None, for_displayed=False):
    """从紧邻交付恢复当前义务允许的对象或筛选状态。"""
    answered = _read_previous_delivery(graph, memory, current)
    if answered is None:
        return None
    if request is not None:
        for_displayed = bool(request.displayed)
        if request.rule.kind == DETAIL and not any(field in TARGET_DOMAINS for field in request.rule.detail_fields()):
            domain = _attribute_focus_domain(graph, answered)
        else:
            domain = 0
        if domain:
            if request.rule.domain not in (0, domain):
                return None
            required = evidence_keys(answered.inputs)
            if answered.prior:
                before = _read_previous_delivery(graph, memory, answered.observation)
                if (before is None or before.delivery != answered.prior or before.entities != answered.entities
                        or not _attribute_focus_domain(graph, before)):
                    return None
                required.update(evidence_keys(before.inputs))
            if answered.adopted != required:
                return None
            return DeliveredSelection(None, answered.entities, answered.delivery, answered.inputs)

    rule = answered.request.rule
    subject = answered.request.subject
    entities = answered.entities
    selection = None
    if subject:
        if (rule.kind != DETAIL or answered.prior or entities != (subject,)
                or answered.active != ((rule.domain, 1),)):
            return None
    else:
        if len(answered.active) < 2:
            return None
        selection = _active_selection(graph, answered.active, entities)
        if selection is None:
            return None
    if rule.kind == DETAIL and any(field in TARGET_DOMAINS for field in rule.detail_fields()):
        if (not for_displayed or len(entities) != 1
                or (not subject and (not answered.prior or rule.domain not in (0, selection.domain)))):
            return None
        if not subject and rule.slots:
            before = previous_selection(graph, memory, answered.observation)
            if (before is None or (before.delivery, before.selection, before.entities) != (
                    answered.prior, selection, entities)
                    or answered.adopted != evidence_keys(answered.inputs) | evidence_keys(before.inputs)):
                return None
        expected, cost = _detail_evidence(graph, entities[0], rule.detail_fields())
        if not expected or (answered.witnesses, answered.reads) != (expected, (cost,)):
            return None
        lists = _directory_lists(graph, entities[0], rule.detail_fields(), expected)
        proof = _list_proof(lists) if subject or rule.slots else ()
        if answered.listed != proof:
            return None
        return DeliveredSelection(None, (), answered.delivery, answered.inputs, lists)
    if subject or answered.listed:
        return None
    lists = ()
    if for_displayed and rule.kind in (FIND, REVISE, ORDER) and entities:
        source = selection.anchor or selection.pool_source
        field = NEARBY_FIELDS[selection.domain] if source else 0
        lists = (DisplayedList(selection.domain, source, field, entities),)
    return DeliveredSelection(selection, entities, answered.delivery, answered.inputs, lists)


def _displayed_selection(request, prior):
    """当前指称使用紧邻交付中同域且唯一合格的列表。"""
    if prior is None:
        return None
    related, count = request.displayed
    rule = request.rule
    choices = tuple(item for item in prior.lists if item.domain == rule.domain and (not related or item.field))
    if len(choices) != 1:
        return None
    chosen, = choices
    if not chosen.members or (count and count != len(chosen.members)):
        return None
    return Selection(rule.domain, rule.limit, request.conditions, pool=chosen.members, pool_source=chosen.source,
                     preferred=getattr(request, "preferred", ()))


def _nearby_selection(graph, request, prior):
    """当前请求必须显式授权关系，来源只取具名节点或紧邻唯一对象。"""
    domain, anchor = request.nearby
    if not anchor:
        if prior is None or len(prior.entities) != 1:
            return None
        anchor, = prior.entities
    if domain and graph.entities[anchor][0] != domain:
        return None
    rule = request.rule
    return Selection(rule.domain, rule.limit, request.conditions, anchor, preferred=getattr(request, "preferred", ()))


def _matches_condition(graph, entity, condition):
    """只读当前成员的已证坐标，复用条件区间判定。"""
    if condition.operation >= CATEGORY:
        return (entity, condition.field, condition.lower) in graph.typed_witnesses
    fact = graph.facts.get((entity, condition.field))
    return fact is not None and bool(condition.postings(((fact[0], entity),)))


def _nearby_matches(graph, selection, budget):
    """以目录的完整邻接成员原序核对条件，展示上限后置。"""
    edge = graph.directory.get((selection.anchor, NEARBY_FIELDS[selection.domain]))
    if edge is None:
        return None
    reads = 1 + len(edge.targets) * (1 + len(selection.conditions))
    if reads > budget:
        return None
    entities = _select_members(graph, selection, tuple(node for node in edge.targets if node))
    if not entities and 0 in edge.targets:
        return None
    return entities, reads, edge.key


def _select_members(graph, selection, members):
    """必需条件确定资格，偏好按满足项数稳定排序后应用数量。"""
    scored = []
    for node in members:
        matches = tuple(_matches_condition(graph, node, item) for item in selection.conditions)
        if all(value for index, value in enumerate(matches) if index not in selection.preferred):
            scored.append((node, sum(matches[index] for index in selection.preferred)))
    if selection.preferred:
        scored.sort(key=lambda item: -item[1])
    return tuple(node for node, _ in scored[:selection.limit])


def _calculate(graph, request, prior, budget):
    """执行本轮义务。修订重新查询原域，排序和追问只取前次交付对象。"""
    rule = request.rule
    if rule.kind == DETAIL:
        return _calculate_detail(graph, request, prior, budget)
    if rule.kind == FIND:
        if getattr(request, "displayed", ()):
            selection = _displayed_selection(request, prior)
        elif request.nearby:
            selection = _nearby_selection(graph, request, prior)
        else:
            selection = Selection(rule.domain, rule.limit, request.conditions, preferred=getattr(request, "preferred", ()))
        if selection is None:
            return None
    elif prior is None or prior.selection is None:
        return None
    elif rule.kind == REVISE:
        selection = prior.selection.revise(request.conditions[0])
        if selection is None:
            return None
    else:
        selection = prior.selection

    relation = ()
    if rule.kind in (FIND, REVISE) and selection.anchor:
        result = _nearby_matches(graph, selection, budget)
        if result is None:
            return None
        entities, reads, edge = result
        relation = (edge,)
    elif rule.kind in (FIND, REVISE) and selection.pool:
        reads = len(selection.pool) * (1 + len(selection.conditions))
        if reads > budget:
            return None
        entities = _select_members(graph, selection, selection.pool)
    elif rule.kind in (FIND, REVISE):
        universe = tuple(node for node, (domain, _) in graph.entities.items()
                         if domain == selection.domain) if selection.preferred else ()
        result = intersect_conditions(selection, graph.postings, budget, universe=universe)
        if result is None:
            return None
        entities, reads = result
    elif rule.kind == ORDER:
        entities = order_entities(prior.entities, graph.facts, rule.field, rule.direction)
        if entities is None:
            return None
        reads = len(entities)
    else:
        return None
    coordinates = tuple((item.field, item.lower if item.operation >= CATEGORY else 0)
                        for item in selection.conditions)
    if rule.kind == ORDER:
        coordinates += ((rule.field, 0),)
    coordinates = tuple(dict.fromkeys(coordinates))
    reads += len(entities) * (len(coordinates) + 1)
    if reads > budget:
        return None
    witnesses = relation + tuple(
        graph.typed_witnesses[entity, field, value] if value else graph.facts[entity, field][1]
        for entity in entities for field, value in coordinates
        if ((entity, field, value) in graph.typed_witnesses if value else (entity, field) in graph.facts))
    return selection, entities, witnesses, reads


def _calculate_detail(graph, request, prior, budget):
    """只为本轮具名或紧邻交付的唯一对象查当前图字段。"""
    rule = request.rule
    fields = rule.detail_fields()
    subject = getattr(request, "subject", 0)
    selection = None
    if not subject:
        if prior is None or len(prior.entities) != 1:
            return None
        subject, = prior.entities
        selection = prior.selection
        domain = graph.entities.get(subject, (0,))[0]
        if (not domain or rule.domain not in (0, domain) or (selection is not None and selection.domain != domain)
                or (selection is None and any(field in TARGET_DOMAINS for field in fields))
                or (rule.slots and any((domain, field) not in graph.detail_availability for field in fields))):
            return None
    witnesses, reads = _detail_evidence(graph, subject, fields)
    return (selection, (subject,), witnesses, reads) if witnesses and reads <= budget else None


def _detail_evidence(graph, entity, fields):
    """按原问序查同一对象的属性，缺值也计入读取预算。"""
    witnesses, reads = [], 0
    for field in fields:
        address = entity, field
        value = graph.directory.get(address)
        if value is not None:
            witnesses.append(value.key)
            reads += 2 + len(value.units)
        else:
            fact = graph.facts.get(address)
            if fact is not None:
                witnesses.append(fact[1])
            reads += 3 if fact is not None else 1
    return tuple(witnesses), reads


def _detail_group_surface(graph, entity, fields, witnesses, label_hash):
    """从各字段的值和证据生成有序槽，缺值保留显式状态。"""
    observed = {unpack_record(key, key[0])[0][1]: key for key in witnesses}
    slots, surfaces = [], []
    for field in fields:
        address = entity, field
        directory = graph.directory.get(address)
        witness = observed.get(field)
        status = 0
        source_hash = label_hash
        if witness is None:
            units = graph.presentation[DETAIL_UNKNOWN,]
        else:
            source = unpack_record(witness, witness[0])[1]
            source_hash = (int.from_bytes(bytes(source[:8]), "big") & ((1 << 63) - 1)) or 1
            status = 1
            if directory is None:
                units = fixed_units(graph.facts[address][0]) + graph.presentation[field, DETAIL]
            else:
                separator = graph.presentation[SEPARATOR,]
                units = tuple(unit for i, member in enumerate(directory.units)
                              for unit in (separator if i else ()) + member)
                if directory.partial:
                    units += graph.presentation[DETAIL_PARTIAL,]
                    status = 2
        value = "".join(map(chr, units))
        title = "".join(map(chr, graph.presentation[DETAIL_FIELD_LABEL, field]))
        role = ObjectIdentity(OBJECT_STRUCTURE_CONCEPT, (OUTPUT, DETAIL, field))
        filler = ObjectIdentity(OBJECT_STRUCTURE_CONCEPT, (OUTPUT, entity, field, status))
        slots.append(ResponseSlot(role, filler, value, True, source_hash, allowed_node_kinds=(OBJECT_STRUCTURE_CONCEPT,)))
        surfaces.append(title + value)
    return tuple(slots), "".join(map(chr, graph.presentation[DETAIL_FIELD_SEPARATOR,])).join(surfaces)


def _list_proof(lists):
    """以单一证明成员保存本轮实际交付的有序列表。"""
    return (pack_record(DISPLAYED_LIST, *(item.key() for item in lists)),)


def _response(graph, request, prior, observation, dependencies, budget):
    """在当前图取计算见证，按结果序生成 ResponsePlan 和交付证明。"""
    result = _calculate(graph, request, prior, budget)
    if result is None:
        return None
    selection, entities, witnesses, reads = result
    rule = request.rule
    listed = ()
    if rule.kind == DETAIL and (request.subject or (rule.slots and any(
            field in TARGET_DOMAINS for field in rule.detail_fields()))):
        listed = _list_proof(_directory_lists(graph, entities[0], rule.detail_fields(), witnesses))
    if selection is None:
        active = pack_record(ACTIVE, (graph.entities[entities[0]][0], 1))
    else:
        scope = (selection.anchor,) if selection.anchor else ()
        if selection.pool:
            scope = pack_record(DISPLAYED_SCOPE, (selection.pool_source,), selection.pool)
        active = pack_record(ACTIVE, (selection.domain, selection.limit, *scope),
                             *(item.key() for item in selection.conditions),
                             *((pack_record(PREFERENCE_POSITIONS, selection.preferred),) if selection.preferred else ()))
    link = () if prior is None else prior.delivery
    proof = pack_record(PROOF, graph.identity, observation.stable_key(), request.key(),
                        active, link, entities, pack_record(FACT, *witnesses), (reads,), *listed)
    role = ObjectIdentity(OBJECT_STRUCTURE_CONCEPT, (OUTPUT, rule.kind))
    label_hash = (int.from_bytes(bytes(graph.identity[:8]), "big") & ((1 << 63) - 1)) or 1
    if rule.kind == DETAIL and rule.slots:
        slots, surface = _detail_group_surface(graph, entities[0], rule.detail_fields(), witnesses, label_hash)
    else:
        slots, surface = _single_surface(graph, rule, entities, role, label_hash,
                                        selection.preferred if selection and rule.kind in (FIND, REVISE) else ())
    act = response_act_identity((OUTPUT, rule.kind, int(bool(entities))))
    memory_refs = tuple(MemoryObjectRef.from_stable_key(key) for key in sorted(dependencies))
    plan = ResponsePlan(act, (), slots, (ResponseRealization(surface, role, label_hash, len(slots)),),
                        (proof,), scope_and_time=(PROOF, rule.kind), memory_refs=memory_refs)
    return GenericResponseGeneration(plan, observation, (PROOF, rule.kind), tuple(map(ord, surface)),
                                     result_proof=proof), witnesses, reads


def _single_surface(graph, rule, entities, role, label_hash, preferred=()):
    """保留既有筛选列表和单属性的槽位、来源及输出表层。"""
    def text(parts):
        return "".join(map(chr, parts))

    intro = graph.presentation[(PREFERENCE_INTRO if preferred else DETAIL_INTRO if rule.kind == DETAIL else INTRO,)]
    separator = graph.presentation[SEPARATOR,]
    items = tuple(((entity,), graph.entities[entity][1]) for entity in entities)
    tail = ()
    if rule.kind == DETAIL:
        entity, = entities
        address = entity, rule.field
        value = graph.directory.get(address)
        if value is None:
            units = fixed_units(graph.facts[address][0]) + graph.presentation[rule.field, DETAIL]
            items = (((entity,), units),)
        else:
            intro = graph.presentation[DETAIL_INTRO, rule.field]
            items = tuple(((entity, rule.field, ordinal), units) for ordinal, units in enumerate(value.units, 1))
            if value.partial:
                tail = graph.presentation[DETAIL_PARTIAL,]
    if not items:
        intro, items = (), (((0,), graph.presentation[EMPTY,]),)
    slots = tuple(ResponseSlot(role, ObjectIdentity(OBJECT_STRUCTURE_CONCEPT, (OUTPUT, *identity)),
                               text(units), True, label_hash, allowed_node_kinds=(OBJECT_STRUCTURE_CONCEPT,))
                  for identity, units in items)
    surface = text(intro) + text(separator).join(slot.filler_surface for slot in slots) + text(tail)
    return slots, surface


def _current_response(graph, memory, observation, budget):
    """组装可复算的当前与前序依赖，冷交付也使用同一条路径。"""
    current = _read_input(graph, memory, observation)
    if current is None:
        return None
    request, active = current
    prior = (previous_selection(graph, memory, observation, request=request)
             if request.needs_previous() else None)
    dependencies = evidence_keys(active)
    if prior is not None:
        dependencies.update(evidence_keys(prior.inputs))
    return _response(graph, request, prior, observation, dependencies, budget)


def _state_covers(state, response):
    """待采用的 O/H/E 必须已在三图查询中实际展开。"""
    keys = {item.root_key for item in state.roots if item.owner_space == SPACE_MEMORY}
    keys.update(key for item in state.evidence if item.space == SPACE_MEMORY
                for key in (item.hypothesis_key, item.evidence_key))
    return all(ref.stable_key() in keys for ref in response.response_plan.memory_refs)


def build_selection(graph, memory, observation, state):
    """完整的同轮图求值才产生可交付候选，遵守当前查询读取预算。"""
    if (memory is None or observation is None or state.conflict_open
            or state.termination == TERMINATION_BUDGET_EXHAUSTED
            or {root.owner_space for root in state.roots} != {1, 2, 3}
            or any(root.status == ROOT_PENDING for root in state.roots)
            or unvisited_frontier(state.frontier, state.visited)):
        return None
    result = _current_response(graph, memory, observation, state.budget.max_reads - state.read_count)
    if result is None or not _state_covers(state, result[0]):
        return None
    response, witnesses, reads = result
    proof = response.result_proof
    binding = BindingEntry((PROOF,), proof, space=SPACE_CORE, scope_key=state.query_key)
    evidence = tuple(EvidenceEntry(unpack_record(key, key[0])[1], proof, evidence_key=key, scope_key=state.query_key)
                     for key in dict.fromkeys(witnesses))
    state = state.with_(termination=TERMINATION_OPERATION_RESULT, generation_ready=1,
                        evidence_closed=1, required_slots_open=0, read_count=state.read_count + reads,
                        bindings=(*state.bindings, binding), evidence=(*state.evidence, *evidence)).canonical()
    return state, response, {"kind": 13, "selection_proof": list(proof),
                             "surface_values": list(response.emitted_units)}


def verify_selection_delivery(graph, memory, state, generation):
    """真实送达前重跑图求值，核对当前状态、证据顺序和实际表层。"""
    result = _current_response(graph, memory, generation.input_observation, state.budget.max_reads)
    if result is None:
        raise ValueError("无法重新求值当前筛选请求")
    expected, witnesses, _ = result
    binding = BindingEntry((PROOF,), generation.result_proof, space=SPACE_CORE, scope_key=state.query_key)
    core_witnesses = {item.evidence_key for item in state.evidence
                      if item.space == SPACE_CORE and item.hypothesis_key == generation.result_proof}
    if (expected.result_proof != generation.result_proof or expected.stable_key() != generation.stable_key()
            or set(witnesses) != core_witnesses or binding not in state.bindings
            or state.termination != TERMINATION_OPERATION_RESULT or not _state_covers(state, generation)):
        raise ValueError("筛选交付与当前图或会话证据不一致")
