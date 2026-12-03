"""核对已交付事实用于追问时所采用的主体证据。"""

from pure_integer_ai.cognition.shared.memory_event import MEMORY_OBJECT_OBSERVATION
from pure_integer_ai.cognition.shared.memory_record_identity import observation_reference_source
from pure_integer_ai.cognition.understanding.query_memory_candidates import MEMORY_CANDIDATE_VERSION
from pure_integer_ai.cognition.understanding.query_open_roles import unpack_record
from pure_integer_ai.experiments.kdconv_structure_bridge import NAMESPACE, ROLE_SUBJECT
from pure_integer_ai.experiments.trained_property_aliases import SUBJECT_USE
from pure_integer_ai.experiments.trained_property_question_graph import FRAME, SUBJECT
from pure_integer_ai.experiments.trained_property_repair import evidence_keys
from pure_integer_ai.experiments.trained_property_topic import HISTORY_TURNS, recover_topic
from pure_integer_ai.experiments.trained_response_context import (
    DeliveredFactualResponseContext, restore_response_contexts,
)


def _delivered_subjects(context):
    """从实际交付的角色槽中取主体身份。"""
    return {slot.filler.stable_key() for slot in context.slots
            if slot.role.components[-2:] == (NAMESPACE, ROLE_SUBJECT)}


def _has_current_subject_proof(memory, context, subject, aliases, used):
    """核对交付采用的源内命题假设及其完整主体跨度。"""
    active = memory.active_structures(candidate_keys=(), observation_refs=(context.input_observation,),
                                      context_depth_limit=0)
    for item in active.hypotheses:
        key = item.candidate_key
        if item.hypothesis_key not in used or key[0] != MEMORY_CANDIDATE_VERSION:
            continue
        fields = unpack_record(key, MEMORY_CANDIDATE_VERSION)
        if fields[:2] != ((5,), context.proposition_key) or len(fields) != 6:
            continue
        carrier = fields[4]
        if not carrier or carrier[0] != FRAME:
            continue
        kind, _, *layout = unpack_record(carrier, FRAME)
        if kind != (NAMESPACE, 1):
            continue
        spans = tuple(part for part in layout if len(part) == 3 and part[0] == SUBJECT)
        proofs = tuple(part for part in layout if part and part[0] == SUBJECT_USE)
        if len(spans) == len(proofs) == 1:
            _, start, end = spans[0]
            if aliases.licenses_subject_proof(proofs[0], subject, width=end - start):
                return True
    return False


def allows_delivered_property_subject(memory, context, grammar, subject, *, property_graph=None, runtime=None):
    """沿实际采用的相邻交付回找主体证据，并按现行竞争图复验。"""
    aliases = grammar.aliases
    if aliases is None or not aliases.competes(subject):
        return True
    for _ in range(HISTORY_TURNS):
        if _delivered_subjects(context) != {subject}:
            return False
        episodes = memory.response_episodes_for(context.observation)
        if len(episodes) != 1 or episodes[0].input_observation_ref != context.input_observation:
            return False
        used = {ref.stable_key() for ref in episodes[0].used_memory_refs}
        if _has_current_subject_proof(memory, context, subject, aliases, used):
            return True
        topic = recover_topic(memory, context.input_observation, grammar, property_graph=property_graph, runtime=runtime)
        if topic is not None and topic[0] == subject and evidence_keys(topic[1]).issubset(used):
            return True
        preceding = observation_reference_source(context.input_observation).document_id - 1
        prior = tuple(ref for ref in episodes[0].used_memory_refs
                      if ref.object_kind == MEMORY_OBJECT_OBSERVATION
                      and observation_reference_source(ref).document_id == preceding)
        if len(prior) != 1:
            return False
        active = memory.active_structures(candidate_keys=(), observation_refs=prior, context_depth_limit=0)
        deliveries = tuple(item for item in restore_response_contexts(memory, active)
                           if isinstance(item, DeliveredFactualResponseContext) and item.observation == prior[0])
        if len(deliveries) != 1:
            return False
        context, = deliveries
    return False
