"""读取标题别名关系，按原始整数跨度查找既有属性主体。"""

from bisect import bisect_left
from dataclasses import dataclass
from hashlib import sha256

from pure_integer_ai.cognition.shared.identity import OBJECT_ENTITY, ObjectIdentity
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.kdconv_structure_bridge import KdConvStructureRuntime, _positive
from pure_integer_ai.experiments.trained_property_context import _read_members, _valid_units
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


ALIAS_EDGE, ALIAS_GRAPH = 93284, 93285
SUBJECT_CONFLICT, SUBJECT_USE = 93295, 93297


def alias_graph_digest(provenance, edges):
    """把来源摘要和全部有向别名关系编入共用的模型身份。"""
    return tuple(sha256(encode_integer_tuple(pack_record(ALIAS_GRAPH, provenance, *edges))).digest())


def _matching_rows(rows, values):
    """按首码点读取实际出现的词形，保留完整跨度所对应的成员。"""
    matches = set()
    for start, value in enumerate(values):
        index = bisect_left(rows, ((value,),))
        for position in range(index, len(rows)):
            surface, member = rows[position]
            if surface[0] != value:
                break
            if values[start:start + len(surface)] == surface:
                matches.add((surface, member))
    return tuple(sorted(matches))


def _entity_lookup(subject):
    """将规范主体身份投影回同一 Core 的实体索引。"""
    identity = ObjectIdentity.from_stable_key(subject)
    if identity.object_kind == OBJECT_ENTITY:
        return KdConvStructureRuntime._graph_object_lookup_key(identity)
    return None


@dataclass(frozen=True, slots=True)
class TrainedPropertyAliases:
    identity: tuple[int, ...]
    routes: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    conflict_identity: tuple[int, ...] = ()
    conflicts: tuple[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]], ...] = ()

    def target(self, surface):
        """仅使用完整别名词形精确恢复唯一主体。"""
        index = bisect_left(self.routes, (surface,))
        return self.routes[index][1] if index < len(self.routes) and self.routes[index][0] == surface else ()

    def matching(self, values):
        """读取精确出现在输入中的唯一别名边。"""
        return _matching_rows(self.routes, values)

    def conflicting_mentions(self, values):
        """提供可进入主体语法的冲突词形，保留其未决状态。"""
        return tuple(surface for surface, _ in _matching_rows(self.conflicts, values))

    def conflicted(self, surface):
        """仅裁决语法选定的完整主体词形。"""
        index = bisect_left(self.conflicts, (surface,))
        return index < len(self.conflicts) and self.conflicts[index][0] == surface

    def competes(self, subject):
        """检查实体是否有需要在冷恢复中重新授权的简称。"""
        return any(subject in members for _, members in self.conflicts)

    def subject_proof(self, surface, subject):
        """记录在现行竞争图下获得授权的别名或 Core 完整主体。"""
        if not self.conflict_identity or not _valid_units(surface) or self.conflicted(surface):
            return ()
        lookup = _entity_lookup(subject)
        if lookup is None or (self.target(surface) != subject and lookup[2] != _positive(surface)):
            return ()
        return pack_record(SUBJECT_USE, self.conflict_identity, surface, subject)

    def licenses_subject_proof(self, proof, subject, *, width=None):
        """复验已采用的主体证明及它关联的现行图身份。"""
        model, surface, target = unpack_record(proof, SUBJECT_USE)
        return (target == subject and model == self.conflict_identity and width in (None, len(surface))
                and proof == self.subject_proof(surface, subject))


def read_property_aliases(db):
    """校验唯一边、竞争关系及其父图身份。"""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='subject_alias_owner'").fetchone() is None:
        return None
    provenance, digest = (decode_integer_tuple(row) for row in db.execute(
        "SELECT provenance,digest FROM subject_alias_owner").fetchone())
    edges = tuple(sorted(decode_integer_tuple(row) for row, in db.execute("SELECT key FROM subject_alias")))
    if not provenance or digest != alias_graph_digest(provenance, edges):
        raise ValueError("属性主体别名图身份不一致")
    routes = tuple(sorted(unpack_record(edge, ALIAS_EDGE) for edge in edges))
    if len({surface for surface, _ in routes}) != len(routes):
        raise ValueError("属性主体别名图含多个主体")
    for surface, subject in routes:
        if len(surface) < 2 or not _valid_units(surface) or _entity_lookup(subject) is None:
            raise ValueError("属性主体别名成员非法")
    identity, records = _read_members(db, "subject_conflict", SUBJECT_CONFLICT, digest)
    conflicts = []
    seen = set()
    legacy = dict(routes)
    for surface, *members in records:
        if (len(surface) < 2 or not _valid_units(surface) or surface in seen or len(members) < 2
                or members != sorted(set(members)) or any(_entity_lookup(member) is None for member in members)
                or (surface in legacy and legacy[surface] not in members)):
            raise ValueError("属性主体竞争成员非法")
        seen.add(surface)
        conflicts.append((surface, tuple(members)))
    if not routes and not conflicts:
        raise ValueError("属性主体别名图缺少成员")
    active = tuple((surface, subject) for surface, subject in routes if surface not in seen)
    return TrainedPropertyAliases(digest, active, identity, tuple(sorted(conflicts)))
