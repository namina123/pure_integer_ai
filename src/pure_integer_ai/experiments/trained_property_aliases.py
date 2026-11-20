"""读取标题别名关系，按原始整数跨度查找既有属性主体。"""

from bisect import bisect_left
from dataclasses import dataclass
from hashlib import sha256

from pure_integer_ai.cognition.shared.identity import OBJECT_ENTITY, ObjectIdentity
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.kdconv_structure_bridge import KdConvStructureRuntime
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


ALIAS_EDGE, ALIAS_GRAPH = 93284, 93285


def alias_graph_digest(provenance, edges):
    """把来源摘要和全部有向别名关系编入共用的模型身份。"""
    return tuple(sha256(encode_integer_tuple(pack_record(ALIAS_GRAPH, provenance, *edges))).digest())


@dataclass(frozen=True, slots=True)
class TrainedPropertyAliases:
    identity: tuple[int, ...]
    routes: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]

    def target(self, surface):
        """仅使用完整别名词形精确恢复唯一主体。"""
        index = bisect_left(self.routes, (surface,))
        return self.routes[index][1] if index < len(self.routes) and self.routes[index][0] == surface else ()

    def matching(self, values):
        """按首码点检索，保留精确出现在输入中的有向关系。"""
        matches = set()
        for start, value in enumerate(values):
            index = bisect_left(self.routes, ((value,),))
            for position in range(index, len(self.routes)):
                surface, target = self.routes[position]
                if surface[0] != value:
                    break
                if values[start:start + len(surface)] == surface:
                    matches.add((surface, target))
        return tuple(sorted(matches))


def read_property_aliases(db):
    """校验别名模型身份、词形唯一性及 Core 实体类型。"""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='subject_alias_owner'").fetchone() is None:
        return None
    provenance, digest = (decode_integer_tuple(row) for row in db.execute(
        "SELECT provenance,digest FROM subject_alias_owner").fetchone())
    edges = tuple(sorted(decode_integer_tuple(row) for row, in db.execute("SELECT key FROM subject_alias")))
    if not provenance or not edges or digest != alias_graph_digest(provenance, edges):
        raise ValueError("属性主体别名图身份不一致")
    routes = tuple(sorted(unpack_record(edge, ALIAS_EDGE) for edge in edges))
    if len({surface for surface, _ in routes}) != len(routes):
        raise ValueError("属性主体别名图含多个主体")
    for surface, subject in routes:
        identity = ObjectIdentity.from_stable_key(subject)
        if (len(surface) < 2 or any(value > 0x10FFFF or 0xD800 <= value <= 0xDFFF for value in surface)
                or identity.object_kind != OBJECT_ENTITY
                or KdConvStructureRuntime._graph_object_lookup_key(identity) is None):
            raise ValueError("属性主体别名成员非法")
    return TrainedPropertyAliases(digest, routes)
