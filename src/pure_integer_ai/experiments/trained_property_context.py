"""从已训练的整数成员读取属性问句的前段和跨轮指称。"""

from dataclasses import dataclass
from hashlib import sha256

from pure_integer_ai.cognition.shared.semantic_object import OBJECT_ENTITY, ObjectIdentity
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.storage.integer_codec import decode_integer_tuple, encode_integer_tuple


PROPERTY_LEAD, TOPIC_REFERENCE = 93291, 93292
TOPIC_PROPERTY = 93298
REFERENCE_HEAD, REFERENCE_TAIL = 1, 2


def context_graph_digest(kind, source, rules):
    """绑定规则类别、来源和全部有序成员。"""
    return tuple(sha256(encode_integer_tuple(pack_record(kind, source, *rules))).digest())


def _valid_units(units):
    """限定句内图成员为非空 Unicode 标量序列。"""
    return bool(units) and all(0 <= unit <= 0x10FFFF and not 0xD800 <= unit <= 0xDFFF for unit in units)


def _read_members(db, name, kind, parent):
    """对可选语言图核对父图、来源和整数成员的物理身份。"""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (name + "_owner",)).fetchone() is None:
        return (), ()
    source, identity = (decode_integer_tuple(raw) for raw in db.execute(
        f"SELECT provenance,identity FROM {name}_owner").fetchone())
    keys = tuple(sorted(decode_integer_tuple(raw) for raw, in db.execute(f"SELECT key FROM {name}")))
    if (not parent or len(source) <= len(parent) or source[:len(parent)] != parent or not keys
            or context_graph_digest(kind, source, keys) != identity):
        raise ValueError("属性语境图的父图或来源身份不一致")
    return identity, tuple(unpack_record(key, kind) for key in keys)


def read_property_leads(db, question_identity):
    """回读可独立出现在完整局部问句之前的承接分句。"""
    _, members = _read_members(db, "property_lead", PROPERTY_LEAD, question_identity)
    leads = []
    for clause, boundary in members:
        if not (1 <= len(clause) <= 20 and 1 <= len(boundary) <= 2
                and _valid_units(clause) and _valid_units(boundary)):
            raise ValueError("属性承接分句成员非法")
        leads.append((*clause, *boundary))
    return tuple(sorted(set(leads)))


@dataclass(frozen=True, slots=True)
class TrainedTopicReferences:
    """将指称头和完整问句尾部按共有的域连接。"""

    identity: tuple[int, ...]
    heads: tuple[tuple[int, tuple[int, ...]], ...]
    tails: tuple[tuple[int, tuple[int, ...]], ...]

    def match(self, values):
        """只允许一条覆盖完整输入的域内指称链。"""
        matches = {(domain, head, tail) for domain, head in self.heads if values[:len(head)] == head
                   for other, tail in self.tails if domain == other and values[len(head):] == tail}
        return next(iter(matches)) if len(matches) == 1 else None

    def licenses(self, domain, head, tail):
        """按原位置和域核对已记录的指称组合。"""
        return (domain, head) in self.heads and (domain, tail) in self.tails


def read_topic_references(db, topic_identity):
    """恢复独立观察所得的域关系，保留指称头和问句尾部的序。"""
    identity, members = _read_members(db, "topic_reference", TOPIC_REFERENCE, topic_identity)
    if not identity:
        return None
    heads, tails = [], []
    for (role, domain), units in members:
        if role not in (REFERENCE_HEAD, REFERENCE_TAIL) or domain < 1 or not _valid_units(units):
            raise ValueError("域内指称成员非法")
        if len(units) > (20 if role == REFERENCE_HEAD else 64):
            raise ValueError("域内指称成员超出句内范围")
        (heads if role == REFERENCE_HEAD else tails).append((domain, units))
    if not heads or {domain for domain, _ in heads} != {domain for domain, _ in tails}:
        raise ValueError("域内指称的头尾成员未闭合")
    return TrainedTopicReferences(identity, tuple(heads), tuple(tails))


@dataclass(frozen=True, slots=True)
class TrainedPropertyTopicContinuations:
    """保存同主题属性追问的来源身份与授权域。"""

    identity: tuple[int, ...]
    relations: tuple[tuple[int, tuple[int, ...]], ...]

    def domains(self, attribute, required_domain=0):
        """以当前完整问式的属性与域约束读取训练支持。"""
        return tuple(domain for domain, prop in self.relations
                     if prop == attribute and required_domain in (0, domain))


def read_property_topic_continuations(db, question_identity):
    """按父问式身份恢复跨轮追问关系的整数成员。"""
    identity, members = _read_members(db, "topic_property", TOPIC_PROPERTY, question_identity)
    if not identity:
        return None
    relations = []
    for (domain,), prop in members:
        if domain < 1 or not _valid_units(prop):
            raise ValueError("属性追问的语境成员非法")
        relations.append((domain, prop))
    return TrainedPropertyTopicContinuations(identity, tuple(sorted(set(relations))))


def topic_in_domain(subject, domain):
    """从现有 Core 实体身份核对域，无需重新检索实体表面。"""
    from pure_integer_ai.experiments.kdconv_structure_bridge import KdConvStructureRuntime

    lookup = KdConvStructureRuntime._graph_object_lookup_key(ObjectIdentity.from_stable_key(subject))
    return lookup is not None and lookup[:2] == (OBJECT_ENTITY, domain)
