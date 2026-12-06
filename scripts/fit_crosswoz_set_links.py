"""以实际列表和有序条件学习集合续问。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from typing import NamedTuple

from fit_crosswoz_condition_groups import collect_groups, fit as fit_groups
from fit_crosswoz_delivered_lists import _covered_fields, _set_course, _set_parts, adopt_sets
from fit_crosswoz_nearby import AREA_NAMES, DELIVERY_ACTS, delivered, obligation
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, REVISION, SOURCE_URL, TRAIN_SHA, catalog_rows, digest, read_training,
    units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.shared.selection_program import MAX_RESULTS
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_condition_groups import read_condition_bindings
from pure_integer_ai.experiments.trained_selection_details import NEARBY_FIELDS
from pure_integer_ai.experiments.trained_selection_graph import read_selection_graph, selection_graph_records
from pure_integer_ai.experiments.trained_selection_runtime import _matches_condition
from pure_integer_ai.experiments.trained_selection_turns import MEMBER, read_turn
from pure_integer_ai.experiments.trained_selection_values import TYPED_VALUE
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


SELECTION_PATH = "model/selection.sqlite3"


class SetObservation(NamedTuple):
    """记录原话读法、前轮目录关系、有序列举和值域重算。"""

    family: str
    turn: int
    domain: int
    limit: int
    relation: int
    count: int
    subject: int
    edge: tuple
    shown: tuple
    conditions: tuple
    matched: tuple
    reply: int
    spans: tuple


def value_lookup(records):
    """从已固定的类型标识恢复课程标注和值的对应。"""
    return {(domain, field, operation, word): value
            for key in records["typed_value"]
            for (value, domain, field, operation), word in (unpack_record(key, TYPED_VALUE),)}


def _shown_list(graph, target, source, anchor, messages, turn, catalog, names):
    """核对原答复中确实出现且有目录边的列表，并提取原文次序。"""
    if turn < 2:
        return None
    query, answer = messages[turn - 2:turn]
    if (query["role"], answer["role"]) != ("usr", "sys"):
        return None
    previous = ()
    if anchor:
        domain, word = graph.entities[anchor]
        previous = AREA_NAMES[domain], "".join(map(chr, word))
    coverage = _covered_fields(query, answer, catalog, names, previous)
    if coverage is None or coverage[1] != source:
        return None
    subject, field = coverage[2], NEARBY_FIELDS[target]
    body = answer["content"]
    if any(act in DELIVERY_ACTS and area == coverage[0] and slot == "名称"
           and name and name != coverage[3] and name in body
           for act, area, slot, name in answer["dialog_act"]):
        return None
    edge = graph.directory.get((subject, field))
    labels = coverage[-1].get(field, ())
    if edge is None or not 1 <= len(labels) <= MAX_RESULTS:
        return None
    spans = []
    for label in labels:
        node = names.get((target, units(label)), 0)
        if not node or node not in edge.targets or body.count(label) != 1:
            return None
        start = body.index(label)
        spans.append((start, start + len(label), node))
    spans = tuple(sorted(spans))
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        return None
    return subject, edge.key, spans


def _ordered_conditions(graph, values, domain, conditions, spans):
    """用实际跨度恢复各条件的值，同字段续接只承接相邻条件。"""
    expected = Counter(conditions)
    ordered, cursor = [], -1
    for field, left, right, literal in spans:
        if literal:
            continue
        previous = ordered[-1] if left == cursor else None
        matches = {condition for form in graph._forms_by_first.get((domain, field, values[left]), ())
                   for end, condition in form.matches(values, left, previous) if end == right}
        if len(matches) != 1:
            return ()
        condition, = matches
        ordered.append(condition)
        cursor = right
    return tuple(ordered) if Counter(ordered) == expected else ()


def observe(dialogues, graph, records, catalog):
    """核验前轮列表与当前原序请求，独立记录后轮推荐是否吻合。"""
    names = {(domain, word): node for node, (domain, word) in graph.entities.items()}
    appearances = Counter(word for _, word in graph.entities.values())
    names = {key: node for key, node in names.items() if appearances[key[1]] == 1}
    origin = {(domain, "".join(map(chr, word))): (line, checksum, fields)
              for domain, word, line, checksum, fields in catalog}
    lookup = value_lookup(records)
    courses = {domain: _set_course(domain) for domain in AREA_NAMES}
    stats, observations = Counter(), []
    for family, dialogue in sorted(dialogues.items()):
        messages = dialogue["messages"]
        for turn, item in enumerate(messages[:-1]):
            if item["role"] != "usr":
                continue
            goal = obligation(item["dialog_act"], lookup)
            if goal is None or not goal[1] or goal[2]:
                continue
            domain, source, _, conditions = goal
            raw, course = item["content"], courses[domain]
            if not any(word in raw for word in course[1]):
                continue
            stats["referenced"] += 1
            alignment = _set_parts(graph, raw, domain, conditions, course)
            if alignment is None:
                continue
            stats["aligned"] += 1
            relation, count, limit, spans = alignment
            conditions = _ordered_conditions(graph, units(raw), domain, conditions, spans)
            if not conditions:
                stats["unresolved_values"] += 1
                continue
            before = delivered(messages[turn - 3], names) if turn >= 3 else 0
            witness = _shown_list(graph, domain, source, before, messages, turn, origin, names)
            if witness is None:
                continue
            subject, edge, shown = witness
            if count and count != len(shown):
                stats["wrong_count"] += 1
                continue
            matched = tuple(node for _, _, node in shown
                            if all(_matches_condition(graph, node, condition) for condition in conditions))
            reply = delivered(messages[turn + 1], names)
            stats["matching_reply" if reply in matched else "different_reply" if reply else "no_unique_reply"] += 1
            stats["empty_intersection"] += not matched
            observations.append(SetObservation(family, turn, domain, limit, relation, count, subject, edge,
                                               shown, tuple(c.key() for c in conditions), matched, reply, spans))
    return tuple(observations), stats


def fit(observations, supplemental=()):
    """分别采用获证连接与同域可替换的连续条件组。"""
    by_scope = defaultdict(list)
    for row in observations:
        by_scope[row.relation, row.count].append(
            (row.family, row.turn, row.domain, row.limit, 0, 0, row.subject, 0, row.spans))
    layouts = adopt_sets(by_scope, compose=True)
    local = collect_groups(tuple(
        (row.family, row.turn, row.domain, row.limit, 3, (row.relation, row.count),
         row.subject, row.subject, row.spans) for row in observations))
    groups, bindings, _ = fit_groups({"displayed_turn": tuple(sorted(layouts))}, (*local, *supplemental))
    return layouts, groups, bindings


def compiled(graph, layouts, groups, bindings):
    """使用与模型挂载一致的读法还原检查稍后的条件组替换。"""
    turns = tuple((key, read_turn(key, graph.forms, graph.postings)) for key in sorted(layouts))
    derived = read_condition_bindings(turns, groups, tuple(sorted(bindings)), graph.forms, graph.postings)
    return tuple(dict.fromkeys((*[read for _, read in turns], *derived)))


def inherited_witnesses(path):
    """从可重验的既有条件组账本取跨范围观察。"""
    from pure_integer_ai.storage.integer_codec import decode_integer_tuple

    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return tuple((*row[:3], decode_integer_tuple(row[3]), *row[4:7], decode_integer_tuple(row[7]), *row[8:])
                     for row in db.execute("SELECT * FROM witness WHERE kind != 3 ORDER BY family,turn,kind"))


def write_learning(path, info, stats, observations, layouts, bindings):
    """在模型包外固化原序、条件交集、采用计数及原答差异。"""
    with path.open("xb"):
        pass
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "CREATE TABLE identity(name TEXT PRIMARY KEY,value BLOB NOT NULL) STRICT;"
            "CREATE TABLE stat(name TEXT PRIMARY KEY,count INTEGER NOT NULL) STRICT;"
            "CREATE TABLE observation(family TEXT,turn INTEGER,domain INTEGER,lim INTEGER,relation INTEGER,"
            "listed_count INTEGER,subject INTEGER,edge BLOB,shown BLOB,conditions BLOB,matched BLOB,"
            "reply INTEGER,spans BLOB,PRIMARY KEY(family,turn)) STRICT;"
            "CREATE TABLE layout(key BLOB PRIMARY KEY,families INTEGER,objects INTEGER) STRICT;"
            "CREATE TABLE member(layout BLOB,position INTEGER,word BLOB,families INTEGER,objects INTEGER,"
            "PRIMARY KEY(layout,position,word)) STRICT;"
            "CREATE TABLE binding(key BLOB PRIMARY KEY,scope INTEGER,families INTEGER,objects INTEGER) STRICT;")
        db.executemany("INSERT INTO identity VALUES(?,?)",
                       ((key, _canonical_json(value)) for key, value in sorted(info.items())))
        db.executemany("INSERT INTO stat VALUES(?,?)", sorted(stats.items()))
        db.executemany("INSERT INTO observation VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            (*row[:7], encode_integer_tuple(row.edge), encode_integer_tuple(pack_record(MEMBER, *row.shown)),
             encode_integer_tuple(pack_record(MEMBER, *row.conditions)), encode_integer_tuple(row.matched), row.reply,
             encode_integer_tuple(pack_record(MEMBER, *(pack_record(MEMBER, (role, left, right), word)
                                                        for role, left, right, word in row.spans))))
            for row in observations))
        db.executemany("INSERT INTO layout VALUES(?,?,?)",
                       ((encode_integer_tuple(key), *proof[:2]) for key, proof in sorted(layouts.items())))
        db.executemany("INSERT INTO member VALUES(?,?,?,?,?)", (
            (encode_integer_tuple(key), position, encode_integer_tuple(word), families, objects)
            for key, (_, _, guide) in sorted(layouts.items()) for position, word, families, objects in guide))
        db.executemany("INSERT INTO binding VALUES(?,?,?,?)",
                       ((encode_integer_tuple(key), *proof) for key, proof in sorted(bindings.items())))


def train(run, parent, source, prior_ledger):
    """从固定原话和有来源的条件见证增量构建开发模型。"""
    run, parent, source, prior_ledger = (path.resolve(strict=True) for path in (run, parent, source, prior_ledger))
    if (any(path.drive.upper() != "K:" for path in (run, parent, source, prior_ledger))
            or any(run == path or run in path.parents or path in run.parents for path in (parent, source, prior_ledger))):
        raise ValueError("集合筛选训练要求独立 K 盘运行目录")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("集合筛选训练运行已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("集合筛选训练来源身份不符")
    inherited = parent / SELECTION_PATH
    graph = read_selection_graph(inherited)
    _, parent_identity, records = selection_graph_records(inherited)
    observations, stats = observe(read_training(training), graph, records, catalog_rows(source))
    layouts, groups, bindings = fit(observations, inherited_witnesses(prior_ledger))
    stats.update(observations=len(observations), layouts=len(layouts), groups=len(groups), bindings=len(bindings))
    print(dict(sorted(stats.items())), flush=True)
    if not layouts:
        raise ValueError("集合连接没有足够采用证据")
    records["displayed_extension"] = tuple(sorted(layouts))
    records["displayed_condition_group"] = groups
    records["displayed_condition_binding"] = tuple(sorted(bindings))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "tables": {name: expected for _, name, expected in AREAS.values()},
        "parent_graph": bytes(parent_identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "condition_witness_sha256": digest(prior_ledger),
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_delivered_lists.py", "fit_crosswoz_nearby.py",
            "fit_crosswoz_condition_groups.py", "fit_crosswoz_bridges.py", "fit_crosswoz_selection.py")},
        "displayed_link_version": 1, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    destination = target / SELECTION_PATH
    destination.parent.mkdir(parents=True)
    write_graph_records(destination, tuple(sha256(_canonical_json(info)).digest()), records)
    write_learning(ledger, info, stats, observations, layouts, bindings)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source", "prior_ledger"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source, args.prior_ledger)
