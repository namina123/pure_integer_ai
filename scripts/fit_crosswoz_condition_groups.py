"""从不同筛选作用域的训练会话学习可复用的有序条件组。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from fit_crosswoz_bridges import observe as observe_bridges
from fit_crosswoz_delivered_lists import observe as observe_lists
from fit_crosswoz_mixed import SELECTION_PATH
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA,
    catalog_rows, digest, read_training, units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_condition_groups import (
    binding_fits, condition_binding_key, condition_group_key, condition_span, relation_digest,
)
from pure_integer_ai.experiments.trained_selection_graph import read_selection_graph, selection_graph_records
from pure_integer_ai.experiments.trained_selection_turns import CONNECTOR, MEMBER
from pure_integer_ai.experiments.trained_selection_values import TYPED_VALUE
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


TURN_TABLES = ("turns", "nearby_turn", "displayed_turn")
OBSERVATION_SCOPES = (0, 1, 1, 2)
CONJUNCTIONS = frozenset(units(prefix + word) for prefix in ("", "，", ",", "、")
                         for word in ("", "且", "并", "并且", "而且", "以及", "和", "及", "同时")
                         if prefix or word)


def observe(dialogues, graph, rows, catalog):
    """复用既有目录与对话见证，把展示集合的关系和数量独立保留。"""
    lookup = {}
    for key in rows["typed_value"]:
        (value, domain, field, operation), content = unpack_record(key, TYPED_VALUE)
        lookup[domain, field, operation, content] = value
    ordinary, _ = observe_bridges(dialogues, graph, lookup)
    _, displayed, _ = observe_lists(dialogues, graph, rows, catalog)
    return tuple(sorted((
        *((family, turn, domain, limit, kind, (scope,), anchor, entity, parts)
          for family, turn, domain, limit, kind, scope, anchor, entity, parts in ordinary),
        *((*row[:4], 3, scope, row[6], row[7], row[-1])
          for scope, group in displayed.items() for row in group),
    )))


def _boundaries(parts, block):
    """报告可替换组两侧紧邻的角色，句首或句尾使用零身份。"""
    first, end = block
    return parts[first - 1][0] if first else 0, parts[end][0] if end < len(parts) else 0


def _members(key):
    """恢复完整问式的有序成员，可供训练和留出使用。"""
    _, *members = unpack_record(key, key[0])
    return tuple((role, tuple(words)) for (role,), *words in (unpack_record(row, MEMBER) for row in members))


def collect_groups(observations):
    """提取带两侧角色的原序组，逐条保存采用前的全部来源。"""
    witnesses = []
    for family, turn, domain, _, kind, scope, _, entity, spans in observations:
        parts = tuple((role, (word,) if word else ()) for role, _, _, word in spans)
        block = condition_span(parts)
        if block is None:
            continue
        first, end = block
        body = parts[first:end]
        if any(words[0] not in CONJUNCTIONS for role, words in body if role == CONNECTOR):
            continue
        boundaries = _boundaries(parts, block)
        witnesses.append((family, turn, kind, scope, entity, *boundaries,
                          condition_group_key(domain, body), spans[first][1], spans[end - 1][2]))
    return tuple(witnesses)


def fit(rows, witnesses, *, same_scope=False):
    """生成同域同位置的绑定，见证须覆盖多个独立会话及对象。"""
    support = defaultdict(set)
    for family, _, kind, _, entity, left, right, group, _, _ in witnesses:
        scope = OBSERVATION_SCOPES[kind] if same_scope else 0
        support[group, left, right, scope].add((family, entity))
    choices = defaultdict(list)
    for (group, left, right, scope), confirmed in sorted(support.items()):
        count = len({family for family, _ in confirmed}), len({entity for _, entity in confirmed})
        if min(count) >= ORDINARY_SUPPORT:
            (domain,), *_ = unpack_record(group, group[0])
            choices[domain, left, right, scope].append((group, _members(group), count))
    groups, bindings, stats = set(), {}, Counter()
    for scope, table in enumerate(TURN_TABLES):
        for base in rows.get(table, ()):
            domain = unpack_record(base, base[0])[0][0]
            parts = _members(base)
            block = condition_span(parts)
            if block is None:
                continue
            left, right = _boundaries(parts, block)
            base_id = relation_digest(base)
            for group, body, count in choices[domain, left, right, scope if same_scope else 0]:
                if body == parts[block[0]:block[1]] or not binding_fits(parts, body, block):
                    continue
                groups.add(group)
                binding = condition_binding_key(base_id, relation_digest(group))
                bindings[binding] = (scope, *count)
                stats[scope] += 1
    return tuple(sorted(groups)), bindings, stats


def write_learning(path, info, observations, witnesses, bindings):
    """把原话跨度、交付身份与采用计数登记在模型外的有类型记录。"""
    with path.open("xb"):
        pass
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "CREATE TABLE identity(name TEXT PRIMARY KEY,value BLOB NOT NULL) STRICT;"
            "CREATE TABLE observation(family TEXT,turn INTEGER,domain INTEGER,lim INTEGER,kind INTEGER,"
            "scope BLOB,anchor INTEGER,entity INTEGER,spans BLOB,PRIMARY KEY(family,turn,kind)) STRICT;"
            "CREATE TABLE witness(family TEXT,turn INTEGER,kind INTEGER,scope BLOB,entity INTEGER,prev_role INTEGER,"
            "next_role INTEGER,group_key BLOB,first INTEGER,last INTEGER,PRIMARY KEY(family,turn,kind)) STRICT;"
            "CREATE TABLE binding(key BLOB PRIMARY KEY,scope INTEGER,families INTEGER,entities INTEGER) STRICT;")
        db.executemany("INSERT INTO identity VALUES(?,?)", (
            (name, _canonical_json(value)) for name, value in sorted(info.items())))
        db.executemany("INSERT INTO observation VALUES(?,?,?,?,?,?,?,?,?)", (
            (family, turn, domain, limit, kind, encode_integer_tuple(scope), anchor, entity,
             encode_integer_tuple(pack_record(MEMBER, *(pack_record(MEMBER, (role, first, last), word)
                                                        for role, first, last, word in spans))))
            for family, turn, domain, limit, kind, scope, anchor, entity, spans in observations))
        db.executemany("INSERT INTO witness VALUES(?,?,?,?,?,?,?,?,?,?)", (
            (family, turn, kind, encode_integer_tuple(scope), entity, left, right, encode_integer_tuple(group), first, last)
            for family, turn, kind, scope, entity, left, right, group, first, last in witnesses))
        db.executemany("INSERT INTO binding VALUES(?,?,?,?)", (
            (encode_integer_tuple(key), *row) for key, row in sorted(bindings.items())))


def train(run, parent, source):
    """核对来源身份并以独立账本写出纯整数候选增量。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if any(path.drive.upper() != "K:" for path in (run, parent, source)) or len({run, parent, source}) != 3:
        raise ValueError("条件组训练要求不同的 K 盘目录")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("条件组训练运行已存在")
    if digest(source / "train.json.zip") != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("训练来源身份不符")
    graph_path = parent / SELECTION_PATH
    graph = read_selection_graph(graph_path)
    _, identity, rows = selection_graph_records(graph_path)
    if "condition_binding" in rows:
        raise ValueError("父模型已经采用条件组绑定")
    observations = observe(read_training(source / "train.json.zip"), graph, rows, catalog_rows(source))
    witnesses = collect_groups(observations)
    groups, bindings, stats = fit(rows, witnesses)
    print("observations", sorted(Counter(row[4] for row in observations).items()),
          "witnesses", sorted(Counter(row[2] for row in witnesses).items()),
          "groups", len(groups), "bindings", sorted(stats.items()), flush=True)
    if not bindings:
        raise ValueError("训练见证未支持条件组绑定")
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "parent_graph": bytes(identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "tables": {name: expected for _, name, expected in AREAS.values()},
        "trainers": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_bridges.py", "fit_crosswoz_delivered_lists.py",
            "fit_crosswoz_detail_groups.py", "fit_crosswoz_details.py", "fit_crosswoz_nearby.py",
            "fit_crosswoz_mixed.py", "fit_crosswoz_fragments.py", "fit_crosswoz_turns.py",
            "fit_crosswoz_selection.py")},
        "condition_group_version": 1, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    rows["condition_group"], rows["condition_binding"] = groups, tuple(sorted(bindings))
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), rows)
    write_learning(ledger, info, observations, witnesses, bindings)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
