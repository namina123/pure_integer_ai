"""用具名列表、承接列表和并列请求学习可复用的目录分句。"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from fit_crosswoz_compound_details import course, observe
from fit_crosswoz_details import FIELD_IDS
from fit_crosswoz_property_clauses import SELECTION_PATH, _single_witnesses, _split_witnesses, fit, write_learning
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, REVISION, SOURCE_URL, TRAIN_SHA, catalog_rows, digest, read_training,
    units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_details import DETAIL_JOIN, QUESTION, REFERENCE, TARGET_DOMAINS
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, PRESENTATION, read_selection_graph, selection_graph_records,
)
from pure_integer_ai.experiments.trained_selection_property_clauses import PROPERTY_CLAUSE
from pure_integer_ai.experiments.trained_selection_turns import ANCHOR_NAME
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


FIELD_WORDS = {
    "周边景点": ("景点儿", "游玩的地方", "可以游玩的地方", "能玩的地方", "好玩的地方"),
    "周边酒店": ("住宿的地方", "可以住宿的地方", "可以休息的酒店"),
    "周边餐馆": ("用餐的地方", "可以吃饭的地方", "能吃饭的地方"),
    "门票": ("门票费", "要门票", "需要门票", "收门票"),
}


def directory_course(area, slots):
    """提出可由原问和目录答复证成的名单词形及分句连接。"""
    entries = {pair for pairs in course(area, slots).values() for pair in pairs}
    for slot in slots:
        entries.update((FIELD_IDS[slot], word) for word in FIELD_WORDS.get(slot, ()))
    entries.update((REFERENCE, word) for word in ("他", "她", "这儿", "那儿"))
    entries.update((QUESTION, word) for word in ("有没", "可有", "都有哪些", "都有啥", "都有些什么", "还有什么"))
    entries.update((DETAIL_JOIN, word) for word in ("，之后", "，然后", "，接着", "，再问一下", "？然后", "？另外，"))
    first = defaultdict(list)
    for role, word in sorted(entries, key=lambda item: (-len(item[1]), item)):
        first[word[0]].append((role, word))
    return first


def observations(dialogues, graph, catalog):
    aligned, witnesses, stats = observe(dialogues, graph, catalog, course_for=directory_course,
                                        include_single=True, local_endings=True)
    lists, groups = [], []
    for clauses, joins in _split_witnesses(aligned):
        if joins:
            groups.append((clauses, joins))
        else:
            lists.append(clauses[0]._replace(single=1))
    singles = tuple(row for row in _single_witnesses(dialogues, graph, catalog, stats)
                    if row.field not in TARGET_DOMAINS)
    stats.update(single_lists=len(lists), named_lists=sum(any(role == ANCHOR_NAME for role, *_ in row.parts) for row in lists),
        compound_groups=len(groups), single_scalar=len(singles))
    return tuple(groups), (*lists, *singles), witnesses, stats


def train(run, parent, source):
    """增量写入目录分句和连接，继承其余模型组件。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if (any(path.drive.upper() != "K:" for path in (run, parent, source))
            or any(run == path or run in path.parents or path in run.parents for path in (parent, source))):
        raise ValueError("目录分句训练要求独立 K 盘运行目录")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("目录分句训练运行已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("目录分句训练来源身份不符")
    inherited = parent / SELECTION_PATH
    graph = read_selection_graph(inherited)
    _, parent_identity, records = selection_graph_records(inherited)
    groups, singles, witnesses, stats = observations(read_training(training), graph, catalog_rows(source))
    clauses, links = fit(groups, singles, share_list_questions=True)
    inherited_clauses, inherited_links = set(records["property_clause"]), set(records["property_link"])
    clauses = {key: proof for key, proof in clauses.items() if key not in inherited_clauses}
    links = {key: proof for key, proof in links.items() if key not in inherited_links}
    if not clauses:
        raise ValueError("目录分句没有足够采用证据")
    stats.update(directory_clauses=len(clauses), directory_links=len(links))
    print(dict(sorted(stats.items())), flush=True)
    records["directory_clause"] = tuple(sorted(clauses))
    records["directory_link"] = tuple(sorted(links))
    fields = {unpack_record(key, PROPERTY_CLAUSE)[0][1] for key in clauses}
    records["presentation"] = tuple(sorted(set(records["presentation"]) | {
        pack_record(PRESENTATION, (DETAIL_FIELD_LABEL, field), units(slot + "："))
        for slot, field in FIELD_IDS.items() if field in fields}))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "tables": {name: expected for _, name, expected in AREAS.values()},
        "parent_graph": bytes(parent_identity).hex(),
        "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_property_clauses.py", "fit_crosswoz_compound_details.py",
            "fit_crosswoz_delivered_lists.py", "fit_crosswoz_details.py", "fit_crosswoz_detail_groups.py",
            "fit_crosswoz_selection.py")},
        "directory_clause_version": 1, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), records)
    write_learning(ledger, info, groups, singles, clauses, links, stats)
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("CREATE TABLE field_evidence(family TEXT,turn INTEGER,field INTEGER,present INTEGER,key BLOB,"
                   "PRIMARY KEY(family,turn,field)) STRICT")
        accepted = {(group[0].family, group[0].turn) for group, _ in groups}
        accepted.update((row.family, row.turn) for row in singles if row.field in TARGET_DOMAINS)
        db.executemany("INSERT INTO field_evidence VALUES(?,?,?,?,?)", (
            (*row[:4], encode_integer_tuple(row[-1])) for row in sorted(witnesses) if row[:2] in accepted))
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
