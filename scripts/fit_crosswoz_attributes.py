"""从已交付的目录问答学习有序属性分句及独立开场。"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from fit_crosswoz_compound_details import observe
from fit_crosswoz_details import FIELD_IDS
from fit_crosswoz_directory_clauses import directory_course
from fit_crosswoz_gratitude import SPLIT, withheld
from fit_crosswoz_nearby import _support
from fit_crosswoz_property_clauses import SELECTION_PATH, _split_witnesses, fit, write_learning
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA, catalog_rows, digest,
    read_training, units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_property_question_graph import read_property_question_graph
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, PRESENTATION, read_selection_graph, selection_graph_records,
)
from pure_integer_ai.experiments.trained_selection_property_clauses import PROPERTY_CLAUSE
from pure_integer_ai.experiments.trained_selection_turns import MAX_PART_WIDTH, OPENING
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


PROPERTY_PATH = "model/property_questions.sqlite3"


def opening_candidates(grammar):
    """复用父图中有边界的中性分句作为待取证开场。"""
    return tuple(sorted({"".join(map(chr, (*clause, *boundary)))
                         for clause in grammar.neutral_clauses for boundary in grammar.clause_boundaries
                         if len(clause) + len(boundary) <= MAX_PART_WIDTH}))


def observations(dialogues, graph, catalog, candidates, *, carry_scalar=False):
    """分别记录开场与属性请求的位置，保留答复和目录证据。"""
    aligned, evidence, stats = observe(dialogues, graph, catalog, course_for=directory_course,
                                       include_single=True, local_endings=True, require_list=False,
                                       leading_clauses=candidates, carry_scalar=carry_scalar)
    openings = frozenset(map(units, candidates))
    bodies, heads, groups, singles = [], [], [], []
    for *row, parts in aligned:
        role, start, end, word = parts[0]
        if role == OPENING and word in openings:
            family, turn, domain, line, checksum, *_ = row
            heads.append((family, turn, domain, line, checksum, start, end, word))
            parts = parts[1:]
        bodies.append((*row, parts))
    for clauses, joins in _split_witnesses(bodies):
        if joins:
            groups.append((clauses, joins))
        else:
            singles.append(clauses[0]._replace(single=1))
    stats.update(opening_observations=len(heads), compound_groups=len(groups), single_clauses=len(singles))
    return groups, singles, heads, evidence, stats


def write_evidence(ledger, heads, openings, evidence):
    """在模型外存放开场原位置、采用计数及字段答复见证。"""
    with closing(sqlite3.connect(ledger)) as db, db:
        db.executescript(
            "CREATE TABLE opening(family TEXT,turn INTEGER,domain INTEGER,line INTEGER,source BLOB,"
            "start INTEGER,end INTEGER,word BLOB,PRIMARY KEY(family,turn)) STRICT;"
            "CREATE TABLE opening_adoption(key BLOB PRIMARY KEY,families INTEGER,objects INTEGER) STRICT;"
            "CREATE TABLE field_evidence(family TEXT,turn INTEGER,field INTEGER,present INTEGER,key BLOB,"
            "PRIMARY KEY(family,turn,field)) STRICT;")
        db.executemany("INSERT INTO opening VALUES(?,?,?,?,?,?,?,?)", (
            (*row[:4], bytes.fromhex(row[4]), *row[5:7], encode_integer_tuple(row[7])) for row in heads))
        db.executemany("INSERT INTO opening_adoption VALUES(?,?,?)", (
            (encode_integer_tuple(key), *size) for key, size in sorted(openings.items())))
        db.executemany("INSERT INTO field_evidence VALUES(?,?,?,?,?)", (
            (*row[:4], encode_integer_tuple(row[-1])) for row in sorted(evidence)))


def train(run, parent, source):
    """只从拟合会话增量训练属性图，复用父图的只读组件。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if (any(path.drive.upper() != "K:" for path in (run, parent, source))
            or any(run.is_relative_to(path) or path.is_relative_to(run) for path in (parent, source))):
        raise ValueError("属性训练需要独立 K 盘运行根")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("属性训练运行已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("CrossWOZ 训练分区或许可身份不符")
    graph = read_selection_graph(parent / SELECTION_PATH)
    _, parent_identity, records = selection_graph_records(parent / SELECTION_PATH)
    grammar = read_property_question_graph(parent / PROPERTY_PATH).topic_grammar
    if grammar is None or not grammar.neutral_clauses or not grammar.clause_boundaries:
        raise ValueError("父图缺少有序中性分句和边界")
    dialogues = {family: row for family, row in read_training(training).items() if not withheld(family)}
    groups, singles, heads, evidence, stats = observations(dialogues, graph, catalog_rows(source),
                                                          opening_candidates(grammar))
    clauses, links = fit(groups, singles)
    head_support = defaultdict(set)
    for family, _, domain, line, _, _, _, word in heads:
        head_support[word].add((family, (domain, line)))
    openings = {pack_record(OPENING, word): size for word, witnesses in head_support.items()
                if min(size := _support(witnesses)) >= ORDINARY_SUPPORT}
    if not clauses:
        raise ValueError("属性分句缺少重复支持")
    stats.update(attribute_clauses=len(clauses), attribute_links=len(links), attribute_openings=len(openings))
    print(dict(sorted(stats.items())), flush=True)
    records["attribute_clause"] = tuple(sorted(clauses))
    records["attribute_link"] = tuple(sorted(links))
    records["attribute_opening"] = tuple(sorted(openings))
    fields = {unpack_record(key, PROPERTY_CLAUSE)[0][1] for key in clauses}
    records["presentation"] = tuple(sorted(set(records["presentation"]) | {
        pack_record(PRESENTATION, (DETAIL_FIELD_LABEL, field), units(slot + "："))
        for slot, field in FIELD_IDS.items() if field in fields and (DETAIL_FIELD_LABEL, field) not in graph.presentation}))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "tables": {name: expected for _, name, expected in AREAS.values()},
        "parent_graph": bytes(parent_identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "opening_graph": bytes(grammar.identity).hex(), "split": SPLIT, "holdout_prefix_less_than": 52,
        "minimum_support": ORDINARY_SUPPORT, "attribute_version": 1,
        "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_compound_details.py", "fit_crosswoz_directory_clauses.py",
            "fit_crosswoz_delivered_lists.py", "fit_crosswoz_detail_groups.py", "fit_crosswoz_details.py",
            "fit_crosswoz_gratitude.py", "fit_crosswoz_nearby.py", "fit_crosswoz_property_clauses.py",
            "fit_crosswoz_selection.py")},
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), records)
    write_learning(ledger, info, groups, singles, clauses, links, stats)
    write_evidence(ledger, heads, openings, evidence)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
