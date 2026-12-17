"""从相邻目录问答学习具名属性请求的同指关系。"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from typing import NamedTuple

from fit_crosswoz_attributes import PROPERTY_PATH, SELECTION_PATH, opening_candidates, write_evidence
from fit_crosswoz_compound_details import _align, observe
from fit_crosswoz_details import FIELD_IDS
from fit_crosswoz_directory_clauses import directory_course
from fit_crosswoz_gratitude import SPLIT, withheld
from fit_crosswoz_nearby import _support
from fit_crosswoz_property_clauses import _split_witnesses, fit, write_learning
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA, catalog_rows, digest,
    read_training, units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_property_question_graph import read_property_question_graph
from pure_integer_ai.experiments.trained_selection_details import DETAIL_JOIN, PROPERTY, REFERENCE
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, PRESENTATION, read_selection_graph, selection_graph_records,
)
from pure_integer_ai.experiments.trained_selection_property_clauses import PROPERTY_CLAUSE, index_property_clauses
from pure_integer_ai.experiments.trained_selection_subject_clauses import (
    INTRODUCTION_BOUNDARY, INTRODUCTION_CUE, SUBJECT_DESCRIPTION, SUBJECT_INTRODUCTION, description_key,
    introduction_key, subject_clause_roles,
)
from pure_integer_ai.experiments.trained_selection_turns import ANCHOR_NAME, DOMAIN_NAME, MAX_TURN_PARTS, MEMBER, OPENING
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


INTRODUCTION_CUES = (
    "想去", "我想去", "我打算去", "我决定去", "就去", "那就去", "我就去", "我们就去",
    "就选", "那就选", "我就选", "我选择", "我选", "就住", "那就住", "我想住", "我就住", "我想吃",
)
INTRODUCTION_ENDINGS = ("", "吧", "了", "好了")


class SubjectObservation(NamedTuple):
    """保留关系采用前的原问跨度及有来源的目录对象。"""

    family: str
    turn: int
    domain: int
    line: int
    checksum: str
    relation: tuple
    spans: tuple


def subject_aligner(grammar):
    """用课程提出独立对象引入分句的边界，只有原问和答复同时对齐才记见证。"""
    endings = tuple(sorted({tail + "".join(map(chr, mark))
                            for tail in INTRODUCTION_ENDINGS for mark in grammar.clause_boundaries}))

    def align(raw, domain, name, required, lexicon, **options):
        """组合名称、同域修饰或独立引入分句，并回填原句位置。"""
        if not name:
            return None
        left = raw.index(name)
        end = left + len(name)
        matches = []
        for role, word in lexicon.get(raw[end:end + 1], ()):
            if role != DOMAIN_NAME or not raw.startswith(word, end):
                continue
            width = len(word)
            aligned = _align(raw[:end] + raw[end + width:], domain, name, required, lexicon, **options)
            if aligned is not None:
                fields, parts = aligned[1:]
                anchor = next(i for i, part in enumerate(parts) if part[0] == ANCHOR_NAME)
                if anchor + 1 < len(parts) and parts[anchor + 1][0] != DETAIL_JOIN:
                    spans = (*parts[:anchor + 1], (SUBJECT_DESCRIPTION, end, end + width, units(word)),
                             *((r, a + width, b + width, w) for r, a, b, w in parts[anchor + 1:]))
                    matches.append((fields, spans))
        cue = raw[:left]
        if cue in INTRODUCTION_CUES:
            for boundary in endings:
                if not raw.startswith(boundary, end):
                    continue
                start = end + len(boundary)
                aligned = _align(raw[start:], domain, "", required, lexicon, **options)
                if aligned is not None:
                    fields, parts = aligned[1:]
                    spans = ((INTRODUCTION_CUE, 0, left, units(cue)), (ANCHOR_NAME, left, end, ()),
                             (INTRODUCTION_BOUNDARY, end, start, units(boundary)),
                             *((r, a + start, b + start, w) for r, a, b, w in parts))
                    matches.append((fields, spans))
        matches = [item for item in matches if len(item[1]) <= MAX_TURN_PARTS]
        if not matches or len({fields for fields, _ in matches}) != 1:
            return None
        fields, spans = min(matches, key=lambda item: (len(item[1]), item[1]))
        return domain, fields, spans

    return align


def observations(dialogues, graph, catalog, grammar):
    """把同指见证和请求本体分开计数，后者保留原始字段顺序。"""
    aligned, evidence, stats = observe(dialogues, graph, catalog, course_for=directory_course, include_single=True,
                                       local_endings=True, require_list=False, leading_clauses=opening_candidates(grammar),
                                       aligner=subject_aligner(grammar))
    subjects, bodies = [], []
    for family, turn, domain, line, checksum, _, fields, spans in aligned:
        parts = spans[1:] if spans[0][0] == OPENING else spans
        if parts[0][0] == INTRODUCTION_CUE:
            cue, _, boundary, *parts = parts
            first = next((i for i, part in enumerate(parts) if part[0] == DETAIL_JOIN), len(parts))
            source = next((role for role, *_ in parts[:first] if role in (DOMAIN_NAME, REFERENCE)), 0)
            relation = introduction_key(domain, source, cue[-1], boundary[-1])
            scope = domain if source == DOMAIN_NAME else 0
        else:
            index = next(i for i, part in enumerate(parts) if part[0] == SUBJECT_DESCRIPTION)
            following = parts[index + 1][0]
            relation = description_key(domain, PROPERTY if following in fields else following, parts[index][-1])
            parts = (*parts[:index], *parts[index + 1:])
            scope = domain
        subjects.append(SubjectObservation(family, turn, domain, line, checksum, relation, spans))
        bodies.append((family, turn, domain, line, checksum, scope, fields, parts))
    groups, singles = [], []
    for clauses, joins in _split_witnesses(bodies):
        if joins:
            groups.append((clauses, joins))
        else:
            singles.append(clauses[0]._replace(single=1))
    stats.update(observed_descriptions=sum(row.relation[0] == SUBJECT_DESCRIPTION for row in subjects),
                 observed_introductions=sum(row.relation[0] == SUBJECT_INTRODUCTION for row in subjects))
    return groups, singles, subjects, evidence, stats


def learn(graph, records, groups, singles, subjects):
    """采用可与当前属性分句连接的独立会话和对象支持。"""
    clauses, links = fit(groups, singles)
    base = {key for name in ("property_clause", "directory_clause", "attribute_clause") for key in records.get(name, ())}
    joints = {key for name in ("property_link", "directory_link", "attribute_link") for key in records.get(name, ())}
    clauses = {key: proof for key, proof in clauses.items() if key not in base}
    links = {key: proof for key, proof in links.items() if key not in joints}
    index = index_property_clauses(tuple(sorted(base.union(clauses))), tuple(sorted(joints.union(links))),
                                   graph.detail_availability)
    followers, references = subject_clause_roles(index)
    supporters = defaultdict(set)
    for row in subjects:
        supporters[row.relation].add((row.family, (row.domain, row.line)))
    descriptions, introductions = {}, {}
    for key, witnesses in sorted(supporters.items()):
        size = _support(witnesses)
        if min(size) < ORDINARY_SUPPORT:
            continue
        (domain, role), *_ = unpack_record(key, key[0])
        if key[0] == SUBJECT_DESCRIPTION and (domain, role) in followers:
            descriptions[key] = size
        if key[0] == SUBJECT_INTRODUCTION and (domain if role == DOMAIN_NAME else 0, role) in references:
            introductions[key] = size
    if not descriptions and not introductions:
        raise ValueError("属性对象关系缺少独立支持及兼容的后续分句")
    return clauses, links, descriptions, introductions


def write_subjects(ledger, observations, adopted):
    """将原位见证和采用计数保存在模型包外。"""
    with closing(sqlite3.connect(ledger)) as db, db:
        db.executescript(
            "CREATE TABLE subject(family TEXT,turn INTEGER,domain INTEGER,line INTEGER,source BLOB,"
            "relation BLOB NOT NULL,spans BLOB NOT NULL,PRIMARY KEY(family,turn)) STRICT;"
            "CREATE TABLE subject_adoption(key BLOB PRIMARY KEY,families INTEGER,objects INTEGER) STRICT;")
        db.executemany("INSERT INTO subject VALUES(?,?,?,?,?,?,?)", (
            (*row[:4], bytes.fromhex(row.checksum), encode_integer_tuple(row.relation), encode_integer_tuple(pack_record(
                row.relation[0], *(pack_record(MEMBER, (role, left, right), word)
                                   for role, left, right, word in row.spans)))) for row in observations))
        db.executemany("INSERT INTO subject_adoption VALUES(?,?,?)", (
            (encode_integer_tuple(key), *support) for key, support in sorted(adopted.items())))


def train(run, parent, source):
    """继承已验证模型，仅写入拟合会话支持的对象关系增量。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if (any(path.drive.upper() != "K:" for path in (run, parent, source))
            or any(run.is_relative_to(path) or path.is_relative_to(run) for path in (parent, source))):
        raise ValueError("同指训练需要独立 K 盘运行根")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("同指训练运行已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("CrossWOZ 训练分区或许可身份不符")
    graph = read_selection_graph(parent / SELECTION_PATH)
    _, parent_identity, records = selection_graph_records(parent / SELECTION_PATH)
    grammar = read_property_question_graph(parent / PROPERTY_PATH).topic_grammar
    if grammar is None or not grammar.clause_boundaries or not records.get("attribute_clause"):
        raise ValueError("同指训练缺少已验证的属性分句或边界")
    dialogues = {family: row for family, row in read_training(training).items() if not withheld(family)}
    groups, singles, subjects, evidence, stats = observations(dialogues, graph, catalog_rows(source), grammar)
    clauses, links, descriptions, introductions = learn(graph, records, groups, singles, subjects)
    increments = {"attribute_description": descriptions, "attribute_introduction": introductions,
                  "attribute_subject_clause": clauses, "attribute_subject_link": links}
    records.update((name, tuple(sorted(rows))) for name, rows in increments.items() if rows)
    stats.update({name: len(rows) for name, rows in increments.items()})
    fields = {unpack_record(key, PROPERTY_CLAUSE)[0][1] for key in clauses}
    records["presentation"] = tuple(sorted(set(records["presentation"]) | {
        pack_record(PRESENTATION, (DETAIL_FIELD_LABEL, field), units(slot + "："))
        for slot, field in FIELD_IDS.items() if field in fields and (DETAIL_FIELD_LABEL, field) not in graph.presentation}))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "tables": {name: expected for _, name, expected in AREAS.values()},
        "parent_graph": bytes(parent_identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "boundary_graph": bytes(grammar.identity).hex(), "split": SPLIT, "holdout_prefix_less_than": 52,
        "minimum_support": ORDINARY_SUPPORT, "attribute_subject_version": 1,
        "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_attributes.py", "fit_crosswoz_compound_details.py",
            "fit_crosswoz_directory_clauses.py", "fit_crosswoz_delivered_lists.py", "fit_crosswoz_detail_groups.py",
            "fit_crosswoz_details.py", "fit_crosswoz_gratitude.py", "fit_crosswoz_nearby.py",
            "fit_crosswoz_property_clauses.py", "fit_crosswoz_selection.py")},
    }
    print(dict(sorted(stats.items())), flush=True)
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), records)
    write_learning(ledger, info, groups, singles, clauses, links, stats)
    write_evidence(ledger, (), {}, evidence)
    write_subjects(ledger, subjects, descriptions | introductions)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
