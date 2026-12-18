"""联合具名与连续属性问答训练有来源的承接词形和有序分句。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from fit_crosswoz_attributes import PROPERTY_PATH, SELECTION_PATH, observations, write_evidence
from fit_crosswoz_compound_details import scalar_previous
from fit_crosswoz_details import FIELD_IDS
from fit_crosswoz_gratitude import SPLIT, withheld
from fit_crosswoz_nearby import EXTRA_MEMBERS, _support, delivered
from fit_crosswoz_property_clauses import fit, write_learning
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA, catalog_rows, digest,
    read_training, units, write_candidate_manifest, write_graph_records,
)
from fit_crosswoz_turns import ROLE_COURSE
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_property_question_graph import read_property_question_graph
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, PRESENTATION, read_selection_graph, selection_graph_records,
)
from pure_integer_ai.experiments.trained_selection_property_clauses import PROPERTY_CLAUSE
from pure_integer_ai.experiments.trained_selection_turns import MAX_PART_WIDTH, OPENING
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


def continuation_openings(grammar):
    """复用已有教师课程提出开场候选，实际采用仍需问答和目录重复支持。"""
    heads = {"".join(map(chr, clause)) for clause in grammar.neutral_clauses}
    heads.update(ROLE_COURSE[OPENING])
    heads.update(EXTRA_MEMBERS[OPENING])
    return tuple(sorted({head + "".join(map(chr, boundary))
                         for head in heads for boundary in grammar.clause_boundaries
                         if len(head) + len(boundary) <= MAX_PART_WIDTH}))


def write_seeds(ledger, dialogues, graph, catalog, groups, singles):
    """记录被分句采用的前问、紧邻答复及所有当前图字段证明。"""
    copies = Counter(word for _, word in graph.entities.values())
    names = {(domain, word): node for node, (domain, word) in graph.entities.items() if copies[word] == 1}
    unique_names = tuple("".join(map(chr, word)) for word, count in copies.items() if count == 1)
    source = {(domain, "".join(map(chr, word))): (line, checksum, values)
              for domain, word, line, checksum, values in catalog}
    accepted = {(row.family, row.turn) for row in singles}
    accepted.update((rows[0].family, rows[0].turn) for rows, _ in groups)
    seeds = []
    for family, turn in sorted(accepted):
        messages = dialogues[family]["messages"]
        if not turn or delivered(messages[turn - 1], names):
            continue
        current = messages[turn]
        if (any(act == "Inform" and area in AREAS and slot == "名称"
                for act, area, slot, _ in current["dialog_act"])
                or any(name in current["content"] for name in unique_names)):
            continue
        seed = scalar_previous(messages, turn, graph, source, names)
        if seed is None:
            continue
        _, domain, node, _, line, checksum, slots, _ = seed
        for slot in slots:
            field = FIELD_IDS[slot]
            directory = graph.directory.get((node, field))
            proof = directory.key if directory is not None else graph.facts[node, field][1]
            seeds.append((family, turn, turn - 2, domain, node, line, bytes.fromhex(checksum), field,
                          encode_integer_tuple(proof)))
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("CREATE TABLE scalar_seed(family TEXT,turn INTEGER,prior_turn INTEGER,domain INTEGER,"
                   "node INTEGER,line INTEGER,source BLOB,field INTEGER,proof BLOB,"
                   "PRIMARY KEY(family,turn,field)) STRICT")
        db.executemany("INSERT INTO scalar_seed VALUES(?,?,?,?,?,?,?,?,?)", seeds)


def train(run, parent, source):
    """在独立 K 盘运行根联合训练，候选只继承模型及整数语言关系。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if (any(path.drive.upper() != "K:" for path in (run, parent, source))
            or any(run.is_relative_to(path) or path.is_relative_to(run) for path in (parent, source))):
        raise ValueError("属性承接训练需要独立 K 盘运行根")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("属性承接训练运行已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("CrossWOZ 训练分区或许可身份不符")
    graph = read_selection_graph(parent / SELECTION_PATH)
    _, parent_identity, records = selection_graph_records(parent / SELECTION_PATH)
    grammar = read_property_question_graph(parent / PROPERTY_PATH).topic_grammar
    if grammar is None or not grammar.neutral_clauses or not grammar.clause_boundaries:
        raise ValueError("父图缺少有序中性分句和边界")
    dialogues = {family: row for family, row in read_training(training).items() if not withheld(family)}
    catalog = catalog_rows(source)
    groups, singles, heads, evidence, stats = observations(
        dialogues, graph, catalog, continuation_openings(grammar), carry_scalar=True)
    clauses, links = fit(groups, singles)
    prior_clauses = set(records.get("attribute_clause", ()))
    prior_links = set(records.get("attribute_link", ()))
    clauses = {key: proof for key, proof in clauses.items() if key not in prior_clauses}
    links = {key: proof for key, proof in links.items() if key not in prior_links}
    supporters = defaultdict(set)
    for family, _, domain, line, _, _, _, word in heads:
        supporters[word].add((family, (domain, line)))
    prior_openings = set(records.get("attribute_opening", ()))
    openings = {pack_record(OPENING, word): size for word, rows in supporters.items()
                if min(size := _support(rows)) >= ORDINARY_SUPPORT and pack_record(OPENING, word) not in prior_openings}
    if not clauses and not links and not openings:
        raise ValueError("属性承接缺少可采用的新关系")
    stats.update(attribute_clauses=len(clauses), attribute_links=len(links), attribute_openings=len(openings))
    print(dict(sorted(stats.items())), flush=True)
    records["attribute_clause"] = tuple(sorted(prior_clauses.union(clauses)))
    records["attribute_link"] = tuple(sorted(prior_links.union(links)))
    records["attribute_opening"] = tuple(sorted(prior_openings.union(openings)))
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
        "minimum_support": ORDINARY_SUPPORT, "attribute_continuation_version": 1,
        "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_attributes.py", "fit_crosswoz_compound_details.py",
            "fit_crosswoz_directory_clauses.py", "fit_crosswoz_delivered_lists.py", "fit_crosswoz_detail_groups.py",
            "fit_crosswoz_details.py", "fit_crosswoz_gratitude.py", "fit_crosswoz_nearby.py",
            "fit_crosswoz_property_clauses.py", "fit_crosswoz_selection.py", "fit_crosswoz_turns.py")},
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), records)
    write_learning(ledger, info, groups, singles, clauses, links, stats)
    write_evidence(ledger, heads, openings, evidence)
    write_seeds(ledger, dialogues, graph, catalog, groups, singles)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
