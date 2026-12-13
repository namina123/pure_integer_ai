"""用独立问答与并列问答学习可组合的目录字段分句。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple
import sqlite3

from fit_crosswoz_compound_details import _question, observe
from fit_crosswoz_delivered_lists import _named_course, _named_parts
from fit_crosswoz_details import FIELD_IDS, _course, _read_question, grounded_details
from fit_crosswoz_nearby import _support
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA,
    catalog_rows, digest, read_training, units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_details import (
    DETAIL_JOIN, PROPERTY, QUESTION, TARGET_DOMAINS, VICINITY,
)
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, PRESENTATION, read_selection_graph, selection_graph_records,
)
from pure_integer_ai.experiments.trained_selection_property_clauses import (
    PROPERTY_CLAUSE, SOURCE_ROLES, property_clause_key, property_link_key, property_signature,
)
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, CLOSING, DOMAIN_NAME, MAX_LITERAL_WIDTH, MAX_PART_WIDTH, MEMBER,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


SELECTION_PATH = "model/selection.sqlite3"
END_MARKS = frozenset(units("？?。！!"))


class ClauseObservation(NamedTuple):
    """保留原问位置、目录行和同轮字段证据的分句见证。"""

    family: str
    turn: int
    domain: int
    line: int
    checksum: str
    ordinal: int
    scope: int
    field: int
    parts: tuple
    single: int


def _asks(parts):
    """识别分句本身的询问证据。"""
    return int(any(_question(role, word) for role, _, _, word in parts))


def _split(parts, fields):
    """依经核验的连接界限分割已对齐的并列请求。"""
    start, clauses, joins = 0, [], []
    for index, part in enumerate(parts):
        if part[0] == DETAIL_JOIN:
            clauses.append(parts[start:index])
            joins.append(part)
            start = index + 1
    clauses.append(parts[start:])
    return tuple(tuple((PROPERTY if role == field else role, left, right, word)
                       for role, left, right, word in chunk)
                 for field, chunk in zip(fields, clauses, strict=True)), tuple(joins)


def _split_witnesses(compound):
    """从原序并列观察提取两侧分句及连接见证。"""
    for family, turn, domain, line, checksum, scope, fields, parts in compound:
        clauses, joins = _split(parts, fields)
        if any(role in SOURCE_ROLES for chunk in clauses[1:] for role, *_ in chunk):
            continue
        yield tuple(ClauseObservation(family, turn, domain, line, checksum, index, scope if index == 0 else 0,
                                      field, chunk, 0)
                    for index, (field, chunk) in enumerate(zip(fields, clauses, strict=True))), joins


def _single_witnesses(dialogues, graph, catalog, stats):
    """从紧邻答复和图内属性取单字段见证，保留名称或指称位置。"""
    nodes = {(domain, name): node for node, (domain, name) in graph.entities.items()}
    name_counts = Counter(name for _, name in graph.entities.values())
    source = {(domain, line): word for domain, word, line, _, _ in catalog}
    courses, named_courses = {}, {}
    for family, turn, area, domain, line, checksum, (slot,), _, raw in grounded_details(dialogues, catalog, stats):
        word = source[domain, line]
        node = nodes.get((domain, word), 0)
        field = FIELD_IDS[slot]
        if name_counts[word] != 1 or not ((node, field) in graph.directory or (node, field) in graph.facts):
            continue
        name = "".join(map(chr, word))
        address = area, slot
        if raw.count(name) == 1:
            if address not in named_courses:
                named_courses[address] = _named_course(area, (slot,))
            matched = _named_parts(raw, name, (slot,), named_courses[address])
            if matched is None:
                continue
            parts = tuple((PROPERTY if role == field else role, left, right, text)
                          for role, left, right, text in matched[1])
        else:
            if address not in courses:
                first = defaultdict(list)
                for role, text in _course(area, slot):
                    first[text[0]].append((role, text))
                courses[address] = first
            spans = _read_question(raw, courses[address], field in TARGET_DOMAINS)
            if spans is None:
                continue
            parts = tuple((role, left, right, units(raw[left:right])) for role, left, right in spans)
        scope = domain if any(role in (DOMAIN_NAME, ANCHOR_NAME) for role, *_ in parts) else 0
        yield ClauseObservation(family, turn, domain, line, checksum, 0, scope, field, parts, 1)


def _clause_variants(parts, single):
    """独立问句的末尾标点可由已获证连接承担，保留其余角色原位。"""
    yield parts
    if single and parts[-1][0] == CLOSING:
        role, start, end, word = parts[-1]
        if word[-1] in END_MARKS:
            yield (*parts[:-1], (role, start, end - 1, word[:-1])) if len(word) > 1 else parts[:-1]


def _context(scope, field, roles, force, index, share_list_questions):
    """属性和询问词按字段取证，带领域指称保持同域。"""
    role = roles[index]
    typed_question = role == QUESTION and not (share_list_questions and field in TARGET_DOMAINS)
    binding = field if role == PROPERTY or typed_question else scope if role == DOMAIN_NAME else 0
    before = roles[index - 1] if index else 0
    after = roles[index + 1] if index + 1 < len(roles) else 0
    return role, binding, before, after, force[index]


def fit(groups, singles, *, share_list_questions=False):
    """分别采用分句结构、位置词形及有方向的并列连接。"""
    layouts, members, bridges = defaultdict(set), defaultdict(lambda: defaultdict(set)), defaultdict(set)
    observed = [row for clauses, _ in groups for row in clauses]
    for row in (*observed, *singles):
        witness = row.family, (row.domain, row.line)
        for parts in _clause_variants(row.parts, row.single):
            roles = tuple(role for role, *_ in parts)
            force = tuple(int(_question(role, word)) for role, _, _, word in parts)
            layout = row.scope, row.field, roles, force
            layouts[layout].add(witness)
            for index, (_, _, _, word) in enumerate(parts):
                if word:
                    members[_context(*layout, index, share_list_questions)][word].add(witness)
    adopted, signatures = {}, set()
    for (scope, field, roles, force), witnesses in sorted(layouts.items()):
        size = _support(witnesses)
        if min(size) < ORDINARY_SUPPORT:
            continue
        options = tuple(tuple((word, *support) for word, rows in sorted(
            members[_context(scope, field, roles, force, index, share_list_questions)].items())
            if min(support := _support(rows)) >= ORDINARY_SUPPORT) if role != ANCHOR_NAME else ()
            for index, role in enumerate(roles))
        if any(role != ANCHOR_NAME and not choices for role, choices in zip(roles, options, strict=True)):
            continue
        if sum(max((len(word) for word, *_ in choices), default=0) for choices in options) > MAX_LITERAL_WIDTH:
            continue
        asks = int(any(force))
        key = property_clause_key(scope, field, asks, tuple(
            (role, tuple(word for word, *_ in choices)) for role, choices in zip(roles, options, strict=True)))
        adopted[key] = (*size, tuple((index, *item) for index, choices in enumerate(options) for item in choices))
        signatures.add(property_signature(field, roles.count(VICINITY), asks))
    for clauses, joins in groups:
        scopes = tuple(property_signature(row.field, sum(part[0] == VICINITY for part in row.parts),
                                          _asks(row.parts)) for row in clauses)
        first = clauses[0]
        witness = first.family, (first.domain, first.line)
        for left, right, (_, _, _, word) in zip(scopes[:-1], scopes[1:], joins, strict=True):
            if left in signatures and right in signatures and len(word) <= MAX_PART_WIDTH:
                bridges[property_link_key(left, right, int(_question(DETAIL_JOIN, word)), word)].add(witness)
    links = {key: size for key, witnesses in sorted(bridges.items())
             if min(size := _support(witnesses)) >= ORDINARY_SUPPORT}
    return adopted, links


def observations(dialogues, graph, catalog):
    """在固定训练快照收集两种可独立回读的见证。"""
    compound, _, stats = observe(dialogues, graph, catalog)
    groups = tuple(_split_witnesses(compound))
    singles = tuple(_single_witnesses(dialogues, graph, catalog, stats))
    stats.update(compound_groups=len(groups), single_clauses=len(singles))
    return groups, singles, stats


def write_learning(ledger, info, groups, singles, clauses, links, stats):
    """将训练位置和独立支持写入包外有类型账本。"""
    with ledger.open("xb"):
        pass
    with closing(sqlite3.connect(ledger)) as db, db:
        db.executescript(
            "CREATE TABLE identity(name TEXT PRIMARY KEY,value BLOB NOT NULL) STRICT;"
            "CREATE TABLE stat(name TEXT PRIMARY KEY,count INTEGER NOT NULL) STRICT;"
            "CREATE TABLE clause(family TEXT,turn INTEGER,domain INTEGER,line INTEGER,source BLOB,"
            "ordinal INTEGER,scope INTEGER,field INTEGER,spans BLOB,single INTEGER,"
            "PRIMARY KEY(family,turn,ordinal,single)) STRICT;"
            "CREATE TABLE bridge(family TEXT,turn INTEGER,ordinal INTEGER,span BLOB,"
            "PRIMARY KEY(family,turn,ordinal)) STRICT;"
            "CREATE TABLE adoption(key BLOB PRIMARY KEY,families INTEGER,objects INTEGER) STRICT;"
            "CREATE TABLE member(layout BLOB,position INTEGER,word BLOB,families INTEGER,objects INTEGER,"
            "PRIMARY KEY(layout,position,word)) STRICT;")
        db.executemany("INSERT INTO identity VALUES(?,?)", ((name, _canonical_json(value))
                                                           for name, value in sorted(info.items())))
        db.executemany("INSERT INTO stat VALUES(?,?)", sorted(stats.items()))
        rows = (*singles, *(row for group, _ in groups for row in group))
        db.executemany("INSERT INTO clause VALUES(?,?,?,?,?,?,?,?,?,?)", (
            (*row[:4], bytes.fromhex(row.checksum), *row[5:8], encode_integer_tuple(pack_record(
                PROPERTY_CLAUSE, *(pack_record(MEMBER, (role, start, end), word)
                                   for role, start, end, word in row.parts))), row.single)
            for row in sorted(rows)))
        db.executemany("INSERT INTO bridge VALUES(?,?,?,?)", (
            (group[0].family, group[0].turn, index, encode_integer_tuple(pack_record(MEMBER, (role, a, b), word)))
            for group, joins in groups for index, (role, a, b, word) in enumerate(joins)))
        db.executemany("INSERT INTO adoption VALUES(?,?,?)", ((encode_integer_tuple(key), *proof[:2])
                                                            for key, proof in sorted((clauses | links).items())))
        db.executemany("INSERT INTO member VALUES(?,?,?,?,?)", (
            (encode_integer_tuple(key), index, encode_integer_tuple(word), families, objects)
            for key, (_, _, choices) in sorted(clauses.items()) for index, word, families, objects in choices))


def train(run, parent, source):
    """增量编译分句图并复用父图的只读模型组件。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if (any(path.drive.upper() != "K:" for path in (run, parent, source)) or len({run, parent, source}) != 3
            or any(run in path.parents or path in run.parents for path in (parent, source))):
        raise ValueError("分句训练要求互不重叠的 K 盘目录")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("分句训练运行已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("分句训练来源身份不符")
    graph = read_selection_graph(parent / SELECTION_PATH)
    _, parent_identity, records = selection_graph_records(parent / SELECTION_PATH)
    groups, singles, stats = observations(read_training(training), graph, catalog_rows(source))
    clauses, links = fit(groups, singles)
    stats.update(clauses=len(clauses), links=len(links))
    print(dict(sorted(stats.items())), flush=True)
    if not clauses or not links:
        raise ValueError("分句或连接缺少采用证据")
    records["property_clause"] = tuple(sorted(clauses))
    records["property_link"] = tuple(sorted(links))
    fields = {unpack_record(key, PROPERTY_CLAUSE)[0][1] for key in clauses}
    records["presentation"] = tuple(sorted(set(records["presentation"]) | {
        pack_record(PRESENTATION, (DETAIL_FIELD_LABEL, field), units(slot + "："))
        for slot, field in FIELD_IDS.items() if field in fields}))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "tables": {name: expected for _, name, expected in AREAS.values()},
        "parent_graph": bytes(parent_identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_compound_details.py", "fit_crosswoz_delivered_lists.py",
            "fit_crosswoz_details.py", "fit_crosswoz_detail_groups.py", "fit_crosswoz_selection.py")},
        "property_clause_version": 1, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), records)
    write_learning(ledger, info, groups, singles, clauses, links, stats)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    arguments = parser.parse_args()
    train(arguments.run, arguments.parent, arguments.source)
