"""从目录和实际答复学习同一对象的并列属性及列表。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from fit_crosswoz_delivered_lists import JOINS, SCOPE, _covered_fields, _named_course, _record_parts
from fit_crosswoz_detail_groups import _is_request, group_course, write_learning
from fit_crosswoz_details import DELIVERY_ACTS, FIELD_IDS, MISSING
from fit_crosswoz_nearby import AREA_NAMES, _support, delivered
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA,
    catalog_rows, digest, read_training, units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_details import (
    DETAIL_JOIN, PROPERTY, REFERENCE, TARGET_DOMAINS, compound_detail_key, compound_detail_scope,
)
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, PRESENTATION, read_selection_graph, selection_graph_records,
)
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, CLOSING, DOMAIN_NAME, MAX_LITERAL_WIDTH, MAX_TURN_PARTS, OPENING,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


SELECTION_PATH = "model/selection.sqlite3"
SOURCE_ROLES = (ANCHOR_NAME, DOMAIN_NAME, REFERENCE)


def course(area, slots):
    """只在训练时提出分句、字段和来源跨度的候选。"""
    entries = {item for index in (_named_course(area, slots), group_course(area, slots))
               for options in index.values() for item in options}
    entries.update((DETAIL_JOIN, word) for word in (*JOINS, "，再", "，另外", "。还有", "！", "!"))
    first = defaultdict(list)
    for role, word in sorted(entries, key=lambda item: (-len(item[1]), item)):
        first[word[0]].append((role, word))
    return first


def _question(role, word):
    """标识有请求力的跨度，避免只从句尾陈述采用问式。"""
    return _is_request(role, word) or (role == DETAIL_JOIN and any(unit in (63, 65311) for unit in word))


def _align(raw, domain, name, required, lexicon, *, include_single=False, local_endings=False, require_list=True):
    """消费整轮原话，保持唯一来源和不竞争的字段原序。"""
    if not 1 <= len(raw) <= 180 or any(marker in raw for marker in SCOPE):
        return None
    left = raw.index(name) if name else len(raw)
    right = left + len(name)
    agenda, matches, visits = [(0, (), ())], [], 0
    while agenda:
        start, parts, fields = agenda.pop()
        visits += 1
        if visits > 4096:
            return None
        roles = tuple(part[0] for part in parts)
        if start == len(raw):
            scope = domain if ANCHOR_NAME in roles or DOMAIN_NAME in roles else 0
            if (len(fields) == len(required)
                    and compound_detail_scope(roles, fields, scope, required, allow_single=include_single,
                                              require_list=require_list)
                    and any(_question(PROPERTY if role in required else role, word)
                            for role, _, _, word in parts)):
                matches.append((scope, fields, parts))
            continue
        if len(parts) >= MAX_TURN_PARTS:
            continue
        if name and start == left:
            if not set(roles).intersection(SOURCE_ROLES) and roles[-1:] != (CLOSING,):
                agenda.append((right, (*parts, (ANCHOR_NAME, left, right, ())), fields))
            continue
        for role, word in lexicon.get(raw[start], ()):
            end = start + len(word)
            if (not raw.startswith(word, start) or start < left < end or role in fields
                    or (role in SOURCE_ROLES and (name or set(roles).intersection(SOURCE_ROLES)))
                    or (role == OPENING and any(item != OPENING for item in roles))
                    or (roles[-1:] == (CLOSING,) and role != DETAIL_JOIN)
                    or (role == CLOSING and end != len(raw) and not local_endings)
                    or (role == DETAIL_JOIN and len(fields) != 1 + roles.count(DETAIL_JOIN))):
                continue
            ordered = (*fields, role) if role in required else fields
            agenda.append((end, (*parts, (role, start, end, units(word))), ordered))
    if not matches or len({fields for _, fields, _ in matches}) != 1:
        return None
    return min(matches, key=lambda item: (
        -sum(role in SOURCE_ROLES for role, *_ in item[2]), len(item[2]),
        tuple((start - end, role) for role, start, end, _ in item[2]),
    ))


def _missing(slot, field, area, value, reply):
    """目录确无值时，要求标注和明确提及该字段的缺值短语。"""
    if value is not None and value != [] and not (isinstance(value, str) and value in MISSING):
        return ()
    labels = {label for act, where, prop, label in reply["dialog_act"]
              if act in DELIVERY_ACTS and where == area and prop == slot}
    if not labels or not labels <= MISSING - {""}:
        return ()
    terms = {slot, *(word for role, word in _named_course(area, (slot,)).get(slot[0], ()) if role == field)}
    if field in TARGET_DOMAINS:
        terms.add(slot[2:])
    raw = reply["content"]
    for phrase in sorted({a + b for a in ("无", "暂无", "没有", "没有任何", "查不到") for b in terms}
                         | {slot + phrase for phrase in ("未知", "暂无", "没有信息")}, key=lambda word: (-len(word), word)):
        start = raw.find(phrase)
        if start >= 0:
            return start, start + len(phrase)
    return ()


def scalar_previous(messages, turn, graph, catalog, names):
    """由紧邻具名请求和真实属性答复恢复训练主体，保留字段见证。"""
    if turn < 2:
        return None
    request, reply = messages[turn - 2:turn]
    if (request["role"], reply["role"]) != ("usr", "sys"):
        return None
    row = _covered_fields(request, reply, catalog, names, require_list=False)
    if row is None:
        return None
    area, _, node, name, _, _, slots, answers = row
    if (any(FIELD_IDS[slot] in TARGET_DOMAINS or FIELD_IDS[slot] not in answers
            or ((node, FIELD_IDS[slot]) not in graph.directory and (node, FIELD_IDS[slot]) not in graph.facts)
            for slot in slots)
            or any(act in DELIVERY_ACTS and where in AREAS and prop == "名称" and (where, value) != (area, name)
                   for act, where, prop, value in reply["dialog_act"])
            or delivered(reply, names) not in (0, node)):
        return None
    return row


def observe(dialogues, graph, catalog, *, course_for=course, include_single=False, local_endings=False,
            require_list=True, leading_clauses=(), aligner=_align, carry_scalar=False):
    """收集原序布局、逐字段见证和区分不齐备的分母。"""
    names = {(domain, word): node for node, (domain, word) in graph.entities.items()}
    copies = Counter(word for _, word in graph.entities.values())
    names = {key: node for key, node in names.items() if copies[key[1]] == 1}
    catalog = {(domain, "".join(map(chr, word))): (line, checksum, values)
               for domain, word, line, checksum, values in catalog}
    openings = defaultdict(list)
    for word in leading_clauses:
        openings[word[0]].append(word)
    courses, stats, observations, states = {}, Counter(), [], []
    for family, dialogue in sorted(dialogues.items()):
        messages = dialogue["messages"]
        for turn, (item, reply) in enumerate(zip(messages[:-1], messages[1:], strict=True)):
            if (item["role"], reply["role"]) != ("usr", "sys"):
                continue
            requests = {slot for act, _, slot, _ in item["dialog_act"] if act == "Request"}
            if (len(requests) < (1 if include_single else 2)
                    or (require_list and not any(FIELD_IDS.get(slot) in TARGET_DOMAINS for slot in requests))):
                continue
            stats["eligible"] += 1
            node = delivered(messages[turn - 1], names) if turn else 0
            previous = ()
            if node:
                before, word = graph.entities[node]
                previous = AREA_NAMES[before], "".join(map(chr, word))
            elif carry_scalar:
                seed = scalar_previous(messages, turn, graph, catalog, names)
                if seed is not None:
                    previous = seed[0], seed[3]
                    stats["scalar_previous"] += 1
            row = _covered_fields(item, reply, catalog, names, previous, require_list=require_list)
            if row is None:
                stats["unbound"] += 1
                continue
            area, domain, node, name, line, checksum, slots, answers = row
            if any(act in DELIVERY_ACTS and where in AREAS and prop == "名称" and (where, other) != (area, name)
                   for act, where, prop, other in reply["dialog_act"]):
                stats["competing_reply"] += 1
                continue
            values = catalog[domain, name][2]
            field_support = {}
            for slot in slots:
                field = FIELD_IDS[slot]
                directory = graph.directory.get((node, field))
                fact = graph.facts.get((node, field))
                if field in answers and (directory is not None or fact is not None):
                    if include_single and field in TARGET_DOMAINS and any(
                            names.get((TARGET_DOMAINS[field], units(label))) not in directory.targets
                            for label in answers[field]):
                        continue
                    key = directory.key if directory is not None else fact[1]
                    field_support[field] = 1, key
                elif directory is None and fact is None:
                    span = _missing(slot, field, area, values.get(slot), reply)
                    if span:
                        field_support[field] = 0, span
            if len(field_support) != len(slots):
                stats["unverified"] += 1
                continue
            if not any(status and (not (require_list and include_single) or field in TARGET_DOMAINS)
                       for field, (status, _) in field_support.items()):
                stats["all_missing"] += 1
                continue
            raw = item["content"]
            named = name if raw.count(name) == 1 else ""
            stats["grounded/named" if named else "grounded/carried"] += 1
            address = area, slots
            if address not in courses:
                courses[address] = course_for(area, slots)
            # 已获证开场保留独立的原话跨度。
            prefix = max((word for word in openings.get(raw[:1], ()) if raw.startswith(word)),
                         key=len, default="")
            if prefix and named and raw.index(named) < len(prefix):
                continue
            match = aligner(raw[len(prefix):], domain, named, frozenset(field_support), courses[address],
                            include_single=include_single, local_endings=local_endings, require_list=require_list)
            if match is None:
                continue
            scope, fields, parts = match
            if prefix:
                offset = len(prefix)
                parts = ((OPENING, 0, offset, units(prefix)),
                         *((role, left + offset, right + offset, word) for role, left, right, word in parts))
            source_role = next((role for role, *_ in parts if role in SOURCE_ROLES), 0)
            stats[f"aligned/{source_role}"] += 1
            stats["aligned_missing"] += any(status == 0 for status, _ in field_support.values())
            observations.append((family, turn, domain, line, checksum, scope, fields, parts))
            states.extend((family, turn, field, *field_support[field]) for field in fields)
    return tuple(observations), tuple(states), stats


def _contexts(layout, reuse):
    """局部连接跨来源形式共享，带领域的回指词保持域约束。"""
    scope, fields, roles = layout
    generic = _record_parts(((REFERENCE if role in SOURCE_ROLES else role,) for role in roles), fields)
    return tuple(
        (role, scope if role == DOMAIN_NAME else 0, generic[max(0, index - 1):index + 2], int(index == 0))
        if reuse else (layout, index)
        for index, role in enumerate(roles)
    )


def adopt(observations, *, reuse=True):
    """分别核对来源与字段、全轮结构和词形位置的独立支持。"""
    shapes, bindings, members = defaultdict(set), defaultdict(set), defaultdict(lambda: defaultdict(set))
    layouts = {}
    for family, _, domain, line, _, scope, fields, parts in observations:
        roles = tuple(role for role, *_ in parts)
        layout = scope, fields, roles
        shape = _record_parts(((REFERENCE if role in SOURCE_ROLES else role,) for role in roles), fields)
        source = next((role for role in roles if role in SOURCE_ROLES), 0)
        binding = scope, source, fields
        witness = family, (domain, line)
        shapes[shape if reuse else layout].add(witness)
        bindings[binding].add(witness)
        contexts = _contexts(layout, reuse)
        layouts[layout] = shape if reuse else layout, binding, contexts
        for context, (_, _, _, word) in zip(contexts, parts, strict=True):
            if word:
                members[context][word].add(witness)
    adopted = {}
    for (scope, fields, roles), (shape, binding, contexts) in sorted(layouts.items()):
        support = tuple(map(min, zip(_support(shapes[shape]), _support(bindings[binding]), strict=True)))
        if min(support) < ORDINARY_SUPPORT:
            continue
        options = tuple(tuple((word, *size) for word, witnesses in sorted(members[context].items())
                              if min(size := _support(witnesses)) >= ORDINARY_SUPPORT)
                        for context in contexts)
        if any(not group and role != ANCHOR_NAME for role, group in zip(roles, options, strict=True)):
            continue
        if sum(max((len(word) for word, *_ in group), default=0) for group in options) > MAX_LITERAL_WIDTH:
            continue
        parts = tuple((PROPERTY if role in fields else role, tuple(word for word, *_ in group))
                      for role, group in zip(roles, options, strict=True))
        if not any(words and all(_question(role, word) for word in words) for role, words in parts):
            continue
        witnesses = tuple((index, *item) for index, group in enumerate(options) for item in group)
        adopted[compound_detail_key(scope, fields, parts)] = (*support, witnesses)
    return adopted


def train(run, parent, source):
    """在包外保存逐字段见证，以父图增量构建可冷读的候选。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if any(path.drive.upper() != "K:" for path in (run, parent, source)) or len({run, parent, source}) != 3:
        raise ValueError("并列目录训练要求不同的 K 盘目录")
    if any(run in path.parents or path in run.parents for path in (parent, source)):
        raise ValueError("运行根与已有模型或来源重叠")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("并列目录训练运行已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("来源快照身份不符")
    graph = read_selection_graph(parent / SELECTION_PATH)
    _, identity, records = selection_graph_records(parent / SELECTION_PATH)
    observations, states, stats = observe(read_training(training), graph, catalog_rows(source))
    layouts = adopt(observations)
    stats["layouts"] = len(layouts)
    print(dict(sorted(stats.items())), flush=True)
    if not layouts:
        raise ValueError("无获证的并列目录布局")
    records["compound_detail"] = tuple(sorted(set(records.get("compound_detail", ())) | layouts.keys()))
    fields = {field for key in layouts for field in unpack_record(key, key[0])[0][1:]}
    records["presentation"] = tuple(sorted(set(records["presentation"]) | {
        pack_record(PRESENTATION, (DETAIL_FIELD_LABEL, field), units(slot + "："))
        for slot, field in FIELD_IDS.items() if field in fields}))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "tables": {filename: expected for _, filename, expected in AREAS.values()},
        "parent_graph": bytes(identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_delivered_lists.py", "fit_crosswoz_details.py",
            "fit_crosswoz_detail_groups.py", "fit_crosswoz_nearby.py", "fit_crosswoz_selection.py")},
        "compound_detail_version": 1, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), records)
    write_learning(ledger, info, observations, layouts, stats)
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("CREATE TABLE field(family TEXT,turn INTEGER,field INTEGER,status INTEGER,proof BLOB,"
                   "PRIMARY KEY(family,turn,field)) STRICT")
        db.executemany("INSERT INTO field VALUES(?,?,?,?,?)",
                       ((*state, encode_integer_tuple(proof)) for *state, proof in states))
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    arguments = parser.parse_args()
    train(arguments.run, arguments.parent, arguments.source)
