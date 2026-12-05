"""从同一目录对象的相邻问答学习有序多属性续问。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from fit_crosswoz_details import (
    FIELD_IDS, LIST_QUESTIONS, QUESTION_PROPERTIES, WEAK_REQUESTS, _course, _read_question, grounded_details,
)
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA,
    catalog_rows, digest, read_training, units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_details import DETAIL_GROUP, DETAIL_JOIN, PROPERTY, QUESTION, detail_group_key
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, DETAIL_FIELD_SEPARATOR, DETAIL_UNKNOWN, PRESENTATION, selection_graph_records,
)
from pure_integer_ai.experiments.trained_selection_turns import (
    CLOSING, DOMAIN_NAME, MAX_LITERAL_WIDTH, MEMBER, REQUEST_CUE,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


SELECTION_PATH = "model/selection.sqlite3"
JOINS = ("和", "及", "以及", "跟", "与", "、", "，", ",", "还有", "，还有", "，以及", "，和", "和它的")
GROUP_QUESTIONS = ("分别是什么", "各是什么", "分别是多少", "都是什么", "分别是", "分别", "都")
GROUP_REQUESTS = ("能告诉我一下", "麻烦告诉我一下", "方便告诉我", "方便给我", "请提供", "帮我看看")


def group_course(area, slots):
    """同一份词形课程在各属性位置保留独立字段角色。"""
    entries = {(FIELD_IDS[slot] if role == PROPERTY else role, word)
               for slot in slots for role, word in _course(area, slot)}
    entries.update((DETAIL_JOIN, word) for word in JOINS)
    entries.update((QUESTION, word) for word in GROUP_QUESTIONS)
    entries.update((REQUEST_CUE, word) for word in GROUP_REQUESTS)
    first = defaultdict(list)
    for role, word in sorted(entries, key=lambda item: (-len(item[1]), item[0], item[1])):
        first[word[0]].append((role, word))
    return first


def observe(dialogues, catalog):
    """对齐所有属性的原文位置，保留会话与唯一对象见证。"""
    courses, observations, stats = {}, [], Counter()
    for family, turn, area, domain, line, checksum, slots, _, raw in grounded_details(
            dialogues, catalog, stats, multiple=True):
        address = area, slots
        if address not in courses:
            courses[address] = group_course(area, slots)
        required = tuple(FIELD_IDS[slot] for slot in slots)
        spans = _read_question(raw, courses[address], False, required)
        if spans is None:
            continue
        fields = tuple(role for role, _, _ in spans if role in required)
        parts = tuple((role, start, end, units(raw[start:end])) for role, start, end in spans)
        scope = domain if any(role == DOMAIN_NAME for role, _, _, _ in parts) else 0
        observations.append((family, turn, domain, line, checksum, scope, fields, parts))
    stats["detail_observations"] = len(observations)
    return tuple(observations), stats


def _support(witnesses):
    """分别计数会话和带域目录行，两者均需独立。"""
    return len({row[0] for row in witnesses}), len({row[1:] for row in witnesses})


def _word_context(layout, index):
    """按字段、相邻角色和疑问位置界定可复用词形。"""
    scope, fields, roles, question = layout
    role = roles[index]
    generic = tuple(PROPERTY if item in fields else item for item in roles)
    left = generic[index - 1] if index else 0
    right = generic[index + 1] if index + 1 < len(roles) else 0
    if role in fields:
        return PROPERTY, role, left, right
    if role == DOMAIN_NAME:
        return role, scope, left, right
    if role == QUESTION:
        clause = roles[:index].count(DETAIL_JOIN)
        return role, fields[clause], left, right, question
    if role == REQUEST_CUE:
        return role, left, right, int(index > roles.index(fields[0])), question
    if role == CLOSING:
        return role, left, right, question
    return role, left, right


def _is_request(role, word):
    """检查用于组合的疑问、请求或句末词形是否能单独授权询问。"""
    surface = "".join(map(chr, word))
    return ((role == QUESTION and surface not in LIST_QUESTIONS)
            or (role == REQUEST_CUE and surface not in WEAK_REQUESTS)
            or (role == PROPERTY and surface in QUESTION_PROPERTIES)
            or (role == CLOSING and (surface.endswith(("？", "?"))
                                    or surface.rstrip("。！!").endswith(("呢", "吗", "么", "嘛", "不")))))


def _layout_candidates(supporters, skeletons, bindings, compose_fields):
    """按独立见证复用字段位置，不交换已获证的有序字段元组。"""
    if not compose_fields:
        yield from sorted(supporters.items())
        return
    for (explicit, roles, question), witnesses in sorted(skeletons.items()):
        shape_support = _support(witnesses)
        if min(shape_support) < ORDINARY_SUPPORT:
            continue
        width = roles.count(PROPERTY)
        for (scope, fields), field_witnesses in sorted(bindings.items()):
            if bool(scope) != explicit or len(fields) != width:
                continue
            field_support = _support(field_witnesses)
            if min(field_support) < ORDINARY_SUPPORT:
                continue
            sequence = iter(fields)
            bound = tuple(next(sequence) if role == PROPERTY else role for role in roles)
            yield (scope, fields, bound, question), tuple(map(min, zip(shape_support, field_support, strict=True)))


def adopt_groups(observations, *, reuse_members, compose_fields=False):
    """采用重复出现的原序布局，并分别核对每个位置的词形。"""
    supporters = defaultdict(set)
    members = defaultdict(lambda: defaultdict(set))
    skeletons, bindings = defaultdict(set), defaultdict(set)
    for family, _, domain, line, _, scope, fields, parts in observations:
        roles = tuple(role for role, _, _, _ in parts)
        question = int(roles[-1] == CLOSING and any(unit in units("？?吗么呢") for unit in parts[-1][3]))
        layout = scope, fields, roles, question
        witness = family, domain, line
        supporters[layout].add(witness)
        skeleton = bool(scope), tuple(PROPERTY if role in fields else role for role in roles), question
        skeletons[skeleton].add(witness)
        bindings[domain, fields].add(witness)
        if not scope:
            bindings[0, fields].add(witness)
        for index, (_, _, _, word) in enumerate(parts):
            context = _word_context(layout, index) if reuse_members else (layout, index)
            members[context][word].add(witness)
    choices = {
        context: tuple((word, families, subjects) for word, witnesses in sorted(words.items())
                       for families, subjects in (_support(witnesses),)
                       if min(families, subjects) >= ORDINARY_SUPPORT)
        for context, words in members.items()
    }
    layouts = {}
    for layout, support in _layout_candidates(supporters, skeletons, bindings, compose_fields):
        families, subjects = support if compose_fields else _support(support)
        if min(families, subjects) < ORDINARY_SUPPORT:
            continue
        scope, fields, roles, _ = layout
        options = tuple(choices.get(_word_context(layout, index) if reuse_members else (layout, index), ())
                        for index in range(len(roles)))
        if not all(options) or sum(max(len(word) for word, _, _ in group) for group in options) > MAX_LITERAL_WIDTH:
            continue
        parts = tuple((PROPERTY if role in fields else role, tuple(word for word, _, _ in group))
                      for role, group in zip(roles, options, strict=True))
        if not any(all(_is_request(role, word) for word in words) for role, words in parts):
            continue
        key = detail_group_key(scope, fields, parts)
        support = tuple((index, word, count, objects) for index, group in enumerate(options)
                        for word, count, objects in group)
        layouts[key] = families, subjects, support
    return layouts


def publication_words(layouts):
    """提供输出槽连接和缺值状态的训练课程词形。"""
    fields = {field for key in layouts for field in unpack_record(key, DETAIL_GROUP)[0][1:]}
    surfaces = {(DETAIL_FIELD_SEPARATOR,): "。", (DETAIL_UNKNOWN,): "暂无可靠信息",
                **{(DETAIL_FIELD_LABEL, field): slot + "：" for slot, field in FIELD_IDS.items() if field in fields}}
    return tuple(pack_record(PRESENTATION, address, units(value)) for address, value in sorted(surfaces.items()))


def write_learning(path, source_id, observations, layouts, stats):
    """在模型外保存原序跨度、支持来源和采用状态。"""
    with path.open("xb"):
        pass
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "CREATE TABLE identity(name TEXT PRIMARY KEY,value BLOB NOT NULL) STRICT;"
            "CREATE TABLE stat(name TEXT PRIMARY KEY,count INTEGER NOT NULL) STRICT;"
            "CREATE TABLE observation(family TEXT,turn INTEGER,domain INTEGER,line INTEGER,source BLOB,"
            "scope INTEGER,fields BLOB,spans BLOB,PRIMARY KEY(family,turn)) STRICT;"
            "CREATE TABLE layout(key BLOB PRIMARY KEY,families INTEGER,objects INTEGER) STRICT;"
            "CREATE TABLE member(layout BLOB,position INTEGER,word BLOB,families INTEGER,objects INTEGER,"
            "PRIMARY KEY(layout,position,word)) STRICT;"
        )
        db.executemany("INSERT INTO identity VALUES(?,?)",
                       ((name, _canonical_json(value)) for name, value in sorted(source_id.items())))
        db.executemany("INSERT INTO stat VALUES(?,?)", sorted(stats.items()))
        db.executemany("INSERT INTO observation VALUES(?,?,?,?,?,?,?,?)", (
            (family, turn, domain, line, bytes.fromhex(source), scope, encode_integer_tuple(fields),
             encode_integer_tuple(pack_record(DETAIL_GROUP, *(pack_record(MEMBER, (role, start, end), word)
                                                             for role, start, end, word in parts))))
            for family, turn, domain, line, source, scope, fields, parts in observations))
        db.executemany("INSERT INTO layout VALUES(?,?,?)", ((encode_integer_tuple(key), *value[:2])
                                                           for key, value in sorted(layouts.items())))
        db.executemany("INSERT INTO member VALUES(?,?,?,?,?)", (
            (encode_integer_tuple(key), index, encode_integer_tuple(word), count, subjects)
            for key, (_, _, support) in sorted(layouts.items()) for index, word, count, subjects in support))


def train(run, parent, source):
    """增量写入已核验的续问布局，继承父图及其它模型组件。"""
    run, parent, source = (item.resolve(strict=True) for item in (run, parent, source))
    if any(path.drive.upper() != "K:" for path in (run, parent, source)) or len({run, parent, source}) != 3:
        raise ValueError("续问训练要求不同的 K 盘目录")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("续问训练运行已存在")
    train_path = source / "train.json.zip"
    if digest(train_path) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("续问训练或许可快照身份不符")
    _, parent_graph, records = selection_graph_records(parent / SELECTION_PATH)
    observations, stats = observe(read_training(train_path), catalog_rows(source))
    layouts = adopt_groups(observations, reuse_members=True, compose_fields=True)
    if not layouts:
        raise ValueError("缺少采用的多属性续问布局")
    stats["detail_group_layouts"] = len(layouts)
    records["detail_turn"] = tuple(sorted(set(records["detail_turn"]) | layouts.keys()))
    records["presentation"] = tuple(sorted(set(records["presentation"]) | set(publication_words(layouts))))
    source_id = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "train_sha256": TRAIN_SHA, "license_sha256": LICENSE_SHA,
        "tables": {filename: expected for _, filename, expected in AREAS.values()},
        "parent_graph": bytes(parent_graph).hex(),
        "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_details.py", "fit_crosswoz_selection.py")},
        "ordered_detail_groups": 3, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    graph = target / SELECTION_PATH
    graph.parent.mkdir(parents=True)
    write_graph_records(graph, tuple(sha256(_canonical_json(source_id)).digest()), records)
    write_learning(ledger, source_id, observations, layouts, stats)
    identity = write_candidate_manifest(run, parent, source_id, SELECTION_PATH)
    print(dict(sorted(stats.items())), identity, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
