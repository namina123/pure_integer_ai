"""从核验原话学习普通、邻接和集合筛选的局部有向连接。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from typing import NamedTuple

from fit_crosswoz_bridges import DEICTIC, PLURALS, _adjacency, _condition_spans, _usable_gap, contains
from fit_crosswoz_delivered_lists import SCOPE, _set_course
from fit_crosswoz_nearby import AREA_NAMES, SCOPE_MARKERS, delivered, grounded_requests, member_course, obligation
from fit_crosswoz_selection import (
    LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA, catalog_rows, digest,
    read_training, units, write_candidate_manifest, write_graph_records,
)
from fit_crosswoz_set_links import _ordered_conditions, _shown_list, value_lookup
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_graph import (
    PRESENTATION, PREFERENCE_INTRO, read_selection_graph, selection_graph_records,
)
from pure_integer_ai.experiments.trained_selection_paths import (
    CONDITION_BOUNDARY, PATH_FRAME, PATH_ROLES, REQUIRED, TARGET_CONTINUATION,
    path_frame_key, path_step_key, role_counts, valid_condition_continuation, valid_request_frame,
)
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, CLOSING, CONNECTOR, DISPLAYED_REFERENCE, DOMAIN_NAME, MAX_LITERAL_WIDTH,
    MAX_TURN_PARTS, MEMBER, OPENING, PREFERENCE, QUANTITY, REQUEST_CUE,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


SELECTION_PATH = "model/selection.sqlite3"
PREFERENCE_WORDS = ("最好", "最好是", "最好能", "最好能有", "最好还", "最好还要", "最好还得", "尽量", "优先")
REQUIRED_WORDS = ("必须", "必须要", "一定要", "要求", "要求是", "得", "要", "需要", "还要")
QUANTITY_WORDS = {number + classifier: value for value, numbers in (
    (1, ("一", "1")), (2, ("两", "二", "2")), (3, ("三", "3")), (4, ("四", "4")),
    (5, ("五", "5")), (6, ("六", "6")), (7, ("七", "7")), (8, ("八", "8")),
) for number in numbers for classifier in ("个", "家", "处")}
DOMAIN_WORDS = {1: ("能玩的地方", "游玩的地方", "玩的地方", "好玩的地方"),
                2: ("住的地方", "住宿的地方"), 3: ("吃饭的地方", "吃东西的地方")}


class PathObservation(NamedTuple):
    """包外记录原话角色、条件值和核验对象。"""

    family: str
    turn: int
    group: tuple
    subject: int
    reply: int
    conditions: tuple
    parts: tuple


def path_course(domain, source, displayed=False, *, continuations=False):
    """教师只提出词形角色，运行图的成员采用依赖普通原话。"""
    original, references = _set_course(domain) if displayed else member_course(domain, source)
    words = {}
    for group in original.values():
        for role, word in group:
            words[word] = CONNECTOR if role == PREFERENCE else role
    words.update((units(word), PREFERENCE) for word in PREFERENCE_WORDS)
    words.update((units(word), REQUIRED) for word in REQUIRED_WORDS)
    words.update((units(word), QUANTITY) for word in QUANTITY_WORDS)
    words.update((units(word), DOMAIN_NAME) for word in DOMAIN_WORDS[domain])
    if continuations:
        words.update((units(word), CLOSING) for word in ("就可以", "就行"))
    course = defaultdict(list)
    for word, role in sorted(words.items(), key=lambda row: (-len(row[0]), row[1], row[0])):
        course[word[0]].append((role, word))
    return dict(course), references


def _parts(values, fixed, course):
    """连续消费锚点之间的角色跨度，剩余连接完整保留。"""
    result, cursor = [], 0
    for role, left, right, word in (*fixed, (0, len(values), len(values), ())):
        gap = cursor
        while cursor < left:
            member = next(((tag, literal) for tag, literal in course.get(values[cursor], ())
                           if tag not in (ANCHOR_NAME, DISPLAYED_REFERENCE)
                           and cursor + len(literal) <= left and values[cursor:cursor + len(literal)] == literal), None)
            if member is None:
                cursor += 1
                continue
            if gap < cursor:
                result.append((CONNECTOR, gap, cursor, values[gap:cursor]))
            tag, literal = member
            end = cursor + len(literal)
            result.append((tag, cursor, end, literal))
            gap = cursor = end
        if gap < left:
            result.append((CONNECTOR, gap, left, values[gap:left]))
        if role:
            result.append((role, left, right, word))
        cursor = right
    merged = []
    for role, left, right, word in result:
        if merged and role == CONNECTOR == merged[-1][0]:
            _, start, _, before = merged.pop()
            merged.append((role, start, right, before + word))
        else:
            merged.append((role, left, right, word))
    return tuple(merged)


def condition_occurrences(graph, values, domain, conditions):
    """定位标注条件的全部最大出现，重复提及保留各自跨度。"""
    spans = _condition_spans(graph, values, domain, conditions)
    if spans:
        return spans, _ordered_conditions(graph, values, domain, conditions, spans)
    occurrences = []
    for condition in conditions:
        options = set()
        previous = next((item for item in conditions if item != condition and item.field == condition.field), None)
        for start, first in enumerate(values):
            for form in graph._forms_by_first.get((domain, condition.field, first), ()):
                options.update((start, end, bool(getattr(form, "continuation", 0)))
                               for end, candidate in form.matches(values, start, previous) if candidate == condition)
        maximal = {(left, right) for left, right, _ in options if not any(
            start <= left and right <= end and (start, end) != (left, right) for start, end, _ in options)}
        if not maximal:
            return (), ()
        occurrences.extend((left, right, condition, (left, right, False) in options) for left, right in maximal)
    occurrences.sort(key=lambda row: (row[0], row[1], row[2].key()))
    cursor, previous = 0, None
    for left, right, condition, independent in occurrences:
        if left < cursor or (not independent and (left != cursor or previous is None or previous.field != condition.field)):
            return (), ()
        cursor, previous = right, condition
    return (tuple((condition.field, left, right, ()) for left, right, condition, _ in occurrences),
            tuple(condition for _, _, condition, _ in occurrences))


def align_path(graph, raw, domain, source, name, conditions, course, *, displayed=False, continuations=False):
    """完整对齐目标、条件、必要性切换和单一来源。"""
    if (len(raw) > 180 or any(word in raw for word in (SCOPE if displayed else SCOPE_MARKERS))
            or "没有" in raw.replace("有没有", "")):
        return None
    values = units(raw)
    spans, ordered = condition_occurrences(graph, values, domain, conditions)
    if not spans or (not displayed and any(contains(values, word) for word in DEICTIC)):
        return None
    words, references = course
    if displayed:
        mentions = [(raw.index(word), raw.index(word) + len(word), word) for word in references if raw.count(word) == 1]
        if not mentions:
            return None
        left, right, word = min(mentions, key=lambda row: (row[0], -row[1], row[2]))
        if any(start < left or end > right for start, end, _ in mentions):
            return None
        scope = references[word]
        local = ((DISPLAYED_REFERENCE, left, right, units(word)),)
    else:
        adjacency = _adjacency(values, source, name, words, references)
        if adjacency is None:
            return None
        local, reference = adjacency
        scope = (reference,) if source else ()
    fixed = tuple(sorted((*spans, *local), key=lambda row: row[1:3]))
    if any(left[2] > right[1] for left, right in zip(fixed, fixed[1:])):
        return None
    parts = _parts(values, fixed, words)
    if continuations:
        questions = tuple(index for index, (role, _, right, word) in enumerate(parts)
                          if role == CLOSING and right < len(values) and word[-1] in (ord("？"), ord("?"))
                          and any(tag not in PATH_ROLES for tag, *_ in parts[index + 1:]))
        if len(questions) > 1:
            return None
        if questions:
            (boundary,) = questions
            _, left, right, word = parts[boundary]
            tail = tuple((TARGET_CONTINUATION if role == DOMAIN_NAME else role, left, right, word)
                         for role, left, right, word in parts[boundary + 1:])
            parts = (*parts[:boundary], (CONDITION_BOUNDARY, left, right, word), *tail)
    roles = tuple(role for role, *_ in parts)
    if (not valid_condition_continuation(roles, displayed)
            or len(parts) > MAX_TURN_PARTS or roles.count(DISPLAYED_REFERENCE if displayed else DOMAIN_NAME) != 1
            or REQUEST_CUE not in roles
            or (displayed and DOMAIN_NAME in roles)
            or sum(len(word) for role, _, _, word in parts if role != ANCHOR_NAME) > MAX_LITERAL_WIDTH
            or any(not _usable_gap(word, right == len(values)) for role, _, right, word in parts if role == CONNECTOR)):
        return None
    first_condition = next(index for index, (role, *_ ) in enumerate(parts) if role not in PATH_ROLES)
    if OPENING in roles[first_condition:]:
        return None
    for index, (role, _, _, word) in enumerate(parts):
        if role == CLOSING and any(char in (ord("？"), ord("?")) for char in word):
            following = next((tag for tag in roles[index + 1:] if tag not in (CLOSING, CONNECTOR)), 0)
            if following not in (0, PREFERENCE, REQUIRED):
                return None
    if not ordered:
        return None
    plural = any(role in (REQUEST_CUE, QUANTITY) and word in PLURALS for role, _, _, word in parts)
    declared = {QUANTITY_WORDS["".join(map(chr, word))] for role, _, _, word in parts
                if role == QUANTITY and "".join(map(chr, word)) in QUANTITY_WORDS}
    if len(declared) > 1 or (declared and plural):
        return None
    limit = next(iter(declared)) if declared else 3 if plural else 1
    return (domain, limit, 2 if displayed else int(bool(source)), *scope), ordered, parts


def observe(dialogues, graph, records, catalog, *, continuations=False):
    """独立筛选核对后轮对象，集合引用核对实际原答成员。"""
    stats, observations, courses = Counter(), [], {}
    lookup = value_lookup(records)
    for family, turn, kind, anchor, entity, domain, source, name, conditions, raw in grounded_requests(
            dialogues, graph, lookup, stats):
        key = domain, source, False
        if key not in courses:
            courses[key] = path_course(domain, source, continuations=continuations)
        alignment = align_path(graph, raw, domain, source, name, conditions, courses[key],
                               continuations=continuations)
        if alignment is not None:
            group, ordered, parts = alignment
            observations.append(PathObservation(family, turn, group, anchor or entity, entity,
                                                tuple(item.key() for item in ordered), parts))
            stats[kind, "path_aligned"] += 1
    names = {(domain, word): node for node, (domain, word) in graph.entities.items()}
    counts = Counter(word for _, word in graph.entities.values())
    names = {key: node for key, node in names.items() if counts[key[1]] == 1}
    origin = {(domain, "".join(map(chr, word))): (line, checksum, fields)
              for domain, word, line, checksum, fields in catalog}
    for family, session in sorted(dialogues.items()):
        messages = session["messages"]
        for turn, item in enumerate(messages[:-1]):
            if item["role"] != "usr":
                continue
            goal = obligation(item["dialog_act"], lookup)
            if goal is None or not goal[1] or goal[2]:
                continue
            domain, source, name, conditions = goal
            key = domain, 0, True
            if key not in courses:
                courses[key] = path_course(domain, 0, True, continuations=continuations)
            if not any(word in item["content"] for word in courses[key][1]):
                continue
            alignment = align_path(graph, item["content"], domain, source, name, conditions, courses[key],
                                   displayed=True, continuations=continuations)
            if alignment is None:
                continue
            group, ordered, parts = alignment
            before = delivered(messages[turn - 3], names) if turn >= 3 else 0
            witness = _shown_list(graph, domain, source, before, messages, turn, origin, names)
            if witness is None or (group[-1] and group[-1] != len(witness[2])):
                continue
            reply = delivered(messages[turn + 1], names)
            observations.append(PathObservation(family, turn, group, witness[0], reply,
                                                tuple(item.key() for item in ordered), parts))
            stats[3, "path_aligned"] += 1
    return tuple(sorted(observations)), stats


def fit(observations, *, minimum_support=ORDINARY_SUPPORT):
    """各局部连接和框架分别采用可审计的跨会话、跨对象支持门槛。"""
    if type(minimum_support) is not int or minimum_support < 1:
        raise ValueError("请求路径支持门槛必须是正整数")
    frames, steps = defaultdict(set), defaultdict(set)
    for row in observations:
        roles = tuple(role for role, *_ in row.parts)
        witness = row.family, row.subject
        frames[path_frame_key(row.group, role_counts(roles))].add(witness)
        sequence = (0, *roles, 0)
        for index, (_, _, _, word) in enumerate(row.parts):
            role = roles[index]
            key = path_step_key(row.group, sequence[index:index + 3], () if role == ANCHOR_NAME else word)
            steps[key].add(witness)
    def adopted(records):
        result = {}
        for key, witnesses in sorted(records.items()):
            counts = len({family for family, _ in witnesses}), len({node for _, node in witnesses})
            if min(counts) >= minimum_support:
                result[key] = counts
        return result
    learned_frames = adopted(frames)
    learned_frames = {
        key: counts for key, counts in learned_frames.items()
        if valid_request_frame(*unpack_record(key, PATH_FRAME))
    }
    return learned_frames, adopted(steps)


def write_learning(path, info, stats, observations, frames, steps):
    """原话、角色与独立支持保存在模型包外的有类型账本。"""
    with path.open("xb"):
        pass
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "CREATE TABLE identity(name TEXT PRIMARY KEY,value BLOB NOT NULL) STRICT;"
            "CREATE TABLE stat(kind INTEGER,name TEXT,count INTEGER,PRIMARY KEY(kind,name)) STRICT;"
            "CREATE TABLE observation(family TEXT,turn INTEGER,scope BLOB,subject INTEGER,reply INTEGER,"
            "conditions BLOB,parts BLOB,PRIMARY KEY(family,turn,scope)) STRICT;"
            "CREATE TABLE adopted(kind INTEGER,key BLOB,families INTEGER,objects INTEGER,PRIMARY KEY(kind,key)) STRICT;")
        db.executemany("INSERT INTO identity VALUES(?,?)", ((key, _canonical_json(value)) for key, value in sorted(info.items())))
        db.executemany("INSERT INTO stat VALUES(?,?,?)", ((*key, value) for key, value in sorted(stats.items())))
        db.executemany("INSERT INTO observation VALUES(?,?,?,?,?,?,?)", (
            (row.family, row.turn, encode_integer_tuple(row.group), row.subject, row.reply,
             encode_integer_tuple(pack_record(MEMBER, *row.conditions)),
             encode_integer_tuple(pack_record(MEMBER, *(pack_record(MEMBER, (role, left, right), word)
                                                        for role, left, right, word in row.parts)))) for row in observations))
        db.executemany("INSERT INTO adopted VALUES(?,?,?,?)", (
            (kind, encode_integer_tuple(key), *counts) for kind, records in enumerate((frames, steps))
            for key, counts in sorted(records.items())))


def train(run, parent, source):
    """增量生成整数模型，沿用父模型组件的硬链接。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if any(path.drive.upper() != "K:" for path in (run, parent, source)) or len({run, parent, source}) != 3:
        raise ValueError("局部请求训练需要独立的 K 盘目录")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("局部请求训练输出已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("局部请求训练来源身份不符")
    graph = read_selection_graph(parent / SELECTION_PATH)
    _, identity, records = selection_graph_records(parent / SELECTION_PATH)
    observations, stats = observe(read_training(training), graph, records, catalog_rows(source))
    frames, steps = fit(observations)
    # 去掉因框架证据不足而无法挂载的局部连接。
    from pure_integer_ai.cognition.understanding.query_open_roles import unpack_record
    groups = {unpack_record(key, PATH_FRAME)[0] for key in frames}
    steps = {key: counts for key, counts in steps.items() if unpack_record(key, key[0])[0] in groups}
    if not frames or not steps:
        raise ValueError("局部请求没有足够独立支持")
    records["request_frame"], records["request_step"] = tuple(sorted(frames)), tuple(sorted(steps))
    records["presentation"] = tuple(sorted((*records["presentation"],
        pack_record(PRESENTATION, (PREFERENCE_INTRO,), units("按必需条件筛选并按偏好排序，推荐")))))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "parent_graph": bytes(identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "request_path_version": 1, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_selection.py", "fit_crosswoz_nearby.py", "fit_crosswoz_bridges.py",
            "fit_crosswoz_set_links.py", "fit_crosswoz_delivered_lists.py")},
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), records)
    write_learning(ledger, info, stats, observations, frames, steps)
    print("observations", sorted(stats.items()), "frames", len(frames), "steps", len(steps), flush=True)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "parent", "source"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
