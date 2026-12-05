"""依据已核对的角色跨度学习有序筛选连接。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from fit_crosswoz_nearby import (
    AREA_NAMES, SCOPE_MARKERS, adopt, grounded_requests, member_course, write_learning,
)
from fit_crosswoz_selection import (
    LICENSE_SHA, NOTICE, REVISION, SOURCE_URL, TRAIN_SHA,
    digest, read_training, units, write_candidate_manifest, write_graph_records,
)
from fit_crosswoz_mixed import SELECTION_PATH
from pure_integer_ai.cognition.shared.selection_program import MEMBER_OF
from pure_integer_ai.cognition.understanding.query_open_roles import unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_graph import read_selection_graph, selection_graph_records
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, ANCHOR_REFERENCE, CONNECTOR, DOMAIN_NAME, MAX_LITERAL_WIDTH, MAX_PART_WIDTH,
    MAX_TURN_PARTS, NEARBY_CUE, NEARBY_TURN, QUANTITY, REQUEST_CUE,
)
from pure_integer_ai.experiments.trained_selection_values import TYPED_VALUE


ANCHORS = frozenset((DOMAIN_NAME, REQUEST_CUE, QUANTITY, ANCHOR_REFERENCE, NEARBY_CUE))
QUANTITIES = frozenset(units(word) for word in ("一个", "一家", "一处", "几个", "几家"))
PLURALS = frozenset(units(word) for word in ("几个", "几家", "哪些", "有哪些"))
DEICTIC = tuple(units(word) for word in ("你刚", "你推荐的", "给我推荐的", "推荐过的", "上述", "其余"))
UNSAFE_GAP = tuple(units(word) for word in ("评分", "得分", "门票", "票价", "价格", "人均", "时长", "游玩时间",
                                           "周边", "附近", "周围", "旁边", "四周", "吗？", "？", "?",
                                           "不", "没", "无", "或", "是否", "比较", "取消", "别", "改成", "改为"))
DIGITS = frozenset(range(ord("0"), ord("9") + 1))
NAME_SUFFIXES = {"景点": ("", "的", "景点的", "这个景点的", "景区的"),
                 "酒店": ("", "的", "这家酒店的", "酒店的", "宾馆的"),
                 "餐馆": ("", "的", "这家餐馆的", "餐馆的", "餐厅的")}


def contains(values, word):
    """检查原标量序列中是否出现完整字面成员。"""
    return any(values[start:start + len(word)] == word for start in range(len(values) - len(word) + 1))


def _condition_spans(graph, values, domain, conditions):
    """为每项标注选取唯一的最大跨度，并按原序核对集合续接。"""
    matches = defaultdict(set)
    forms = graph._forms_by_first
    for condition in conditions:
        previous = next((item for item in conditions
                         if item != condition and item.operation == condition.operation == MEMBER_OF
                         and item.field == condition.field), None)
        for start, first in enumerate(values):
            for form in forms.get((domain, condition.field, first), ()):
                for end, candidate in form.matches(values, start, previous):
                    if candidate == condition:
                        matches[condition].add((start, end, bool(getattr(form, "continuation", 0))))
    spans = []
    for condition in conditions:
        options = matches[condition]
        maximal = {(start, end) for start, end, _ in options if not any(
            left <= start and end <= right and (left, right) != (start, end) for left, right, _ in options)}
        if len(maximal) != 1:
            return ()
        (start, end), = maximal
        spans.append((start, end, condition))
    spans.sort(key=lambda row: row[:2])
    cursor, previous = 0, None
    for start, end, condition in spans:
        if start < cursor:
            return ()
        if (start, end, False) not in matches[condition] and (
                start != cursor or previous is None or previous.field != condition.field):
            return ()
        cursor, previous = end, condition
    return tuple((condition.field, start, end, ()) for start, end, condition in spans)


def _adjacency(values, source, name, words, references):
    """绑定唯一邻接关系及其紧邻的具名或指称来源。"""
    if not source:
        return (), 0
    anchor = units(name)
    candidates = []
    suffixes = tuple(units(word) for word in NAME_SUFFIXES[AREA_NAMES[source]])
    for start, first in enumerate(values):
        for role, cue in words.get(first, ()):
            end = start + len(cue)
            if role != NEARBY_CUE or values[start:end] != cue:
                continue
            for suffix in suffixes:
                if suffix and cue[:1] == units("的"):
                    continue
                left = start - len(suffix)
                if left < 0 or values[left:start] != suffix:
                    continue
                if anchor:
                    head = left - len(anchor)
                    if head >= 0 and values[head:left] == anchor:
                        parts = ((ANCHOR_NAME, head, left, anchor), (role, left, end, values[left:end]))
                        candidates.append((parts, 0))
                elif not suffix:
                    for word, scope in references.items():
                        head = start - len(word)
                        if head >= 0 and values[head:start] == word:
                            parts = ((ANCHOR_REFERENCE, head, start, word), (role, start, end, cue))
                            candidates.append((parts, scope))
                    if cue[:1] != units("的"):
                        candidates.append((((role, start, end, cue),), 0))
    if not candidates or len({parts[-1][2] for parts, _ in candidates}) != 1:
        return None
    return min(candidates, key=lambda row: (row[0][0][1], -len(row[0]), -row[1], row[0]))


def _partition(values, fixed, course):
    """在未占用区间定位已知角色，记录各自之间的完整剩余跨度。"""
    cursor = 0
    for role, left, right, word in (*fixed, (0, len(values), len(values), ())):
        gap = cursor
        while cursor < left:
            member = next(((tag, literal) for tag, literal in course.get(values[cursor], ())
                           if tag in ANCHORS and tag not in (ANCHOR_REFERENCE, NEARBY_CUE)
                           and (tag != QUANTITY or literal in QUANTITIES)
                           and cursor + len(literal) <= left and values[cursor:cursor+len(literal)] == literal), None)
            if member is None:
                cursor += 1
                continue
            if gap < cursor:
                yield CONNECTOR, gap, cursor, values[gap:cursor]
            tag, literal = member
            end = cursor + len(literal)
            yield tag, cursor, end, literal
            cursor = gap = end
        if gap < left:
            yield CONNECTOR, gap, left, values[gap:left]
        if role:
            yield role, left, right, word
        cursor = right


def _usable_gap(word, final):
    """限制连接跨度可含的词面，保留条件、作用域和其他请求边界。"""
    if len(word) > MAX_PART_WIDTH or DIGITS.intersection(word):
        return False
    if not final and any(unit in (ord("？"), ord("?")) for unit in word):
        return False
    return not any(contains(word, term) for term in UNSAFE_GAP if not final or term not in (units("？"), units("?")))


def align_bridges(graph, raw, domain, source, name, conditions, course):
    """用带作用域的条件、角色和有界连接覆盖整轮，并保留原序。"""
    if len(raw) > 180 or any(word in raw for word in SCOPE_MARKERS) or "没有" in raw.replace("有没有", ""):
        return None
    values = units(raw)
    if any(contains(values, word) for word in DEICTIC):
        return None
    words, references = course
    slots = _condition_spans(graph, values, domain, conditions)
    relation = _adjacency(values, source, name, words, references)
    if not slots or relation is None:
        return None
    local, scope = relation
    fixed = tuple(sorted((*slots, *local), key=lambda row: row[1:3]))
    if any(left[2] > right[1] for left, right in zip(fixed, fixed[1:])):
        return None
    parts = tuple(_partition(values, fixed, words))
    roles = {role for role, *_ in parts}
    if (not {DOMAIN_NAME, REQUEST_CUE, CONNECTOR} <= roles or len(parts) > MAX_TURN_PARTS
            or sum(len(word) for role, _, _, word in parts if role != ANCHOR_NAME) > MAX_LITERAL_WIDTH
            or any(not _usable_gap(word, end == len(values)) for role, _, end, word in parts if role == CONNECTOR)):
        return None
    limit = 3 if any(role in (REQUEST_CUE, QUANTITY) and word in PLURALS for role, _, _, word in parts) else 1
    return limit, scope, parts


def observe(dialogues, graph, lookup):
    """对齐目录和答复已核验的话轮，保留会话及对象见证。"""
    courses = {(domain, scope): member_course(domain, scope)
               for domain in AREA_NAMES for scope in (0, *AREA_NAMES)}
    stats, observations = Counter(), []
    for family, turn, kind, anchor, entity, domain, source, name, conditions, raw in grounded_requests(
            dialogues, graph, lookup, stats):
        result = align_bridges(graph, raw, domain, source, name, conditions, courses[domain, source])
        if result is not None:
            limit, scope, parts = result
            observations.append((family, turn, domain, limit, kind, scope, anchor, entity, parts))
            stats[kind, "aligned"] += 1
    return tuple(observations), stats


def train(run, parent, source):
    """核对固定训练源和父图，增量写出规范整数图及包外学习账本。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if any(path.drive.upper() != "K:" for path in (run, parent, source)) or len({run, parent, source}) != 3:
        raise ValueError("Expected distinct directories on K:")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("Training output already exists")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("Source snapshot or license mismatch")
    parent_graph = parent / SELECTION_PATH
    graph = read_selection_graph(parent_graph)
    _, identity, rows = selection_graph_records(parent_graph)
    lookup = {}
    for key in rows["typed_value"]:
        (value, area, field, operation), content = unpack_record(key, TYPED_VALUE)
        lookup[area, field, operation, content] = value
    dialogues = read_training(training)
    observations, stats = observe(dialogues, graph, lookup)
    layouts = adopt(observations, compose=True)
    for table, kind in (("turns", 0), ("nearby_turn", 1)):
        additions = {key for key in layouts if (key[0] == NEARBY_TURN) == bool(kind)} - set(rows[table])
        stats[kind, "layouts"] = len(additions)
        rows[table] = tuple(sorted((*rows[table], *additions)))
    print("observations", sorted(stats.items()), flush=True)
    if not stats[0, "layouts"] + stats[1, "layouts"]:
        raise ValueError("No supported connectors")
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "parent_graph": bytes(identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "trainers": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_nearby.py", "fit_crosswoz_selection.py", "fit_crosswoz_details.py",
            "fit_crosswoz_mixed.py", "fit_crosswoz_fragments.py", "fit_crosswoz_turns.py")},
        "connector_layout_version": 1, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), rows)
    write_learning(ledger, info, observations, (), {}, layouts, stats)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
