"""从目录和紧邻答复学习具名列表请求与已展示集合筛选。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

from fit_crosswoz_bridges import _condition_spans, _partition, _usable_gap
from fit_crosswoz_detail_groups import _is_request, group_course, write_learning
from fit_crosswoz_details import DELIVERY_ACTS, FIELD_IDS, QUESTION_PUNCT, _stated_value
from fit_crosswoz_mixed import SELECTION_PATH
from fit_crosswoz_nearby import (
    AREA_NAMES, SCOPE_MARKERS, _support, delivered, member_course, obligation,
    write_learning as write_selection_learning,
)
from fit_crosswoz_selection import (
    ALLOWED, AREAS, FIELDS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA,
    catalog_rows, digest, read_training, units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_details import (
    DETAIL_JOIN, MAX_DETAIL_FIELDS, PROPERTY, QUESTION, REFERENCE, TARGET_DOMAINS, VICINITY,
    named_detail_key, named_detail_scope,
)
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_FIELD_LABEL, PRESENTATION, read_selection_graph, selection_graph_records,
)
from pure_integer_ai.experiments.trained_selection_runtime import _matches_condition
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, CLOSING, CONNECTOR, DISPLAYED_REFERENCE, DOMAIN_NAME, MAX_LITERAL_WIDTH, MAX_PART_WIDTH,
    MAX_TURN_PARTS, OPENING, QUANTITY, REQUEST_CUE, displayed_turn_key,
)
from pure_integer_ai.experiments.trained_selection_values import TYPED_VALUE


SCOPE = tuple(word for word in SCOPE_MARKERS if word not in ("这些", "这几", "这两", "其中"))
JOINS = ("。", "；", ";", "？", "?", "？，", "？还有", "？再", "？另外")
LIST_QUESTIONS = ("有哪些", "有什么", "有啥", "有没有", "有", "还有", "有没", "有哪些比较好的")
CONTEXT_WORDS = ("玩完后", "游玩后", "吃完饭", "休息", "用餐", "住宿", "可以住宿", "好玩的", "好吃的",
                 "想去", "我想去", "我打算去", "就去", "就选", "那就去", "我就去", "去", "吧")
NOUNS = {1: ("景点", "景区"), 2: ("酒店", "宾馆"), 3: ("餐馆", "餐厅", "饭馆")}
VICINITIES = ("周边", "附近", "周围", "旁边")
PLURAL = frozenset(units(word) for word in ("哪些", "有哪些", "哪几家", "哪几个", "几家", "几个"))
SET_ENDINGS = tuple(sorted({units(particle + mark)
                            for particle, mark in product(("", "吗", "呢", "吧", "啊", "呀", "么", "嘛", "呗"),
                                                          ("", "？", "?", "。", "！", "!"))
                            if particle or mark}, key=lambda word: (-len(word), word)))


def _covered_fields(row, reply, catalog, names, previous=(), *, require_list=True):
    """从具名或紧邻唯一对象的请求和答复恢复有目录见证的字段。"""
    acts, raw = row["dialog_act"], row["content"]
    named = {(area, value) for act, area, slot, value in acts
             if act == "Inform" and area in AREAS and slot == "名称" and value and raw.count(value) == 1}
    if not named and previous and all(act not in ("Inform", "Select") for act, *_ in acts):
        named.add(previous)
    if len(named) != 1:
        return None
    area, name = next(iter(named))
    domain = AREAS[area][0]
    subject = names.get((domain, units(name)), 0)
    entry = catalog.get((domain, name))
    if not subject or entry is None:
        return None
    requests = {(where, slot) for act, where, slot, _ in acts if act == "Request"}
    if (not 1 <= len(requests) <= MAX_DETAIL_FIELDS or any(
        where != area or slot not in FIELD_IDS or (slot in FIELDS and slot not in ALLOWED[domain])
        for where, slot in requests
    ) or any(act in ("Inform", "Select") and (where, slot, value) != (area, "名称", name)
             for act, where, slot, value in acts)):
        return None
    slots = tuple(sorted(slot for _, slot in requests))
    if require_list and not any(FIELD_IDS[slot] in TARGET_DOMAINS for slot in slots):
        return None
    line, checksum, properties = entry
    answers = {}
    for slot in slots:
        labels = [value for act, where, field, value in reply["dialog_act"]
                  if act in DELIVERY_ACTS and where == area and field == slot and isinstance(value, str)]
        answer = _stated_value(slot, properties.get(slot), labels, reply["content"])
        if answer:
            answers[FIELD_IDS[slot]] = answer
    return area, domain, subject, name, line, checksum, slots, answers


def _named_course(area, slots):
    """提出具名和并列字段的角色词形，保留供训练使用的其他解释。"""
    entries = {(role, word) for options in group_course(area, slots).values() for role, word in options
               if role not in (DOMAIN_NAME, REFERENCE)}
    entries.update((DETAIL_JOIN, word) for word in JOINS)
    entries.update((VICINITY, word) for word in VICINITIES)
    entries.update((REQUEST_CUE, word) for word in LIST_QUESTIONS)
    entries.update((CONNECTOR, word) for word in (*CONTEXT_WORDS, "，", ",", " ", "还有", "和", "到", "的", "再"))
    index = defaultdict(list)
    for role, word in sorted(entries, key=lambda item: (-len(item[1]), item[0], item[1])):
        index[word[0]].append((role, word))
    return index


def _named_parts(raw, name, slots, course):
    """完整对齐一个具名来源和各个有序字段，拒绝不同字段序的竞争读法。"""
    if len(raw) > 180 or any(marker in raw for marker in SCOPE):
        return None
    left = raw.index(name)
    right = left + len(name)
    required = frozenset(FIELD_IDS[slot] for slot in slots)
    agenda, reads, matches = [(0, (), ())], 0, []
    while agenda:
        start, parts, fields = agenda.pop()
        reads += 1
        if reads > 4096:
            return None
        if start == len(raw):
            roles = tuple(role for role, *_ in parts)
            if (len(fields) == len(required) and named_detail_scope(roles, fields, required)
                    and (raw[-1] in QUESTION_PUNCT or any(_is_request(
                        PROPERTY if role in required else role, word) for role, _, _, word in parts))):
                matches.append((fields, parts))
            continue
        if len(parts) >= MAX_TURN_PARTS:
            continue
        if start == left:
            agenda.append((right, (*parts, (ANCHOR_NAME, left, right, ())), fields))
            continue
        for role, word in course.get(raw[start], ()):
            end = start + len(word)
            if (not raw.startswith(word, start) or start < left < end or role in fields
                    or (role == OPENING and start > left)
                    or (role == CLOSING and end != len(raw))
                    or (role == DETAIL_JOIN and len(fields) != 1 + sum(part[0] == DETAIL_JOIN for part in parts))):
                continue
            ordered = (*fields, role) if role in required else fields
            agenda.append((end, (*parts, (role, start, end, units(word))), ordered))
    if not matches or len({fields for fields, _ in matches}) != 1:
        return None
    return min(matches, key=lambda item: (len(item[1]), tuple((a - b, role) for role, a, b, _ in item[1])))


def _record_parts(parts, fields):
    """投影字段角色供同类骨架复用，保留每个列表的类型。"""
    return tuple((PROPERTY, int(role in TARGET_DOMAINS)) if role in fields else (role, 0)
                 for role, *_ in parts)


def adopt_named(observations, *, compose):
    """采用多会话、多主体均支持的具名骨架和局部成员。"""
    shapes, witnesses = {}, defaultdict(set)
    members = defaultdict(lambda: defaultdict(set))
    for family, _, domain, line, _, _, fields, parts in observations:
        roles = tuple(role for role, *_ in parts)
        skeleton = _record_parts(parts, fields)
        layout = domain, fields, roles
        shape = skeleton if compose else layout
        shapes[layout] = shape
        witness = family, (domain, line)
        witnesses[shape].add(witness)
        for i, (role, _, _, word) in enumerate(parts):
            if word:
                scope = (role, skeleton[max(0, i - 1):i + 2], int(i == 0)) if compose else (layout, i)
                members[scope][word].add(witness)
    layouts = {}
    for (domain, fields, roles), shape in sorted(shapes.items()):
        count = _support(witnesses[shape])
        if min(count) < ORDINARY_SUPPORT:
            continue
        parts, proof = [], []
        skeleton = _record_parts(((role,) for role in roles), fields)
        for i, role in enumerate(roles):
            if role == ANCHOR_NAME:
                parts.append((role, ()))
                continue
            scope = ((role, skeleton[max(0, i - 1):i + 2], int(i == 0)) if compose
                     else ((domain, fields, roles), i))
            options = tuple((word, *s) for word, rows in sorted(members[scope].items())
                            if min(s := _support(rows)) >= ORDINARY_SUPPORT)
            if not options:
                break
            parts.append((PROPERTY if role in fields else role, tuple(word for word, *_ in options)))
            proof.extend((i, *item) for item in options)
        if (len(parts) == len(roles)
                and sum(max(map(len, words), default=0) for _, words in parts) <= MAX_LITERAL_WIDTH):
            layouts[named_detail_key(domain, fields, parts)] = (*count, tuple(proof))
    return layouts


def _set_course(domain):
    """由指示语、可选邻接词、目标域和数量生成待取证的引用跨度。"""
    references = {}
    heads = (("这些", 0), ("这几家", 0), ("这几个", 0), ("这几处", 0),
             ("这两家", 2), ("这两个", 2), ("这两处", 2),
             ("这三家", 3), ("这三个", 3), ("这三处", 3))
    for (head, count), noun in product(heads, NOUNS[domain]):
        references[head + noun] = (0, count)
        if count == 0:
            for cue in VICINITIES:
                for word in (head + cue + "的" + noun, cue + "的" + head + noun,
                             head + cue + noun, cue + head + noun):
                    references[word] = (1, count)
    options = defaultdict(list, member_course(domain, 0)[0])
    for word in ("有", "还有", "有没有", "哪家", "哪个", "谁家", "是不是有", "有没有符合", "有哪些"):
        literal = units(word)
        options[literal[0]] = sorted({(REQUEST_CUE, literal), *options[literal[0]]},
                                     key=lambda row: (-len(row[1]), row[0], row[1]))
    return options, references


def _set_parts(graph, raw, domain, conditions, course):
    """对齐完整集合引用与条件原序，保留全部原话标量。"""
    if (not raw or len(raw) > 180 or any(marker in raw for marker in SCOPE)
            or not raw.endswith(("？", "?", "吗", "呢", "吧", "。"))
            or "没有" in raw.replace("有没有", "")):
        return None
    options, references = course
    mentions = [(raw.index(word), raw.index(word) + len(word), word) for word in references
                if raw.count(word) == 1]
    if not mentions:
        return None
    start, end, head = min(mentions, key=lambda item: (item[0], -item[1], item[2]))
    if any(left < start or right > end for left, right, _ in mentions):
        return None
    if any(marker in raw[:start] + raw[end:] for marker in ("这些", "这几", "这两", "其中")):
        return None
    values = units(raw)
    spans = _condition_spans(graph, values, domain, conditions)
    if not spans or any(left < end and start < right for _, left, right, _ in spans):
        return None
    fixed = (*spans, (DISPLAYED_REFERENCE, start, end, units(head)))
    last = max(right for _, _, right, _ in fixed)
    ending = next((word for word in SET_ENDINGS if values[-len(word):] == word
                   and len(values) - len(word) >= last), ())
    if ending:
        fixed = (*fixed, (CLOSING, len(values) - len(ending), len(values), ending))
    fixed = tuple(sorted(fixed, key=lambda row: row[1]))
    parts = tuple(_partition(values, fixed, options))
    if (len(parts) > MAX_TURN_PARTS or REQUEST_CUE not in {role for role, *_ in parts}
            or sum(len(word) for _, _, _, word in parts) > MAX_LITERAL_WIDTH
            or any(not _usable_gap(word, right == len(raw)) for role, _, right, word in parts if role == CONNECTOR)):
        return None
    limit = 3 if any(role in (REQUEST_CUE, QUANTITY) and word in PLURAL for role, _, _, word in parts) else 1
    return (*references[head], limit, parts)


def observe(dialogues, graph, rows, catalog):
    """同时记录原目录属性、多项答复和后续集合成员见证。"""
    names = {(area, word): node for node, (area, word) in graph.entities.items()}
    appearances = Counter(word for _, word in graph.entities.values())
    names = {key: node for key, node in names.items() if appearances[key[1]] == 1}
    lookup = {}
    for key in rows["typed_value"]:
        (value, area, field, operation), content = unpack_record(key, TYPED_VALUE)
        lookup[area, field, operation, content] = value
    catalog = {(d, "".join(map(chr, name))): (line, sha, properties)
               for d, name, line, sha, properties in catalog}
    courses, set_courses = {}, {domain: _set_course(domain) for domain in AREA_NAMES}
    named, sets, stats = [], defaultdict(list), Counter()
    for family, dialogue in sorted(dialogues.items()):
        messages = dialogue["messages"]
        for turn, (row, reply) in enumerate(zip(messages[:-1], messages[1:], strict=True)):
            if (row["role"], reply["role"]) != ("usr", "sys"):
                continue
            previous = delivered(messages[turn - 1], names) if turn else 0
            if previous:
                where, word = graph.entities[previous]
                previous = (AREA_NAMES[where], "".join(map(chr, word)))
            coverage = _covered_fields(row, reply, catalog, names, previous)
            if coverage is None:
                continue
            area, domain, subject, name, line, checksum, slots, answers = coverage
            if row["content"].count(name) == 1 and len(slots) == len(answers):
                stats[f"grounded/{len(slots)}"] += 1
                key = area, slots
                if key not in courses:
                    courses[key] = _named_course(area, slots)
                match = _named_parts(row["content"], name, slots, courses[key])
                if match is not None:
                    fields, parts = match
                    named.append((family, turn, domain, line, checksum, domain, fields, parts))
                    stats[f"aligned/{len(slots)}"] += 1
            if turn + 3 >= len(messages):
                continue
            current, response = messages[turn + 2:turn + 4]
            goal = obligation(current["dialog_act"], lookup)
            if not goal:
                continue
            target, source, explicit, conditions = goal
            if source != domain or explicit:
                continue
            known = [tuple(names.get((target, units(value)), 0) for value in items)
                     for field, items in answers.items() if TARGET_DOMAINS.get(field) == target]
            if len(known) != 1 or not all(known[0]):
                continue
            entity = delivered(response, names)
            if entity not in known[0] or not all(_matches_condition(graph, entity, item) for item in conditions):
                continue
            stats["set_grounded"] += 1
            match = _set_parts(graph, current["content"], target, conditions, set_courses[target])
            if match is None:
                continue
            relation, count, limit, parts = match
            if count and count != len(known[0]):
                continue
            sets[relation, count].append((family, turn + 2, target, limit, 0, 0, subject, entity, parts))
            stats["set_aligned"] += 1
    return tuple(named), dict(sets), stats


def _set_member_context(domain, roles, position):
    """限定字面成员可复用的角色位置，指称和领域词绑定目标域。"""
    role = roles[position]
    if role in (DISPLAYED_REFERENCE, DOMAIN_NAME):
        return domain, role
    skeleton = tuple(0 if item < OPENING else item for item in roles)
    left = skeleton[position - 1] if position else -1
    right = skeleton[position + 1] if position + 1 < len(roles) else -1
    return 0, role, left, right


def adopt_sets(observations, *, compose):
    """复用有见证的集合骨架，只采用实际观察到的领域和字段原序。"""
    shapes, support = {}, defaultdict(set)
    words = defaultdict(lambda: defaultdict(set))
    for (relation, count), records in sorted(observations.items()):
        for family, _, domain, limit, _, _, subject, _, parts in records:
            roles = tuple(role for role, *_ in parts)
            layout = domain, limit, relation, count, roles
            shape = ((limit, tuple(0 if role < OPENING else role for role in roles)) if compose else layout)
            shapes[layout] = shape
            witness = family, subject
            support[shape].add(witness)
            for position, (role, _, _, word) in enumerate(parts):
                if not word:
                    continue
                context = _set_member_context(domain, roles, position) if compose else (layout, position)
                if role == DISPLAYED_REFERENCE:
                    context = (*context, relation, count)
                words[context][word].add(witness)
    layouts = {}
    for (domain, limit, relation, count, roles), shape in sorted(shapes.items()):
        witnesses = _support(support[shape])
        if min(witnesses) < ORDINARY_SUPPORT:
            continue
        parts, evidence = [], []
        for position, role in enumerate(roles):
            if role < OPENING:
                parts.append((role, ()))
                continue
            layout = domain, limit, relation, count, roles
            context = _set_member_context(domain, roles, position) if compose else (layout, position)
            if role == DISPLAYED_REFERENCE:
                context = (*context, relation, count)
            group = tuple((word, *size) for word, observed in sorted(words[context].items())
                          if len(word) <= MAX_PART_WIDTH and min(size := _support(observed)) >= ORDINARY_SUPPORT)
            if not group:
                break
            parts.append((role, tuple(word for word, *_ in group)))
            evidence.extend((position, *item) for item in group)
        if (len(parts) == len(roles)
                and sum(max(map(len, options), default=0) for _, options in parts) <= MAX_LITERAL_WIDTH):
            layouts[displayed_turn_key(domain, limit, relation, count, parts)] = (*witnesses, tuple(evidence))
    return layouts


def train(run, parent, source):
    """校验固定资料，向父图添加采用布局和字段输出关系。"""
    run, parent, source = (item.resolve(strict=True) for item in (run, parent, source))
    if any(path.drive.upper() != "K:" for path in (run, parent, source)) or len({run, parent, source}) != 3:
        raise ValueError("训练要求不同的 K 盘目录")
    target, ledger, set_ledger = run / "candidate", run / "learning.sqlite3", run / "sets.sqlite3"
    if any(path.exists() for path in (target, ledger, set_ledger)):
        raise FileExistsError("列表训练运行已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("来源快照身份不符")
    graph = read_selection_graph(parent / SELECTION_PATH)
    _, identity, rows = selection_graph_records(parent / SELECTION_PATH)
    named, sets, stats = observe(read_training(training), graph, rows, catalog_rows(source))
    layouts = adopt_named(named, compose=True)
    displayed = adopt_sets(sets, compose=True)
    stats["named_layouts"], stats["displayed_layouts"] = len(layouts), len(displayed)
    print(dict(sorted(stats.items())), flush=True)
    if not layouts or not displayed:
        raise ValueError("训练见证未支持两种可用请求")
    rows["detail_turn"] = tuple(sorted(set(rows["detail_turn"]) | layouts.keys()))
    rows["displayed_turn"] = tuple(sorted(displayed))
    fields = {field for key in layouts for field in unpack_record(key, key[0])[0][1:]}
    rows["presentation"] = tuple(sorted(set(rows["presentation"]) | {
        pack_record(PRESENTATION, (DETAIL_FIELD_LABEL, field), units(slot + "："))
        for slot, field in FIELD_IDS.items() if field in fields}))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "parent_graph": bytes(identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "trainers": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_nearby.py", "fit_crosswoz_bridges.py",
            "fit_crosswoz_details.py", "fit_crosswoz_detail_groups.py", "fit_crosswoz_selection.py",
            "fit_crosswoz_mixed.py", "fit_crosswoz_fragments.py", "fit_crosswoz_turns.py")},
        "tables": {filename: expected for _, filename, expected in AREAS.values()},
        "displayed_list_version": 1, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), rows)
    write_learning(ledger, info, named, layouts, stats)
    write_selection_learning(set_ledger, info, tuple(sorted(
        row for records in sets.values() for row in records)), (), {}, displayed,
        Counter({(0, "grounded"): stats["set_grounded"], (0, "aligned"): stats["set_aligned"]}))
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
