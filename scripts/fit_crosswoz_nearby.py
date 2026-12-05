"""从目录和独立会话学习具名、指称及独立筛选的有序布局。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from fit_crosswoz_details import DELIVERY_ACTS, FIELD_IDS, _course, _read_question, grounded_details
from fit_crosswoz_mixed import MIXED_SCOPE, SELECTION_PATH, mixed_course, mixed_target
from fit_crosswoz_selection import (
    AREAS, DOMAIN_SCOPE, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA,
    catalog_rows, digest, read_training, targets, units, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.shared.selection_program import CATEGORY
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_details import NEARBY_FIELDS, REFERENCE, TARGET_DOMAINS
from pure_integer_ai.experiments.trained_selection_details import VICINITY as DETAIL_VICINITY
from pure_integer_ai.experiments.trained_selection_graph import read_selection_graph, selection_graph_records
from pure_integer_ai.experiments.trained_selection_turns import (
    ANCHOR_NAME, ANCHOR_REFERENCE, CLOSING, CONNECTOR, CONTEXT, DOMAIN_NAME, MAX_LITERAL_WIDTH,
    MAX_PART_WIDTH, MAX_TURN_PARTS, MEMBER, NEARBY_CUE, NEARBY_TURN, OPENING, PREFERENCE, QUANTITY,
    REQUEST_CUE, nearby_turn_key, turn_key,
)
from pure_integer_ai.experiments.trained_selection_values import TYPED_VALUE
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


AREA_NAMES = {row[0]: area for area, row in AREAS.items()}
REFERENCES = ("它", "它的", "其", "这", "这儿", "这里", "那里", "此处", "这家", "这个", "该处")
AREA_REFERENCES = {
    "景点": ("这个景点", "这个景区", "该景点", "景点", "景区"),
    "酒店": ("这家酒店", "这家宾馆", "这个酒店", "该酒店", "酒店", "宾馆"),
    "餐馆": ("这家餐馆", "这家餐厅", "这个餐馆", "该餐馆", "餐馆", "餐厅"),
}
VICINITY = ("附近", "周边", "周围", "旁边", "四周")
EXTRA_MEMBERS = {
    OPENING: ("不错", "真不错", "太好了", "那太好了", "谢谢你", "谢啦", "麻烦了", "明白了", "可以的",
              "清楚了", "对了", "好啊", "好吧", "嗯嗯", "真是太好了"),
    CONTEXT: ("吃饱了", "休息一下", "玩累了", "吃完以后", "游玩后", "游玩结束以后", "游玩结束以后再",
              "游玩之后", "吃饱喝足", "安排一下", "接着玩", "继续游玩", "继续玩", "想去逛逛", "想休息",
              "休息", "吃个饭", "游玩一下", "玩一下", "吃一顿", "一起吃饭", "招待客人"),
    REQUEST_CUE: ("想再找", "我想再找", "另找", "可以推荐", "推荐下", "帮我推荐一个",
                  "你能推荐", "能推荐", "有合适的", "有推荐的没", "哪个比较合适", "哪家合适", "能找到",
                  "请问有", "能找", "谁家有", "哪一家", "有哪家", "你能帮找一下", "可以帮我找"),
    PREFERENCE: ("最好还", "最好还要", "最好能有", "偏好", "我希望能", "想要找"),
    CONNECTOR: ("在", "从", "去", "到", "里", "里面", "中", "之中", "内", "也有", "再有", "并且有",
                "还有", "可以", "接着", "就", "还", "最好", "再", "再去", "请", "那么", "我想在",
                "我想去", "我要去", "我打算在", "的地方", "的店", "的呢", "的有", "哪", "还想在"),
    CLOSING: ("就好了", "呀", "呢", "吧", "啊", "也行", "有", "谢谢了"),
}
MAX_ALIGN_VISITS = 4096
SCOPE_MARKERS = (*DOMAIN_SCOPE, *(word for word in MIXED_SCOPE if word != "没有"))


def delivered(message, names):
    """只采用原系统话轮中有真实表面的唯一已知目录对象。"""
    if not message or message["role"] != "sys":
        return 0
    mentions = {(area, units(value)) for act, area, field, value in message["dialog_act"]
                if act in DELIVERY_ACTS and area in AREAS and field == "名称" and value
                and value in message["content"]}
    if len(mentions) != 1:
        return 0
    area, word = next(iter(mentions))
    return names.get((AREAS[area][0], word), 0)


def obligation(acts, lookup):
    """保留独立筛选或显式标注的邻接筛选所承担的完整条件。"""
    selected = {(area, field, value) for act, area, field, value in acts if act == "Select"}
    named = {(area, value) for act, area, field, value in acts if act == "Inform" and field == "名称"}
    requested = {(area, field) for act, area, field, _ in acts if act == "Request"}
    if selected:
        if len(selected) != 1:
            return None
        (area, field, source), = selected
        if field != "源领域" or area not in AREAS or source not in AREAS:
            return None
        if len(named) > 1 or any(where != source for where, _ in named):
            return None
        filtered = [row for row in acts if row[0] != "Select" and (row[0] != "Inform" or row[2] != "名称")]
    else:
        source = ""
        if named:
            return None
        if requested:
            if len(requested) != 1:
                return None
            area, _ = next(iter(requested))
        else:
            informed = {(area, field) for act, area, field, _ in acts if act == "Inform"}
            if informed != {("餐馆", "推荐菜")}:
                return None
            area = "餐馆"
        filtered = list(acts)
    if area not in AREAS or (requested and requested != {(area, "名称")}):
        return None
    if not requested:
        filtered.append(("Request", area, "名称", ""))
    typed = mixed_target(filtered, lookup)
    if typed:
        domain, conditions, _ = typed
    else:
        plain = targets(filtered)
        if plain is None:
            return None
        domain, conditions = plain
    name = next(iter(named))[1] if named else ""
    return domain, (AREAS[source][0] if source else 0), name, conditions


def member_course(domain, source_domain):
    """在训练中提出可验证的语言角色，保留目标域和引用域的差异。"""
    area = AREA_NAMES[domain]
    options = defaultdict(set)
    for limit in (1, 3):
        for position in (0, 1, 2):
            for word, role in mixed_course(area, limit, position):
                options[units(word)].add(role)
    for role, words in EXTRA_MEMBERS.items():
        for word in words:
            options[units(word)].add(role)
    references = {}
    if source_domain:
        for word in REFERENCES:
            references[units(word)] = 0
        for word in AREA_REFERENCES[AREA_NAMES[source_domain]]:
            references[units(word)] = source_domain
            references[units(word + "的")] = source_domain
        for word in references:
            options[word].add(ANCHOR_REFERENCE)
        for word in (*VICINITY, *("的" + word for word in VICINITY)):
            options[units(word)].add(NEARBY_CUE)
    courses = defaultdict(list)
    for word, roles in sorted(options.items(), key=lambda row: (-len(row[0]), row[0])):
        courses[word[0]].extend((role, word) for role in sorted(roles))
    return courses, references


def align_request(graph, raw, domain, source, name, conditions, course):
    """完全消费原轮，按目录名、邻接义务、目标和条件原序对齐。"""
    if (len(raw) > 180 or any(word in raw for word in SCOPE_MARKERS)
            or "没有" in raw.replace("有没有", "")):
        return None
    values = units(raw)
    words, references = course
    anchor = units(name)
    condition_set = frozenset(conditions)
    match = []
    stack = [(0, (), ())]
    visits = 0
    while stack:
        start, parts, found = stack.pop()
        visits += 1
        if visits > MAX_ALIGN_VISITS:
            return None
        roles = tuple(part[0] for part in parts)
        if start == len(values):
            if (len(found) == len(conditions) and DOMAIN_NAME in roles and REQUEST_CUE in roles
                    and (not source or roles.count(NEARBY_CUE) == 1)):
                match.append((parts, found))
            continue
        if len(parts) >= MAX_TURN_PARTS:
            continue
        if anchor and NEARBY_CUE not in roles and ANCHOR_NAME not in roles and values[start:start + len(anchor)] == anchor:
            end = start + len(anchor)
            stack.append((end, (*parts, (ANCHOR_NAME, start, end, anchor)), found))
        pending = bool(roles and roles[-1] in (ANCHOR_NAME, ANCHOR_REFERENCE))
        if not pending and len(found) < len(conditions):
            previous = found[-1] if found and roles[-1] == found[-1].field else None
            for field in sorted({item.field for item in conditions}):
                for form in graph._forms_by_first.get((domain, field, values[start]), ()):
                    for end, condition in form.matches(values, start, previous):
                        if condition in condition_set and condition not in found:
                            stack.append((end, (*parts, (field, start, end, ())), (*found, condition)))
        for role, word in words.get(values[start], ()):
            end = start + len(word)
            if values[start:end] != word or (pending and role != NEARBY_CUE):
                continue
            if role == NEARBY_CUE and (role in roles or (anchor and not pending)
                                       or (not pending and "".join(map(chr, word)).startswith("的"))):
                continue
            if role == ANCHOR_REFERENCE and (anchor or role in roles or NEARBY_CUE in roles):
                continue
            if role == OPENING and any(item not in (OPENING, CONNECTOR) for item in roles):
                continue
            stack.append((end, (*parts, (role, start, end, word)), found))
    if not match or len({found for _, found in match}) != 1:
        return None
    parts, _ = min(match, key=lambda row: (
        sum(role == REQUEST_CUE for role, *_ in row[0]) != 1,
        len(row[0]), tuple((left - right, role) for role, left, right, _ in row[0])))
    if sum(len(word) for role, _, _, word in parts if role != ANCHOR_NAME) > MAX_LITERAL_WIDTH:
        return None
    source_scope = next((references[word] for role, _, _, word in parts if role == ANCHOR_REFERENCE), 0)
    plural = any(role == QUANTITY and "".join(map(chr, word)) in ("几个", "几家")
                 or role == REQUEST_CUE and "".join(map(chr, word)) in ("哪些", "有哪些")
                 for role, _, _, word in parts)
    return 3 if plural else 1, source_scope, parts


def grounded_requests(dialogues, graph, lookup, stats):
    """以目录条件、邻接边和前后轮对象核对可用训练见证。"""
    names = {(domain, word): entity for entity, (domain, word) in graph.entities.items()}
    appearances = Counter(word for _, word in graph.entities.values())
    for family, dialogue in sorted(dialogues.items()):
        messages = dialogue["messages"]
        for number, row in enumerate(messages[:-1]):
            if row["role"] != "usr":
                continue
            goal = obligation(row["dialog_act"], lookup)
            if goal is None:
                continue
            domain, source, name, conditions = goal
            kind = 0 if not source else 1 if name else 2
            stats[kind, "eligible"] += 1
            entity = delivered(messages[number + 1], names)
            if not entity or graph.entities[entity][0] != domain:
                continue
            if not all((entity, item.field, item.lower) in graph.typed_witnesses if item.operation >= CATEGORY
                       else (fact := graph.facts.get((entity, item.field))) is not None
                       and item.postings(((fact[0], entity),)) for item in conditions):
                continue
            if source:
                word = units(name)
                anchor = (names.get((source, word), 0) if name and appearances[word] == 1
                          else delivered(messages[number - 1], names) if not name and number else 0)
                if not anchor or graph.entities[anchor][0] != source:
                    continue
                edge = graph.directory.get((anchor, NEARBY_FIELDS[domain]))
                if edge is None or entity not in edge.targets:
                    continue
            else:
                anchor = 0
            stats[kind, "grounded"] += 1
            yield family, number, kind, anchor, entity, domain, source, name, conditions, row["content"]


def _observations(dialogues, graph, lookup):
    """对齐通过目录及前后轮对象核验的原话。"""
    courses = {(domain, source): member_course(domain, source)
               for domain in AREA_NAMES for source in (0, *AREA_NAMES)}
    stats = Counter()
    records = []
    for family, number, kind, anchor, entity, domain, source, name, conditions, raw in grounded_requests(
            dialogues, graph, lookup, stats):
        aligned = align_request(graph, raw, domain, source, name, conditions, courses[domain, source])
        if aligned is None:
            continue
        limit, scope, parts = aligned
        records.append((family, number, domain, limit, kind, scope, anchor, entity, parts))
        stats[kind, "aligned"] += 1
    return tuple(records), stats


def _support(witnesses):
    """会话与目录节点各自提供独立支持。"""
    return len({family for family, _ in witnesses}), len({node for _, node in witnesses})


def _layout_context(sequence, index):
    """同一角色的词形只在相同直接邻接角色与条件侧复用。"""
    role = sequence[index]
    generic = tuple(0 if item < OPENING else item for item in sequence)
    left = generic[index - 1] if index else -1
    right = generic[index + 1] if index < len(sequence) - 1 else -1
    return role, left, right, min(2, generic[:index].count(0))


def _shape_support(observations):
    """相同原序跨目标域共享结构证据，领域词形仍独立统计。"""
    shapes, support = set(), defaultdict(set)
    for family, _, domain, limit, kind, scope, anchor, entity, parts in observations:
        sequence = tuple(role for role, *_ in parts)
        shapes.add((domain, limit, kind, scope, sequence))
        share = sequence if not kind else tuple(0 if role < OPENING else role for role in sequence)
        support[limit, kind, bool(scope), share].add((family, anchor or entity))
    return tuple(sorted(shapes)), support


def _member_group(group, role, compose):
    """仅跨域共享通用话语成员，领域、背景和指称词形仍由各自语境授权。"""
    domain, limit, kind, scope = group
    if compose and kind and role in (OPENING, CONNECTOR, NEARBY_CUE, REQUEST_CUE, PREFERENCE, CLOSING):
        return 0, limit, kind, int(bool(scope))
    return group


def adopt(observations, *, compose):
    """保留已见条件顺序，让命名和条件词形各从独立图关系填充。"""
    shapes, shared = _shape_support(observations)
    exact, options = defaultdict(set), defaultdict(lambda: defaultdict(set))
    for family, _, domain, limit, kind, scope, anchor, entity, parts in observations:
        sequence = tuple(role for role, *_ in parts)
        group = domain, limit, kind, scope
        witness = family, anchor or entity
        exact[group, sequence].add(witness)
        for index, (role, _, _, word) in enumerate(parts):
            if word and role != ANCHOR_NAME and len(word) <= MAX_PART_WIDTH:
                position = _layout_context(sequence, index) if compose else (sequence, index)
                options[_member_group(group, role, compose), position][word].add(witness)
    adopted = {}
    for domain, limit, kind, scope, sequence in shapes:
        group = domain, limit, kind, scope
        if compose and kind:
            generic = tuple(0 if role < OPENING else role for role in sequence)
            count = _support(shared[limit, kind, bool(scope), generic])
        else:
            count = _support(exact[group, sequence])
        if min(count) < ORDINARY_SUPPORT:
            continue
        parts, evidence = [], []
        for index, role in enumerate(sequence):
            if role < OPENING or role == ANCHOR_NAME:
                parts.append((role, ()))
                continue
            position = _layout_context(sequence, index) if compose else (sequence, index)
            member_group = _member_group(group, role, compose)
            words = tuple((word, *supports) for word, witnesses in sorted(options[member_group, position].items())
                          if min(supports := _support(witnesses)) >= ORDINARY_SUPPORT)
            if not words:
                break
            parts.append((role, tuple(word for word, *_ in words)))
            evidence.extend((index, *row) for row in words)
        if (len(parts) == len(sequence)
                and sum(max(map(len, words), default=0) for _, words in parts) <= MAX_LITERAL_WIDTH):
            key = nearby_turn_key(domain, limit, scope, parts) if kind else turn_key(domain, limit, parts)
            adopted[key] = (*count, tuple(evidence))
    return adopted


def observe_reference_pairs(dialogues, catalog):
    """从同对象周边续问保留相连的指称与关系词，验证紧邻的目录和答复见证。"""
    courses, observations = {}, []
    for family, turn, area, domain, line, checksum, (slot,), _, raw in grounded_details(
            dialogues, catalog, Counter()):
        target = TARGET_DOMAINS.get(FIELD_IDS[slot])
        if not target:
            continue
        if (area, slot) not in courses:
            first = defaultdict(list)
            for role, word in _course(area, slot):
                first[word[0]].append((role, word))
            courses[area, slot] = first
        spans = _read_question(raw, courses[area, slot], True)
        if spans is None:
            continue
        index = next(i for i, part in enumerate(spans) if part[0] == DETAIL_VICINITY)
        _, start, end = spans[index]
        cue_start = start
        head, scope = (), 0
        if index and spans[index - 1][0] == CONNECTOR and raw[spans[index - 1][1]:start] == "的":
            index -= 1
            cue_start = spans[index][1]
        if index and spans[index - 1][0] in (DOMAIN_NAME, REFERENCE):
            role, left, right = spans[index - 1]
            head = units(raw[left:right])
            scope = domain if role == DOMAIN_NAME else 0
        elif cue_start != start or any(role in (DOMAIN_NAME, REFERENCE) for role, _, _ in spans):
            continue
        cue = units(raw[cue_start:end])
        observations.append((family, turn, domain, line, checksum, target, scope, head, cue))
    return tuple(observations)


def compose_references(layouts, observations):
    """将有重复证据的相邻指称和关系词放回筛选原位，保留来源类型。"""
    by_pair = defaultdict(set)
    for family, _, domain, line, _, target, scope, reference, cue in observations:
        by_pair[target, scope, reference, cue].add((family, (domain, line)))
    approved = defaultdict(lambda: defaultdict(list))
    for (target, scope, reference, cue), witnesses in sorted(by_pair.items()):
        count = _support(witnesses)
        if min(count) >= ORDINARY_SUPPORT:
            approved[target, cue][scope, bool(reference)].append((reference, *count))
    additions, derivations = {}, {}
    for base, (families, objects, proof) in sorted(layouts.items()):
        if base[0] != NEARBY_TURN:
            continue
        (target, limit, _), *members = unpack_record(base, NEARBY_TURN)
        parts = tuple((roles[0], tuple(words)) for roles, *words in (unpack_record(part, MEMBER) for part in members))
        roles = tuple(role for role, _ in parts)
        if ANCHOR_NAME not in roles:
            continue
        index = roles.index(ANCHOR_NAME)
        for cue in parts[index + 1][1]:
            cue_count = next((a, b) for pos, word, a, b in proof if pos == index + 1 and word == cue)
            for (scope, explicit), members in sorted(approved[target, cue].items()):
                head = ((ANCHOR_REFERENCE, tuple(word for word, *_ in members)),) if explicit else ()
                joined = head + ((NEARBY_CUE, (cue,)),)
                new = (*parts[:index], *joined, *parts[index + 2:])
                if sum(max(map(len, words), default=0) for _, words in new) > MAX_LITERAL_WIDTH:
                    continue
                member_proof = tuple((pos if pos < index else pos - int(not explicit), word, a, b)
                                     for pos, word, a, b in proof if pos != index + 1)
                if explicit:
                    member_proof += tuple((index, word, a, b) for word, a, b in members)
                member_proof += ((index + int(explicit), cue, *cue_count),)
                key = nearby_turn_key(target, limit, scope, new)
                count = min(families, max(a for _, a, _ in members)), min(objects, max(b for _, _, b in members))
                additions[key] = (*count, tuple(sorted(member_proof)))
                derivations[key] = base
    return additions, derivations


def write_learning(path, source, observations, pairs, derivations, layouts, stats):
    """将训练见证、字段原序和学习支持留在包外有类型账本。"""
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "CREATE TABLE identity(name TEXT PRIMARY KEY,value BLOB NOT NULL) STRICT;"
            "CREATE TABLE stat(kind INTEGER,name TEXT,count INTEGER,PRIMARY KEY(kind,name)) STRICT;"
            "CREATE TABLE observation(family TEXT,turn INTEGER,domain INTEGER,lim INTEGER,kind INTEGER,"
            "scope INTEGER,anchor INTEGER,object INTEGER,spans BLOB,PRIMARY KEY(family,turn)) STRICT;"
            "CREATE TABLE layout(key BLOB PRIMARY KEY,families INTEGER,objects INTEGER) STRICT;"
            "CREATE TABLE member(layout BLOB,position INTEGER,word BLOB,families INTEGER,objects INTEGER,"
            "PRIMARY KEY(layout,position,word)) STRICT;"
            "CREATE TABLE reference_pair(family TEXT,turn INTEGER,domain INTEGER,line INTEGER,source BLOB,"
            "target INTEGER,scope INTEGER,reference BLOB,cue BLOB,PRIMARY KEY(family,turn)) STRICT;"
            "CREATE TABLE reference_layout(key BLOB PRIMARY KEY,base BLOB NOT NULL) STRICT;")
        db.executemany("INSERT INTO identity VALUES(?,?)",
                       ((key, _canonical_json(value)) for key, value in sorted(source.items())))
        db.executemany("INSERT INTO stat VALUES(?,?,?)", ((*key, count) for key, count in sorted(stats.items())))
        db.executemany("INSERT INTO observation VALUES(?,?,?,?,?,?,?,?,?)", (
            (*row[:-1], encode_integer_tuple(pack_record(NEARBY_TURN, *(
                pack_record(MEMBER, (role, start, end), word) for role, start, end, word in row[-1]))))
            for row in observations))
        db.executemany("INSERT INTO layout VALUES(?,?,?)", (
            (encode_integer_tuple(key), *value[:2]) for key, value in sorted(layouts.items())))
        db.executemany("INSERT INTO member VALUES(?,?,?,?,?)", (
            (encode_integer_tuple(key), position, encode_integer_tuple(word), families, objects)
            for key, (_, _, support) in sorted(layouts.items()) for position, word, families, objects in support))
        db.executemany("INSERT INTO reference_pair VALUES(?,?,?,?,?,?,?,?,?)", (
            (family, turn, domain, line, bytes.fromhex(checksum), target, scope,
             encode_integer_tuple(reference), encode_integer_tuple(cue))
            for family, turn, domain, line, checksum, target, scope, reference, cue in pairs))
        db.executemany("INSERT INTO reference_layout VALUES(?,?)", (
            (encode_integer_tuple(key), encode_integer_tuple(base)) for key, base in sorted(derivations.items())))


def train(run, parent, source):
    """增量写入规范筛选布局，复用父模型事实、邻接边及其他组件。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if any(path.drive.upper() != "K:" for path in (run, parent, source)) or len({run, parent, source}) != 3:
        raise ValueError("训练要求不同的 K 盘目录")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("本次训练运行已存在")
    train_path = source / "train.json.zip"
    if digest(train_path) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("训练快照或许可身份不符")
    graph_path = parent / SELECTION_PATH
    graph = read_selection_graph(graph_path)
    _, identity, rows = selection_graph_records(graph_path)
    lookup = {}
    for key in rows["typed_value"]:
        (value, area, field, operation), content = unpack_record(key, TYPED_VALUE)
        lookup[area, field, operation, content] = value
    dialogues = read_training(train_path)
    observations, stats = _observations(dialogues, graph, lookup)
    layouts = adopt(observations, compose=True)
    pairs = observe_reference_pairs(dialogues, catalog_rows(source))
    references, derivations = compose_references(layouts, pairs)
    layouts.update(references)
    nearby = {key for key in layouts if key[:1] == (NEARBY_TURN,)}
    stats[0, "new_layouts"] = len(layouts.keys() - nearby - set(rows["turns"]))
    stats[2, "reference_observations"] = len(pairs)
    stats[2, "composed_layouts"] = len(derivations)
    for kind in (1, 2):
        stats[kind, "layouts"] = sum(
            int(any(unpack_record(member, MEMBER)[0] == (ANCHOR_NAME,)
                    for member in unpack_record(key, NEARBY_TURN)[1:])) == (kind == 1)
            for key in nearby)
    print(sorted(stats.items()), flush=True)
    if not nearby:
        raise ValueError("训练见证未支持可采用的邻接读法")
    rows["nearby_turn"] = tuple(sorted(nearby))
    rows["turns"] = tuple(sorted(set(rows["turns"]) | (layouts.keys() - nearby)))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "parent_graph": bytes(identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "trainers": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_details.py", "fit_crosswoz_mixed.py", "fit_crosswoz_selection.py",
            "fit_crosswoz_fragments.py", "fit_crosswoz_turns.py")},
        "tables": {filename: expected for _, filename, expected in AREAS.values()},
        "nearby_layout_version": 2, "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), rows)
    write_learning(ledger, info, observations, pairs, derivations, layouts, stats)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
