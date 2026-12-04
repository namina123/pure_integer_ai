"""从有来源的目录和训练会话增量学习混合筛选条件。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
from typing import NamedTuple

from fit_crosswoz_clauses import learn_clauses
from fit_crosswoz_compositions import learn_compositions
from fit_crosswoz_fragments import fragment_course, learn_fragments
from fit_crosswoz_selection import (
    ALLOWED, AREAS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA,
    _write_turn_evidence, align, catalog_rows, course_forms, digest, labelled_condition, numeric,
    read_training, units, write_candidate_manifest, write_graph_records,
)
from fit_crosswoz_turns import observe_turns, supported_layouts
from pure_integer_ai.cognition.shared.selection_program import (
    CATEGORY, DURATION_IS, MAX_CONDITIONS, MAX_VALUE, MEMBER_OF, SCALE, Condition,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record, unpack_record
from pure_integer_ai.experiments.trained_graph_release import (
    TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json,
)
from pure_integer_ai.experiments.trained_selection_details import DISHES, DURATION, HOTEL_TYPE
from pure_integer_ai.experiments.trained_selection_graph import ENTITY, selection_graph_records
from pure_integer_ai.experiments.trained_selection_turns import CONNECTOR, CONTEXT, REQUEST_CUE, turn_key
from pure_integer_ai.experiments.trained_selection_values import (
    FACILITIES, MAX_MEMBER_WIDTH, TYPED_ALIAS, TYPED_FACT, TYPED_FORM, TYPED_VALUE,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


SLOTS = {
    "游玩时间": (1, DURATION, DURATION_IS),
    "酒店类型": (2, HOTEL_TYPE, CATEGORY),
    "酒店设施": (2, FACILITIES, MEMBER_OF),
    "推荐菜": (3, DISHES, MEMBER_OF),
}
FACILITY_PREFIX = "酒店设施-"
VALUE_MISSING = frozenset(("", "-", "--", "无", "暂无", "未知"))
NUMBERS = dict(zip("一二三四五六七八九十两半", (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 200, 50)))
TIME_UNITS = {"小时": 3600, "个小时": 3600, "天": 86400, "分钟": 60}
AMOUNT = r"(?:[0-9]{1,8}(?:\.[0-9]{1,2})?|[一二三四五六七八九十两半])"
TIME_UNIT = "(?:" + "|".join(TIME_UNITS) + ")"
TIME = re.compile(
    rf"(?<![0-9.])(?P<first>{AMOUNT})(?:(?P<first_unit>{TIME_UNIT})? *[-－—到至~～] *"
    rf"(?P<last>{AMOUNT})(?P<last_unit>{TIME_UNIT})|(?P<single_unit>{TIME_UNIT}))"
)
DURATION_PREFIXES = (
    "", "游玩时间为", "游玩时间是", "游玩时间", "游玩时长为", "游玩时长是", "游玩时长", "时长是",
    "游玩的时间是", "游玩的时长是", "能游玩", "可以游玩", "可游玩", "可以玩", "能玩", "可玩", "游玩", "玩",
)
CATEGORY_PREFIXES = ("", "是", "类型是", "类型为", "酒店类型为", "酒店类型是", "属于")
MEMBER_PREFIXES = {
    FACILITIES: ("有", "要有", "带", "带有", "提供", "能提供", "配有", "配备", "设有", "自带", "具备"),
    DISHES: ("有", "要有", "吃", "想吃", "能吃到", "可以吃", "要吃", "推荐菜有", "提供", "供应", "能做", "有卖"),
}
CONTINUATIONS = ("和", "、", "以及", "及", "与")
MEMBER_ENDS = {FACILITIES: ("服务", "设施"), DISHES: ("这道菜", "这款菜", "这道美食", "菜")}
MIXED_SCOPE = ("没有", "不含", "不提供", "不想吃", "不吃", "或是", "或者", "也可以", "任选", "左右", "大约")
SELECTION_PATH = "model/selection.sqlite3"


class TypedTraining(NamedTuple):
    """保留固定目录关系、规范值和目录直接供证的词形。"""

    values: tuple
    facts: tuple
    lookup: dict
    canonical_aliases: frozenset


class MixedLearning(NamedTuple):
    """在图外保留角色及条件观察，各采用结果可由会话复算。"""

    forms: tuple
    aliases: tuple
    layouts: dict
    observations: tuple
    aligned: tuple
    stats: Counter


def time_bounds(match):
    """把目录的单点或区间精确换算成整数秒，拒绝残缺和倒序区间。"""
    def seconds(value, unit):
        amount = NUMBERS[value] if value in NUMBERS else numeric(value)
        if amount is None:
            return 0
        whole, remainder = divmod(amount * TIME_UNITS[unit], SCALE)
        return 0 if remainder else whole

    last_unit = match["last_unit"] or match["single_unit"]
    low = seconds(match["first"], match["first_unit"] or last_unit)
    high = seconds(match["last"], last_unit) if match["last"] is not None else low
    return (low, high) if 0 < low <= high <= MAX_VALUE else ()


def value_units(slot, word):
    """独立读出目录或标签内完整的值，不跨越词形边界。"""
    if not isinstance(word, str) or word in VALUE_MISSING:
        return ()
    if slot == "游玩时间":
        match = TIME.fullmatch(word)
        return time_bounds(match) if match else ()
    return units(word)


def compile_directory(catalog, entity_rows):
    """按规范整数顺序分配值身份，关系保留来源与集合原位置。"""
    entities = {}
    for key in entity_rows:
        (entity, domain), name = unpack_record(key, ENTITY)
        entities[domain, name] = entity
    observations = []
    for domain, name, line, checksum, properties in catalog:
        entity = entities.get((domain, name))
        if entity is None:
            continue
        for slot, (area, field, operation) in SLOTS.items():
            if area != domain:
                continue
            value = properties.get(slot)
            words = value if operation == MEMBER_OF else (value,)
            if not isinstance(words, (list, tuple)):
                raise ValueError("目录集合缺少有序成员")
            seen = set()
            for position, word in enumerate(words, 1):
                content = value_units(slot, word)
                if content and content not in seen:
                    seen.add(content)
                    observations.append(((domain, field, operation, content), units(word), entity,
                                         line, position, tuple(bytes.fromhex(checksum))))
    lookup = {key: ordinal for ordinal, key in enumerate(sorted({row[0] for row in observations}), 1)}
    values = tuple(pack_record(TYPED_VALUE, (value, *key[:3]), key[3]) for key, value in lookup.items())
    facts = tuple(pack_record(TYPED_FACT, (entity, key[1], lookup[key], line, position), source)
                  for key, _, entity, line, position, source in observations)
    aliases = frozenset(pack_record(TYPED_ALIAS, (lookup[key],), word) for key, word, *_ in observations
                        if len(word) <= MAX_MEMBER_WIDTH)
    return TypedTraining(values, facts, lookup, aliases)


def mixed_target(acts, lookup):
    """读同域名称请求的全部已知条件，保留集合正成员和数值比较。"""
    areas = {area for action, area, slot, _ in acts if action == "Request" and slot == "名称"}
    if len(areas) != 1 or not areas <= AREAS.keys():
        return None
    area, = areas
    domain = AREAS[area][0]
    conditions, words = set(), {}
    for action, where, slot, value in acts:
        if action == "Select" or (action == "Request" and (where, slot) != (area, "名称")):
            return None
        if action != "Inform":
            continue
        if where != area:
            return None
        if slot in ALLOWED[domain]:
            condition = labelled_condition(slot, value)
            if condition is None:
                return None
            conditions.add(condition)
            continue
        if slot.startswith(FACILITY_PREFIX):
            if value != "是":
                return None
            value, slot = slot[len(FACILITY_PREFIX):], "酒店设施"
        scope = SLOTS.get(slot)
        if scope is None or scope[0] != domain:
            return None
        identity = lookup.get((*scope, value_units(slot, value)))
        if identity is None:
            return None
        condition = Condition(scope[1], scope[2], identity)
        conditions.add(condition)
        words[condition] = value
    if not words or not 1 <= len(conditions) <= MAX_CONDITIONS:
        return None
    return domain, tuple(sorted(conditions, key=Condition.key)), words


def _value_spans(raw, condition, canonical):
    """只提出能与标签的原始值独立对齐的完整词形跨度。"""
    if condition.operation == DURATION_IS:
        labelled = value_units("游玩时间", canonical)
        return tuple((match.start(), match.end()) for match in TIME.finditer(raw)
                     if time_bounds(match) == labelled)
    return tuple((match.start(), match.end()) for match in re.finditer(re.escape(canonical), raw))


def _typed_spans(raw, domain, words):
    """同时记录值跨度及具有主从位置的正向作用域成员。"""
    values = units(raw)
    for condition, canonical in words.items():
        field, operation = condition.field, condition.operation
        if operation == DURATION_IS:
            prefixes = DURATION_PREFIXES
        elif operation == CATEGORY:
            prefixes = CATEGORY_PREFIXES
        else:
            prefixes = (*MEMBER_PREFIXES[field], *CONTINUATIONS)
        suffixes = ("", *MEMBER_ENDS.get(field, ()))
        for left, right in _value_spans(raw, condition, canonical):
            if right - left > MAX_MEMBER_WIDTH:
                continue
            for prefix in prefixes:
                start = left - len(prefix)
                if start < 0 or raw[start:left] != prefix:
                    continue
                continuation = int(operation == MEMBER_OF and prefix in CONTINUATIONS)
                for suffix in suffixes:
                    if raw.startswith(suffix, right):
                        form = pack_record(TYPED_FORM, (domain, field, operation, continuation),
                                           units(prefix), units(suffix))
                        alias = pack_record(TYPED_ALIAS, (condition.lower,), values[left:right])
                        yield (start, right + len(suffix), form, condition), alias


def _valid_sequence(spans):
    """集合续成员必须紧邻同字段的前项，保留输入条件次序。"""
    for index, (start, _, key, condition) in enumerate(spans):
        if key[0] == TYPED_FORM and unpack_record(key, TYPED_FORM)[0][-1]:
            if index == 0 or spans[index - 1][1] != start or spans[index - 1][3].field != condition.field:
                return False
    return True


def mixed_course(area, limit, position):
    """沿用筛选课程并提出常用语境和直接请求的候选角色。"""
    words = dict(fragment_course(area, limit, position))
    for role, forms in (
        (CONTEXT, ("找个地方", "刚才的地方", "这个景点", "这个酒店", "这家餐馆", "玩完了", "游玩完后",
                   "玩完了之后", "吃完了", "吃过饭", "吃完饭以后", "今天晚上", "明天早上", "出去玩一下")),
        (REQUEST_CUE, ("想找", "再找", "我还想找", "我希望找", "我现在想找", "帮我再找", "麻烦你帮我找",
                       "帮忙找", "麻烦给我推荐", "您帮我找", "你帮我找", "能不能帮我找", "有没有推荐的",
                       "有合适的吗", "有什么合适的", "你有什么建议", "给我推荐一家吧")),
        (CONNECTOR, ("和", "以及", "并且还", "并且有", "并且要", "另外", "还有", "还", "也要"))):
        words.update((word, role) for word in forms)
    return tuple(sorted(words.items(), key=lambda pair: (-len(pair[0]), pair[0])))


def learn_mixed(dialogues, directory, numeric_forms):
    """先按独立会话采用条件词形，再复用完整、有序的请求结构。"""
    domains = defaultdict(list)
    for form in course_forms(linked=True):
        for start in form.starts():
            domains[form.domain, start[0]].append(form)
    found, form_support, form_values, alias_support = [], defaultdict(set), defaultdict(set), defaultdict(set)
    counts = Counter()
    for family, dialogue in sorted(dialogues.items()):
        for turn, row in enumerate(dialogue["messages"]):
            if row["role"] != "usr":
                continue
            target = mixed_target(row["dialog_act"], directory.lookup)
            if target is None:
                continue
            counts["eligible"] += 1
            raw = row["content"]
            if any(marker in raw for marker in MIXED_SCOPE):
                continue
            domain, conditions, words = target
            candidates = dict(_typed_spans(raw, domain, words))
            match = align(domains, raw, domain, conditions, candidates)
            if match is None or not _valid_sequence(match[1]):
                continue
            rule, spans = match
            for span in spans:
                if (alias := candidates.get(span)) is not None:
                    form_support[span[2]].add(family)
                    form_values[span[2]].add(span[3].lower)
                    alias_support[alias].add(family)
            found.append((family, turn, rule, spans, candidates))
    forms = {key for key, families in form_support.items()
             if len(families) >= ORDINARY_SUPPORT and len(form_values[key]) >= 2}
    aliases = set(directory.canonical_aliases)
    aliases.update(key for key, families in alias_support.items() if len(families) >= ORDINARY_SUPPORT)
    aligned = tuple((family, turn, rule, spans) for family, turn, rule, spans, candidates in found
                    if all(candidates.get(span) in aliases for span in spans if span[2][0] == TYPED_FORM))
    observations = observe_turns(aligned, forms | set(numeric_forms), AREAS, mixed_course)
    layouts = {turn_key(domain, limit, parts): (count, witnesses)
               for domain, limit, parts, count, witnesses in supported_layouts(observations, ORDINARY_SUPPORT)}
    layouts.update(learn_clauses(observations, ORDINARY_SUPPORT).layouts)
    layouts.update(learn_fragments(observations, ORDINARY_SUPPORT))
    layouts.update(learn_compositions(observations, ORDINARY_SUPPORT))
    counts.update(aligned=len(found), approved=len(aligned), forms=len(forms), aliases=len(aliases),
                  learned_aliases=len(aliases - directory.canonical_aliases), layouts=len(layouts),
                  role_observations=len(observations), typed_values=len(directory.values), typed_facts=len(directory.facts))
    ledger = tuple((family, turn, spans, tuple(candidates.get(span, ()) for span in spans))
                   for family, turn, _, spans, candidates in found)
    return MixedLearning(tuple(sorted(forms)), tuple(sorted(aliases)), layouts, observations, ledger, counts)


def write_learning(path, learning, source_id):
    """在包外保存词形、次序、支持及每个已对齐的原文位置。"""
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "CREATE TABLE identity(key TEXT PRIMARY KEY,value TEXT NOT NULL) STRICT;"
            "CREATE TABLE stat(key TEXT PRIMARY KEY,value INTEGER NOT NULL) STRICT;"
            "CREATE TABLE condition(dialogue TEXT,turn INTEGER,ordinal INTEGER,start INTEGER,end INTEGER,"
            "form BLOB,condition BLOB,alias BLOB,adopted INTEGER,PRIMARY KEY(dialogue,turn,ordinal)) STRICT;"
        )
        db.executemany("INSERT INTO identity VALUES(?,?)",
                       ((key, _canonical_json(value).decode("utf-8")) for key, value in sorted(source_id.items())))
        db.executemany("INSERT INTO stat VALUES(?,?)", sorted(learning.stats.items()))
        forms, aliases = set(learning.forms), set(learning.aliases)
        db.executemany("INSERT INTO condition VALUES(?,?,?,?,?,?,?,?,?)", (
            (family, turn, ordinal, start, end, encode_integer_tuple(form), encode_integer_tuple(condition.key()),
             encode_integer_tuple(alias), int(form in forms and alias in aliases))
            for family, turn, spans, words in learning.aligned
            for ordinal, ((start, end, form, condition), alias) in enumerate(zip(spans, words, strict=True))))
        _write_turn_evidence(db, learning.observations, learning.layouts, prefix="mixed")


def train(run, parent, source):
    """在独立新 K 盘目录上重训混合组并核对完整模型身份。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if any(path.drive.upper() != "K:" for path in (run, parent, source)) or len({run, parent, source}) != 3:
        raise ValueError("运行根、父模型与训练源须为独立 K 盘目录")
    target = run / "candidate"
    ledger = run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("混合训练运行已存在")
    train_path = source / "train.json.zip"
    if digest(train_path) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("训练或许可快照身份不符")
    _, parent_graph, records = selection_graph_records(parent / SELECTION_PATH)
    directory = compile_directory(catalog_rows(source), records["entity"])
    learning = learn_mixed(read_training(train_path), directory, records["form"])
    if not learning.layouts or not learning.forms:
        raise ValueError("缺少采用的混合筛选结构")
    records.update(turns=tuple(sorted(set(records.get("turns", ())) | learning.layouts.keys())),
                   typed_value=directory.values, typed_fact=directory.facts,
                   typed_form=learning.forms, typed_alias=learning.aliases)
    source_id = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "tables": {filename: expected for _, filename, expected in AREAS.values()},
        "trainers": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_selection.py", "fit_crosswoz_compositions.py",
            "fit_crosswoz_turns.py", "fit_crosswoz_fragments.py", "fit_crosswoz_clauses.py")},
        "mixed_layout_version": 1, "parent_selection_graph": bytes(parent_graph).hex(),
        "parent_manifest_sha256": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
    }
    graph = target / SELECTION_PATH
    graph.parent.mkdir(parents=True)
    write_graph_records(graph, tuple(sha256(_canonical_json(source_id)).digest()), records)
    write_learning(ledger, learning, source_id)
    identity = write_candidate_manifest(run, parent, source_id, SELECTION_PATH)
    print(dict(sorted(learning.stats.items())), identity, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("run", "parent", "source"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
