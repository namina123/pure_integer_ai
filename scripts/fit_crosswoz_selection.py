"""从固定 CrossWOZ 训练分区归纳条件读法并增量构建整数图。"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import file_digest, sha256
from itertools import product
import json
import os
from pathlib import Path
import sqlite3
from zipfile import ZipFile

from pure_integer_ai.cognition.shared.selection_program import (
    ASCENDING, BETWEEN, DESCENDING, DETAIL, EQ, FIND, GE, GT, LE, LT, NE, ORDER, REVISE,
    Condition, fixed_spans,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record
from pure_integer_ai.experiments.trained_graph_release import (
    TRAINED_GRAPH_RELEASE_DIGEST, TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json, load_trained_graph_release,
)
from pure_integer_ai.experiments.trained_selection_graph import (
    DETAIL_INTRO, DETAIL_PARTIAL, EMPTY, ENTITY, FACT, INTRO, LINKS, OPTIONAL_TABLES, PRESENTATION,
    REQUIRED_TABLES, SEPARATOR,
    ConditionForm, SelectionRule, read_selection_graph, selection_graph_identity,
)
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


REVISION = "df82c9fdff91b9b130f2d6b89110d3870ba6260e"
SOURCE_URL = "https://github.com/thu-coai/CrossWOZ"
NOTICE = "Qi Zhu, Kaili Huang, Zheng Zhang, Xiaoyan Zhu, Minlie Huang (THU-CoAI CrossWOZ)"
LICENSE_SHA = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
TRAIN_SHA = "b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8"
AREAS = {
    "景点": (1, "attraction_db.json", "89b0db1a11ce63233e822ead70c30522d5b7715542307b9235d8c4d69d18929d"),
    "酒店": (2, "hotel_db.json", "5746b3846f285c82dd7640b50d3ac21f2ae929f52fdca2b603e452585a4a694e"),
    "餐馆": (3, "restaurant_db.json", "df3827ac9bd0536d4c7c92aa41c7071b240a8c85d8a24fbd6b8b25753382d296"),
}
FIELDS = {"评分": (1, "分", ("评分", "得分")), "门票": (2, "元", ("门票价", "门票", "票价")),
          "价格": (3, "元", ("最低价格", "价格", "价位", "房价")),
          "人均消费": (4, "元", ("人均消费", "人均价格", "人均价", "人均"))}
ALLOWED = {1: ("评分", "门票"), 2: ("评分", "价格"), 3: ("评分", "人均消费")}
OPERATORS = {EQ: ("",), LE: ("以下", "以内", "及以下", "或以下"), GE: ("以上", "及以上", "或以上"),
             LT: (), GT: (), NE: ()}
DOMAIN_SCOPE = ("这些", "这几", "这两", "那几", "那两", "其中", "刚才", "前面", "假如", "如果",
                "除非", "据说", "有人说", "「", "」", "“", "”", "不是", "不能", "别推荐", "不要", "不需要")
ORDINARY_SUPPORT = 3
MAX_LAYOUT_WIDTH = 48


def units(text):
    """以 Unicode 标量值编码课程词形。"""
    return tuple(map(ord, text))


def digest(path):
    """对物理来源和产物读取同一 SHA-256 字节协议。"""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def numeric(text):
    """读取原始标签和数据库中的完整定点数，缺值显式失败。"""
    values = units(str(text))
    return next((value for end, value in fixed_spans(values, 0) if end == len(values)), None)


def labelled_condition(slot, value):
    """读取结构化条件标签，比较符与原文的对齐独立裁决。"""
    field, unit, _ = FIELDS[slot]
    if slot == "门票" and value in ("免费", "不免费"):
        return Condition(field, EQ if value == "免费" else NE, 0)
    if not isinstance(value, str):
        return None
    if "-" in value and value.endswith(unit):
        bounds = tuple(numeric(part.strip()) for part in value[:-len(unit)].split("-"))
        if len(bounds) == 2 and None not in bounds and bounds[0] <= bounds[1]:
            return Condition(field, BETWEEN, *bounds)
        return None
    for operation, tails in OPERATORS.items():
        for tail in tails:
            suffix = unit + tail
            if value.endswith(suffix) and (number := numeric(value[:-len(suffix)])) is not None:
                return Condition(field, operation, number)
    return None


def targets(acts):
    """选取有明确对象输出、全部条件都有受支持数值类型的独立请求。"""
    areas = {area for action, area, slot, _ in acts if action == "Request" and slot == "名称"}
    if len(areas) != 1 or not areas <= AREAS.keys():
        return None
    area, = areas
    domain = AREAS[area][0]
    if any(action == "Select" or (action == "Inform" and (where != area or slot not in ALLOWED[domain]))
           or (action == "Request" and (where != area or slot != "名称")) for action, where, slot, _ in acts):
        return None
    conditions = {labelled_condition(slot, value) for action, _, slot, value in acts if action == "Inform"}
    if not 1 <= len(conditions) <= 3 or None in conditions:
        return None
    return domain, tuple(sorted(conditions, key=Condition.key))


def course_forms(*, linked=False):
    """教师只提出字段、连接成员、单位和比较方向的候选。"""
    for domain, names in ALLOWED.items():
        for name in names:
            field, unit, aliases = FIELDS[name]
            for alias, join in product(aliases, ("", "是", "为", "在", "要", "要在", "控制在")):
                prefix = units(alias + join)
                for operation, tails in OPERATORS.items():
                    for suffix in tails:
                        yield ConditionForm(domain, field, operation, prefix, (), units(unit + suffix))
                for middle, suffix in product(("-", "到", "至"), ("", "之间")):
                    yield ConditionForm(domain, field, BETWEEN, prefix, units(middle), units(unit + suffix))
            for alias, (comparison, operation) in product(
                    aliases, (("不超过", LE), ("低于", LT), ("不少于", GE), ("高于", GT))):
                yield ConditionForm(domain, field, operation, units(alias + comparison), (), units(unit))
            if name == "门票":
                for surface in ("免费", "门票免费", "票价免费", "免门票", "不收门票", "不用买门票"):
                    yield ConditionForm(domain, field, EQ, units(surface), (), (), (0,))
                for surface in ("门票不免费", "票价不免费", "要买门票", "需要买门票"):
                    yield ConditionForm(domain, field, NE, units(surface), (), (), (0,))
                if linked:
                    for alias, verb in product(aliases, ("是", "为", "要")):
                        yield ConditionForm(domain, field, EQ, units(alias + verb + "免费"), (), (), (0,))
            if linked and name == "评分":
                for operation, tails in OPERATORS.items():
                    for suffix in tails:
                        yield ConditionForm(domain, field, operation, (), (), units(unit + suffix))


def align(domains, raw, domain, conditions, extra=()):
    """寻找有标注条件的完整原序跨度，竞争且不可统一的定位拒绝采用。"""
    values = units(raw)
    if len(values) > 180 or any(marker in raw for marker in DOMAIN_SCOPE):
        return None
    groups = defaultdict(list)
    for span in extra:
        groups[span[3]].append(span)
    for start, first in enumerate(values):
        for form in domains.get((domain, first), ()):
            for end, condition in form.matches(values, start):
                if condition in conditions:
                    groups[condition].append((start, end, form.key(), condition))
    options = []
    for condition in conditions:
        matches = groups[condition]
        strongest = {item for item in matches if not any(
            other[0] <= item[0] and item[1] <= other[1] and other[:2] != item[:2] for other in matches)}
        if len(strongest) != 1:
            return None
        options.extend(strongest)
    spans = tuple(sorted(options))
    bounds = tuple(zip((0, *(end for _, end, _, _ in spans)),
                       (*(start for start, _, _, _ in spans), len(values)), strict=True))
    gaps = tuple(values[left:right] for left, right in bounds)
    if any(left > right for left, right in bounds) or sum(map(len, gaps)) > MAX_LAYOUT_WIDTH:
        return None
    limit = 3 if any(cue in raw for cue in ("哪些", "几家", "几个", "有哪些")) else 1
    rule = SelectionRule(FIND, domain, limit, 0, 0, tuple(item.field for *_, item in spans), gaps)
    if not any(gaps):
        return None
    return rule.key(), spans


def teacher(*, linked=False):
    """单列显式改条件、排序、属性追问和复数输出的教师课程。"""
    forms, rules = set(), set()
    for name, (field, unit, _) in FIELDS.items():
        for verb in ("改成", "改为"):
            for operation, tails in OPERATORS.items():
                for tail in tails:
                    form = ConditionForm(0, field, operation, units(name + verb), (), units(unit + tail))
                    forms.add(form.key())
            forms.add(ConditionForm(0, field, BETWEEN, units(name + verb), units("-"), units(unit)).key())
        rules.add(SelectionRule(REVISE, 0, 0, 0, 0, (field,), (units("把"), units("。"))).key())
        for direction, wording in ((ASCENDING, "从低到高"), (DESCENDING, "从高到低")):
            for action in ("排序。", "排。"):
                rules.add(SelectionRule(ORDER, 0, 0, field, direction, (),
                                        (units("按" + name + wording + action),)).key())
        rules.add(SelectionRule(DETAIL, 0, 0, field, 0, (),
                                (units("它的" + name + "是多少？"),)).key())
    for area, (domain, _, _) in AREAS.items():
        for name in ALLOWED[domain]:
            field = FIELDS[name][0]
            for prefix, limit in (("请列出三个", 3), ("请推荐一个", 1)):
                rules.add(SelectionRule(FIND, domain, limit, 0, 0, (field,),
                                        (units(prefix), units("的" + area + "。"))).key())
        if linked:
            fields = tuple(FIELDS[name][0] for name in ALLOWED[domain])
            for order in (fields, fields[::-1]):
                rules.add(SelectionRule(FIND, domain, 1, 0, 0, order,
                                        (units("请推荐一个"), units("、"), units("的" + area + "。"))).key())
    return forms, rules


def learn_links(aligned, learned_forms):
    """分别计数同域同义务布局和各位置词形，采用得到重复支持的成员。"""
    areas = {row[0]: area for area, row in AREAS.items()}
    groups = defaultdict(list)
    for identifier, _, key, spans in aligned:
        if not all(form in learned_forms for _, _, form, _ in spans):
            continue
        rule = SelectionRule.from_key(key)
        gap_text = tuple("".join(map(chr, gap)) for gap in rule.gaps)
        marks = tuple((bool(gap), areas[rule.domain] in gap,
                       any(cue in gap for cue in ("哪些", "几家", "几个", "有哪些"))) for gap in gap_text)
        if not any(mark[1] for mark in marks):
            continue
        groups[rule.domain, rule.limit, rule.slots, marks].append((identifier, rule))
    result = {}
    for observations in groups.values():
        supports = [defaultdict(set) for _ in observations[0][1].gaps]
        for identifier, rule in observations:
            for gap, members in zip(rule.gaps, supports, strict=True):
                members[gap].add(identifier)
        alternatives = tuple(tuple(sorted(gap for gap, witness in members.items() if len(witness) >= ORDINARY_SUPPORT))
                             for members in supports)
        if all(alternatives) and any(len(choices) > 1 for choices in alternatives):
            originals = {rule.key() for _, rule in observations
                         if all(gap in choices for gap, choices in zip(rule.gaps, alternatives, strict=True))}
            if originals:
                key = pack_record(LINKS, min(originals), *(pack_record(LINKS, *choices) for choices in alternatives))
                result[key] = tuple((ordinal, gap, len(members[gap]))
                                    for ordinal, (choices, members) in enumerate(zip(alternatives, supports, strict=True))
                                    for gap in choices)
    return result


def fit_dialogue(path, *, linked=False):
    """从固定训练 ZIP 读取完整会话后执行对齐。"""
    return fit_dialogues(read_training(path), linked=linked)


def read_training(path):
    """载入固定训练 ZIP 中的相邻原始会话轮次。"""
    with ZipFile(path) as archive, archive.open("train.json") as stream:
        return json.load(stream)


def fit_dialogues(dialogues, *, linked=False):
    """条件词形与角色排列分开记账，保留每次观察的来源和顺序。"""
    domains, statistics = defaultdict(list), Counter()
    for form in course_forms(linked=linked):
        for first in form.prefix[:1] or range(48, 58):
            domains[form.domain, first].append(form)
    aligned, form_support = [], defaultdict(set)
    for identifier, dialogue in sorted(dialogues.items()):
        for turn, message in enumerate(dialogue["messages"]):
            if message["role"] != "usr":
                continue
            goal = targets(message["dialog_act"])
            if goal is None:
                continue
            statistics["eligible"] += 1
            domain, conditions = goal
            match = align(domains, message["content"], domain, conditions)
            if match is None:
                continue
            rule, spans = match
            aligned.append((identifier, turn, rule, spans))
            for _, _, key, condition in spans:
                form_support[key].add((identifier, condition.lower, condition.upper))
    learned_forms = {key for key, witnesses in form_support.items() if len({row[0] for row in witnesses}) >= ORDINARY_SUPPORT}
    adopted = defaultdict(set)
    for identifier, _, rule, spans in aligned:
        if all(key in learned_forms for _, _, key, _ in spans):
            adopted[rule].add(identifier)
    learned_rules = {key for key, witnesses in adopted.items() if len(witnesses) >= ORDINARY_SUPPORT}
    links = learn_links(aligned, learned_forms) if linked else {}
    statistics.update(aligned=len(aligned), forms=len(learned_forms), rules=len(learned_rules), links=len(links))
    return aligned, learned_forms, learned_rules, statistics, links


def catalog_rows(source):
    """读取有物理校验和原始行身份的三份目录。"""
    catalog = []
    for domain, filename, expected in AREAS.values():
        file = source / filename
        if digest(file) != expected:
            raise ValueError("CrossWOZ 结构事实与固定修订不符")
        records = json.loads(file.read_bytes(), parse_float=str)
        for line, (name, properties) in enumerate(records, 1):
            catalog.append((domain, units(name), line, expected, properties))
    return tuple(sorted(catalog))


def topology(catalog):
    """把结构化数值字段编成可独立回读来源行的属性命题。"""
    entities, facts = [], []
    identity_counts = Counter((domain, name) for domain, name, *_ in catalog)
    for entity, (domain, name, line, expected, properties) in enumerate(catalog, 1):
        if identity_counts[domain, name] != 1:
            continue
        entities.append(pack_record(ENTITY, (entity, domain), name))
        for slot in ALLOWED[domain]:
            value = numeric(properties[slot])
            if value is not None:
                facts.append(pack_record(FACT, (entity, FIELDS[slot][0], value, line), tuple(bytes.fromhex(expected))))
    return entities, facts


def write_graph(path, provenance, forms, rules, entities, facts, links, turns=(), *, directory=(), details=()):
    """写规范整数关系和课程输出成员，不复制来源正文或对话。"""
    present = {(INTRO,): "符合已知条件的有：", (SEPARATOR,): "、", (EMPTY,): "暂未找到已知符合条件的条目。",
               (DETAIL_INTRO,): "已知数值为：", **{(field, DETAIL): unit for field, unit, _ in FIELDS.values()}}
    if directory:
        from fit_crosswoz_details import DIRECTORY_FIELDS

        present.update({(DETAIL_INTRO, field): f"目录{slot}："
                        for slot, (field, _) in DIRECTORY_FIELDS.items()})
        present[DETAIL_PARTIAL,] = "（部分条目）"
    words = tuple(pack_record(PRESENTATION, address, units(text)) for address, text in present.items())
    records = dict(zip(REQUIRED_TABLES, (forms, rules, entities, facts, words), strict=True))
    records.update((name, keys) for name, keys in (
        ("links", links), ("turns", turns), ("directory", directory), ("detail_turn", details)) if keys)
    write_graph_records(path, provenance, records)


def write_graph_records(path, provenance, records):
    """按规范表次序写整数本体，再由现役读取器独立复核。"""
    tables = (*REQUIRED_TABLES, *(table for table in OPTIONAL_TABLES if table in records))
    rows = tuple(tuple(sorted(records[table])) for table in tables)
    key = selection_graph_identity(provenance, rows)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE owner(provenance BLOB NOT NULL, identity BLOB NOT NULL) STRICT")
        db.execute("INSERT INTO owner VALUES (?,?)", (encode_integer_tuple(provenance), encode_integer_tuple(key)))
        for table, values in zip(tables, rows, strict=True):
            db.execute(f"CREATE TABLE {table}(key BLOB PRIMARY KEY) STRICT, WITHOUT ROWID")
            db.executemany(f"INSERT INTO {table} VALUES (?)", ((encode_integer_tuple(item),) for item in values))
    graph = read_selection_graph(path)
    if graph.identity != key:
        raise ValueError("整数图训练和冷读身份不同")


def write_candidate_manifest(run, parent, source_id, relative, *, component="selection_graph"):
    """登记新图和来源清单，其它训练后组件从只读父模型复用。"""
    base = load_trained_graph_release(parent, require_k_drive=True, verify_payload_hashes=False)
    target = run / "candidate"
    source_name = base.manifest["entry"]["source_manifest"]
    merged = _canonical_json({"format": "LOCAL_DEVELOPMENT_MODEL_IDENTITY_V1",
                              "inherited": json.loads((parent / source_name).read_bytes()),
                              component.removesuffix("_graph"): source_id})
    (target / source_name).write_bytes(merged)
    files = []
    for row in base.manifest["files"]:
        name = row["path"]
        if name not in (source_name, relative):
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(parent / name, path)
            files.append(row)
    for name in (relative, source_name):
        file = target / name
        files.append({"path": name, "size_bytes": file.stat().st_size, "sha256": digest(file)})
    raw = _canonical_json(dict(base.manifest, release_id="conditional-dialogue",
                               files=sorted(files, key=lambda row: row["path"]),
                               entry={**base.manifest["entry"], component: relative}))
    identity = sha256(raw).hexdigest()
    (target / TRAINED_GRAPH_RELEASE_DIGEST).write_bytes(identity.encode("ascii") + b"\n")
    (target / TRAINED_GRAPH_RELEASE_MANIFEST).write_bytes(raw)
    load_trained_graph_release(target, require_k_drive=True, verify_payload_hashes=False)
    return identity


def _candidate(run, parent, source, aligned, learned_forms, learned_rules, stats, links, *,
               linked, turns=None, clauses=None, detail_training=None, fragments=None, compositions=None):
    """复用只读父组件，将新条件图和来源身份登记到候选清单。"""
    target = run / "candidate"
    relative = "model/selection.sqlite3"
    graph_path = target / relative
    source_id = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "tables": {filename: expected for _, filename, expected in AREAS.values()},
        "trainer_sha256": digest(Path(__file__)), "teacher_license": "CC0-1.0",
        "teacher_attribution": "zero_ai project authors",
        "connection_layout_version": 2 if linked else 1,
        "parent_manifest_sha256": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
    }
    layouts = {}
    if turns is not None:
        source_id.update(turn_layout_version=1, turn_trainer_sha256=digest(Path(__file__).with_name("fit_crosswoz_turns.py")))
        stats.update(turn_layouts=len(turns.layouts), turn_observations=len(turns.observations))
        layouts.update(turns.layouts)
    if clauses is not None:
        source_id.update(clause_layout_version=1,
                         clause_trainer_sha256=digest(Path(__file__).with_name("fit_crosswoz_clauses.py")))
        stats.update(clause_layouts=len(clauses.layouts), clause_observations=len(clauses.observations))
        layouts.update(clauses.layouts)
    fragment_layouts = {}
    if fragments is not None:
        expanded, projected = fragments
        source_id.update(fragment_layout_version=1,
                         fragment_trainer_sha256=digest(Path(__file__).with_name("fit_crosswoz_fragments.py")))
        stats.update(expanded_layouts=len(expanded), projected_layouts=len(projected.layouts),
                     fragment_observations=len(projected.observations))
        fragment_layouts = projected.layouts | expanded
    composition_layouts = compositions or {}
    if compositions is not None:
        source_id.update(composition_layout_version=1,
                         composition_trainer_sha256=digest(Path(__file__).with_name("fit_crosswoz_compositions.py")))
        stats["composition_layouts"] = len(compositions)
    teachers, teacher_rules = teacher(linked=linked)
    catalog = catalog_rows(source)
    entities, facts = topology(catalog)
    directory, details, detail_learning = (), (), None
    if detail_training is not None:
        from fit_crosswoz_details import directory_rows, learn_details, write_detail_evidence

        source_id.update(detail_layout_version=1,
                         detail_trainer_sha256=digest(Path(__file__).with_name("fit_crosswoz_details.py")))
        directory = directory_rows(catalog, entities)
        detail_learning = learn_details(detail_training, catalog)
        details = tuple(key for key, *_ in detail_learning.layouts)
        if not directory or not details:
            raise ValueError("训练分区缺少可采用的目录关系或续问布局")
        stats.update(detail_learning.stats)
        stats["directory_values"] = len(directory)
    target.mkdir()
    graph_path.parent.mkdir()
    provenance = tuple(sha256(_canonical_json(source_id)).digest())
    write_graph(graph_path, provenance, learned_forms | teachers, learned_rules | teacher_rules,
                entities, facts, links, layouts | fragment_layouts | composition_layouts,
                directory=directory, details=details)
    identity = write_candidate_manifest(run, parent, source_id, relative)
    with closing(sqlite3.connect(run / "learning.sqlite3")) as db, db:
        db.executescript("CREATE TABLE source(key TEXT PRIMARY KEY,value TEXT NOT NULL) STRICT;"
                         "CREATE TABLE stat(key TEXT PRIMARY KEY,value INTEGER NOT NULL) STRICT;"
                         "CREATE TABLE observation(dialogue TEXT,turn INTEGER,ordinal INTEGER,start INTEGER,end INTEGER,"
                         "form BLOB,rule BLOB,condition BLOB,adopted INTEGER,PRIMARY KEY(dialogue,turn,ordinal)) STRICT;")
        db.execute("CREATE TABLE link(rule BLOB,ordinal INTEGER,units BLOB,dialogs INTEGER,"
                   "PRIMARY KEY(rule,ordinal,units)) STRICT")
        db.executemany("INSERT INTO source VALUES(?,?)", ((key, json.dumps(value, ensure_ascii=False, sort_keys=True))
                                                         for key, value in sorted(source_id.items())))
        db.executemany("INSERT INTO stat VALUES (?,?)", sorted(stats.items()))
        db.executemany("INSERT INTO observation VALUES (?,?,?,?,?,?,?,?,?)", (
            (dialogue, turn, ordinal, start, end, encode_integer_tuple(form), encode_integer_tuple(rule),
             encode_integer_tuple(condition.key()), int(form in learned_forms and rule in learned_rules))
            for dialogue, turn, rule, spans in aligned for ordinal, (start, end, form, condition) in enumerate(spans)))
        db.executemany("INSERT INTO link VALUES(?,?,?,?)", (
            (encode_integer_tuple(key), ordinal, encode_integer_tuple(gap), dialogs)
            for key, witnesses in sorted(links.items()) for ordinal, gap, dialogs in witnesses))
        if turns is not None:
            _write_turn_evidence(db, turns.observations, layouts)
        if fragments is not None:
            _write_turn_evidence(db, fragments[1].observations, fragment_layouts, prefix="fragment")
        if compositions is not None:
            _write_layout_evidence(db, compositions, "composition")
        if clauses is not None:
            db.execute("CREATE TABLE clause_observation(dialogue TEXT,turn INTEGER,domain INTEGER,output_limit INTEGER,"
                       "leading_members INTEGER,trailing_members INTEGER,PRIMARY KEY(dialogue,turn)) STRICT")
            db.executemany("INSERT INTO clause_observation VALUES(?,?,?,?,?,?)", clauses.observations)
        if detail_learning is not None:
            write_detail_evidence(db, detail_learning)
    print(dict(stats), len(entities), len(facts), identity, flush=True)


def _write_turn_evidence(db, observations, layouts, *, prefix="turn"):
    """为训练阶段保存原观察跨度、布局和逐位置的独立会话支持。"""
    from pure_integer_ai.experiments.trained_selection_turns import MEMBER, TURN

    db.execute(f"CREATE TABLE {prefix}_observation(dialogue TEXT,turn INTEGER,domain INTEGER,output_limit INTEGER,"
               "parts BLOB NOT NULL,PRIMARY KEY(dialogue,turn)) STRICT")
    db.executemany(f"INSERT INTO {prefix}_observation VALUES(?,?,?,?,?)", (
        (dialogue, turn, domain, limit, encode_integer_tuple(pack_record(
            TURN, *(pack_record(MEMBER, (role, position, start, end), word)
                    for role, position, start, end, word in parts))))
        for dialogue, turn, domain, limit, parts in observations))
    _write_layout_evidence(db, layouts, prefix)


def _write_layout_evidence(db, layouts, prefix):
    """记录整数布局的支持下限和逐位置的词形见证数。"""
    db.execute(f"CREATE TABLE {prefix}_layout(key BLOB PRIMARY KEY,dialogs INTEGER NOT NULL) STRICT")
    db.execute(f"CREATE TABLE {prefix}_member(layout BLOB,ordinal INTEGER,units BLOB,dialogs INTEGER,"
               "PRIMARY KEY(layout,ordinal,units)) STRICT")
    db.executemany(f"INSERT INTO {prefix}_layout VALUES(?,?)", (
        (encode_integer_tuple(key), count) for key, (count, _) in sorted(layouts.items())))
    db.executemany(f"INSERT INTO {prefix}_member VALUES(?,?,?,?)", (
        (encode_integer_tuple(key), ordinal, encode_integer_tuple(word), count)
        for key, (_, witnesses) in sorted(layouts.items()) for ordinal, word, count in witnesses))


def main():
    """只从校验过的物理快照学习，所有输出位于新 K 盘运行目录。"""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--linked", action="store_true")
    parser.add_argument("--turns", action="store_true")
    parser.add_argument("--clauses", action="store_true")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--fragments", action="store_true",
                        help="保留目录续问，增加同域局部角色排列")
    parser.add_argument("--compositions", action="store_true",
                        help="增加由骨架原位片段重组的筛选排列")
    args = parser.parse_args()
    run, parent, source = (value.resolve(strict=True) for value in (args.run, args.parent, args.source))
    if any(path.drive.upper() != "K:" for path in (run, parent, source)) or run == source or parent == run:
        raise ValueError("训练输出、父模型和源快照须指定 K 盘独立目录")
    if (run / "candidate").exists() or (run / "learning.sqlite3").exists():
        raise FileExistsError("运行已存在")
    train = source / "train.json.zip"
    if digest(train) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("CrossWOZ 训练分区或许可核验失败")
    include_fragments = args.fragments or args.compositions
    include_details = args.details or include_fragments
    include_clauses = args.clauses or include_details
    linked = args.linked or args.turns or include_clauses
    dialogues = read_training(train)
    fitted = fit_dialogues(dialogues, linked=linked)
    turns = clauses = fragments = compositions = None
    if args.turns or include_clauses:
        from fit_crosswoz_turns import learn_turns

        turns = learn_turns(fitted[0], fitted[1], AREAS, ORDINARY_SUPPORT)
        if not turns.layouts:
            raise ValueError("训练分区缺少可采用的整轮结构")
    if include_clauses:
        from fit_crosswoz_clauses import learn_clauses

        clauses = learn_clauses(turns.observations, ORDINARY_SUPPORT)
        if not clauses.layouts:
            raise ValueError("训练分区缺少可复用的外围分句")
    if include_fragments:
        from fit_crosswoz_fragments import fit_fragments

        fragments = fit_fragments(fitted[0], fitted[1], AREAS, ORDINARY_SUPPORT)
        if not fragments[1].layouts:
            raise ValueError("训练分区缺少可复用的局部排列")
    if args.compositions:
        from fit_crosswoz_compositions import learn_compositions

        compositions = learn_compositions(fragments[1].observations, ORDINARY_SUPPORT)
        if not compositions:
            raise ValueError("训练分区缺少可重组的完整排列")
    _candidate(run, parent, source, *fitted, linked=linked, turns=turns, clauses=clauses,
               detail_training=dialogues if include_details else None,
               fragments=fragments, compositions=compositions)


if __name__ == "__main__":
    main()
