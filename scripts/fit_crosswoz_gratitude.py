"""以原问和应答学习现役感谢行为的有序上下文成分。"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from fit_crosswoz_selection import (
    LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA,
    digest, read_training, units, write_candidate_manifest,
)
from pure_integer_ai.cognition.understanding.query_open_roles import pack_record
from pure_integer_ai.experiments.input_dialogue_act_graph import (
    GRAPH_KIND, TrainedInputDialogueActFrame, TrainedInputDialogueActLexeme,
    materialize_input_dialogue_act_graph, read_input_dialogue_act_graph,
)
from pure_integer_ai.experiments.trained_graph_release import _canonical_json, load_trained_graph_release
from pure_integer_ai.experiments.trained_property_question_graph import read_property_question_graph
from pure_integer_ai.experiments.unknown_response_course import RESPONSE_FEATURE_GRATITUDE
from pure_integer_ai.storage.integer_codec import encode_integer_tuple


GRATITUDE_LABEL = [["General", "thank", "none", "none"]]
WELCOME_LABEL = [["General", "welcome", "none", "none"]]
SPLIT = "selection-composition-v1/"
TERMINATORS = frozenset(units("。！!"))
PARTICLES = tuple(map(units, ("了", "啊", "呀", "了啊", "了呀")))


def withheld(family):
    """在已有按会话划分的开发留出上保持同一分母。"""
    return sha256((SPLIT + family).encode("utf-8")).digest()[0] < 52


def align(graph, values, openings):
    """用已获证的完整行为作锚点，分别消费承接分句、语气和句尾。"""
    if not 1 <= len(values) <= 256 or graph.match(values) is not None:
        return None
    ending = values[-1:] if values[-1] in TERMINATORS else ()
    matches = set()
    for opening in ((), *openings.get(values[0], ())):
        start, end = len(opening), len(values) - len(ending)
        if values[:start] != opening or start >= end:
            continue
        for particle in ((), *PARTICLES):
            stop = end - len(particle)
            if stop <= start or values[stop:end] != particle:
                continue
            act = graph.match(values[start:stop])
            if act is not None and act.response_feature_mask == RESPONSE_FEATURE_GRATITUDE:
                matches.add((act.frame_keys[0], (opening, particle, ending)))
    return next(iter(matches)) if len(matches) == 1 else None


def observations(graph, grammar, dialogues):
    """独立来源轮次须同时标作感谢与回应，且每段原话都可对齐。"""
    openings = defaultdict(list)
    for clause in grammar.neutral_clauses:
        for boundary in grammar.clause_boundaries:
            openings[clause[0]].append((*clause, *boundary))
    for family, dialogue in sorted(dialogues.items()):
        if withheld(family):
            continue
        messages = dialogue["messages"]
        for turn, (request, reply) in enumerate(zip(messages, messages[1:])):
            if (request["role"] != "usr" or request["dialog_act"] != GRATITUDE_LABEL
                    or reply["role"] != "sys" or reply["dialog_act"] != WELCOME_LABEL):
                continue
            read = align(graph, units(request["content"]), openings)
            if read is not None:
                yield (family, turn, *read)


def fit(graph, rows):
    """用独立会话支持分开采用位置布局与每个位置的词形。"""
    by_key = {frame.stable_key(): frame for frame in graph.frames}
    groups = defaultdict(set)
    members = defaultdict(set)
    for family, _, frame, parts in rows:
        present = tuple(map(bool, parts))
        group = frame, present
        groups[group].add(family)
        for index, word in enumerate(parts):
            if word:
                members[group, index, word].add(family)
    by_position = defaultdict(list)
    for (group, index, word), families in sorted(members.items()):
        if len(families) >= ORDINARY_SUPPORT:
            by_position[group, index].append(word)
    lexemes, frames = set(graph.lexemes), set(graph.frames)
    for group, families in sorted(groups.items()):
        frame_key, present = group
        if len(families) < ORDINARY_SUPPORT or any(
                enabled and not by_position[group, index] for index, enabled in enumerate(present)):
            continue
        seed = by_key[frame_key]
        slots = [(), (), ()]
        for index, enabled in enumerate(present):
            if enabled:
                key = pack_record(GRAPH_KIND, frame_key, tuple(map(int, present)), (index,))
                slots[index] = (key,)
                lexemes.update(TrainedInputDialogueActLexeme(key, word) for word in by_position[group, index])
        frames.add(TrainedInputDialogueActFrame(seed.act_key, seed.response_feature_mask,
                                               (*slots[0], *seed.symbol_sequence, *slots[1], *slots[2])))
    return (tuple(sorted(lexemes, key=lambda row: row.stable_key())),
            tuple(sorted(frames, key=lambda row: row.stable_key())))


def train(run, parent, source):
    """只物化行为图增量，独立保存训练观察和来源身份。"""
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if (any(path.drive.upper() != "K:" for path in (run, parent, source))
            or any(run.is_relative_to(path) or path.is_relative_to(run) for path in (parent, source))):
        raise ValueError("训练需要独立 K 盘运行根")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("CrossWOZ 训练分区或许可身份不符")
    model = load_trained_graph_release(parent, require_k_drive=True, verify_payload_hashes=False)
    entry = model.manifest["entry"]
    component = "input_dialogue_act_graph"
    relative = entry[component]
    graph = read_input_dialogue_act_graph(parent / relative)
    context = read_property_question_graph(parent / entry["property_question_graph"])
    if context.topic_grammar is None:
        raise ValueError("父模型缺已验证的承接分句语法")
    rows = tuple(observations(graph, context.topic_grammar, read_training(training)))
    lexemes, frames = fit(graph, rows)
    if len(frames) == len(graph.frames):
        raise ValueError("训练区缺独立的感谢构造支持")

    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("训练运行已存在")
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "train_sha256": TRAIN_SHA, "license_sha256": LICENSE_SHA,
        "trainer_sha256": digest(Path(__file__)), "parent_act_sha256": digest(parent / relative),
        "parent_property_sha256": digest(parent / entry["property_question_graph"]),
        "split": SPLIT, "holdout_prefix_less_than": 52, "minimum_support": ORDINARY_SUPPORT,
    }
    with ledger.open("xb"):
        pass
    with closing(sqlite3.connect(ledger)) as db, db:
        db.executescript(
            "CREATE TABLE source(name TEXT PRIMARY KEY,value BLOB NOT NULL) STRICT;"
            "CREATE TABLE observation(family TEXT,turn INTEGER,frame BLOB,opening BLOB,particle BLOB,ending BLOB,"
            "PRIMARY KEY(family,turn)) STRICT;")
        db.executemany("INSERT INTO source VALUES(?,?)",
                       ((key, _canonical_json(value)) for key, value in sorted(info.items())))
        db.executemany("INSERT INTO observation VALUES(?,?,?,?,?,?)", (
            (family, turn, encode_integer_tuple(frame), *(encode_integer_tuple(word) for word in parts))
            for family, turn, frame, parts in rows))
    output = target / relative
    output.parent.mkdir(parents=True)
    materialize_input_dialogue_act_graph(
        lexemes, frames, output,
        source_identity=(*graph.source_identity, *bytes.fromhex(TRAIN_SHA)),
        license_identity=(*graph.license_identity, *bytes.fromhex(LICENSE_SHA)),
        course_sha256=tuple(bytes.fromhex(digest(ledger))),
    )
    restored = read_input_dialogue_act_graph(output)
    assert restored.frames == frames and restored.lexemes == lexemes
    print("observations", len(rows), "new_frames", len(frames) - len(graph.frames),
          "new_lexemes", len(lexemes) - len(graph.lexemes), flush=True)
    print(write_candidate_manifest(run, parent, info, relative, component=component), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "parent", "source"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    train(args.run, args.parent, args.source)
