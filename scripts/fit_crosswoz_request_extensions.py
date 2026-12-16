"""以已核验问答学习筛选条件位置及后置分句。"""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from fit_crosswoz_request_paths import SELECTION_PATH, fit, observe, write_learning
from fit_crosswoz_selection import (
    AREAS, LICENSE_SHA, NOTICE, ORDINARY_SUPPORT, REVISION, SOURCE_URL, TRAIN_SHA,
    catalog_rows, digest, read_training, write_candidate_manifest, write_graph_records,
)
from pure_integer_ai.cognition.understanding.query_open_roles import unpack_record
from pure_integer_ai.experiments.trained_graph_release import TRAINED_GRAPH_RELEASE_MANIFEST, _canonical_json
from pure_integer_ai.experiments.trained_selection_graph import read_selection_graph, selection_graph_records
from pure_integer_ai.experiments.trained_selection_paths import (
    CONDITION_BOUNDARY, CONDITION_ROLE, PATH_FRAME, PATH_ROLES, PATH_STEP, path_step_key,
)
from pure_integer_ai.experiments.trained_selection_turns import ANCHOR_NAME


def fit_extended(observations, *, continuations=True, minimum_support=ORDINARY_SUPPORT):
    """两侧条件位置分别需要字段多样性以及跨会话和对象的重复证据。"""
    observations = tuple(row for row in observations if continuations
                         or all(role != CONDITION_BOUNDARY for role, *_ in row.parts))
    frames, steps = fit(observations, minimum_support=minimum_support)
    groups = {unpack_record(key, PATH_FRAME)[0] for key in frames}
    links = defaultdict(set)
    for row in observations:
        if row.group not in groups:
            continue
        roles = (0, *(role for role, *_ in row.parts), 0)
        for index, (role, _, _, word) in enumerate(row.parts):
            left, _, right = roles[index:index + 3]
            lefts = (left, CONDITION_ROLE) if left and left not in PATH_ROLES else (left,)
            rights = (right, CONDITION_ROLE) if right and right not in PATH_ROLES else (right,)
            for previous in lefts:
                for following in rights:
                    if CONDITION_ROLE not in (previous, following):
                        continue
                    key = path_step_key(row.group, (previous, role, following), () if role == ANCHOR_NAME else word)
                    links[key].add((row.family, row.subject, left, right))
    steps = {key: value for key, value in steps.items() if unpack_record(key, PATH_STEP)[0] in groups}
    for key, witnesses in sorted(links.items()):
        _, (left, _, right), _ = unpack_record(key, PATH_STEP)
        counts = len({family for family, *_ in witnesses}), len({node for _, node, *_ in witnesses})
        if (min(counts) >= minimum_support
                and (left != CONDITION_ROLE or len({tag for _, _, tag, _ in witnesses}) >= 2)
                and (right != CONDITION_ROLE or len({tag for *_, tag in witnesses}) >= 2)):
            steps[key] = counts
    return frames, steps


def train(run, parent, source, *, minimum_support=ORDINARY_SUPPORT):
    """在继承完整父图的独立 K 盘目录中只写新增请求关系及包外账本。"""
    if type(minimum_support) is not int or minimum_support < 1:
        raise ValueError("请求路径支持门槛必须是正整数")
    run, parent, source = (path.resolve(strict=True) for path in (run, parent, source))
    if (any(path.drive.upper() != "K:" for path in (run, parent, source))
            or any(run == path or run in path.parents or path in run.parents for path in (parent, source))):
        raise ValueError("分句训练需要独立的 K 盘运行目录")
    target, ledger = run / "candidate", run / "learning.sqlite3"
    if target.exists() or ledger.exists():
        raise FileExistsError("分句训练输出已存在")
    training = source / "train.json.zip"
    if digest(training) != TRAIN_SHA or digest(source / "LICENSE") != LICENSE_SHA:
        raise ValueError("分句训练来源身份不符")
    parent_graph = parent / SELECTION_PATH
    graph = read_selection_graph(parent_graph)
    _, identity, records = selection_graph_records(parent_graph)
    if graph.request_paths is None or graph.request_extensions is not None:
        raise ValueError("分句训练需要已封存的基本局部请求图")
    data = read_training(training)
    catalog = catalog_rows(source)
    base, stats = observe(data, graph, records, catalog)
    continued, _ = observe(data, graph, records, catalog, continuations=True)
    added = tuple(row for row in continued if any(role == CONDITION_BOUNDARY for role, *_ in row.parts))
    observations = {(row.family, row.turn, row.group): row for row in (*base, *added)}
    observations = tuple(observations[key] for key in sorted(observations))
    frames, steps = fit_extended(observations, minimum_support=minimum_support)
    if not frames or not steps:
        raise ValueError("分句与条件位置缺少训练支持")
    records["request_extension_frame"] = tuple(sorted(frames))
    records["request_extension_step"] = tuple(sorted(steps))
    info = {
        "url": SOURCE_URL, "revision": REVISION, "license": "Apache-2.0", "attribution": NOTICE,
        "license_sha256": LICENSE_SHA, "train_sha256": TRAIN_SHA,
        "tables": {name: expected for _, name, expected in AREAS.values()},
        "parent_graph": bytes(identity).hex(), "parent_manifest": digest(parent / TRAINED_GRAPH_RELEASE_MANIFEST),
        "request_extension_version": 1, "minimum_support": minimum_support,
        "teacher_license": "CC0-1.0", "teacher_attribution": "zero_ai project authors",
        "trainer": {name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_crosswoz_request_paths.py", "fit_crosswoz_selection.py",
            "fit_crosswoz_nearby.py", "fit_crosswoz_mixed.py", "fit_crosswoz_bridges.py",
            "fit_crosswoz_set_links.py", "fit_crosswoz_delivered_lists.py")},
    }
    output = target / SELECTION_PATH
    output.parent.mkdir(parents=True)
    write_graph_records(output, tuple(sha256(_canonical_json(info)).digest()), records)
    stats[4, "condition_continuation"] = len(added)
    write_learning(ledger, info, stats, observations, frames, steps)
    print("observations", len(observations), "continuations", len(added), "frames", len(frames),
          "steps", len(steps), "field_positions",
          sum(CONDITION_ROLE in unpack_record(key, PATH_STEP)[1] for key in steps), flush=True)
    print(write_candidate_manifest(run, parent, info, SELECTION_PATH), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "parent", "source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--minimum-support", type=int, default=ORDINARY_SUPPORT)
    args = parser.parse_args()
    train(args.run, args.parent, args.source, minimum_support=args.minimum_support)
