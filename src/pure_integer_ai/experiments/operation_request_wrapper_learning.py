"""从无端点的typed教师指令统一学习已授权请求的首尾语言组合。"""
from pure_integer_ai.cognition.understanding.operation_request_composition import (
    compose_operation_request, make_request_wrapper_instruction,
)


def compile_train_operation_request_wrapper_record(record, parents):
    """只学teacher/train/CC0首尾成员；每个父reader及事实权限逐项继承。"""
    if (type(record) is not dict
            or set(record) != {"owner", "split", "license_id", "prefix_values", "suffix_values"}
            or (record["owner"], record["split"], record["license_id"])
            != ("teacher", "train", "CC0-1.0")
            or any(type(record[name]) is not list for name in ("prefix_values", "suffix_values"))):
        raise ValueError("request wrapper requires a licensed teacher train instruction")
    if (type(parents) is not tuple or not parents or len(set(parents)) != len(parents)
            or any(parent.composition_key for parent in parents)):
        raise ValueError("request wrapper requires unique original parent frames")
    result = []
    for parent in sorted(parents, key=lambda frame: frame.stable_key()):
        instruction = make_request_wrapper_instruction(tuple(record["prefix_values"]),
            tuple(record["suffix_values"]), owner=parent.source.owner, versions=parent.source.versions)
        result.append(compose_operation_request(parent, instruction))
    return tuple(result)
