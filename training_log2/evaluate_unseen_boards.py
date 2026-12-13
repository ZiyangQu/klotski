"""用保存的模型在抽样之外的全部非目标可解棋盘上做干净输入、8 位 CPU 评估。

在 klotski 目录运行
python -B training_log2/evaluate_unseen_boards.py 实验目录1 实验目录2 --output training_log2/全域复查.json
省略 --output 时向标准输出写完整 JSON。该程序不更新模型，也不按这些结果选择模型。
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import torch

LOG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(LOG_ROOT.parent))
import klotski_code as code


# 与小样本训练的难度划分相同，数字表示最短基本步数。
BANDS = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20), (21, 24), (25, 28), (29, 31)]
SPLITS = ("train", "validation", "test")
SOLVE_LIMIT = 31
BATCH_SIZE = 4096
RATES = {
    "move_accuracy": ("move_correct", "move_count"),
    "stop_accuracy": ("stop_correct", "stop_count"),
    "channel_accuracy": ("channel_correct", "channel_count"),
    "full_8_accuracy": ("full_8_correct", "board_count"),
    "plan_solve_rate": ("plan_solved", "board_count"),
}


def load_run(path, distances):
    """从实验目录读取棋盘身份，并确认分组未重复、未含目标盘。"""
    path = path if path.is_dir() else LOG_ROOT / path
    split = torch.load(path / "data_split.pt", map_location="cpu", weights_only=True)
    groups = {key: [tuple(b) for b in split[key + "_boards"].tolist()] for key in SPLITS}
    all_boards = [b for group in groups.values() for b in group]
    if len(set(all_boards)) != len(all_boards) or any(distances.get(b, 0) <= 0 for b in all_boards):
        raise ValueError(f"{path} 的划分中存在重复、不可解或目标棋盘")
    _, model, checkpoint = code.load_predictor(path / "best_model.pt", quantized=True)
    config = json.loads((path / "config.json").read_text(encoding="utf-8-sig"))
    info = {
        "run": path.name,
        "epoch": checkpoint["evaluation"]["best_epoch"],
        "learning_rate": config["learning_rate"],
        "init_std": config["weight_init_logit_std"],
        "split_counts": {name: len(boards) for name, boards in groups.items()},
        "by_band": {},
    }
    return model.eval(), tuple(checkpoint["input_levels_V"]), groups, info


def count_batch(model, boards, inputs_v, labels, levels_v):
    """移动分母按监督标签定义。误报 STOP、拒判、其他错码均计作移动失败。"""
    outputs_v = model(inputs_v, quantized=True)
    error_v, predicted = (outputs_v.unsqueeze(-1) - levels_v).abs().min(dim=-1)
    accepted = error_v <= code.OUTPUT_TOLERANCE_V + code.EPSILON
    hits = accepted & (predicted == labels)
    moving = labels != code.STOP_CODE
    # 调用原控制器，保留按顺序执行、拒判、提前 STOP 和重复局面等实际规则。
    solved = 0
    for board, voltages in zip(boards, outputs_v.tolist()):
        result = code.run_controller(board, lambda _inputs: voltages)
        solved += int(result["success"] and result["primitive_steps"] <= SOLVE_LIMIT)
    return Counter({
        "board_count": len(boards),
        "move_count": int(moving.sum()),
        "move_correct": int((hits & moving).sum()),
        "move_as_stop": int((moving & accepted & (predicted == code.STOP_CODE)).sum()),
        "move_rejected": int((moving & ~accepted).sum()),
        "move_wrong_code": int((moving & accepted & ~hits & (predicted != code.STOP_CODE)).sum()),
        "stop_count": int((~moving).sum()),
        "stop_correct": int((hits & ~moving).sum()),
        "channel_count": hits.numel(),
        "channel_correct": int(hits.sum()),
        "full_8_correct": int(hits.all(1).sum()),
        "plan_solved": solved,
    })


def with_rates(counts):
    """保留原始分子和分母，分母为 0 时正确率记为 null。"""
    if counts["channel_count"] != counts["board_count"] * code.OUTPUT_PORTS:
        raise ValueError("通道数量与棋盘数不符")
    if counts["move_count"] + counts["stop_count"] != counts["channel_count"]:
        raise ValueError("移动与 STOP 目标数不符")
    if counts["move_correct"] + counts["stop_correct"] != counts["channel_correct"]:
        raise ValueError("移动与 STOP 正确数不符")
    if sum(counts[k] for k in ("move_correct", "move_as_stop", "move_rejected",
                               "move_wrong_code")) != counts["move_count"]:
        raise ValueError("移动结果分类数量不符")
    rates = {key: counts[num] / counts[den] if counts[den] else None
             for key, (num, den) in RATES.items()}
    return {**counts, **rates}


def macro_average(bands):
    """每个难度段等权。29～31 步没有 STOP 标签，其 STOP 率不参与该项平均。"""
    averages = {}
    for key in RATES:
        values = [row[key] for row in bands.values() if row[key] is not None]
        averages[key] = sum(values) / len(values) if values else None
        averages[key + "_bands"] = len(values)
    return averages


@torch.inference_mode()
def evaluate(paths):
    started = time.perf_counter()
    distances = code.build_distances()
    levels_v = torch.tensor(code.OUTPUT_LEVELS_V, dtype=torch.float32)
    runs = [load_run(path, distances) for path in paths]
    # 这些实验使用相同的编码和数据划分。若目标集合不同，应分次评估，避免误比。
    _, input_levels, split, _ = runs[0]
    if any(levels != input_levels or groups != split for _, levels, groups, _ in runs):
        raise ValueError("实验的输入编码或棋盘划分不同，请分别评估")
    excluded = {board for group in split.values() for board in group} | {code.GOAL}
    totals = [Counter() for _ in runs]
    split_bands = {}
    for low, high in BANDS:
        key = f"{low}-{high}"
        boards = [b for b, distance in distances.items() if low <= distance <= high and b not in excluded]
        split_bands[key] = {name: sum(low <= distances[b] <= high for b in group)
                            for name, group in split.items()}
        counts = [Counter() for _ in runs]
        for start in range(0, len(boards), BATCH_SIZE):
            batch = boards[start:start + BATCH_SIZE]
            inputs = torch.tensor([code.encode_board(b, input_levels_v=input_levels) for b in batch],
                                  dtype=torch.float32)
            targets = torch.tensor([code.label_for(b, distances)[0] for b in batch], dtype=torch.float32)
            labels = (targets.unsqueeze(-1) - levels_v).abs().argmin(dim=-1)
            for i, (model, _, _, _) in enumerate(runs):
                counts[i].update(count_batch(model, batch, inputs, labels, levels_v))
        for i, (_, _, _, info) in enumerate(runs):
            totals[i].update(counts[i])
            info["by_band"][key] = with_rates(counts[i])
        print(f"{key} 步共 {len(boards)} 盘，耗时累计 {time.perf_counter()-started:.1f} 秒",
              file=sys.stderr, flush=True)
    for i, (_, _, _, info) in enumerate(runs):
        if totals[i]["board_count"] != len(distances) - len(excluded):
            raise ValueError("评估棋盘数与排除后可解棋盘数不一致")
        info["overall"] = with_rates(totals[i])
        info["macro_by_band"] = macro_average(info["by_band"])
    return {
        "device": "cpu", "quantized": True, "noise_std_V": 0.0,
        "max_solve_steps": SOLVE_LIMIT,
        "all_solvable_count": len(distances),
        "excluded_count_including_goal": len(excluded),
        "excluded_split_by_band": split_bands,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "runs": [info for _, _, _, info in runs],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="一个或多个本地实验目录")
    parser.add_argument("--output", type=Path, help="新 JSON 报告文件，禁止覆盖已有文件")
    args = parser.parse_args()
    if args.output and (args.output.suffix.lower() != ".json" or args.output.exists()):
        parser.error("--output 须为尚不存在的 .json 文件")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = evaluate(args.paths)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        for run in report["runs"]:
            print(json.dumps({k: v for k, v in run.items() if k != "by_band"}, ensure_ascii=False))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
