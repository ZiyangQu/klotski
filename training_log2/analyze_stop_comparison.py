"""同一组棋盘、同一组扰动下，复核已保存模型的移动动作与 STOP。

在 klotski 目录运行
python -B training_log2/analyze_stop_comparison.py 目录1 目录2 --output training_log2/对照.json
可传入日志目录或其中的检查点文件。省略 --output 只打印 JSON。
"""

import argparse
import json
import sys
from pathlib import Path

import torch

LOG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(LOG_ROOT.parent))
import klotski_code as code
import training


# 三组相互独立，所有检查点重用同一组干净输入与同一批噪声样本。
NOISE_SEEDS = {"train": 45, "validation": 43, "test": 44}
NOISE_TRIALS = 20
SOLVE_LIMIT = 31  # 到达目标允许的基本步数。


def load_run(value):
    path = Path(value)
    if not path.exists():
        path = LOG_ROOT / path
    checkpoint_path = path / "best_model.pt" if path.is_dir() else path
    folder = checkpoint_path.parent
    config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
    split = torch.load(folder / "data_split.pt", map_location="cpu", weights_only=True)
    boards = {
        name: [tuple(row) for row in split[name + "_boards"].tolist()]
        for name in NOISE_SEEDS
    }
    _, model, checkpoint = code.load_predictor(checkpoint_path, quantized=True)
    info = {
        "run": folder.name,
        "checkpoint": checkpoint_path.name,
        "epoch": checkpoint.get("evaluation", {}).get("best_epoch", checkpoint.get("epoch")),
        "learning_rate": config["learning_rate"],
        "init_std": config["weight_init_logit_std"],
        "move_weight": config["move_channel_weight"],
    }
    return info, model, boards, tuple(checkpoint["input_levels_V"]), config["noise_std_v"]


def make_inputs(boards, distances, levels, std_v, seed):
    # 每行对应相同棋盘的 8 路电压，单位 V。标签由最短路径监督表独立生成。
    clean = torch.tensor([code.encode_board(b, input_levels_v=levels) for b in boards],
                         dtype=torch.float32)
    targets = torch.tensor([code.label_for(b, distances)[0] for b in boards],
                           dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noisy = []
    peak = 0.0
    for _ in range(NOISE_TRIALS):
        inputs, noise = training.add_training_noise(clean, std_v, torch, generator=generator)
        peak = max(peak, float(noise.abs().max()))
        noisy.append(inputs)
    if peak > 0.01:
        raise RuntimeError(f"噪声超过 ±0.01 V，峰值 {peak} V")
    return targets, [clean], noisy, peak


def evaluate(model, boards, targets, inputs):
    # 将不同重复的输出沿棋盘维度拼接，保留 8 路顺序。
    values = torch.cat([model(x, quantized=True) for x in inputs])
    truth = targets.repeat(len(inputs), 1)
    levels = values.new_tensor(code.OUTPUT_LEVELS_V)
    labels = (truth.unsqueeze(-1) - levels).abs().argmin(-1)
    error, predicted = (values.unsqueeze(-1) - levels).abs().min(-1)
    accepted = error <= code.OUTPUT_TOLERANCE_V + code.EPSILON
    hits = accepted & (predicted == labels)

    # 仅按目标剔除 STOP。移动动作被拒判、误判 STOP 或误判成其他移动均记错。
    moving = labels != code.STOP_CODE
    predicted_stop = accepted & (predicted == code.STOP_CODE)
    move_hits = moving & hits
    move_count = int(moving.sum())
    stop_count = int((~moving).sum())
    move_correct = int(move_hits.sum())
    stop_correct = int((~moving & hits).sum())
    move_to_stop = int((moving & predicted_stop).sum())
    move_rejected = int((moving & ~accepted).sum())
    move_wrong_code = int((moving & accepted & ~predicted_stop & ~hits).sum())
    if move_correct + move_to_stop + move_rejected + move_wrong_code != move_count:
        raise RuntimeError("移动动作分类计数不一致")

    # 使用原控制器模拟解盘。后续未用路与监督标签不符时依然可能成功。
    solved = 0
    for board, volts in zip(boards * len(inputs), values.tolist()):
        result = code.run_controller(board, lambda _x: volts)
        solved += int(result["success"] and result["primitive_steps"] <= SOLVE_LIMIT)

    return {
        "move_correct": move_correct,
        "move_total": move_count,
        "move_accuracy": move_correct / move_count if move_count else None,
        "move_to_stop": move_to_stop,
        "move_rejected": move_rejected,
        "move_wrong_code": move_wrong_code,
        "stop_correct": stop_correct,
        "stop_total": stop_count,
        "stop_accuracy": stop_correct / stop_count if stop_count else None,
        "stop_rejected": int((~moving & ~accepted).sum()),
        "move_correct_by_channel": move_hits.sum(0).tolist(),
        "move_total_by_channel": moving.sum(0).tolist(),
        "board_trials": len(values),
        "first_two_correct": int(hits[:, :2].all(-1).sum()),
        "full_8_correct": int(hits.all(-1).sum()),
        "plan_solved": solved,
        "mse_V2": float((values - truth).square().double().mean()),
    }


@torch.inference_mode()
def compare(paths):
    report = {
        "device": "cpu", "quantized": True, "noise_trials": NOISE_TRIALS,
        "noise_seeds": NOISE_SEEDS, "max_steps": SOLVE_LIMIT, "runs": [],
    }
    for path in paths:
        info, model, boards, levels, std_v = load_run(path)
        if not report["runs"]:
            reference = (boards, levels, std_v)
            distances = code.build_distances()
            groups = {
                name: make_inputs(boards[name], distances, levels, std_v, seed)
                for name, seed in NOISE_SEEDS.items() if boards[name]
            }
            report["noise_std_V"] = std_v
            report["max_abs_noise_V"] = {name: group[3] for name, group in groups.items()}
        elif (boards, levels, std_v) != reference:
            raise ValueError(f"{path} 的棋盘划分、顺序、输入电平或噪声标准差与首个实验不同")
        for name, (targets, clean, noisy, _) in groups.items():
            info[name] = {
                "clean": evaluate(model, boards[name], targets, clean),
                "noisy": evaluate(model, boards[name], targets, noisy),
            }
        report["runs"].append(info)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="实验目录或检查点路径")
    parser.add_argument("--output", type=Path, help="可选的 JSON 报告路径")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = compare(args.paths)
    if args.output:
        if args.output.suffix.lower() != ".json":
            parser.error("--output 应为 .json 文件")
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
