"""独立分析已保存模型的逐路正确率、目标电压区间和隐藏层动态范围。

在 klotski 目录运行，例如：
python -B training_log2/analyze_run_channels.py training_log2/某次运行目录
支持一次传入多个日志目录；不训练模型，不更改模型权重。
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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run_path(value):
    path = Path(value)
    path = path.resolve() if path.is_dir() else (LOG_ROOT / path).resolve()
    # 诊断报告只允许写入本实验日志根目录下的现有运行目录。
    if LOG_ROOT not in path.parents:
        raise ValueError(f"运行目录必须位于 {LOG_ROOT} 下：{path}")
    return path


def analyze_run(path, distances, noise_trials, noise_seed):
    config = read_json(path / "config.json")
    summary = read_json(path / "summary.json")
    _, model, checkpoint = code.load_predictor(path / "best_model.pt")
    split = torch.load(path / "data_split.pt", map_location="cpu", weights_only=True)
    boards = [tuple(board) for board in split["train_boards"].tolist()]
    inputs_v = torch.tensor([
        code.encode_board(board, input_levels_v=checkpoint["input_levels_V"])
        for board in boards
    ], dtype=torch.float32)
    targets_v = torch.tensor([code.label_for(board, distances)[0] for board in boards], dtype=torch.float32)
    levels_v = torch.tensor(code.OUTPUT_LEVELS_V, dtype=torch.float32)
    target_codes = (targets_v.unsqueeze(-1) - levels_v).abs().argmin(-1)
    band_masks = (targets_v < .2, (targets_v >= .2) & (targets_v < .5), targets_v >= .5)
    band_names = ("below_0.20_V", "0.20_to_below_0.50_V", "at_least_0.50_V")

    def correct_mask(output_v):
        error_v, codes = (output_v.unsqueeze(-1) - levels_v).abs().min(-1)
        return (codes == target_codes) & (error_v <= code.OUTPUT_TOLERANCE_V + code.EPSILON)

    def evaluate(quantized, noisy):
        count = len(boards)
        trials = noise_trials if noisy else 1
        generator = torch.Generator().manual_seed(noise_seed)
        correct = torch.zeros(code.OUTPUT_PORTS, dtype=torch.int64)
        band_hits = [0] * len(band_masks)
        board_correct = 0
        squared_error = 0.0
        for _ in range(trials):
            applied_v = inputs_v
            if noisy:
                applied_v, _ = training.add_training_noise(inputs_v, config["noise_std_v"], torch, generator=generator)
            output_v = model(applied_v, quantized=quantized)
            hits = correct_mask(output_v)
            correct += hits.long().sum(0)
            band_hits = [total + int(hits[mask].sum()) for total, mask in zip(band_hits, band_masks)]
            board_correct += int(hits.all(-1).sum())
            squared_error += float((output_v - targets_v).square().sum())
        per_channel_total = count * trials
        total = per_channel_total * code.OUTPUT_PORTS
        return {
            "trials": trials,
            "per_channel_total": per_channel_total,
            "per_channel_correct": correct.tolist(),
            "per_channel_accuracy": (correct.double() / per_channel_total).tolist(),
            "total_correct": int(correct.sum()),
            "total": total,
            "channel_accuracy": int(correct.sum()) / total,
            "full_board_correct": board_correct,
            "full_board_accuracy": board_correct / per_channel_total,
            "mse_V2": squared_error / total,
            "target_band_hits": {
                name: {"correct": hit, "total": int(mask.sum()) * trials}
                for name, mask, hit in zip(band_names, band_masks, band_hits)
            },
        }

    report = {
        "run": path.name,
        "best_epoch": summary["best_epoch"],
        "trained_epochs": summary["epochs_completed"],
        "architecture": checkpoint["architecture"],
        "train_boards": [list(board) for board in boards],
        "input_levels_V": checkpoint["input_levels_V"],
        "layer_output_divisors": [layer.output_divisor for layer in model.layers],
        "noise_seed": noise_seed,
        "noise_std_V": config["noise_std_v"],
        "input_noise_hard_limit_V": code.INPUT_NOISE_LIMIT_V,
        "basis_active_threshold_mA": 1e-6,
        "target_span_by_channel_V": (targets_v.max(0).values - targets_v.min(0).values).tolist(),
        "metrics": {},
        "layers": {},
    }
    with torch.inference_mode():
        for quantized, name in ((False, "float"), (True, "u8")):
            for noisy in (False, True):
                report["metrics"][f"{'noisy' if noisy else 'clean'}_{name}"] = evaluate(quantized, noisy)
            # 各层范围/跨度和激活比例固定来自干净输入，避免受不同随机扰动影响。
            _, traces = model(inputs_v, quantized=quantized, return_traces=True)
            report["layers"][f"clean_{name}"] = []
            for i, trace in enumerate(traces, 1):
                output_v = trace["output_voltage_V"]
                span_v = output_v.max(0).values - output_v.min(0).values
                current_ma = trace["diode_current_mA"]
                active = (current_ma > report["basis_active_threshold_mA"]).double()
                # 平移网络电流张量为[样本,输入通道,基函数]；旧非平移网络只有一支。
                active_fraction = active.mean((0, 1)).reshape(-1).tolist()
                report["layers"][f"clean_{name}"].append({
                    "layer": i,
                    "output_range_V": [float(output_v.min()), float(output_v.max())],
                    "output_span_by_channel_V": span_v.tolist(),
                    "output_span_minmax_V": [float(span_v.min()), float(span_v.max())],
                    "input_basis_active_fraction": active_fraction,
                })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", help="日志绝对路径、相对路径或training_log2下的目录名")
    parser.add_argument("--noise-trials", type=int, default=20, help="每盘带噪重复次数，默认20")
    parser.add_argument("--noise-seed", type=int, default=42, help="带噪评估随机种子，默认42")
    args = parser.parse_args()
    if args.noise_trials < 1:
        parser.error("--noise-trials 必须大于0")
    torch.set_num_threads(1)
    distances = code.build_distances()
    first_boards = None
    for value in args.run_dirs:
        path = run_path(value)
        # 仅写已存在且确有模型文件的日志目录。
        report = analyze_run(path, distances, args.noise_trials, args.noise_seed)
        if first_boards is None:
            first_boards = report["train_boards"]
        report["same_training_board_order_as_first_run"] = report["train_boards"] == first_boards
        destination = path / "channel_voltage_diagnostics.json"
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "run": report["run"],
            "best_epoch": report["best_epoch"],
            "same_training_board_order_as_first_run": report["same_training_board_order_as_first_run"],
            "metrics": report["metrics"],
            "layers_float": report["layers"]["clean_float"],
            "report": str(destination),
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
