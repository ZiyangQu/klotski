#!/usr/bin/env python3
"""用完整路径查表监督训练三层8×8平移基函数TD-KAN，按控制器实际解盘评估。

训练入口：python training.py
TensorBoard入口：python training.py --tensorboard-only
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from itertools import islice, zip_longest
from pathlib import Path

import klotski_code as klotski


# Windows终端统一使用UTF-8，确保训练状态和物理量名称可读。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


# ======================== 训练参数：通常只修改本区 ========================

# 自定义实验名；留空时按训练盘数、安全窗口、学习率、初始化标准差和轮数命名。
RUN_NAME = None
# 从左上到右下九个棋盘位置的标称输入电压，单位V。
INPUT_POSITION_LEVELS_V = klotski.INPUT_LEVELS_V
# 位置电压表的优化学习率；0固定标称电压。
INPUT_LEVEL_LEARNING_RATE = 0.0
# 评估棋盘最短距离上限，单位基本步；31覆盖全部可解棋盘。
MAX_SOLVE_STEPS = 31
# 训练棋盘最短距离上限；与评估上限相同时统一随机划分。
TRAIN_MAX_SOLVE_STEPS = 31
# TRAIN_BOARD_COUNT 只计优化器使用的干净棋盘，验证和测试另取，重复加噪不增加盘数。
TRAIN_BOARD_COUNT = 300
# 按总样本的 10% 分别留出验证和测试，取整后本次各 37 盘。
VALIDATION_FRACTION = 0.1
TEST_FRACTION = 0.1
# SAMPLE_LIMIT 是划分前的总量，默认 300 + 37 + 37 = 374 盘。
TRAIN_FRACTION = 1.0 - VALIDATION_FRACTION - TEST_FRACTION
SAMPLE_LIMIT = (TRAIN_BOARD_COUNT
                + int(TRAIN_BOARD_COUNT * VALIDATION_FRACTION / TRAIN_FRACTION)
                + int(TRAIN_BOARD_COUNT * TEST_FRACTION / TRAIN_FRACTION))
# 按最短步数分档无放回抽样，按训练集移动命中率选优。
SMALL_FIT_DIAGNOSTIC = True
# 沿用 26 盘实解 6 盘的配置。每轮遍历训练表一次，各盘重新加噪。
EPOCHS = 10000
# 每次更新最多读取 8 盘，最后不足 8 盘也参与训练。
BATCH_SIZE = 8
# Adam初始学习率；损失振荡时降低，下降过慢时可小幅提高。
LEARNING_RATE = 0.04
# Adam一阶矩衰减系数，无单位，范围0～1。
ADAM_BETA1 = 0.9
# Adam二阶矩衰减系数，无单位，范围0～1。
ADAM_BETA2 = 0.99
# Adam数值稳定项，无单位，必须为正数。
ADAM_EPSILON = 1e-08
# 权重衰减系数，无单位；0表示不额外施加L2衰减。
WEIGHT_DECAY = 0.0
# True时直接更新归一化电阻和偏置，并把每次更新投影回允许范围。
UPDATE_PHYSICAL_PARAMETERS = False
# 分档拟合模式监测训练集干净 MSE，其他模式监测验证集干净 MSE。
LR_PATIENCE = 30
# 学习率触发调度时的乘法系数；0.5表示减半。
LR_REDUCTION_FACTOR = 0.5
# 调度器允许的最小学习率，无单位。
MIN_LEARNING_RATE = 1e-06
# 第一层外部输入的截断高斯标准差，单位V。
INPUT_NOISE_STD_V = 0.001
# 输入噪声绝对值硬上限，单位V；严格固定为±0.01 V。
INPUT_NOISE_LIMIT_V = klotski.INPUT_NOISE_LIMIT_V
# 随机种子；控制参数初始化、批次顺序和训练噪声。
SEED = 42
# 权重初始化专用种子；None沿用训练种子，显式设置时不改变棋盘划分或评估噪声。
INITIALIZATION_SEED = 43
# 权重初始化的 logit 标准差（无单位）；中心为0，对应电阻约0.5 kΩ。
WEIGHT_INIT_LOGIT_STD = 0.8
# 启用时，隐藏层每条基函数的对角电阻约0.97 kΩ，非对角约0.03 kΩ，偏置0.40 V。
HIDDEN_DIAGONAL_INIT = False
# 从训练表拟合的物理候选支路个数；0使用常规随机初始化。
TABLE_FEATURE_INIT_CANDIDATES = 0
# True时用带噪八路判定窗口校准读出初值。
TABLE_FEATURE_INIT_WINDOW_FIT = False
# 扩样训练的初始模型路径；None从随机初值训练；来源训练棋盘必须属于本轮训练集。
WARM_START_CHECKPOINT = None
# 判定窗口损失占比；0恢复普通MSE。窗口采用判定容差的80%，为输入噪声留余量。
DECODE_LOSS_WEIGHT = 0.7
# 八路跨棋盘电压差的平方误差权重，无单位；0关闭这项损失。
# 同组26盘对照中设为1未提高逐路正确率，因此保留0。
BOARD_VOLTAGE_VARIATION_WEIGHT = 0.0
# 整盘判窗损失占比，无单位；0关闭。
FULL_PLAN_WINDOW_WEIGHT = 0.0
# 影响整盘判窗损失衰减速率的窗外电压尺度，单位V。
FULL_PLAN_WINDOW_SCALE_V = 0.04
# 判定命中损失占比与移动通道相对STOP的权重；设为1时八路等权。
DECODE_HIT_LOSS_WEIGHT = 0.35
MOVE_CHANNEL_WEIGHT = 1
# 命中损失的零惩罚半宽，单位 V。移动与 STOP 同用，设为 0 可做无窗口对照。
HIT_SAFETY_V = 0.006
# 训练窗口为正式判定容差的80%，单位为相对比例。
DECODE_MARGIN_RATIO = 0.8
# 连续多少次评估未改善即停止；0关闭早停，确保对照实验跑满指定轮数。
EARLY_STOPPING_EVALUATIONS = 0
# 每隔多少轮记录一次正式验证指标。
METRIC_INTERVAL = 10
# 为训练集噪声诊断使用独立随机数流，避免测量频率改变后续训练噪声。
ISOLATE_TRAIN_METRIC_NOISE = False

# 最终有界噪声稳健性评估的独立重复次数。
ROBUSTNESS_TRIALS = 20
# 验证时每个棋盘使用10次扰动；不同检查点复用这组扰动。
SELECTION_NOISE_TRIALS = 10

# DataLoader后台进程数；Windows下0最稳定。
NUM_WORKERS = 0

# 训练设备；本机使用"cuda"，设为None时自动选择。
DEVICE = 'cuda'

# True表示训练前向使用8位参数直通估计；浮点训练设为False。
QUANTIZED_TRAINING = False

# True只检查数据、噪声和逐层范围，不进行参数更新。
DRY_RUN = False

# 每次训练的独立日志根目录；训练产物和TensorBoard事件统一保存在这里。
LOG_ROOT = Path(r"D:\Neural\klotski\training_log2")

# True时为正式训练写入TensorBoard事件文件。
TENSORBOARD_ENABLED = False

# TensorBoard本地服务地址和端口。
TENSORBOARD_HOST = '127.0.0.1'
TENSORBOARD_PORT = 6006

# TensorBoard事件写盘间隔，单位秒。
TENSORBOARD_FLUSH_SECONDS = 10

# 每隔多少轮记录一次各层电阻和偏置直方图。
TENSORBOARD_HISTOGRAM_INTERVAL = 5

# 最佳模型路径；None表示自动保存在本次日志目录。
CHECKPOINT_PATH = None

# 参数JSON路径；None表示自动保存在本次日志目录。
EXPORT_PATH = None

# ========================================================================


def require_torch():
    """导入PyTorch；训练和网络检查都依赖该库。"""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("训练TD-KAN需要PyTorch") from error
    return torch


def set_random_seed(seed, torch):
    """固定Python、CPU与CUDA随机序列，便于重复训练。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TeeStream:
    """把控制台文本同时写入终端和本次训练的console.log。"""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, text):
        self.terminal.write(text)
        self.log_file.write(text)
        self.log_file.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        return self.terminal.isatty()


def write_json(path, payload):
    """以UTF-8保存便于人工检查的缩进JSON。"""
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def append_json_line(path, payload):
    """向逐轮指标文件追加一条独立JSON记录。"""
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def split_sizes(sample_count):
    """划分前的基础棋盘总数 → 训练、验证、测试盘数。"""
    if sample_count < 10:
        raise ValueError("独立训练、验证、测试至少需要10个棋盘")
    val_count = max(1, int(sample_count * VALIDATION_FRACTION))
    test_count = max(1, int(sample_count * TEST_FRACTION))
    return sample_count - val_count - test_count, val_count, test_count


def create_run_directory(args):
    """为本次运行创建不会覆盖其他训练的独立日志目录。"""
    log_root = Path(args.log_root)
    if not args.run_name:
        # 默认取实际训练盘数，包含额外难度的自定义实验按基础样本总数标记。
        count = "全量" if not args.sample_limit else f"基础{args.sample_limit}盘"
        if args.sample_limit and MAX_SOLVE_STEPS == TRAIN_MAX_SOLVE_STEPS:
            count = f"训练{split_sizes(args.sample_limit)[0]}盘"
        args.run_name = (f"{count}_安全窗{args.hit_safety_v * 1000:g}mV_学习率{args.learning_rate:g}"
                         f"_初始化标准差{WEIGHT_INIT_LOGIT_STD:g}_{args.epochs}轮")
    raw_name = args.run_name.removeprefix("gpttraining_")
    if args.dry_run:
        raw_name = "预检_" + raw_name
    safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw_name)
    safe_name = re.sub(r"\s+", "_", safe_name).strip(" ._") or "train"
    # 使用北京时间，实验名包含本次改动的参数及其具体数值。
    created_at = datetime.now(timezone(timedelta(hours=8)))
    timestamp = created_at.strftime("%Y_%m_%d_%H%M%S")
    run_directory = log_root / f"{timestamp}_{safe_name}"
    run_directory.mkdir(parents=True, exist_ok=False)

    # 未显式指定时，模型和参数随日志保存在同一目录，避免训练间互相覆盖。
    args.checkpoint = args.checkpoint or (run_directory / "best_model.pt")
    args.export = args.export or (run_directory / "parameters.json")
    args.run_dir = run_directory

    configuration = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    configuration["created_at"] = created_at.isoformat()
    configuration["model"] = klotski.checkpoint_metadata(input_levels_v=INPUT_POSITION_LEVELS_V)
    configuration["small_fit_diagnostic"] = SMALL_FIT_DIAGNOSTIC
    configuration["selection_basis"] = "training_move_accuracy" if SMALL_FIT_DIAGNOSTIC else "validation_metrics"
    configuration["max_solve_steps"] = MAX_SOLVE_STEPS
    configuration["train_max_solve_steps"] = TRAIN_MAX_SOLVE_STEPS
    configuration["input_level_learning_rate"] = INPUT_LEVEL_LEARNING_RATE
    configuration["weight_init_logit_std"] = WEIGHT_INIT_LOGIT_STD
    configuration["update_physical_parameters"] = UPDATE_PHYSICAL_PARAMETERS
    configuration["hidden_diagonal_init"] = HIDDEN_DIAGONAL_INIT
    configuration["table_feature_init_candidates"] = TABLE_FEATURE_INIT_CANDIDATES
    configuration["table_feature_init_window_fit"] = TABLE_FEATURE_INIT_WINDOW_FIT
    configuration["warm_start_checkpoint"] = (
        str(Path(WARM_START_CHECKPOINT).resolve()) if WARM_START_CHECKPOINT else None
    )
    configuration["decode_loss_weight"] = DECODE_LOSS_WEIGHT
    configuration["board_voltage_variation_weight"] = BOARD_VOLTAGE_VARIATION_WEIGHT
    configuration["full_plan_window_weight"] = FULL_PLAN_WINDOW_WEIGHT
    configuration["full_plan_window_scale_V"] = FULL_PLAN_WINDOW_SCALE_V
    configuration["decode_loss_margin_V"] = DECODE_MARGIN_RATIO * klotski.OUTPUT_TOLERANCE_V
    configuration["decode_hit_safety_V"] = configuration.pop("hit_safety_v")
    configuration["decode_hit_loss_weight"] = DECODE_HIT_LOSS_WEIGHT
    configuration["move_channel_weight"] = MOVE_CHANNEL_WEIGHT
    configuration["selection_noise_trials"] = SELECTION_NOISE_TRIALS
    configuration["validation_fraction"] = VALIDATION_FRACTION
    configuration["test_fraction"] = TEST_FRACTION
    configuration["early_stopping_evaluations"] = EARLY_STOPPING_EVALUATIONS
    configuration["isolate_train_metric_noise"] = ISOLATE_TRAIN_METRIC_NOISE
    write_json(run_directory / "config.json", configuration)
    return run_directory


def launch_tensorboard_service(log_root, host, port):
    """启动TensorBoard并持续观察指定训练日志目录。"""
    try:
        from tensorboard import program
    except ImportError as error:
        raise RuntimeError("启动TensorBoard需要安装tensorboard") from error
    log_root = Path(log_root).resolve()
    log_root.mkdir(parents=True, exist_ok=True)
    tensorboard = program.TensorBoard()
    tensorboard.configure(argv=[
        None,
        "--logdir",
        str(log_root),
        "--host",
        host,
        "--port",
        str(port),
    ])
    url = tensorboard.launch()
    print(f"TensorBoard日志目录：{log_root}")
    print(f"TensorBoard地址：{url}")
    print("保持本窗口运行；按Ctrl+C停止TensorBoard。")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("TensorBoard已停止。")
    return 0


def tensorboard_log_parameters(writer, model, epoch, quantized):
    """记录各层有效电阻和偏置的物理值分布。"""
    if writer is None:
        return
    for layer_index, layer in enumerate(model.layers, 1):
        resistance_kohm = layer.effective_resistance_kohm(quantized).detach().cpu()
        bias_voltage_v = layer.effective_bias_v(quantized).detach().cpu()
        writer.add_histogram(
            f"Layer_{layer_index}/resistance_kOhm",
            resistance_kohm,
            epoch,
        )
        writer.add_histogram(
            f"Layer_{layer_index}/bias_voltage_V",
            bias_voltage_v,
            epoch,
        )


def sample_by_difficulty(states, distances, sample_limit):
    """从已随机打乱的棋盘中按 1～4、5～8、…、29～31 步轮流取样。"""
    # 每档保留原随机次序。1～4 步仅有 30 盘，取完后由还有棋盘的档补足。
    bands = [[] for _ in range((MAX_SOLVE_STEPS + 3) // 4)]
    for board in states:
        bands[(distances[board] - 1) // 4].append(board)
    candidates = (board for row in zip_longest(*bands) for board in row if board is not None)
    # 按档稳定排序，保证相同种子抽取 32 盘时仍能复现原有划分。
    return sorted(islice(candidates, sample_limit), key=lambda b: (distances[b] - 1) // 4)


def build_supervision_table(torch, sample_limit=0, *, seed=SEED):
    """构造固定八路监督表；基础棋盘在前，额外训练棋盘在后。"""
    input_levels_v = klotski.validate_input_levels(INPUT_POSITION_LEVELS_V)
    if any(not INPUT_NOISE_LIMIT_V <= v <= 1.0 - INPUT_NOISE_LIMIT_V for v in input_levels_v):
        raise ValueError("每个位置电压必须给±0.01 V的输入噪声留出余量")
    distances = klotski.build_distances()
    if len(distances) != 181440:
        raise RuntimeError(f"可解棋盘数量错误：期望181440，得到{len(distances)}")

    # board_rows：棋盘整数，形状[N,9]，每行都包含0～8各一次。
    board_rows = []

    # input_rows_v：干净棋盘输入，单位V，形状[N,8]，按位置电压表生成。
    input_rows_v = []

    # target_rows_v：8路动作目标，单位V，形状[N,8]。
    target_rows_v = []

    states = sorted(board for board, distance in distances.items() if 0 < distance <= MAX_SOLVE_STEPS)
    random.Random(seed).shuffle(states)
    # eligible_count：满足距离条件的全部棋盘数；sample_limit只限制基础划分。
    extra_states = sorted(board for board, distance in distances.items()
                          if MAX_SOLVE_STEPS < distance <= TRAIN_MAX_SOLVE_STEPS)
    eligible_count = len(states) + len(extra_states)
    if sample_limit:
        if sample_limit > len(states):
            raise ValueError(f"请求抽取 {sample_limit} 盘，符合步数条件的棋盘仅有 {len(states)} 盘")
        if SMALL_FIT_DIAGNOSTIC:
            states = sample_by_difficulty(states, distances, sample_limit)
        else:
            states = states[:sample_limit]
    states += extra_states
    for board in states:
        input_v = klotski.encode_board(board, input_levels_v=input_levels_v)
        target_v, _mask = klotski.label_for(board, distances)
        board_rows.append(board)
        input_rows_v.append(input_v)
        target_rows_v.append(target_v)

    # boards：仅用于监督表追溯，不送入网络。
    boards = torch.tensor(board_rows, dtype=torch.int16)

    # clean_inputs_v：第一层的干净输入电压，单位V。
    clean_inputs_v = torch.tensor(input_rows_v, dtype=torch.float32)

    # targets_v：输出层拟合的8路目标电压，单位V。
    targets_v = torch.tensor(target_rows_v, dtype=torch.float32)

    if clean_inputs_v.shape != targets_v.shape or clean_inputs_v.shape[1:] != (klotski.NODE_COUNT,):
        raise RuntimeError("监督表输入和目标必须都是N×8")
    if not bool(torch.isfinite(clean_inputs_v).all() and torch.isfinite(targets_v).all()):
        raise RuntimeError("监督表包含非有限电压")
    lower_v = min(klotski.OUTPUT_LEVELS_V)
    upper_v = max(klotski.OUTPUT_LEVELS_V)
    if not bool(((targets_v >= lower_v - 1e-6) & (targets_v <= upper_v + 1e-6)).all()):
        raise RuntimeError("监督表目标超出协议电压范围")

    return {
        "boards": boards,
        "clean_inputs_V": clean_inputs_v,
        "targets_V": targets_v,
        # shortest_steps：每盘到目标的BFS最短距离，单位为基本步。
        "shortest_steps": torch.tensor([distances[board] for board in board_rows], dtype=torch.int64),
        "eligible_boards": eligible_count,
        "full_distance_table_size": len(distances),
    }


def sample_bounded_gaussian_noise(reference_v, std_v, torch, *, generator=None):
    """生成与reference_v同形状的截断高斯噪声，单位V，严格位于±0.01 V。"""
    std_v = float(std_v)
    if not math.isfinite(std_v) or not 0.0 <= std_v <= INPUT_NOISE_LIMIT_V:
        raise ValueError(
            f"输入噪声标准差必须位于0～{INPUT_NOISE_LIMIT_V:.3f} V，得到{std_v}"
        )
    if std_v == 0.0:
        return torch.zeros_like(reference_v)

    # noise_v：零均值高斯候选噪声，单位V。
    noise_v = torch.empty_like(reference_v).normal_(generator=generator) * std_v

    # 超过±0.01 V的候选会被重新采样，直到每一个量都满足硬范围。
    rejected = noise_v.abs() > INPUT_NOISE_LIMIT_V
    while bool(rejected.any()):
        replacement = torch.randn(
            int(rejected.sum().item()),
            dtype=reference_v.dtype,
            device=reference_v.device,
            generator=generator,
        ) * std_v
        noise_v[rejected] = replacement
        rejected = noise_v.abs() > INPUT_NOISE_LIMIT_V

    maximum_noise_v = float(noise_v.abs().max().item()) if noise_v.numel() else 0.0
    if maximum_noise_v > INPUT_NOISE_LIMIT_V + 1e-7:
        raise RuntimeError(
            f"输入噪声超过±{INPUT_NOISE_LIMIT_V:.3f} V：{maximum_noise_v:.9f} V"
        )
    return noise_v


def add_training_noise(clean_inputs_v, std_v, torch, *, generator=None):
    """只给第一层外部输入加噪，并检查加噪电压仍位于0～1 V。"""
    # noise_v：每个样本、每个通道独立生成的截断高斯噪声，单位V。
    noise_v = sample_bounded_gaussian_noise(clean_inputs_v, std_v, torch, generator=generator)

    # noisy_inputs_v：第一层实际训练输入，单位V，范围0～1 V。
    noisy_inputs_v = clean_inputs_v + noise_v
    if not bool(((noisy_inputs_v >= 0.0) & (noisy_inputs_v <= 1.0)).all()):
        raise RuntimeError("加噪后的第一层输入必须位于0～1 V")
    return noisy_inputs_v, noise_v


def hit_loss_per_channel(error_v, safety_v):
    """每路无量纲命中损失。安全区内此项和导数均为零，基础 MSE 仍使用完整误差。"""
    # effective_v：只保留超过安全区的电压误差，单位 V，移动和 STOP 对称处理。
    effective_v = (error_v.abs() - safety_v).relu()
    # 平滑尺度仍为 15 mV，安全区不改变解码器接受动作的正式电压范围。
    return 1.0 - (1.0 + (effective_v / klotski.OUTPUT_TOLERANCE_V).square()).reciprocal()


def new_metric_accumulator():
    """创建监督表指标累计器。"""
    return {
        "squared_error_sum": 0.0,
        "absolute_error_max_V": 0.0,
        "channel_correct": 0,
        "channel_count": 0,
        # 按监督标签区分移动和STOP，累计各路命中数、目标数及移动电压平方误差（V²）。
        "move_correct_by_channel": [0] * klotski.OUTPUT_PORTS,
        "move_count_by_channel": [0] * klotski.OUTPUT_PORTS,
        "move_squared_error_sum": 0.0,
        # 目标为移动却被有效解码成STOP的次数，拒判单独计入总拒判数。
        "move_as_stop": 0,
        "full_8_correct": 0,
        "sample_count": 0,
        "rejected_channels": 0,
    }


def update_metric_accumulator(accumulator, prediction_v, target_v, torch):
    """把一个批次的电压误差和17档判决结果加入累计器。"""
    # levels_v：17个动作中心电压，单位V，按动作码索引。
    levels_v = prediction_v.new_tensor(klotski.OUTPUT_LEVELS_V)

    # absolute_error_v：模型电压与监督目标的逐通道绝对误差，单位V。
    absolute_error_v = (prediction_v - target_v).abs()
    accumulator["squared_error_sum"] += float(absolute_error_v.square().sum().item())
    accumulator["absolute_error_max_V"] = max(
        accumulator["absolute_error_max_V"],
        float(absolute_error_v.max().item()),
    )

    # prediction_distance_v：每个预测到17个动作档位的距离，单位V。
    prediction_distance_v = (prediction_v.unsqueeze(-1) - levels_v).abs()
    prediction_min_distance_v, prediction_codes = prediction_distance_v.min(dim=-1)

    # target_codes：监督电压对应的动作码0～16。
    target_codes = (target_v.unsqueeze(-1) - levels_v).abs().argmin(dim=-1)

    # accepted：预测距离最近动作档位不超过协议容差时才接受。
    accepted = prediction_min_distance_v <= klotski.OUTPUT_TOLERANCE_V + klotski.EPSILON
    correct = accepted & (prediction_codes == target_codes)

    # move：只排除目标为STOP的位置，误报STOP、错码和拒判均保留在移动分母内。
    move = target_codes != klotski.STOP_CODE
    # move_hits、move_counts：每路在本批次中的移动命中数和目标数。
    move_hits, move_counts = torch.stack((correct & move, move)).sum(dim=1).tolist()
    for index, (hits, count) in enumerate(zip(move_hits, move_counts)):
        accumulator["move_correct_by_channel"][index] += hits
        accumulator["move_count_by_channel"][index] += count
    accumulator["move_squared_error_sum"] += float((absolute_error_v.square() * move).sum().item())
    accumulator["move_as_stop"] += int((move & accepted & (prediction_codes == klotski.STOP_CODE)).sum().item())

    accumulator["channel_correct"] += int(correct.sum().item())
    accumulator["channel_count"] += correct.numel()
    accumulator["full_8_correct"] += int(correct.all(dim=1).sum().item())
    accumulator["sample_count"] += prediction_v.shape[0]
    accumulator["rejected_channels"] += int((~accepted).sum().item())


def finish_metrics(accumulator):
    """将累计量转换成可保存的监督表指标。"""
    channel_count = max(accumulator["channel_count"], 1)
    sample_count = max(accumulator["sample_count"], 1)
    # 先对全表求和再算比例，避免各批次、各路的移动目标数量不同造成偏差。
    move_count = sum(accumulator["move_count_by_channel"])
    move_correct = sum(accumulator["move_correct_by_channel"])
    stop_count = accumulator["channel_count"] - move_count
    stop_correct = accumulator["channel_correct"] - move_correct
    return {
        "mse_V2": accumulator["squared_error_sum"] / channel_count,
        "max_absolute_error_V": accumulator["absolute_error_max_V"],
        "channel_accuracy": accumulator["channel_correct"] / channel_count,
        "move_correct": move_correct,
        "move_count": move_count,
        "move_accuracy": move_correct / move_count if move_count else None,
        "move_mse_V2": accumulator["move_squared_error_sum"] / move_count if move_count else None,
        "move_as_stop": accumulator["move_as_stop"],
        "move_correct_by_channel": accumulator["move_correct_by_channel"],
        "move_count_by_channel": accumulator["move_count_by_channel"],
        "stop_correct": stop_correct,
        "stop_count": stop_count,
        "stop_accuracy": stop_correct / stop_count if stop_count else None,
        "full_8_accuracy": accumulator["full_8_correct"] / sample_count,
        "rejection_rate": accumulator["rejected_channels"] / channel_count,
        "sample_count": accumulator["sample_count"],
    }


def evaluate_table(
    model,
    clean_inputs_v,
    targets_v,
    batch_size,
    device,
    torch,
    *,
    quantized=False,
    noise_std_v=0.0,
    trials=1,
    controller_table=None,
    noise_seed=None,
):
    """核实电压判定、四步内实解，以及训练距离上限内的完整计划实解。"""
    if trials <= 0:
        raise ValueError("评估重复次数必须为正整数")

    was_training = model.training
    model.eval()
    accumulator = new_metric_accumulator()
    # solve_by_distance：按BFS距离汇总四步实解、完整计划实解与最短实解。
    solve_by_distance = {
        steps: {"attempts": 0, "solved_within_4": 0, "shortest_solved": 0,
                "plan_solved": 0}
        for steps in range(1, TRAIN_MAX_SOLVE_STEPS + 1)
    }
    generator = None
    if noise_seed is not None:
        generator = torch.Generator(device=device).manual_seed(noise_seed % (1 << 64))

    with torch.no_grad():
        for _trial in range(trials):
            for start in range(0, len(clean_inputs_v), batch_size):
                stop = min(start + batch_size, len(clean_inputs_v))

                # batch_clean_v：当前批次干净输入，单位V。
                batch_clean_v = clean_inputs_v[start:stop].to(device)

                # batch_target_v：当前批次8路动作目标，单位V。
                batch_target_v = targets_v[start:stop].to(device)

                if noise_std_v:
                    batch_input_v, _noise_v = add_training_noise(
                        batch_clean_v, noise_std_v, torch, generator=generator,
                    )
                else:
                    batch_input_v = batch_clean_v

                prediction_v = model(batch_input_v, quantized=quantized)
                update_metric_accumulator(accumulator, prediction_v, batch_target_v, torch)
                if controller_table is not None:
                    boards = controller_table["boards"][start:stop].tolist()
                    shortest_steps = controller_table["shortest_steps"][start:stop].tolist()
                    for board, distance, voltages_v in zip(boards, shortest_steps, prediction_v.tolist()):
                        # 原控制器一次读取这8路预测电压，返回实际走过的基本步数。
                        outcome = klotski.run_controller(board, lambda _input_v: voltages_v)
                        tally = solve_by_distance[distance]
                        tally["attempts"] += 1
                        if outcome["success"]:
                            steps_taken = outcome["primitive_steps"]
                            tally["solved_within_4"] += int(steps_taken <= MAX_SOLVE_STEPS)
                            tally["shortest_solved"] += int(steps_taken == distance)
                            tally["plan_solved"] += int(steps_taken <= TRAIN_MAX_SOLVE_STEPS)

    model.train(was_training)
    result = finish_metrics(accumulator)
    result.update({
        "quantized_parameters": bool(quantized),
        "input_noise_std_V": float(noise_std_v),
        "input_noise_limit_V": INPUT_NOISE_LIMIT_V if noise_std_v else 0.0,
        "trials": int(trials),
    })
    if controller_table is not None:
        solved = sum(tally["solved_within_4"] for tally in solve_by_distance.values())
        shortest = sum(tally["shortest_solved"] for tally in solve_by_distance.values())
        # plan_solved：不超过训练距离上限的实解数，含5～6步训练棋盘。
        plan_solved = sum(tally["plan_solved"] for tally in solve_by_distance.values())
        result.update({
            "solved_within_4": solved,
            "solve_within_4_rate": solved / max(result["sample_count"], 1),
            "shortest_solved": shortest,
            "plan_solved": plan_solved,
            "plan_solve_rate": plan_solved / max(result["sample_count"], 1),
            "solve_by_distance": solve_by_distance,
        })
    return result


def inspect_physical_ranges(model, input_v, torch, *, quantized=False):
    """检查各层电流、电阻、偏置以及压缩前后电压范围。"""
    model.eval()
    with torch.no_grad():
        _output_v, traces = model(input_v, quantized=quantized, return_traces=True)

    layer_reports = []
    for layer_index, trace in enumerate(traces, 1):
        # 以下全部为模型实际前向值，字段名包含物理单位。
        report = {
            "layer": layer_index,
            "output_divisor": trace["output_divisor"],
            "input_min_V": float(trace["input_voltage_V"].min().item()),
            "input_max_V": float(trace["input_voltage_V"].max().item()),
            "current_min_mA": float(trace["diode_current_mA"].min().item()),
            "current_max_mA": float(trace["diode_current_mA"].max().item()),
            "resistance_min_kOhm": float(trace["resistance_kOhm"].min().item()),
            "resistance_max_kOhm": float(trace["resistance_kOhm"].max().item()),
            "bias_min_V": float(trace["bias_voltage_V"].min().item()),
            "bias_max_V": float(trace["bias_voltage_V"].max().item()),
            "raw_min_V": float(trace["raw_voltage_V"].min().item()),
            "raw_max_V": float(trace["raw_voltage_V"].max().item()),
            "output_min_V": float(trace["output_voltage_V"].min().item()),
            "output_max_V": float(trace["output_voltage_V"].max().item()),
        }
        if not (
            0.0 <= report["current_min_mA"]
            and report["current_max_mA"] <= klotski.DIODE_CURRENT_DESIGN_MAX_MA + 1e-6
            and 0.0 <= report["resistance_min_kOhm"]
            and report["resistance_max_kOhm"] <= klotski.WEIGHT_RESISTANCE_MAX_KOHM + 1e-6
            and 0.0 <= report["bias_min_V"]
            and report["bias_max_V"] <= klotski.BIAS_VOLTAGE_MAX_V + 1e-6
            and klotski.LAYER_RAW_VOLTAGE_MIN_V - 1e-6 <= report["raw_min_V"]
            and report["raw_max_V"] <= trace["output_divisor"] + 1e-6
            and 0.0 <= report["output_min_V"]
            and report["output_max_V"] <= 1.0 + 1e-6
        ):
            raise RuntimeError(f"第{layer_index}层物理范围检查失败：{report}")
        layer_reports.append(report)
    return layer_reports


def save_artifacts(
    model,
    best_state,
    args,
    table,
    clean_metrics,
    robust_metrics,
    quantized_metrics,
    layer_ranges,
    elapsed_seconds,
    torch,
    *,
    input_levels_v,
):
    """保存检查点和带物理单位的JSON参数导出。"""
    metadata = klotski.checkpoint_metadata(input_levels_v=input_levels_v, architecture=model.architecture,
                                           layer_count=len(model.layers))
    checkpoint = dict(metadata)
    checkpoint.update({
        "state_dict": best_state,
        "training": {
            "supervision_rows": len(table["clean_inputs_V"]),
            "decode_hit_safety_V": args.hit_safety_v,
            "decode_loss_margin_V": DECODE_MARGIN_RATIO * klotski.OUTPUT_TOLERANCE_V,
            "weight_init_logit_std": WEIGHT_INIT_LOGIT_STD,
            "full_distance_table_size": table["full_distance_table_size"],
            "sample_limit": args.sample_limit,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "adam_beta1": args.adam_beta1,
            "adam_beta2": args.adam_beta2,
            "adam_epsilon": args.adam_epsilon,
            "weight_decay": args.weight_decay,
            "update_physical_parameters": UPDATE_PHYSICAL_PARAMETERS,
            "lr_patience": args.lr_patience,
            "lr_reduction_factor": args.lr_reduction_factor,
            "min_learning_rate": args.min_learning_rate,
            "seed": args.seed,
            "init_seed": args.init_seed,
            "input_level_learning_rate": INPUT_LEVEL_LEARNING_RATE,
            "board_voltage_variation_weight": BOARD_VOLTAGE_VARIATION_WEIGHT,
            "full_plan_window_weight": FULL_PLAN_WINDOW_WEIGHT,
            "full_plan_window_scale_V": FULL_PLAN_WINDOW_SCALE_V,
            "table_feature_init_candidates": TABLE_FEATURE_INIT_CANDIDATES,
            "table_feature_init_window_fit": TABLE_FEATURE_INIT_WINDOW_FIT,
            "quantized_training": args.quantized_training,
            "input_noise": {
                "distribution": "zero_mean_truncated_gaussian",
                "std_V": args.noise_std_v,
                "hard_limit_V": INPUT_NOISE_LIMIT_V,
                "applied_to": "external_input_only",
            },
            "elapsed_seconds": elapsed_seconds,
        },
        "metrics": {
            "clean_float": clean_metrics,
            "bounded_noise_float": robust_metrics,
            "clean_u8": quantized_metrics,
        },
        "layer_ranges": layer_ranges,
    })

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.checkpoint)

    args.export.parent.mkdir(parents=True, exist_ok=True)
    klotski.export_parameters(model, args.export, quantized=True, input_levels_v=input_levels_v)
    exported = json.loads(args.export.read_text(encoding="utf-8"))
    exported.update({
        "training_noise": checkpoint["training"]["input_noise"],
        "supervision_rows": checkpoint["training"]["supervision_rows"],
        "metrics": checkpoint["metrics"],
        "layer_ranges": layer_ranges,
    })
    args.export.write_text(json.dumps(exported, ensure_ascii=False, indent=2), encoding="utf-8")


def dry_run(args, table, model, device, torch):
    """检查监督表、噪声、模型前向和全部物理范围。"""
    preview_count = min(len(table["clean_inputs_V"]), max(1, min(args.batch_size, 1024)))

    # preview_clean_v：用于检查的干净输入，单位V。
    preview_clean_v = table["clean_inputs_V"][:preview_count].to(device)

    # preview_noisy_v：按当前噪声规则生成的第一层输入，单位V。
    preview_noisy_v, preview_noise_v = add_training_noise(
        preview_clean_v,
        args.noise_std_v,
        torch,
    )

    with torch.no_grad():
        preview_output_v = model(preview_noisy_v, quantized=args.quantized_training)
    ranges = inspect_physical_ranges(
        model,
        preview_noisy_v,
        torch,
        quantized=args.quantized_training,
    )
    report = {
        "status": "DRY_RUN_PASS",
        "decode_hit_safety_V": args.hit_safety_v,
        "supervision_rows": len(table["clean_inputs_V"]),
        "full_distance_table_size": table["full_distance_table_size"],
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "layers": len(model.layers),
        "parameters_per_layer": klotski.PARAMETERS_PER_LAYER,
        "noise_std_V": args.noise_std_v,
        "noise_hard_limit_V": INPUT_NOISE_LIMIT_V,
        "sampled_noise_max_abs_V": float(preview_noise_v.abs().max().item()),
        "preview_output_min_V": float(preview_output_v.min().item()),
        "preview_output_max_V": float(preview_output_v.max().item()),
        "layer_ranges": ranges,
        "device": str(device),
    }
    write_json(args.run_dir / "dry_run.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def bounded_readout(design, targets, torch, iterations):
    """拟合归一化的读出系数，每个电阻和偏置系数均投影到[0,1]。"""
    gram = design.T @ design
    cross = design.T @ targets
    step = torch.linalg.eigvalsh(gram).amax().clamp_min(1e-8).reciprocal()
    weights = torch.zeros_like(cross)
    extrapolated = weights
    for index in range(iterations):
        updated = (extrapolated - step * (gram @ extrapolated - cross)).clamp(0, 1)
        extrapolated = updated + index / (index + 3) * (updated - weights)
        weights = updated
    return weights


def bounded_window_readout(designs, targets, torch, margin_v):
    """在各盘等权的前提下，拟合尽量多盘同时满足全路窗口的物理读出。"""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError as error:
        raise RuntimeError("启用读出判窗校准需要SciPy") from error

    # 具有相同目标的输出路可以共用一个拟合解，导出时仍分别保存。
    unique_targets, inverse = torch.unique(targets, dim=1, return_inverse=True)
    sample_count, board_count, width = designs.shape
    channel_count = unique_targets.shape[1]
    coefficients = channel_count * width
    observation_count = sample_count * board_count
    # 每盘一个二进制变量，1表示所有噪声样本的所有输出路都在窗内。
    board_switches = np.tile(np.eye(board_count), (sample_count, 1))
    current = designs.reshape(observation_count, width).numpy()
    target = np.tile(unique_targets.numpy(), (sample_count, 1))
    # 通过上界9 V放松未入选棋盘的窗约束，单位V。
    raw_limit_v = klotski.LAYER_RAW_VOLTAGE_MAX_V
    limits = np.zeros((channel_count * 2, observation_count, coefficients + board_count))
    upper = np.zeros((channel_count * 2, observation_count))
    for channel in range(channel_count):
        col = slice(channel * width, (channel + 1) * width)
        limits[2 * channel, :, col] = current
        limits[2 * channel + 1, :, col] = -current
        upper[2 * channel] = target[:, channel] + margin_v + raw_limit_v
        upper[2 * channel + 1] = -target[:, channel] + margin_v + raw_limit_v
    limits[:, :, coefficients:] = raw_limit_v * board_switches
    objective = np.r_[np.full(coefficients, 1e-5), -np.ones(board_count)]
    integrality = np.r_[np.zeros(coefficients), np.ones(board_count)]
    result = milp(
        objective,
        integrality=integrality,
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(limits.reshape(-1, coefficients + board_count), -np.inf, upper.ravel()),
        options={"time_limit": 8.0},
    )
    if result.x is None:
        raise RuntimeError(f"读出判窗校准未返回可行解：{result.message}")
    selected_count = int(np.rint(result.x[coefficients:]).sum())
    print(f"读出窗口校准：{selected_count}/{board_count} 个训练棋盘，求解器状态 {result.status}", flush=True)
    fit = torch.as_tensor(result.x[:coefficients].reshape(channel_count, width).T, dtype=targets.dtype)
    return fit[:, inverse]


def initialize_from_training_table(model, table, args, device, torch):
    """从同一训练表的八路固定目标选择物理隐藏支路并校准读出初值。"""
    candidate_count = TABLE_FEATURE_INIT_CANDIDATES
    width = klotski.NODE_COUNT
    if len(model.layers) != 2 or candidate_count < width:
        raise ValueError("训练表初始化要求两层模型且至少8个候选支路")
    seed = args.seed if args.init_seed is None else args.init_seed
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        # candidate_r：候选电阻矩阵，单位kΩ；分布覆盖接近上下界的支路。
        candidate_r = torch.rand((width, candidate_count), device=device, generator=generator)
        candidate_r = 0.5 - 0.5 * (math.pi * candidate_r).cos()
        # candidate_bias_v：每个候选支路的偏置，单位V。
        candidate_bias_v = torch.rand(candidate_count, device=device, generator=generator)
        if args.quantized_training:
            candidate_r = (candidate_r * 255).round() / 255
            candidate_bias_v = (candidate_bias_v * 255).round() / 255
        input_current_ma = model.layers[0].diode_lookup(table["clean_inputs_V"].to(device))
        hidden_v = (input_current_ma @ candidate_r + candidate_bias_v) / klotski.LAYER_OUTPUT_DIVISOR
        features_ma = model.layers[1].diode_lookup(hidden_v).cpu()
        # target_raw_v：输出层压缩前的目标电压，单位V。
        target_raw_v = table["targets_V"] * klotski.LAYER_OUTPUT_DIVISOR
        centered_features = features_ma - features_ma.mean(dim=0)
        centered_targets = target_raw_v - target_raw_v.mean(dim=0)
        feature_norm = centered_features.square().sum(dim=0).clamp_min(1e-8)
        residual = centered_targets
        selected = []
        for _ in range(width):
            correlation = centered_features.T @ residual
            coefficient = (correlation / feature_norm[:, None]).clamp(0, 1)
            improvement = (2 * coefficient * correlation - coefficient.square() * feature_norm[:, None]).sum(dim=1)
            improvement[selected] = -torch.inf
            selected.append(int(improvement.argmax()))
            design = centered_features[:, selected]
            residual = centered_targets - design @ bounded_readout(design, centered_targets, torch, 120)

        # 读出层每路有八个电阻和一个0～1 V偏置；最后一列对应偏置。
        design = torch.cat((features_ma[:, selected], torch.ones_like(features_ma[:, :1])), dim=1)
        first_layer, output_layer = model.layers
        first_layer.resistance_logits.copy_(candidate_r[:, selected].logit(eps=1e-5))
        first_layer.bias_logits.copy_(candidate_bias_v[selected].logit(eps=1e-5))
        if TABLE_FEATURE_INIT_WINDOW_FIT:
            designs = [design]
            clean_input_v = table["clean_inputs_V"].to(device)
            for _ in range(3):
                noisy_input_v, _ = add_training_noise(clean_input_v, args.noise_std_v, torch, generator=generator)
                hidden_v = first_layer(noisy_input_v, quantized=args.quantized_training)
                current_ma = output_layer.diode_lookup(hidden_v).cpu()
                designs.append(torch.cat((current_ma, torch.ones_like(current_ma[:, :1])), dim=1))
            margin_v = DECODE_MARGIN_RATIO * klotski.OUTPUT_TOLERANCE_V * klotski.LAYER_OUTPUT_DIVISOR
            output_fit = bounded_window_readout(torch.stack(designs), target_raw_v, torch, margin_v)
        else:
            output_fit = bounded_readout(design, target_raw_v, torch, 600)
        output_fit = output_fit.to(device)
        output_layer.resistance_logits.copy_(output_fit[:-1].logit(eps=1e-5))
        output_layer.bias_logits.copy_(output_fit[-1].logit(eps=1e-5))


def validate_training_arguments(args):
    """校验顶部配置和命令行覆盖值，避免无效训练启动。"""
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs和batch_size必须为正整数")
    if not 0.0 <= args.hit_safety_v < klotski.OUTPUT_TOLERANCE_V:
        raise ValueError("命中损失安全窗口必须大于等于 0 V 且小于正式判定容差")
    if type(TRAIN_MAX_SOLVE_STEPS) is not int or not MAX_SOLVE_STEPS <= TRAIN_MAX_SOLVE_STEPS <= 31:
        raise ValueError("训练距离上限必须介于评估距离上限与31步之间")
    if WARM_START_CHECKPOINT and TABLE_FEATURE_INIT_CANDIDATES:
        raise ValueError("加载初始模型时需关闭训练表初值校准")
    if TABLE_FEATURE_INIT_CANDIDATES:
        raise ValueError("三层平移基函数网络需关闭两层支路初值校准（设为0）")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        raise ValueError("learning_rate必须是有限正数")
    if not 0.0 <= args.adam_beta1 < 1.0 or not 0.0 <= args.adam_beta2 < 1.0:
        raise ValueError("Adam beta1和beta2必须位于[0,1)范围")
    if not math.isfinite(args.adam_epsilon) or args.adam_epsilon <= 0.0:
        raise ValueError("Adam epsilon必须是有限正数")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0.0:
        raise ValueError("weight_decay必须是有限非负数")
    if args.lr_patience <= 0:
        raise ValueError("lr_patience必须为正整数")
    if not 0.0 < args.lr_reduction_factor < 1.0:
        raise ValueError("lr_reduction_factor必须位于(0,1)范围")
    if not math.isfinite(args.min_learning_rate) or args.min_learning_rate <= 0.0:
        raise ValueError("min_learning_rate必须是有限正数")
    if args.min_learning_rate > args.learning_rate:
        raise ValueError("min_learning_rate不能大于初始learning_rate")
    if not math.isfinite(INPUT_LEVEL_LEARNING_RATE) or INPUT_LEVEL_LEARNING_RATE < 0:
        raise ValueError("输入电压表学习率必须为有限非负数")
    if INPUT_LEVEL_LEARNING_RATE != 0:
        raise ValueError("各层压缩系数按固定位置电压设计；INPUT_LEVEL_LEARNING_RATE必须为0")
    if not 0.0 <= FULL_PLAN_WINDOW_WEIGHT <= 1.0 or not math.isfinite(FULL_PLAN_WINDOW_SCALE_V) or FULL_PLAN_WINDOW_SCALE_V <= 0:
        raise ValueError("整盘判窗权重需在0～1，窗外电压尺度需为正数")
    if not 0.0 <= args.noise_std_v <= INPUT_NOISE_LIMIT_V:
        raise ValueError(f"noise_std_v必须位于0～{INPUT_NOISE_LIMIT_V:.3f} V")
    if args.sample_limit < 0 or args.metric_interval <= 0 or args.robustness_trials <= 0:
        raise ValueError("样本上限必须非负，指标间隔和稳健性次数必须为正")
    if args.num_workers < 0:
        raise ValueError("num_workers必须是非负整数")


def percent(rate):
    """无对应目标时不显示虚假的 0% 正确率。"""
    return "无目标" if rate is None else f"{rate:.2%}"


def format_results(summary):
    """汇总保存的最佳模型，移动命中率剔除目标为 STOP 的位置。"""
    lines = [
        f"训练完成  共 {summary['epochs_completed']} 轮  最佳第 {summary['best_epoch']} 轮",
        "8 位参数结果  移动不含 STOP  实解按控制器到达目标统计",
    ]
    for label, key in (
        ("训练干净", "clean_u8"), ("训练带噪", "train_noisy_u8"),
        ("验证干净", "validation_clean_u8"), ("验证带噪", "validation_noisy_u8"),
        ("测试干净", "test_clean_u8"), ("测试带噪", "test_noisy_u8"),
    ):
        # 带噪分母为棋盘数乘以评估次数，实解和八路全对分开统计。
        m = summary[key]
        lines.append(
            f"{label}  移动 {percent(m['move_accuracy'])} ({m['move_correct']}/{m['move_count']})  "
            f"STOP {percent(m['stop_accuracy'])}  八路全对 {percent(m['full_8_accuracy'])}  "
            f"实解 {percent(m['plan_solve_rate'])} ({m['plan_solved']}/{m['sample_count']})  "
            f"MSE {m['mse_V2']:.6g} V²"
        )
        channels = zip(m["move_correct_by_channel"], m["move_count_by_channel"])
        lines.append("  第 1～8 路移动命中  " + "  ".join(
            f"{hits}/{count}" if count else "无目标" for hits, count in channels))
    lines.append(f"日志目录  {summary['log_directory']}")
    return "\n".join(lines)


def train(args):
    """执行固定监督查表拟合并保存最佳模型。"""
    torch = require_torch()
    set_random_seed(args.seed, torch)

    # device：模型计算设备；默认优先使用CUDA。
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    print("正在构造棋盘监督查表…", flush=True)
    table = build_supervision_table(torch, args.sample_limit, seed=args.seed)
    model = klotski.make_model(input_levels_v=INPUT_POSITION_LEVELS_V).to(device)
    init_generator = None
    if args.init_seed is not None:
        init_generator = torch.Generator(device=device).manual_seed(args.init_seed)
    # 打破同层连接的初始对称性；有效电阻仍通过 sigmoid 限制在0～1 kΩ。
    with torch.no_grad():
        for layer in model.layers:
            layer.resistance_logits.normal_(mean=0.0, std=WEIGHT_INIT_LOGIT_STD, generator=init_generator)
        if HIDDEN_DIAGONAL_INIT:
            for layer in model.layers[:-1]:
                layer.resistance_logits.sub_(3.5)
                # 对所有五条基函数同时增强输入/输出同编号的连接。
                diagonal = torch.eye(klotski.NODE_COUNT, device=device).unsqueeze(-1)
                layer.resistance_logits.add_(7.0 * diagonal)
                layer.bias_logits.fill_(math.log(0.4 / 0.6))
    # 在任何加噪前按棋盘身份划分，三个集合互不重叠。
    all_table = table
    # basic_indices：对评估步数范围内的棋盘作基础划分。
    basic_indices = (all_table["shortest_steps"] <= MAX_SOLVE_STEPS).nonzero().flatten()
    extra_indices = (all_table["shortest_steps"] > MAX_SOLVE_STEPS).nonzero().flatten()
    sample_count = len(basic_indices)
    basic_train_count, val_count, test_count = split_sizes(sample_count)
    train_count = basic_train_count + len(extra_indices)
    order = basic_indices[torch.randperm(sample_count, generator=torch.Generator().manual_seed(args.seed))]
    def subset(indices):
        return {key: value[indices] if isinstance(value, torch.Tensor) else value
                for key, value in all_table.items()}
    train_indices = torch.cat((order[:basic_train_count], extra_indices))
    val_indices = order[basic_train_count:basic_train_count + val_count]
    test_indices = order[basic_train_count + val_count:]
    table, validation, testing = [subset(ids) for ids in (train_indices, val_indices, test_indices)]
    if WARM_START_CHECKPOINT:
        # 来源模型连同数据划分一起读取，防止把验证或测试盘的训练参数带入。
        source_path = Path(WARM_START_CHECKPOINT).resolve()
        source_split = torch.load(source_path.parent / "data_split.pt", map_location="cpu", weights_only=True)
        source_boards = {tuple(board) for board in source_split["train_boards"].tolist()}
        current_boards = {tuple(board) for board in table["boards"].tolist()}
        if not source_boards <= current_boards:
            raise ValueError("初始模型使用过当前训练集以外的棋盘")
        _source_predictor, source_model, source_checkpoint = klotski.load_predictor(source_path)
        if source_model.architecture != model.architecture:
            raise ValueError("初始模型必须采用相同的三层平移基函数结构")
        if tuple(source_checkpoint["input_levels_V"]) != tuple(INPUT_POSITION_LEVELS_V):
            raise ValueError("初始模型与本轮训练的位置电压必须一致")
        model.load_state_dict(source_model.state_dict())
    if TABLE_FEATURE_INIT_CANDIDATES:
        initialize_from_training_table(model, table, args, device, torch)
    split_path = args.run_dir / "data_split.pt"
    torch.save({"train_boards": table["boards"], "validation_boards": validation["boards"],
                "test_boards": testing["boards"], "seed": args.seed}, split_path)
    write_json(args.run_dir / "data_split.json", {
        "train": train_count, "validation": val_count, "test": test_count,
        "eligible_boards": all_table["eligible_boards"],
        "max_solve_steps": MAX_SOLVE_STEPS,
        "train_max_solve_steps": TRAIN_MAX_SOLVE_STEPS,
        "extra_training_boards": len(extra_indices),
        "counts_by_shortest_steps": {
            name: {steps: group["shortest_steps"].tolist().count(steps)
                   for steps in range(1, TRAIN_MAX_SOLVE_STEPS + 1)}
            for name, group in (("train", table), ("validation", validation), ("test", testing))
        },
        "split_before_noise": True, "sample_weight": "equal",
        "split_sha256": klotski._file_sha256(split_path),
    })
    metrics_path = args.run_dir / "metrics.jsonl"

    if sum(parameter.numel() for parameter in model.parameters()) != klotski.MODEL_PARAMETER_COUNT:
        raise RuntimeError(f"模型可训练参数必须为{klotski.MODEL_PARAMETER_COUNT}")
    if len(model.layers) != klotski.MODEL_LAYERS:
        raise RuntimeError(f"训练模型必须为{klotski.MODEL_LAYERS}层")

    write_json(args.run_dir / "run_info.json", {
        "device": str(device),
        "supervision_rows": len(table["clean_inputs_V"]),
        "full_distance_table_size": table["full_distance_table_size"],
        "trainable_parameters": klotski.MODEL_PARAMETER_COUNT,
        "layers": klotski.MODEL_LAYERS,
        "parameters_per_layer": klotski.PARAMETERS_PER_LAYER,
        "noise_std_V": args.noise_std_v,
        "noise_hard_limit_V": INPUT_NOISE_LIMIT_V,
    })

    print(f"棋盘划分  训练 {train_count}  验证 {val_count}  测试 {test_count}  "
          f"每轮更新 {math.ceil(train_count / args.batch_size)} 次", flush=True)
    print(f"命中损失安全区 ±{1000 * args.hit_safety_v:g} mV  "
          f"判窗损失 ±{1000 * DECODE_MARGIN_RATIO * klotski.OUTPUT_TOLERANCE_V:g} mV  "
          f"正式判定 ±{1000 * klotski.OUTPUT_TOLERANCE_V:g} mV", flush=True)
    if args.dry_run:
        dry_run(args, table, model, device, torch)
        return
    # 创建TensorBoard日志写入器；每个训练目录对应一个独立可视化run。
    writer = None
    if args.tensorboard_enabled:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise RuntimeError("启用TensorBoard需要安装tensorboard") from error
        tensorboard_dir = args.run_dir / "tensorboard"
        writer = SummaryWriter(
            log_dir=str(tensorboard_dir),
            flush_secs=args.tensorboard_flush_seconds,
            filename_suffix=f"_{args.run_name}",
        )
        args.tensorboard_writer = writer
        writer.add_text(
            "Run/configuration",
            "```json\n"
            + json.dumps({
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
                if key != "tensorboard_writer"
            }, ensure_ascii=False, indent=2)
            + "\n```",
            0,
        )
        writer.add_scalar("Data/supervision_rows", len(table["clean_inputs_V"]), 0)
        writer.add_scalar("Model/trainable_parameters", klotski.MODEL_PARAMETER_COUNT, 0)
        tensorboard_log_parameters(writer, model, 0, args.quantized_training)
        writer.flush()
        print(f"TensorBoard事件目录：{tensorboard_dir.resolve()}", flush=True)

    columns = (table["clean_inputs_V"], table["targets_V"])
    position_gap_logits = None
    if INPUT_LEVEL_LEARNING_RATE:
        initial_v = torch.tensor(INPUT_POSITION_LEVELS_V, device=device)
        sorted_v, indices = initial_v.sort()
        inverse = indices.argsort()
        # 每档和输入两端均为完整的±0.01 V噪声范围留出间隔。
        edge_v = INPUT_NOISE_LIMIT_V + 1e-5
        minimum_gap_v = 2 * edge_v
        extra_gaps_v = torch.cat((sorted_v[:1] - edge_v,
                                  sorted_v.diff() - minimum_gap_v,
                                  1.0 - edge_v - sorted_v[-1:]))
        if bool((extra_gaps_v < 0).any()):
            raise ValueError("可训练位置电压需要为有界噪声预留间隔")
        free_span_v = 1.0 - 2 * edge_v - (len(initial_v) - 1) * minimum_gap_v
        position_gap_logits = torch.nn.Parameter(extra_gaps_v.clamp_min(1e-7).log())
        fixed_v = edge_v + torch.arange(len(initial_v), device=device) * minimum_gap_v

        def position_levels_v():
            sorted_levels_v = fixed_v + free_span_v * position_gap_logits.softmax(dim=0)[:-1].cumsum(dim=0)
            return sorted_levels_v[inverse]

        position_indices = [group["boards"].argsort(dim=1)[:, 1:] for group in (table, validation, testing)]
        columns += (position_indices[0],)
    dataset = torch.utils.data.TensorDataset(*columns)

    # loader：每轮打乱读取顺序，但不改变任一监督表目标。
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=loader_generator,
    )

    # 保留模型以logit保存参数的格式；可选地在归一化物理坐标中优化。
    model_parameters = tuple(model.parameters())
    optimizer_parameters = model_parameters
    # 给logit转换保留有限边界；8位前向仍可得到精确的0和1。
    physical_edge = 1e-5
    if UPDATE_PHYSICAL_PARAMETERS:
        optimizer_parameters = tuple(
            torch.nn.Parameter(p.detach().sigmoid().clamp(physical_edge, 1.0 - physical_edge))
            for p in model_parameters
        )
        with torch.no_grad():
            for raw, physical in zip(model_parameters, optimizer_parameters):
                raw.copy_(physical.logit())

    optimizer = torch.optim.Adam(
        optimizer_parameters,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )

    if position_gap_logits is not None:
        optimizer.add_param_group({"params": [position_gap_logits], "lr": INPUT_LEVEL_LEARNING_RATE,
                                   "weight_decay": 0.0})

    # scheduler：监督表MSE停止改善时降低学习率。
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_reduction_factor,
        patience=args.lr_patience,
        min_lr=args.min_learning_rate,
    )

    best_key = None
    best_state = None
    best_input_levels_v = INPUT_POSITION_LEVELS_V
    best_epoch = 0
    stale_evaluations = 0
    last_clean_metrics = None
    last_robust_metrics = None
    started = time.time()
    voltage_span_v = max(klotski.OUTPUT_LEVELS_V) - min(klotski.OUTPUT_LEVELS_V)

    print(json.dumps({
        "supervision_rows": len(dataset),
        "full_distance_table_size": table["full_distance_table_size"],
        "device": str(device),
        "run_name": args.run_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "adam_betas": [args.adam_beta1, args.adam_beta2],
        "adam_epsilon": args.adam_epsilon,
        "weight_decay": args.weight_decay,
        "lr_patience": args.lr_patience,
        "lr_reduction_factor": args.lr_reduction_factor,
        "min_learning_rate": args.min_learning_rate,
        "input_noise_std_V": args.noise_std_v,
        "input_noise_hard_limit_V": INPUT_NOISE_LIMIT_V,
        "metric_interval": args.metric_interval,
        "robustness_trials": args.robustness_trials,
        "quantized_training": args.quantized_training,
        "layers": klotski.MODEL_LAYERS,
        "parameters_per_layer": klotski.PARAMETERS_PER_LAYER,
        "trainable_parameters": klotski.MODEL_PARAMETER_COUNT,
    }, ensure_ascii=False), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        squared_error_sum = 0.0
        value_count = 0
        epoch_noise_max_abs_v = 0.0

        for batch in loader:
            clean_input_v, target_v = batch[:2]
            # clean_input_v：监督表中的干净输入，单位V。
            if position_gap_logits is not None:
                clean_input_v = position_levels_v()[batch[2].to(device, non_blocking=True)]
            else:
                clean_input_v = clean_input_v.to(device, non_blocking=True)

            # target_v：监督表中的8路目标动作电压，单位V。
            target_v = target_v.to(device, non_blocking=True)

            # noisy_input_v：本次优化真正送入第一层的输入，单位V。
            noisy_input_v, noise_v = add_training_noise(
                clean_input_v,
                args.noise_std_v,
                torch,
            )
            epoch_noise_max_abs_v = max(
                epoch_noise_max_abs_v,
                float(noise_v.abs().max().item()),
            )

            optimizer.zero_grad(set_to_none=True)
            if UPDATE_PHYSICAL_PARAMETERS:
                model.zero_grad(set_to_none=True)

            # prediction_v：逐层采用理论压缩系数后的8路输出，单位V。
            prediction_v = model(noisy_input_v, quantized=args.quantized_training)
            # mse：全部样本、全部8路的原始电压均方误差，单位 V²。
            error_v = prediction_v - target_v
            mse = error_v.square().mean()
            # 每盘同时惩罚超窗通道的平均误差与最大误差，优先解决拖累八路全对的输出。
            outside_v2 = (error_v.abs() - DECODE_MARGIN_RATIO * klotski.OUTPUT_TOLERANCE_V).relu().square()
            decode_loss = 0.5 * (outside_v2.mean() + outside_v2.amax(dim=1).mean())
            loss = (1.0 - DECODE_LOSS_WEIGHT) * mse + DECODE_LOSS_WEIGHT * decode_loss
            if BOARD_VOLTAGE_VARIATION_WEIGHT:
                # centered_error_v：移除各路批均值后的电压误差，单位V。
                # 对八路输出统一拟合棋盘之间的相对电压差，绝对电压仍由原损失约束。
                centered_error_v = error_v - error_v.mean(dim=0, keepdim=True)
                variation_loss_v2 = centered_error_v.square().mean()
                loss = loss + BOARD_VOLTAGE_VARIATION_WEIGHT * variation_loss_v2
            if DECODE_HIT_LOSS_WEIGHT:
                # 仅这一项使用安全区，逐盘按通道权重归一化。
                channel_loss = hit_loss_per_channel(error_v, args.hit_safety_v)
                stop_v = klotski.OUTPUT_LEVELS_V[klotski.STOP_CODE]
                channel_weight = torch.where(target_v == stop_v, 1.0, MOVE_CHANNEL_WEIGHT)
                hit_loss = (channel_loss * channel_weight).sum(dim=1) / channel_weight.sum(dim=1)
                loss = ((1.0 - DECODE_HIT_LOSS_WEIGHT) * loss / voltage_span_v ** 2
                        + DECODE_HIT_LOSS_WEIGHT * hit_loss.mean())
            if FULL_PLAN_WINDOW_WEIGHT:
                # worst_outside_v2：每盘最大窗外电压误差的平方，单位V²。
                worst_outside_v2 = outside_v2.amax(dim=1)
                # 每盘同权；平滑惩罚在窗口附近最敏感，远处的误差有界。
                plan_score_loss = (1.0 - (1.0 + worst_outside_v2 / FULL_PLAN_WINDOW_SCALE_V ** 2).reciprocal()).mean()
                scale = 1.0 if DECODE_HIT_LOSS_WEIGHT else voltage_span_v ** 2
                loss = (1.0 - FULL_PLAN_WINDOW_WEIGHT) * loss + FULL_PLAN_WINDOW_WEIGHT * scale * plan_score_loss
            loss.backward()
            if UPDATE_PHYSICAL_PARAMETERS:
                # 用sigmoid的局部导数把logit梯度换算成归一化物理梯度。
                with torch.no_grad():
                    for raw, physical in zip(model_parameters, optimizer_parameters):
                        physical.grad = raw.grad / (physical * (1.0 - physical))
            optimizer.step()
            if UPDATE_PHYSICAL_PARAMETERS:
                with torch.no_grad():
                    for raw, physical in zip(model_parameters, optimizer_parameters):
                        physical.clamp_(physical_edge, 1.0 - physical_edge)
                        raw.copy_(physical.logit())

            squared_error_sum += float(
                (prediction_v.detach() - target_v).square().sum().item()
            )
            value_count += target_v.numel()

        epoch_mse_v2 = squared_error_sum / max(value_count, 1)

        if epoch_noise_max_abs_v > INPUT_NOISE_LIMIT_V + 1e-7:
            raise RuntimeError("训练轮次中检测到超过±0.01 V的输入噪声")

        should_measure = (
            epoch == 1
            or epoch == args.epochs
            or epoch % args.metric_interval == 0
        )
        if should_measure:
            measured_levels_v = INPUT_POSITION_LEVELS_V
            if position_gap_logits is not None:
                evaluated_v = position_levels_v().detach().cpu()
                measured_levels_v = tuple(evaluated_v.tolist())
                table["clean_inputs_V"] = evaluated_v[position_indices[0]]
                validation["clean_inputs_V"] = evaluated_v[position_indices[1]]
            last_clean_metrics = evaluate_table(
                model,
                table["clean_inputs_V"],
                table["targets_V"],
                args.batch_size,
                device,
                torch,
                quantized=args.quantized_training,
            )
            last_robust_metrics = evaluate_table(
                model,
                table["clean_inputs_V"],
                table["targets_V"],
                args.batch_size,
                device,
                torch,
                quantized=args.quantized_training,
                noise_std_v=args.noise_std_v,
                trials=SELECTION_NOISE_TRIALS,
                noise_seed=args.seed + 3 if ISOLATE_TRAIN_METRIC_NOISE else None,
            )

            validation_clean = evaluate_table(
                model, validation["clean_inputs_V"], validation["targets_V"],
                args.batch_size, device, torch, quantized=True, controller_table=validation)
            validation_noisy = evaluate_table(
                model, validation["clean_inputs_V"], validation["targets_V"],
                args.batch_size, device, torch, quantized=True, controller_table=validation,
                noise_std_v=args.noise_std_v, trials=SELECTION_NOISE_TRIALS, noise_seed=args.seed + 1)
            scheduler.step(last_clean_metrics["mse_V2"] if SMALL_FIT_DIAGNOSTIC else validation_clean["mse_V2"])
            key = (
                validation_noisy["solve_within_4_rate"],
                validation_clean["solve_within_4_rate"],
                validation_clean["full_8_accuracy"],
                validation_noisy["full_8_accuracy"],
                -validation_clean["mse_V2"],
            )
            if SMALL_FIT_DIAGNOSTIC:
                # 只用移动目标选优，干净命中率相同时先比带噪命中率，再比干净移动电压MSE。
                key = (last_clean_metrics["move_accuracy"], last_robust_metrics["move_accuracy"],
                       -last_clean_metrics["move_mse_V2"])
            if best_key is None or key > best_key:
                best_key = key
                best_epoch = epoch
                best_input_levels_v = measured_levels_v
                stale_evaluations = 0
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }

            if best_epoch != epoch:
                stale_evaluations += 1
            report = {
                "validation_clean": validation_clean,
                "validation_noisy": validation_noisy,
                "input_levels_V": measured_levels_v,
                "epoch": epoch,
                "epoch_train_mse_V2": epoch_mse_v2,
                "epoch_noise_max_abs_V": epoch_noise_max_abs_v,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "clean": last_clean_metrics,
                "bounded_noise": last_robust_metrics,
                "best_epoch": best_epoch,
            }
        else:
            report = {
                "epoch": epoch,
                "epoch_train_mse_V2": epoch_mse_v2,
                "epoch_noise_max_abs_V": epoch_noise_max_abs_v,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        # 每轮完整记录到文件，终端仅在正式评估时输出关键量。
        append_json_line(metrics_path, report)
        if should_measure:
            print(
                f"第 {epoch}/{args.epochs} 轮  学习率 {report['learning_rate']:.5g}  "
                f"MSE {epoch_mse_v2:.6g} V²  噪声峰值 {epoch_noise_max_abs_v * 1000:.3f} mV  "
                f"训练移动 {percent(last_clean_metrics['move_accuracy'])}  "
                f"带噪移动 {percent(last_robust_metrics['move_accuracy'])}  "
                f"八路全对 {percent(last_clean_metrics['full_8_accuracy'])}  "
                f"验证移动 {percent(validation_clean['move_accuracy'])}  "
                f"验证实解 {percent(validation_clean['plan_solve_rate'])}  最佳第 {best_epoch} 轮",
                flush=True,
            )

        if writer is not None:
            writer.add_scalar("Train/mse_V2", epoch_mse_v2, epoch)
            writer.add_scalar("Train/noise_max_abs_V", epoch_noise_max_abs_v, epoch)
            writer.add_scalar(
                "Optimizer/learning_rate",
                optimizer.param_groups[0]["lr"],
                epoch,
            )
            if last_clean_metrics is not None and should_measure:
                for name, value in last_clean_metrics.items():
                    if isinstance(value, (int, float)):
                        writer.add_scalar(f"Clean/{name}", value, epoch)
                for name, value in last_robust_metrics.items():
                    if isinstance(value, (int, float)):
                        writer.add_scalar(f"Noisy/{name}", value, epoch)
                writer.add_scalar("Selection/best_epoch", best_epoch, epoch)
            if (
                epoch == 1
                or epoch == args.epochs
                or epoch % args.tensorboard_histogram_interval == 0
            ):
                tensorboard_log_parameters(writer, model, epoch, args.quantized_training)
            writer.flush()

        if should_measure and EARLY_STOPPING_EVALUATIONS > 0 and stale_evaluations >= EARLY_STOPPING_EVALUATIONS:
            print(f"验证指标连续{stale_evaluations}次未改善，提前停止。", flush=True)
            break

    if best_state is None:
        raise RuntimeError("训练结束但没有可保存的模型")

    model.load_state_dict(best_state)
    model.eval()
    if position_gap_logits is not None:
        selected_v = torch.tensor(best_input_levels_v, dtype=torch.float32)
        for group, indices in zip((table, validation, testing), position_indices):
            group["clean_inputs_V"] = selected_v[indices]

    clean_metrics = evaluate_table(
        model,
        table["clean_inputs_V"],
        table["targets_V"],
        args.batch_size,
        device,
        torch,
        quantized=False,
    )
    robust_metrics = evaluate_table(
        model,
        table["clean_inputs_V"],
        table["targets_V"],
        args.batch_size,
        device,
        torch,
        quantized=False,
        noise_std_v=args.noise_std_v,
        trials=args.robustness_trials,
    )
    quantized_metrics = evaluate_table(
        model,
        table["clean_inputs_V"],
        table["targets_V"],
        args.batch_size,
        device,
        torch,
        quantized=True,
        controller_table=table,
    )

    range_count = min(len(table["clean_inputs_V"]), 4096)
    range_input_v = table["clean_inputs_V"][:range_count].to(device)
    layer_ranges = inspect_physical_ranges(model, range_input_v, torch)
    elapsed_seconds = round(time.time() - started, 3)

    save_artifacts(
        model,
        best_state,
        args,
        table,
        clean_metrics,
        robust_metrics,
        quantized_metrics,
        layer_ranges,
        elapsed_seconds,
        torch,
        input_levels_v=best_input_levels_v,
    )

    heldout_metrics = {}
    for group_name, group, noise_seed in (
        ("validation", validation, args.seed + 1),
        ("test", testing, args.seed + 2),
    ):
        heldout_metrics[group_name + "_clean_u8"] = evaluate_table(
            model, group["clean_inputs_V"], group["targets_V"],
            args.batch_size, device, torch, quantized=True, controller_table=group)
        heldout_metrics[group_name + "_noisy_u8"] = evaluate_table(
            model, group["clean_inputs_V"], group["targets_V"],
            args.batch_size, device, torch, quantized=True,
            noise_std_v=args.noise_std_v, trials=args.robustness_trials,
            controller_table=group, noise_seed=noise_seed)
    trained_noise_u8 = evaluate_table(
        model, table["clean_inputs_V"], table["targets_V"], args.batch_size,
        device, torch, quantized=True, noise_std_v=args.noise_std_v,
        trials=args.robustness_trials, controller_table=table, noise_seed=args.seed + 3)
    final_summary = {
        **heldout_metrics,
        "decode_hit_safety_V": args.hit_safety_v,
        "input_levels_V": best_input_levels_v,
        "train_noisy_u8": trained_noise_u8,
        "epochs_completed": epoch,
        "split": {"train": train_count, "validation": val_count, "test": test_count},
        "status": "TRAINING_COMPLETE",
        "best_epoch": best_epoch,
        "clean_float": clean_metrics,
        "bounded_noise_float": robust_metrics,
        "clean_u8": quantized_metrics,
        "checkpoint": str(args.checkpoint.resolve()),
        "export": str(args.export.resolve()),
        "log_directory": str(args.run_dir.resolve()),
        "elapsed_seconds": elapsed_seconds,
    }
    if writer is not None:
        writer.add_scalar(
            "Final/clean_full_8_accuracy",
            clean_metrics["full_8_accuracy"],
            args.epochs,
        )
        writer.add_scalar(
            "Final/noisy_full_8_accuracy",
            robust_metrics["full_8_accuracy"],
            args.epochs,
        )
        writer.add_scalar(
            "Final/clean_u8_full_8_accuracy",
            quantized_metrics["full_8_accuracy"],
            args.epochs,
        )
        writer.add_text(
            "Final/summary",
            "```json\n" + json.dumps(final_summary, ensure_ascii=False, indent=2) + "\n```",
            args.epochs,
        )
        writer.flush()
        writer.close()
        args.tensorboard_writer = None
    write_json(args.run_dir / "summary.json", final_summary)
    # 检查点和参数导出同时记录独立评估结果。
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint["evaluation"] = final_summary
    torch.save(checkpoint, args.checkpoint)
    exported = json.loads(args.export.read_text(encoding="utf-8"))
    exported["evaluation"] = final_summary
    write_json(args.export, exported)
    result_text = format_results(final_summary)
    (args.run_dir / "结果概览.txt").write_text(result_text + "\n", encoding="utf-8")
    print(result_text, flush=True)
    return final_summary


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("必须是非负整数")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise argparse.ArgumentTypeError("必须是有限正数")
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise argparse.ArgumentTypeError("必须是有限非负数")
    return number


def open_unit_float(value):
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number < 1.0:
        raise argparse.ArgumentTypeError("必须位于[0,1)范围")
    return number


def reduction_factor(value):
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number < 1.0:
        raise argparse.ArgumentTypeError("必须位于(0,1)范围")
    return number


def bounded_noise_std(value):
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= INPUT_NOISE_LIMIT_V:
        raise argparse.ArgumentTypeError(
            f"必须位于0～{INPUT_NOISE_LIMIT_V:.3f} V"
        )
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=positive_int, default=EPOCHS)
    parser.add_argument("--batch-size", type=positive_int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=positive_float, default=LEARNING_RATE)
    parser.add_argument("--adam-beta1", type=open_unit_float, default=ADAM_BETA1)
    parser.add_argument("--adam-beta2", type=open_unit_float, default=ADAM_BETA2)
    parser.add_argument("--adam-epsilon", type=positive_float, default=ADAM_EPSILON)
    parser.add_argument("--weight-decay", type=nonnegative_float, default=WEIGHT_DECAY)
    parser.add_argument("--lr-patience", type=positive_int, default=LR_PATIENCE)
    parser.add_argument(
        "--lr-reduction-factor",
        type=reduction_factor,
        default=LR_REDUCTION_FACTOR,
    )
    parser.add_argument(
        "--min-learning-rate",
        type=positive_float,
        default=MIN_LEARNING_RATE,
    )
    parser.add_argument(
        "--noise-std-v",
        type=bounded_noise_std,
        default=INPUT_NOISE_STD_V,
        help="第一层外部输入的截断高斯标准差，单位V；硬上限固定±0.01 V",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--init-seed", type=int, default=INITIALIZATION_SEED,
                        help="独立的权重初始化种子，棋盘划分和评估噪声仍由--seed控制")
    parser.add_argument(
        "--sample-limit",
        type=nonnegative_int,
        default=SAMPLE_LIMIT,
        help="划分前总盘数，含验证和测试。默认 374 盘，训练 300 盘。0 表示全部。",
    )
    parser.add_argument(
        "--hit-safety-v", type=nonnegative_float, default=HIT_SAFETY_V,
        help="命中损失的安全区半宽，单位 V。默认 0.006，设为 0 关闭。",
    )
    parser.add_argument(
        "--metric-interval",
        type=positive_int,
        default=METRIC_INTERVAL,
    )
    parser.add_argument(
        "--robustness-trials",
        type=positive_int,
        default=ROBUSTNESS_TRIALS,
    )
    parser.add_argument("--num-workers", type=nonnegative_int, default=NUM_WORKERS)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument(
        "--log-root",
        type=Path,
        default=LOG_ROOT,
        help="每次运行建立独立子目录的日志根目录",
    )
    parser.add_argument(
        "--run-name",
        default=RUN_NAME,
        help="本次训练名称，会写入独立日志目录名",
    )
    parser.add_argument(
        "--tensorboard-only",
        action="store_true",
        help="只启动TensorBoard服务，不开始训练",
    )
    parser.add_argument("--tensorboard-host", default=TENSORBOARD_HOST)
    parser.add_argument(
        "--tensorboard-port",
        type=positive_int,
        default=TENSORBOARD_PORT,
    )
    parser.add_argument(
        "--tensorboard-enabled",
        action=argparse.BooleanOptionalAction,
        default=TENSORBOARD_ENABLED,
        help="正式训练时写入TensorBoard事件",
    )
    parser.add_argument(
        "--tensorboard-flush-seconds",
        type=positive_int,
        default=TENSORBOARD_FLUSH_SECONDS,
    )
    parser.add_argument(
        "--tensorboard-histogram-interval",
        type=positive_int,
        default=TENSORBOARD_HISTOGRAM_INTERVAL,
    )
    parser.add_argument(
        "--quantized-training",
        action=argparse.BooleanOptionalAction,
        default=QUANTIZED_TRAINING,
        help="训练前向使用8位电阻和偏置的直通估计",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=DRY_RUN,
        help="只检查监督表、噪声硬限制和模型物理前向",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_PATH,
        help="最佳模型路径；省略时保存在本次日志目录",
    )
    parser.add_argument(
        "--export",
        type=Path,
        default=EXPORT_PATH,
        help="参数JSON路径；省略时保存在本次日志目录",
    )

    args = parser.parse_args(argv)
    if args.tensorboard_only:
        try:
            if not 1 <= args.tensorboard_port <= 65535:
                raise ValueError("tensorboard-port必须位于1～65535")
            return launch_tensorboard_service(
                args.log_root,
                args.tensorboard_host,
                args.tensorboard_port,
            )
        except (ValueError, RuntimeError, OSError, TypeError) as error:
            print(f"TensorBoard启动失败：{error}", file=sys.stderr)
            return 2

    try:
        validate_training_arguments(args)
        run_directory = create_run_directory(args)
    except (ValueError, OSError) as error:
        print(f"无法初始化训练：{error}", file=sys.stderr)
        return 2

    console_path = run_directory / "console.log"
    original_stdout, original_stderr = sys.stdout, sys.stderr
    exit_code = 0
    with console_path.open("w", encoding="utf-8") as console_file:
        sys.stdout = TeeStream(original_stdout, console_file)
        sys.stderr = TeeStream(original_stderr, console_file)
        try:
            print(f"本次训练日志：{run_directory.resolve()}", flush=True)
            train(args)
        except (ValueError, RuntimeError, OSError, TypeError) as error:
            failure = {
                "status": "FAILED",
                "error": str(error),
                "failed_at": datetime.now().astimezone().isoformat(),
            }
            write_json(run_directory / "failure.json", failure)
            print(f"错误：{error}", file=sys.stderr)
            exit_code = 2
        finally:
            writer = getattr(args, "tensorboard_writer", None)
            if writer is not None:
                writer.flush()
                writer.close()
            sys.stdout, sys.stderr = original_stdout, original_stderr
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
