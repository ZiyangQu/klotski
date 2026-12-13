#!/usr/bin/env python3
"""3×3八数码华容道的三层平移基函数TD-KAN与一次8路控制协议。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import deque
from pathlib import Path


# Windows终端统一使用UTF-8，确保控制结果和错误信息可读。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


# 棋盘与动作协议：0表示空白，方向依次为空白上、下、左、右移动。
GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)
DIRECTIONS = ("U", "D", "L", "R")
OPPOSITE = (1, 0, 3, 2)
MACRO_STEPS = 4
OUTPUT_PORTS = 8
STOP_CODE = 16
MAX_ACTIONS = OUTPUT_PORTS

# 棋盘输入电压，单位V；九个位置依次编码为0.10～0.90 V。
INPUT_LEVELS_V = tuple(0.10 + 0.10 * position for position in range(9))
# 外部输入噪声硬上限，单位V；用于最后一层安全压缩系数的推导。
INPUT_NOISE_LIMIT_V = 0.01

# 17档覆盖0.10～0.74 V。动作码不变，STOP占用中间的第8档。
OUTPUT_LEVELS_V = tuple(
    0.10 + 0.04 * (code if code < 8 else code + 1)
    for code in range(STOP_CODE)
) + (0.42,)

# 输出档位的最大判决误差，单位V；超过该距离进入拒判区。
OUTPUT_TOLERANCE_V = 0.015
EPSILON = 1e-9

# 三层8→8网络；每条连接独立叠加五个固定平移的二极管基函数。
NODE_COUNT = 8
MODEL_LAYERS = 3
# 前两层与末层各自的右移量，单位V；固定器件参数，不参与训练。
BASIS_SHIFTS_V = (0.0, 0.2, 0.4, 0.6, 0.8)
FINAL_BASIS_SHIFTS_V = (0.0, 0.12, 0.24, 0.36, 0.48)
BASIS_COUNT = len(BASIS_SHIFTS_V)
PARAMETERS_PER_LAYER = NODE_COUNT * NODE_COUNT * BASIS_COUNT + NODE_COUNT
MODEL_PARAMETER_COUNT = MODEL_LAYERS * PARAMETERS_PER_LAYER
FORMAT_VERSION = 11
ARCHITECTURE = "three_layer_8x8_shifted_basis_tdkan_final_120mv"
_LEGACY_BALANCED_HIDDEN = "three_layer_8x8_shifted_basis_tdkan_balanced_hidden"
_LEGACY_THREE_LAYER_SHIFTED = "three_layer_8x8_shifted_basis_tdkan"
_LEGACY_LAST_LAYER_SCALED = "three_layer_8x8_shifted_basis_tdkan_board_scaled"
# 平移网络的结构标识与层数一一对应，用于检查点加载。
_SHIFTED_ARCHITECTURES = {
    3: ARCHITECTURE,
    5: "five_layer_8x8_shifted_basis_tdkan",
}
# 已有检查点使用独立结构标识，避免同为五层时误读权重形状。
_ARCHITECTURES_BY_LAYER_COUNT = {
    3: "three_layer_8x8_affine_diode_mlp",
    2: "two_layer_8x8_lookup_tdkan",
    5: "five_layer_8x8_lookup_tdkan",
}
# 隐藏层二极管电流通过固定1 kΩ跨阻转换为下一层电压。
ACTIVATION_TRANSIMPEDANCE_KOHM = 1.0
PROTOCOL_ID = "blank_position_four_step_single_shot_mid_stop"

# 固定器件查表的输入范围与采样定义，单位V。
DIODE_LUT_INPUT_MIN_V = 0.0
DIODE_LUT_INPUT_MAX_V = 1.0
DIODE_LUT_POINT_COUNT = 2001
DIODE_LUT_STEP_V = (DIODE_LUT_INPUT_MAX_V - DIODE_LUT_INPUT_MIN_V) / (DIODE_LUT_POINT_COUNT - 1)

# 二极管查表输出的设计范围，单位mA。
DIODE_CURRENT_MIN_MA = 0.0
DIODE_CURRENT_DESIGN_MAX_MA = 1.0

# 可训练权重的物理单位为kΩ；数值范围0～1对应0～1 kΩ。
WEIGHT_RESISTANCE_MIN_KOHM = 0.0
WEIGHT_RESISTANCE_MAX_KOHM = 1.0

# 可训练偏置的物理单位为V；数值范围0～1对应0～1 V。
BIAS_VOLTAGE_MIN_V = 0.0
BIAS_VOLTAGE_MAX_V = 1.0

# 平移网络的电压上界和固定压缩比例在读取器件曲线后计算。
LAYER_RAW_VOLTAGE_MIN_V = 0.0
# 仅用于已有检查点的查表缩放；平移网络直接使用完整0～1 V定义域。
DIODE_INPUT_SCALE = 0.4

# 二极管I–V表的唯一数据源；路径相对于本代码文件，不受启动目录影响。
DIODE_LUT_SOURCE_RELATIVE_PATH = Path("UpRampProcessed") / "mean_curve_points.csv"
DIODE_LUT_CSV_PATH = Path(__file__).resolve().parent / DIODE_LUT_SOURCE_RELATIVE_PATH


def _file_sha256(path):
    """计算曲线CSV的SHA-256，用于训练、推理和检查点一致性校验。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_diode_current_lut_ma(path=DIODE_LUT_CSV_PATH):
    """引用CSV并返回2001点二极管电流表；输入单位V，输出单位mA。"""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"找不到二极管I–V查表：{path}")

    currents_ma = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"x", "mean_y"}.issubset(reader.fieldnames or ()):
            raise RuntimeError("二极管I–V表必须包含x和mean_y两列")
        for index, row in enumerate(reader):
            try:
                voltage_v = float(row["x"])
                current_ma = float(row["mean_y"])
            except (TypeError, ValueError) as error:
                raise RuntimeError(f"二极管I–V表第{index + 2}行不是有效数字") from error

            expected_voltage_v = (
                DIODE_LUT_INPUT_MIN_V + index * DIODE_LUT_STEP_V
            )
            if not math.isfinite(voltage_v) or abs(voltage_v - expected_voltage_v) > 1e-12:
                raise RuntimeError(
                    f"二极管I–V表第{index + 2}行输入应为"
                    f"{expected_voltage_v:.10f} V，得到{voltage_v}"
                )
            if not (
                math.isfinite(current_ma)
                and DIODE_CURRENT_MIN_MA <= current_ma <= DIODE_CURRENT_DESIGN_MAX_MA
            ):
                raise RuntimeError(
                    f"二极管I–V表第{index + 2}行电流必须位于0～1 mA"
                )
            currents_ma.append(current_ma)

    if len(currents_ma) != DIODE_LUT_POINT_COUNT:
        raise RuntimeError(
            f"二极管I–V表必须恰好包含{DIODE_LUT_POINT_COUNT}点，"
            f"得到{len(currents_ma)}点"
        )
    if currents_ma[0] != 0.0:
        raise RuntimeError("二极管I–V表在0 V处的电流必须为0 mA")
    return tuple(currents_ma)


# 训练与推理引用同一个CSV得到的固定电流表，单位mA；不属于可训练参数。
DIODE_LUT_CSV_SHA256 = _file_sha256(DIODE_LUT_CSV_PATH)
DIODE_CURRENT_LUT_MA = _load_diode_current_lut_ma()
DIODE_CURRENT_MAX_MA = max(DIODE_CURRENT_LUT_MA)


def _basis_sum_lut_ma(shifts_v):
    """同一路输入的五条平移曲线叠加电流，单位mA，平移量须与电压网格对齐。"""
    offsets = tuple(round(shift / DIODE_LUT_STEP_V) for shift in shifts_v)
    if len(offsets) != BASIS_COUNT or any(
        shift < 0 or abs(shift - offset * DIODE_LUT_STEP_V) > 1e-12
        for shift, offset in zip(shifts_v, offsets)
    ):
        raise ValueError("五个平移量均须为电压网格步长的非负整数倍")
    return tuple(
        sum(DIODE_CURRENT_LUT_MA[index - offset] if index >= offset else 0.0 for offset in offsets)
        for index in range(DIODE_LUT_POINT_COUNT)
    )


_BASIS_SUM_LUT_MA = _basis_sum_lut_ma(BASIS_SHIFTS_V)
_FINAL_BASIS_SUM_LUT_MA = _basis_sum_lut_ma(FINAL_BASIS_SHIFTS_V)
BASIS_SUM_MAX_MA = max(_BASIS_SUM_LUT_MA)
FINAL_BASIS_SUM_MAX_MA = max(_FINAL_BASIS_SUM_LUT_MA)
# mA×kΩ=V；使用实际叠加上界，避免按40条支路各自峰值过度压缩。
LAYER_RAW_VOLTAGE_MAX_V = (
    NODE_COUNT * BASIS_SUM_MAX_MA * WEIGHT_RESISTANCE_MAX_KOHM + BIAS_VOLTAGE_MAX_V
)
# 固定比例压缩到0～1 V；不依赖批次、样本或训练后的权重。
LAYER_OUTPUT_DIVISOR = LAYER_RAW_VOLTAGE_MAX_V


def _basis_sum_at_voltage_ma(voltage_v, lut_ma=_BASIS_SUM_LUT_MA):
    """五条平移基函数在同一电压处的总电流，单位mA；分段线性插值。"""
    position = min(1.0, max(0.0, voltage_v)) / DIODE_LUT_STEP_V
    index = min(int(position), DIODE_LUT_POINT_COUNT - 2)
    fraction = position - index
    return lut_ma[index] + fraction * (lut_ma[index + 1] - lut_ma[index])


def _max_basis_sum_ma(lower_v, upper_v, lut_ma=_BASIS_SUM_LUT_MA):
    """分段线性函数在闭区间的最大值只可能出现在端点或网格点。"""
    start = math.ceil(lower_v / DIODE_LUT_STEP_V)
    stop = math.floor(upper_v / DIODE_LUT_STEP_V) + 1
    return max(_basis_sum_at_voltage_ma(lower_v, lut_ma), _basis_sum_at_voltage_ma(upper_v, lut_ma),
               max(lut_ma[start:stop], default=0.0))


def board_output_raw_upper_v(input_levels_v=INPUT_LEVELS_V):
    """合法棋盘及完整±0.01 V输入噪声下，逐空白位置求末层压缩前电压上界。"""
    levels_v = validate_input_levels(input_levels_v)
    if any(not INPUT_NOISE_LIMIT_V <= level <= 1.0 - INPUT_NOISE_LIMIT_V for level in levels_v):
        raise ValueError("位置电压必须为±0.01 V输入噪声留出余量")
    # 每个位置的实际输入独立落在标称电压±噪声上限内。
    currents_ma = [_max_basis_sum_ma(level - INPUT_NOISE_LIMIT_V, level + INPUT_NOISE_LIMIT_V)
                   for level in levels_v]
    bounds_v = []
    for blank in range(len(levels_v)):
        # 第一层有8个互不相同的标称位置，只缺空白位置。
        raw_v = (sum(current for index, current in enumerate(currents_ma) if index != blank)
                 * WEIGHT_RESISTANCE_MAX_KOHM + BIAS_VOLTAGE_MAX_V)
        # 第二、三层的输入范围由上一层的上界确定；前两层除数不变。
        for _ in range(2):
            upper_v = raw_v / LAYER_OUTPUT_DIVISOR
            raw_v = (NODE_COUNT * _max_basis_sum_ma(0.0, upper_v)
                     * WEIGHT_RESISTANCE_MAX_KOHM + BIAS_VOLTAGE_MAX_V)
        bounds_v.append(raw_v)
    return max(bounds_v)


def _board_output_divisor(input_levels_v):
    """末层原始电压上界向上舍入，单位V对应的固定除数，留浮点计算余量。"""
    # 默认九档下理论上界10.9585494463 V，实际除数10.9586。
    return math.ceil((board_output_raw_upper_v(input_levels_v) + 1e-5) * 10000.0) / 10000.0


def _min_basis_sum_ma(lower_v, upper_v):
    """外部输入噪声区间内五条基函数叠加电流的最小值，单位mA。"""
    start = math.ceil(lower_v / DIODE_LUT_STEP_V)
    stop = math.floor(upper_v / DIODE_LUT_STEP_V) + 1
    return min(_basis_sum_at_voltage_ma(lower_v), _basis_sum_at_voltage_ma(upper_v),
               min(_BASIS_SUM_LUT_MA[start:stop], default=math.inf))


def _raw_voltage_upper_from_input_upper_v(input_upper_v, lut_ma=_BASIS_SUM_LUT_MA):
    """隐藏层各路输入均在[0, input_upper_v]时，单路求和电压的上界，单位V。"""
    return (NODE_COUNT * _max_basis_sum_ma(0.0, input_upper_v, lut_ma)
            * WEIGHT_RESISTANCE_MAX_KOHM + BIAS_VOLTAGE_MAX_V)


def _round_up_divisor(raw_upper_v):
    """向上舍入至四位小数，同时留出1e-5的数值计算余量。"""
    return math.ceil((raw_upper_v + 1e-5) * 10000.0) / 10000.0


def balanced_hidden_scaling(input_levels_v=INPUT_LEVELS_V, *, architecture=ARCHITECTURE):
    """均衡前两层压缩：求保持两层不越界的最小公共除数，末层另算。"""
    levels_v = validate_input_levels(input_levels_v)
    if any(not INPUT_NOISE_LIMIT_V <= level <= 1.0 - INPUT_NOISE_LIMIT_V for level in levels_v):
        raise ValueError("位置电压必须为±0.01 V输入噪声留出余量")
    # 对每个空白位置，其余8个标称位置对应的电流独立取区间极值。
    def first_layer_raw_extreme_v(extreme):
        currents_ma = [extreme(v - INPUT_NOISE_LIMIT_V, v + INPUT_NOISE_LIMIT_V) for v in levels_v]
        return [sum(i_ma for index, i_ma in enumerate(currents_ma) if index != blank)
                * WEIGHT_RESISTANCE_MAX_KOHM + BIAS_VOLTAGE_MAX_V
                for blank in range(len(levels_v))]

    raw1_max_v = max(first_layer_raw_extreme_v(_max_basis_sum_ma))
    # 公共隐藏层除数C须同时满足C>=raw1_max和C>=raw2_max(raw1_max/C)。
    # raw2_max随C增大单调不增，因此可二分求最小安全的公共除数。
    lower, upper = raw1_max_v, LAYER_OUTPUT_DIVISOR
    for _ in range(60):
        candidate = (lower + upper) / 2.0
        if _raw_voltage_upper_from_input_upper_v(raw1_max_v / candidate) <= candidate:
            upper = candidate
        else:
            lower = candidate
    hidden_divisor = _round_up_divisor(upper)
    raw2_max_v = _raw_voltage_upper_from_input_upper_v(raw1_max_v / hidden_divisor)
    # 末层曲线在区间内部也可能出现峰值，须在第二层可达范围内取最大值。
    final_lut_ma = _FINAL_BASIS_SUM_LUT_MA if architecture == ARCHITECTURE else _BASIS_SUM_LUT_MA
    raw3_max_v = _raw_voltage_upper_from_input_upper_v(raw2_max_v / hidden_divisor, final_lut_ma)
    final_divisor = _round_up_divisor(raw3_max_v)

    # 最不利输入：各噪声区间取叠加电流最小值，再取九种空白中的最小值。
    # 由于各输出可独立设置电阻和偏置，单棋盘可覆盖0至其最大值。
    # 此检查保证高档位对每个输入都可达，不代表同一套参数能拟合所有棋盘。
    raw1_worst_v = min(first_layer_raw_extreme_v(_min_basis_sum_ma))
    raw2_worst_v = _raw_voltage_upper_from_input_upper_v(raw1_worst_v / hidden_divisor)
    raw3_worst_v = _raw_voltage_upper_from_input_upper_v(raw2_worst_v / hidden_divisor, final_lut_ma)
    worst_reachable_v = raw3_worst_v / final_divisor
    if worst_reachable_v < max(OUTPUT_LEVELS_V):
        raise ValueError("当前输入电压表的均衡隐藏层设计无法保证最高动作档位可达")
    return {
        "layer_output_divisors": (hidden_divisor, hidden_divisor, final_divisor),
        "layer_raw_upper_V": (raw1_max_v, raw2_max_v, raw3_max_v),
        "minimum_single_board_max_output_V": worst_reachable_v,
    }


def _is_shifted_architecture(layer_count, architecture):
    return (architecture is not None and architecture == _SHIFTED_ARCHITECTURES.get(layer_count)) or (
        layer_count == 3 and architecture in (
            _LEGACY_THREE_LAYER_SHIFTED, _LEGACY_LAST_LAYER_SCALED, _LEGACY_BALANCED_HIDDEN
        )
    )


def _uses_per_layer_divisors(architecture):
    return architecture in (ARCHITECTURE, _LEGACY_BALANCED_HIDDEN, _LEGACY_LAST_LAYER_SCALED)


def _layer_basis_shifts_v(layer_count, architecture):
    """各层固定平移量，供前向计算和模型导出共用。"""
    final_shifts_v = FINAL_BASIS_SHIFTS_V if architecture == ARCHITECTURE else BASIS_SHIFTS_V
    return (BASIS_SHIFTS_V,) * (layer_count - 1) + (final_shifts_v,)


def _layer_output_divisors(layer_count, architecture, input_levels_v):
    """各层固定压缩系数；保留历史检查点各自的增益。"""
    if architecture in (ARCHITECTURE, _LEGACY_BALANCED_HIDDEN) and layer_count == MODEL_LAYERS:
        return balanced_hidden_scaling(input_levels_v, architecture=architecture)["layer_output_divisors"]
    if architecture == _LEGACY_LAST_LAYER_SCALED and layer_count == MODEL_LAYERS:
        return (LAYER_OUTPUT_DIVISOR,) * (layer_count - 1) + (_board_output_divisor(input_levels_v),)
    return (LAYER_OUTPUT_DIVISOR if _is_shifted_architecture(layer_count, architecture) else 9.0,) * layer_count


def validate_board(board):
    """校验棋盘包含0～8且每个数字恰好出现一次。"""
    board = tuple(board)
    if len(board) != 9 or any(type(value) is not int for value in board) or set(board) != set(range(9)):
        raise ValueError("棋盘必须是0～8各一次的9个整数，0表示空白")
    return board


def solvable(board):
    """3×3棋盘去掉空白后的逆序数为偶数时可到达目标。"""
    board = validate_board(board)
    values = [value for value in board if value]
    inversions = sum(left > right for index, left in enumerate(values) for right in values[index + 1:])
    return inversions % 2 == 0


def blank_after_move(blank, direction):
    """返回空白按指定方向移动一步后的格号；越界时返回None。"""
    if type(blank) is not int or blank not in range(9):
        raise ValueError("空白位置必须是0～8整数")
    if type(direction) is not int or direction not in range(4):
        raise ValueError("方向必须是0～3整数")
    row, column = divmod(blank, 3)
    delta_row, delta_column = ((-1, 0), (1, 0), (0, -1), (0, 1))[direction]
    next_row, next_column = row + delta_row, column + delta_column
    if not (0 <= next_row < 3 and 0 <= next_column < 3):
        return None
    return next_row * 3 + next_column


def move(board, direction):
    """移动空白一步并返回新棋盘；非法越界移动返回None。"""
    board = validate_board(board)
    blank = board.index(0)
    other = blank_after_move(blank, direction)
    if other is None:
        return None
    result = list(board)
    result[blank], result[other] = result[other], result[blank]
    return tuple(result)


def build_action_tables():
    """为九个空白起点枚举不立即折返的四步宏动作。"""
    tables = []
    for blank in range(9):
        paths = []

        def extend(position, prefix):
            if len(prefix) == MACRO_STEPS:
                paths.append(prefix)
                return
            for direction in range(4):
                if prefix and direction == OPPOSITE[prefix[-1]]:
                    continue
                next_position = blank_after_move(position, direction)
                if next_position is not None:
                    extend(next_position, prefix + (direction,))

        extend(blank, ())
        tables.append(tuple(paths))
    return tuple(tables)


ACTION_TABLES = build_action_tables()


def action_steps(blank, code):
    """按宏动作开始时的空白位置查出动作码对应的四步方向。"""
    if type(blank) is not int or blank not in range(9):
        raise ValueError("空白位置必须是0～8整数")
    if type(code) is not int or code not in range(STOP_CODE + 1):
        raise ValueError("动作码必须是0～16整数，16为STOP")
    if code == STOP_CODE:
        return ()
    table = ACTION_TABLES[blank]
    if code >= len(table):
        raise ValueError(f"空白位置{blank}只有{len(table)}种动作，码{code}无效")
    return table[code]


def action_name(blank, code):
    """把位置相关动作码转成U/D/L/R方向字符串。"""
    steps = action_steps(blank, code)
    return "STOP" if not steps else "".join(DIRECTIONS[direction] for direction in steps)


def build_distances():
    """从目标反向BFS，返回全部181440个可解局面的最短基本步距离表。"""
    distances = {GOAL: 0}
    queue = deque([GOAL])
    while queue:
        board = queue.popleft()
        next_distance = distances[board] + 1
        for direction in range(4):
            next_board = move(board, direction)
            if next_board is not None and next_board not in distances:
                distances[next_board] = next_distance
                queue.append(next_board)
    return distances


def shortest_steps(board, distances):
    """按U/D/L/R固定优先级从距离表恢复唯一最短基本步路径。"""
    board = validate_board(board)
    if board not in distances:
        raise ValueError("无解局面")
    path = []
    while board != GOAL:
        for direction in range(4):
            next_board = move(board, direction)
            if next_board is not None and distances[next_board] == distances[board] - 1:
                path.append(direction)
                board = next_board
                break
        else:
            raise RuntimeError("最短距离表不完整")
    return path


def pack_steps(board, steps):
    """把最短路径每四步编码为一个位置相关宏动作码。"""
    board = validate_board(board)
    steps = tuple(steps)
    if len(steps) > MACRO_STEPS * OUTPUT_PORTS:
        raise ValueError("路径超过8路四步宏动作的编码容量")
    if any(type(direction) is not int or direction not in range(4) for direction in steps):
        raise ValueError("路径方向必须是0～3整数")
    if any(second == OPPOSITE[first] for first, second in zip(steps, steps[1:])):
        raise ValueError("最短路径不能包含立即折返")

    codes = []
    for start in range(0, len(steps), MACRO_STEPS):
        prefix = steps[start:start + MACRO_STEPS]
        table = ACTION_TABLES[board.index(0)]
        code = next((index for index, path in enumerate(table) if path[:len(prefix)] == prefix), None)
        if code is None:
            raise ValueError("路径无法在当前位置的四步动作表中编码")
        codes.append(code)
        for direction in prefix:
            if board == GOAL:
                raise ValueError("路径到达目标后仍包含移动")
            board = move(board, direction)

    if board != GOAL:
        raise ValueError("路径未到达目标")
    return codes


def encode_board(board, *, input_levels_v=INPUT_LEVELS_V):
    """把数字块1～8的位置编码为8路输入电压，单位V。"""
    board = validate_board(board)
    return [input_levels_v[board.index(tile)] for tile in range(1, 9)]


def nearest_level(value, levels, tolerance_v):
    """把0～1 V电压判为最近档位，超过容差时拒绝。"""
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("电压必须是0～1 V内的有限数")
    index = min(range(len(levels)), key=lambda position: abs(value - levels[position]))
    if abs(value - levels[index]) > tolerance_v + EPSILON:
        raise ValueError(f"电压{value:.6f} V位于拒判区")
    return index


def decode_board(voltages_v):
    """把8路位置电压解码成棋盘。"""
    if len(voltages_v) != NODE_COUNT:
        raise ValueError("输入必须包含8路电压")
    positions = [nearest_level(voltage, INPUT_LEVELS_V, 0.04) for voltage in voltages_v]
    if len(set(positions)) != NODE_COUNT:
        raise ValueError("输入电压解码得到重复占位")
    board = [0] * 9
    for tile, position in enumerate(positions, 1):
        board[position] = tile
    return validate_board(board)


def label_for(board, distances):
    """查出棋盘对应的8路目标动作电压与8路全有效监督掩码。"""
    codes = pack_steps(board, shortest_steps(board, distances))
    codes += [STOP_CODE] * (OUTPUT_PORTS - len(codes))
    voltages_v = [OUTPUT_LEVELS_V[code] for code in codes]
    return voltages_v, [1.0] * OUTPUT_PORTS


def iter_supervision_rows(distances=None):
    """逐行产生固定监督表：(棋盘、8路输入V、8路目标V、8路掩码)。"""
    distances = build_distances() if distances is None else distances
    for board in sorted(distances):
        target_v, mask = label_for(board, distances)
        yield board, tuple(encode_board(board)), tuple(target_v), tuple(mask)


def adc_quantize(value_v, step_v):
    """按给定ADC步距量化电压；step_v=0表示不量化。"""
    if not math.isfinite(step_v) or step_v < 0:
        raise ValueError("ADC步距必须是有限非负数")
    return value_v if step_v == 0 else min(1.0, max(0.0, round(value_v / step_v) * step_v))


def run_controller(board, predictor, adc_step_v=0.0, distances=None):
    """只调用一次预测器锁存8路电压，然后顺序执行全部宏动作。"""
    board = validate_board(board)
    if not solvable(board):
        raise ValueError("输入棋盘无解")

    start = board
    history = []
    visited = {board}
    predictor_calls = 0
    latched_voltages_v = []
    latched_codes = []
    audited_steps = 0
    descending_steps = 0

    def result(success, reason):
        return {
            "success": success,
            "reason": reason,
            "predictor_calls": predictor_calls,
            "actions": len(history),
            "primitive_steps": sum(len(item["states"]) for item in history),
            "start": start,
            "final": board,
            "history": history,
            "audited_proposed_steps": audited_steps,
            "descending_proposed_steps": descending_steps,
            "latched_voltages_V": latched_voltages_v,
            "latched_codes": latched_codes,
        }

    if board == GOAL:
        return result(True, "初始即目标")

    predictor_calls += 1
    try:
        # 检查点预测器使用其训练时的位置电压；普通预测器沿用默认电压。
        input_levels_v = getattr(predictor, "input_levels_v", INPUT_LEVELS_V)
        outputs_v = tuple(predictor(encode_board(board, input_levels_v=input_levels_v)))
        if len(outputs_v) != OUTPUT_PORTS:
            return result(False, "预测器必须一次返回8路输出")
        for raw_voltage_v in outputs_v:
            raw_voltage_v = float(raw_voltage_v)
            if not math.isfinite(raw_voltage_v) or not 0.0 <= raw_voltage_v <= 1.0:
                raise ValueError("预测输出必须是0～1 V内的有限数")
            measured_v = adc_quantize(raw_voltage_v, adc_step_v)
            latched_voltages_v.append(measured_v)
            latched_codes.append(nearest_level(measured_v, OUTPUT_LEVELS_V, OUTPUT_TOLERANCE_V))
    except (TypeError, ValueError) as error:
        return result(False, str(error))

    for channel, code in enumerate(latched_codes, 1):
        if code == STOP_CODE:
            return result(False, "尚未到达目标时收到STOP")
        blank = board.index(0)
        try:
            steps = action_steps(blank, code)
        except ValueError as error:
            return result(False, str(error))
        item = {
            "channel": channel,
            "blank_start": blank,
            "code": code,
            "action": action_name(blank, code),
            "voltage_V": latched_voltages_v[channel - 1],
            "states": [],
        }
        for direction in steps:
            next_board = move(board, direction)
            if next_board is None:
                return result(False, "动作表产生越界移动")
            if distances is not None:
                audited_steps += 1
                decreasing = distances[next_board] == distances[board] - 1
                descending_steps += int(decreasing)
                if not decreasing:
                    return result(False, "动作没有使最短距离减少1")
            if next_board in visited:
                return result(False, "检测到重复局面")
            if not item["states"]:
                history.append(item)
            item["states"].append(next_board)
            visited.add(next_board)
            board = next_board
            if board == GOAL:
                return result(True, "到达目标")

    return result(False, "8路输出已执行完但仍未到达目标")


def _require_torch():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("构造、训练或运行TD-KAN需要PyTorch") from error
    return torch


def make_model(*, layer_count=MODEL_LAYERS, architecture=None, input_levels_v=INPUT_LEVELS_V):
    """默认三层平移网络，共984个参数；逐层压缩为合法棋盘及±0.01 V噪声设计。"""
    if type(layer_count) is not int or layer_count not in _ARCHITECTURES_BY_LAYER_COUNT:
        raise ValueError(f"不支持的网络层数：{layer_count}")
    torch = _require_torch()
    nn = torch.nn
    architecture = architecture or (ARCHITECTURE if layer_count == MODEL_LAYERS
                                    else _ARCHITECTURES_BY_LAYER_COUNT[layer_count])
    shifted_basis = _is_shifted_architecture(layer_count, architecture)
    if not shifted_basis and architecture != _ARCHITECTURES_BY_LAYER_COUNT[layer_count]:
        raise ValueError("网络结构标识与层数不一致")
    affine_mlp = architecture == _ARCHITECTURES_BY_LAYER_COUNT[3]
    input_levels_v = validate_input_levels(input_levels_v)
    output_divisors = _layer_output_divisors(layer_count, architecture, input_levels_v)
    layer_shifts_v = _layer_basis_shifts_v(layer_count, architecture)

    class DiodeCurrentLookup(nn.Module):
        """输入0～1 V，分段线性查表输出0～1 mA二极管电流。"""

        def __init__(self):
            super().__init__()
            current_ma = torch.tensor(DIODE_CURRENT_LUT_MA, dtype=torch.float32)
            self.register_buffer("current_ma", current_ma, persistent=False)

        def forward(self, input_voltage_v):
            input_voltage_v = input_voltage_v.clamp(DIODE_LUT_INPUT_MIN_V, DIODE_LUT_INPUT_MAX_V)
            table_position = (
                (input_voltage_v - DIODE_LUT_INPUT_MIN_V)
                / (DIODE_LUT_INPUT_MAX_V - DIODE_LUT_INPUT_MIN_V)
                * (DIODE_LUT_POINT_COUNT - 1)
            )
            lower_index = table_position.floor().to(torch.long).clamp(0, DIODE_LUT_POINT_COUNT - 2)
            fraction = table_position - lower_index.to(table_position.dtype)
            lower_current_ma = self.current_ma[lower_index]
            upper_current_ma = self.current_ma[lower_index + 1]
            return lower_current_ma + fraction * (upper_current_ma - lower_current_ma)

    class TDiodeLayer(nn.Module):
        """8输入/8输出物理层：平移曲线电流乘独立电阻、求和并加偏置。"""

        def __init__(self, *, output_divisor, shifts_v, activate=False):
            super().__init__()
            self.activate = activate
            # 本层固定压缩除数；不参与训练。
            self.output_divisor = output_divisor
            # 电阻坐标轴依次为输入、输出、基函数，物理范围0～1 kΩ。
            resistance_shape = (NODE_COUNT, NODE_COUNT, BASIS_COUNT) if shifted_basis else (NODE_COUNT, NODE_COUNT)
            self.resistance_logits = nn.Parameter(torch.zeros(resistance_shape))
            self.register_buffer("basis_shifts_v", torch.tensor(shifts_v), persistent=False)
            # 原始坐标经sigmoid映射为0～1 V的8个偏置电压。
            self.bias_logits = nn.Parameter(torch.zeros(NODE_COUNT))
            self.diode_lookup = DiodeCurrentLookup()

        @staticmethod
        def _quantize_unit_interval(value, quantized):
            if not quantized:
                return value
            rounded = (value * 255.0).round() / 255.0
            return value + (rounded - value).detach() if value.requires_grad else rounded

        def effective_resistance_kohm(self, quantized=False):
            """返回0～1 kΩ的有效权重电阻。"""
            normalized = self.resistance_logits.sigmoid()
            normalized = self._quantize_unit_interval(normalized, quantized)
            return normalized * WEIGHT_RESISTANCE_MAX_KOHM

        def effective_bias_v(self, quantized=False):
            """返回0～1 V的有效偏置电压。"""
            normalized = self.bias_logits.sigmoid()
            normalized = self._quantize_unit_interval(normalized, quantized)
            return normalized * BIAS_VOLTAGE_MAX_V

        def forward(self, input_voltage_v, quantized=False, return_trace=False):
            diode_input_v = None
            # 权重电阻，单位kΩ，范围0～1 kΩ。
            resistance_kohm = self.effective_resistance_kohm(quantized)
            # 偏置电压，单位V，范围0～1 V。
            bias_voltage_v = self.effective_bias_v(quantized)
            if shifted_basis:
                # diode_input_v：[批次, 输入, 基函数]，每条曲线向右平移。
                diode_input_v = input_voltage_v.unsqueeze(-1) - self.basis_shifts_v
                # 平移曲线左侧补零；不加入任何器件噪声或中间层噪声。
                diode_current_ma = torch.where(
                    diode_input_v >= 0.0, self.diode_lookup(diode_input_v), 0.0
                )
                # 对8路输入×5条基函数求和；每个输出只加一次偏置。
                raw_voltage_v = torch.einsum("...id,iod->...o", diode_current_ma, resistance_kohm) + bias_voltage_v
                output_voltage_v = raw_voltage_v / self.output_divisor
            elif affine_mlp:
                # affine_input_v：先求和加偏置，再缩放到曲线的0～1 V定义域。
                raw_voltage_v = input_voltage_v @ (resistance_kohm / WEIGHT_RESISTANCE_MAX_KOHM) + bias_voltage_v
                affine_input_v = raw_voltage_v / self.output_divisor
                if self.activate:
                    diode_input_v = affine_input_v * DIODE_INPUT_SCALE
                    diode_current_ma = self.diode_lookup(diode_input_v)
                    output_voltage_v = diode_current_ma * ACTIVATION_TRANSIMPEDANCE_KOHM
                else:
                    diode_current_ma = torch.zeros_like(affine_input_v)
                    output_voltage_v = affine_input_v
            else:
                diode_input_v = input_voltage_v * DIODE_INPUT_SCALE
                diode_current_ma = self.diode_lookup(diode_input_v)
                raw_voltage_v = diode_current_ma @ resistance_kohm + bias_voltage_v
                output_voltage_v = raw_voltage_v / self.output_divisor
            # 新三层网络各层的0～1 V保证适用于合法棋盘及±0.01 V外部噪声。
            if return_trace:
                trace = {
                    "activation_applied": self.activate,
                    "input_voltage_V": input_voltage_v,
                    "diode_input_voltage_V": diode_input_v,
                    "diode_current_mA": diode_current_ma,
                    "resistance_kOhm": resistance_kohm,
                    "bias_voltage_V": bias_voltage_v,
                    "raw_voltage_V": raw_voltage_v,
                    "output_divisor": self.output_divisor,
                    "output_voltage_V": output_voltage_v,
                }
                return output_voltage_v, trace
            return output_voltage_v

    class LookupTDKAN(nn.Module):
        """串联多个8→8二极管查表层。"""

        def __init__(self):
            super().__init__()
            self.architecture = architecture
            self.input_levels_v = input_levels_v
            self.layers = nn.ModuleList(
                TDiodeLayer(output_divisor=divisor, shifts_v=layer_shifts_v[index],
                            activate=shifted_basis or (affine_mlp and index < layer_count - 1))
                for index, divisor in enumerate(output_divisors)
            )

        def forward(self, input_voltage_v, quantized=False, return_traces=False):
            value_v = input_voltage_v
            traces = []
            for layer in self.layers:
                if return_traces:
                    value_v, trace = layer(value_v, quantized=quantized, return_trace=True)
                    traces.append(trace)
                else:
                    value_v = layer(value_v, quantized=quantized)
            return (value_v, traces) if return_traces else value_v

    model = LookupTDKAN()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    expected_count = layer_count * (PARAMETERS_PER_LAYER if shifted_basis else NODE_COUNT * NODE_COUNT + NODE_COUNT)
    if parameter_count != expected_count:
        raise RuntimeError(f"模型参数数量错误：期望{expected_count}，得到{parameter_count}")
    return model


def validate_input_levels(input_levels_v):
    """校验并返回从左上到右下九个位置对应的输入电压，单位V。"""
    levels_v = tuple(float(level_v) for level_v in input_levels_v)
    if len(levels_v) != len(GOAL) or len(set(levels_v)) != len(GOAL):
        raise ValueError("输入编码必须为9个互不相同的位置电压")
    if not all(0.0 <= level_v <= 1.0 for level_v in levels_v):
        raise ValueError("位置电压必须位于0～1 V")
    return levels_v


def checkpoint_metadata(*, layer_count=MODEL_LAYERS, input_levels_v=INPUT_LEVELS_V, architecture=None):
    """返回训练检查点必须保存的结构与物理量元数据。"""
    input_levels_v = validate_input_levels(input_levels_v)
    architecture = architecture or (ARCHITECTURE if layer_count == MODEL_LAYERS
                                    else _ARCHITECTURES_BY_LAYER_COUNT[layer_count])
    shifted_basis = _is_shifted_architecture(layer_count, architecture)
    board_scaled = _uses_per_layer_divisors(architecture)
    metadata = {
        "format_version": (FORMAT_VERSION if architecture == ARCHITECTURE else
                           10 if architecture == _LEGACY_BALANCED_HIDDEN else
                           9 if architecture == _LEGACY_LAST_LAYER_SCALED else
                           8 if shifted_basis else 7),
        "architecture": architecture,
        "protocol_id": PROTOCOL_ID,
        "input_levels_V": list(input_levels_v),
        "output_levels_V": list(OUTPUT_LEVELS_V),
        "output_tolerance_V": OUTPUT_TOLERANCE_V,
        "topology": [NODE_COUNT] * (layer_count + 1),
        "trainable_parameter_count": layer_count * (PARAMETERS_PER_LAYER if shifted_basis else 72),
        "curve": {
            "source": DIODE_LUT_SOURCE_RELATIVE_PATH.as_posix(),
            "csv_sha256": DIODE_LUT_CSV_SHA256,
            "point_count": DIODE_LUT_POINT_COUNT,
            "input_unit": "V",
            "input_range_V": [DIODE_LUT_INPUT_MIN_V, DIODE_LUT_INPUT_MAX_V],
            "output_unit": "mA",
            "output_range_mA": [DIODE_CURRENT_MIN_MA, DIODE_CURRENT_MAX_MA],
        },
        "weight": {"unit": "kOhm", "range_kOhm": [0.0, WEIGHT_RESISTANCE_MAX_KOHM]},
        "bias": {"unit": "V", "range_V": [0.0, BIAS_VOLTAGE_MAX_V]},
        "layer_output_divisor": LAYER_OUTPUT_DIVISOR if shifted_basis else 9.0,
        "diode_input_scale": 1.0 if shifted_basis else DIODE_INPUT_SCALE,
    }
    if board_scaled:
        # 新结构用逐层除数表示，避免把隐藏层除数误用于末层。
        metadata.pop("layer_output_divisor")
        metadata["input_noise_hard_limit_V"] = INPUT_NOISE_LIMIT_V
        if architecture in (ARCHITECTURE, _LEGACY_BALANCED_HIDDEN):
            scaling = balanced_hidden_scaling(input_levels_v, architecture=architecture)
            metadata.update({
                "layer_output_divisors": list(scaling["layer_output_divisors"]),
                "layer_raw_upper_V": list(scaling["layer_raw_upper_V"]),
                "final_layer_raw_upper_V": scaling["layer_raw_upper_V"][-1],
                "minimum_single_board_max_output_V": scaling["minimum_single_board_max_output_V"],
            })
        else:
            metadata.update({
                "layer_output_divisors": list(_layer_output_divisors(layer_count, architecture, input_levels_v)),
                "final_layer_raw_upper_V": board_output_raw_upper_v(input_levels_v),
            })
    if shifted_basis:
        metadata["basis_left_extension"] = "zero"
        metadata["resistance_axes"] = ["input", "output", "basis"]
        if architecture == ARCHITECTURE:
            shifts = _layer_basis_shifts_v(layer_count, architecture)
            metadata["layer_basis_shifts_V"] = [list(row) for row in shifts]
            metadata["layer_basis_sum_max_mA"] = [BASIS_SUM_MAX_MA] * (layer_count - 1) + [FINAL_BASIS_SUM_MAX_MA]
        else:
            metadata["basis_shifts_V"] = list(BASIS_SHIFTS_V)
            metadata["basis_sum_max_mA"] = BASIS_SUM_MAX_MA
    return metadata


def export_parameters(model, destination, quantized=True, *, input_levels_v=INPUT_LEVELS_V):
    """导出模型各层的电阻、偏置及完整物理量定义。"""
    input_levels_v = validate_input_levels(input_levels_v)
    if _uses_per_layer_divisors(model.architecture) and input_levels_v != model.input_levels_v:
        raise ValueError("导出的位置电压与模型压缩系数的设计输入不一致")
    torch = _require_torch()
    layers = []
    with torch.no_grad():
        for layer_index, layer in enumerate(model.layers, 1):
            resistance_kohm = layer.effective_resistance_kohm(quantized).detach().cpu()
            bias_voltage_v = layer.effective_bias_v(quantized).detach().cpu()
            layers.append({
                "layer": layer_index,
                "output_divisor": layer.output_divisor,
                "resistance_kOhm": resistance_kohm.tolist(),
                "bias_voltage_V": bias_voltage_v.tolist(),
                "resistance_u8": (resistance_kohm / WEIGHT_RESISTANCE_MAX_KOHM * 255.0)
                .round().to(torch.int64).tolist(),
                "bias_u8": (bias_voltage_v / BIAS_VOLTAGE_MAX_V * 255.0)
                .round().to(torch.int64).tolist(),
            })
    payload = checkpoint_metadata(layer_count=len(model.layers), input_levels_v=input_levels_v,
                                  architecture=model.architecture)
    payload.update({
        "parameter_quantization": "u8" if quantized else "float",
        "layer_formula": (
            "output_V=(sum_i,sum_d(I(input_V[i]-layer_basis_shifts_V[layer-1][d])*R_kOhm[i,o,d])+bias_V[o])/layer_output_divisors[layer-1]; I(x<0)=0"
            if model.architecture == ARCHITECTURE else
            "output_V=(sum_i,sum_d(I(input_V[i]-shift_V[d])*R_kOhm[i,o,d])+bias_V[o])/layer_output_divisors[layer-1]; I(x<0)=0"
            if _uses_per_layer_divisors(model.architecture) else
            "output_V=(sum_i,sum_d(I(input_V[i]-shift_V[d])*R_kOhm[i,o,d])+bias_V[o])/layer_output_divisor; I(x<0)=0"
            if _is_shifted_architecture(len(model.layers), model.architecture) else
            "hidden_V=I((sum(input_V*weight)+bias_V)/9)*1kOhm; output_V=(sum(hidden_V*weight)+bias_V)/9; weight=R/1kOhm"
            if model.architecture == _ARCHITECTURES_BY_LAYER_COUNT[3] else
            "output_V=(sum(current_mA*resistance_kOhm)+bias_V)/9"
        ),
        "layers": layers,
        "action_tables": {
            str(blank): [action_name(blank, code) for code in range(len(table))]
            for blank, table in enumerate(ACTION_TABLES)
        },
    })
    destination = Path(destination)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def _validate_checkpoint(checkpoint):
    topology = checkpoint.get("topology")
    if not isinstance(topology, list) or len(topology) - 1 not in _ARCHITECTURES_BY_LAYER_COUNT:
        raise ValueError("检查点字段topology与受支持的网络层数不一致")
    layer_count = len(topology) - 1
    architecture = checkpoint.get("architecture")
    shifted_basis = _is_shifted_architecture(layer_count, architecture)
    if not shifted_basis and architecture != _ARCHITECTURES_BY_LAYER_COUNT[layer_count]:
        raise ValueError("检查点网络结构标识与层数不一致")
    metadata = checkpoint_metadata(layer_count=layer_count, architecture=architecture,
                                   input_levels_v=checkpoint.get("input_levels_V", INPUT_LEVELS_V))
    for key in (
        "format_version",
        "architecture",
        "protocol_id",
        "output_levels_V",
        "output_tolerance_V",
        "topology",
        "trainable_parameter_count",
    ):
        if checkpoint.get(key) != metadata[key]:
            raise ValueError(f"检查点字段{key}与当前网络定义不一致")
    divisor_keys = ("layer_output_divisors", "final_layer_raw_upper_V", "input_noise_hard_limit_V") \
        if _uses_per_layer_divisors(architecture) else ("layer_output_divisor",)
    if architecture in (ARCHITECTURE, _LEGACY_BALANCED_HIDDEN):
        divisor_keys += ("layer_raw_upper_V", "minimum_single_board_max_output_V")
    for key in ("curve", "weight", "bias", "diode_input_scale", *divisor_keys):
        if checkpoint.get(key) != metadata[key]:
            raise ValueError(f"检查点字段{key}与当前物理定义或I–V表不一致")
    if shifted_basis:
        basis_keys = (("layer_basis_shifts_V", "layer_basis_sum_max_mA") if architecture == ARCHITECTURE
                      else ("basis_shifts_V", "basis_sum_max_mA"))
        for key in ("basis_left_extension", "resistance_axes", *basis_keys):
            if checkpoint.get(key) != metadata[key]:
                raise ValueError(f"检查点字段{key}与平移基函数定义不一致")
    if "state_dict" not in checkpoint:
        raise ValueError("检查点缺少state_dict")
    return layer_count


def load_predictor(path, quantized=False):
    """加载检查点并返回一次8路预测函数、模型和检查点。"""
    torch = _require_torch()
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    layer_count = _validate_checkpoint(checkpoint)
    input_levels_v = validate_input_levels(checkpoint.get("input_levels_V", INPUT_LEVELS_V))
    model = make_model(layer_count=layer_count, architecture=checkpoint["architecture"],
                       input_levels_v=input_levels_v)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    def predict(input_voltages_v):
        tensor = torch.tensor([input_voltages_v], dtype=torch.float32)
        with torch.no_grad():
            return model(tensor, quantized=quantized)[0].tolist()

    predict.input_levels_v = input_levels_v
    return predict, model, checkpoint


def self_test(exhaustive=False, check_model=False):
    """验证固定LUT、动作协议、监督表和可选网络物理范围。"""
    assert DIODE_LUT_POINT_COUNT == len(DIODE_CURRENT_LUT_MA) == 2001
    assert abs(DIODE_LUT_STEP_V - 0.0005) < 1e-15
    assert DIODE_CURRENT_LUT_MA[0] == 0.0
    assert 0.9864 < DIODE_CURRENT_MAX_MA < 0.9866
    assert DIODE_CURRENT_MIN_MA <= min(DIODE_CURRENT_LUT_MA)
    assert DIODE_CURRENT_MAX_MA <= DIODE_CURRENT_DESIGN_MAX_MA
    assert MODEL_LAYERS == 3
    assert MODEL_PARAMETER_COUNT == 984
    assert PARAMETERS_PER_LAYER == 328
    assert [len(table) for table in ACTION_TABLES] == [16, 14, 16, 14, 16, 14, 16, 14, 16]
    assert OUTPUT_LEVELS_V[STOP_CODE] == 0.42
    assert len(set(OUTPUT_LEVELS_V)) == 17
    for code, voltage_v in enumerate(OUTPUT_LEVELS_V):
        for offset_v in (-OUTPUT_TOLERANCE_V, 0.0, OUTPUT_TOLERANCE_V):
            assert nearest_level(voltage_v + offset_v, OUTPUT_LEVELS_V, OUTPUT_TOLERANCE_V) == code

    distances = build_distances()
    assert len(distances) == 181440
    assert max(distances.values()) == 31
    hardest = (8, 6, 7, 2, 5, 4, 3, 0, 1)
    assert distances[hardest] == 31
    target_v, mask = label_for(hardest, distances)
    assert mask == [1.0] * OUTPUT_PORTS
    outcome = run_controller(hardest, lambda _: target_v, distances=distances)
    assert outcome["success"]
    assert outcome["primitive_steps"] == 31
    assert outcome["actions"] == 8
    assert outcome["predictor_calls"] == 1

    checked = 0
    if exhaustive:
        for board, distance in distances.items():
            target_v, _ = label_for(board, distances)
            outcome = run_controller(board, lambda _, values=target_v: values, distances=distances)
            assert outcome["success"]
            assert outcome["primitive_steps"] == distance
            assert outcome["predictor_calls"] == int(board != GOAL)
            checked += 1

    if check_model:
        torch = _require_torch()
        model = make_model()
        assert sum(parameter.numel() for parameter in model.parameters()) == MODEL_PARAMETER_COUNT
        sample = torch.tensor([encode_board(GOAL)], dtype=torch.float32)
        with torch.no_grad():
            output_v, traces = model(sample, quantized=False, return_traces=True)
        assert output_v.shape == (1, OUTPUT_PORTS)
        assert len(traces) == MODEL_LAYERS
        for trace in traces:
            assert bool((trace["diode_current_mA"] >= 0.0).all())
            assert bool((trace["diode_current_mA"] <= DIODE_CURRENT_DESIGN_MAX_MA).all())
            assert bool((trace["resistance_kOhm"] >= 0.0).all())
            assert bool((trace["resistance_kOhm"] <= WEIGHT_RESISTANCE_MAX_KOHM).all())
            assert bool((trace["bias_voltage_V"] >= 0.0).all())
            assert bool((trace["bias_voltage_V"] <= BIAS_VOLTAGE_MAX_V).all())
            assert bool((trace["raw_voltage_V"] >= LAYER_RAW_VOLTAGE_MIN_V).all())
            assert bool((trace["raw_voltage_V"] <= LAYER_RAW_VOLTAGE_MAX_V).all())
            assert bool((trace["output_voltage_V"] >= 0.0).all())
            assert bool((trace["output_voltage_V"] <= 1.0).all())

    print(json.dumps({
        "status": "PASS",
        "lut_points": DIODE_LUT_POINT_COUNT,
        "lut_current_max_mA": DIODE_CURRENT_MAX_MA,
        "solvable_boards": len(distances),
        "maximum_primitive_distance": max(distances.values()),
        "exhaustive_boards_checked": checked,
        "model_checked": check_model,
    }, ensure_ascii=False, indent=2))


def solve(args):
    """使用精确监督表或已训练网络产生一次8路输出并执行。"""
    board = validate_board(args.board)
    if not solvable(board):
        raise ValueError("输入棋盘无解")
    if args.mode == "oracle":
        distances = build_distances()
        predictor = lambda _: label_for(board, distances)[0]
    else:
        distances = None
        predictor, _, _ = load_predictor(args.checkpoint, quantized=args.quantized)
    outcome = run_controller(board, predictor, adc_step_v=args.adc_step_v, distances=distances)
    print(json.dumps(outcome, ensure_ascii=False, indent=2))
    return 0 if outcome["success"] else 2


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("必须是有限非负数")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("self-test", help="验证LUT、动作协议和网络结构")
    command.add_argument("--exhaustive", action="store_true", help="穷举全部181440个可解棋盘")
    command.add_argument("--model", action="store_true", help="同时检查三层平移基函数网络物理前向")

    command = commands.add_parser("solve", help="产生并执行一次8路完整控制计划")
    command.add_argument("--board", nargs=9, type=int, required=True)
    command.add_argument("--mode", choices=("oracle", "network"), default="oracle")
    command.add_argument("--checkpoint", type=Path, default=Path("klotski_checkpoint.pt"))
    command.add_argument("--quantized", action="store_true", help="使用8位电阻和偏置参数")
    command.add_argument("--adc-step-v", type=nonnegative_float, default=0.0)

    args = parser.parse_args(argv)
    try:
        if args.command == "self-test":
            self_test(exhaustive=args.exhaustive, check_model=args.model)
            return 0
        return solve(args)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

