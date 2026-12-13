"""平移基函数的数值、梯度、物理边界及参数文件一致性检查。

运行：python -B -m unittest test_shifted_basis -v
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch

import klotski_code as code
import training


class ShiftedBasisTest(unittest.TestCase):
    def test_hit_safety_only_affects_hit_penalty(self):
        # 误差覆盖安全区两端、区内、区外和正式判定之外，单位 V。
        error_v = torch.tensor([-0.021, -0.006, 0.003, 0.006, 0.021],
                               dtype=torch.float64, requires_grad=True)
        penalty = training.hit_loss_per_channel(error_v, 0.006)
        torch.testing.assert_close(penalty, error_v.new_tensor([0.5, 0., 0., 0., 0.5]))
        penalty.sum().backward()
        self.assertTrue(bool((error_v.grad[1:4] == 0).all()))
        self.assertLess(error_v.grad[0].item(), 0)
        self.assertGreater(error_v.grad[-1].item(), 0)
        # 关闭安全区时与原公式完全相同，正式容差和额外的判窗损失仍独立。
        expected = 1 - (1 + (error_v / 0.015).square()).reciprocal()
        torch.testing.assert_close(training.hit_loss_per_channel(error_v, 0), expected)
        self.assertAlmostEqual(code.OUTPUT_TOLERANCE_V, 0.015)
        self.assertAlmostEqual(training.DECODE_MARGIN_RATIO * code.OUTPUT_TOLERANCE_V, 0.012)

    def test_difficulty_sample_with_short_first_band(self):
        # 模拟第一档只有 30 盘，其他档各有 60 盘，检查取满后无重复。
        distances = {(band, row): 4 * band + 1 for band in range(8)
                     for row in range(30 if band == 0 else 60)}
        boards = training.sample_by_difficulty(list(distances), distances, 374)
        self.assertEqual(len(boards), 374)
        self.assertEqual(len(set(boards)), 374)
        counts = [sum(b == band for b, _ in boards) for band in range(8)]
        self.assertEqual(counts[0], 30)
        self.assertLessEqual(max(counts[1:]) - min(counts[1:]), 1)
        self.assertEqual(training.split_sizes(len(boards)), (300, 37, 37))
        self.assertEqual(training.split_sizes(32), (26, 3, 3))

    def test_shift_matches_original_curve(self):
        model = code.make_model()
        self.assertEqual(code.BASIS_SHIFTS_V, (0.0, 0.2, 0.4, 0.6, 0.8))
        self.assertEqual(code.FINAL_BASIS_SHIFTS_V, (0.0, 0.12, 0.24, 0.36, 0.48))
        shifts_by_layer = (code.BASIS_SHIFTS_V, code.BASIS_SHIFTS_V, code.FINAL_BASIS_SHIFTS_V)
        # 电压网格包含边界及每个平移起点，单位V。
        grid_v = torch.linspace(0.0, 1.0, 2001)
        inputs_v = grid_v[:, None].expand(-1, code.NODE_COUNT)
        original_ma = torch.tensor(code.DIODE_CURRENT_LUT_MA)
        for index, (layer, shifts) in enumerate(zip(model.layers, shifts_by_layer), 1):
            with self.subTest(layer=index):
                _, trace = layer(inputs_v, return_trace=True)
                currents_ma = trace["diode_current_mA"][:, 0]
                for basis, shift_v in enumerate(shifts):
                    offset = round(shift_v / code.DIODE_LUT_STEP_V)
                    expected_ma = torch.zeros_like(grid_v)
                    expected_ma[offset:] = original_ma[:len(grid_v) - offset]
                    torch.testing.assert_close(currents_ma[:, basis], expected_ma, atol=2e-6, rtol=2e-5)

    @torch.no_grad()
    def test_only_output_layer_changes_for_identical_parameters(self):
        current = code.make_model()
        previous = code.make_model(architecture=code._LEGACY_BALANCED_HIDDEN)
        current.load_state_dict(previous.state_dict())
        # 同一组参数和九种空白位置下，前两层的电压须完全一致。
        levels_v = torch.tensor(code.INPUT_LEVELS_V)
        inputs_v = torch.stack([levels_v[torch.arange(9) != blank] for blank in range(9)])
        for quantized in (False, True):
            output, traces = current(inputs_v, quantized=quantized, return_traces=True)
            reference, old_traces = previous(inputs_v, quantized=quantized, return_traces=True)
            for index in (0, 1):
                torch.testing.assert_close(traces[index]["output_voltage_V"],
                                           old_traces[index]["output_voltage_V"], rtol=0, atol=0)
            self.assertFalse(torch.allclose(output, reference))

    def test_independent_connection_weights_and_bias(self):
        layer = code.make_model().layers[0]
        self.assertEqual(tuple(layer.resistance_logits.shape), (8, 8, 5))
        with torch.no_grad():
            layer.resistance_logits.fill_(-100.0)
            layer.bias_logits.fill_(-100.0)
            # 仅输入2到输出3的第4条基函数导通，电阻1 kΩ。
            layer.resistance_logits[2, 3, 4] = 100.0
            # 输出5只由1 V偏置驱动。
            layer.bias_logits[5] = 100.0
        inputs_v = torch.full((2, 8), 0.95)
        output_v = layer(inputs_v)
        expected_v = torch.zeros_like(output_v)
        expected_v[:, 3] = layer.diode_lookup(inputs_v[:, 2] - 0.8) / layer.output_divisor
        expected_v[:, 5] = 1.0 / layer.output_divisor
        torch.testing.assert_close(output_v, expected_v)

    def test_fixed_compression_bound(self):
        # 任意八路均为1 V不属于合法棋盘输入；旧全域缩放仍保证此范围。
        layer = code.make_model(architecture=code._LEGACY_THREE_LAYER_SHIFTED).layers[0]
        with torch.no_grad():
            layer.resistance_logits.fill_(100.0)
            layer.bias_logits.fill_(100.0)
            grid_v = torch.linspace(0.0, 1.0, 2001)[:, None].expand(-1, 8)
            output_v = layer(grid_v)
        self.assertLessEqual(float(output_v.max()), 1.0 + 1e-6)
        self.assertAlmostEqual(float(output_v.max()), 1.0, places=5)

    def test_board_scaled_last_layer_bound_and_reachability(self):
        model = code.make_model(architecture=code._LEGACY_LAST_LAYER_SCALED)
        # 末层采用实际棋盘及±0.01 V噪声的理论上界；隐藏层不变。
        self.assertAlmostEqual(code.board_output_raw_upper_v(), 10.958549446253953, places=9)
        self.assertEqual([layer.output_divisor for layer in model.layers],
                         [code.LAYER_OUTPUT_DIVISOR, code.LAYER_OUTPUT_DIVISOR, 10.9586])
        # 合法棋盘、各档区间端点噪声：最大电阻/偏置和随机参数都不越界。
        grid_v = torch.tensor(code.INPUT_LEVELS_V)
        boards_v = torch.stack([grid_v[torch.arange(9) != blank] for blank in range(9)])
        signs = torch.tensor([[(-1.0 if (mask >> bit) & 1 else 1.0) for bit in range(8)]
                              for mask in range(256)])
        noisy_v = (boards_v[:, None, :] + code.INPUT_NOISE_LIMIT_V * signs).reshape(-1, 8)
        with torch.no_grad():
            for layer in model.layers:
                layer.resistance_logits.fill_(100.0)
                layer.bias_logits.fill_(100.0)
            for quantized in (False, True):
                output_v = model(noisy_v, quantized=quantized)
                self.assertGreaterEqual(float(output_v.min()), 0.0)
                self.assertLessEqual(float(output_v.max()), 1.0)
            # 极值构造：将第二层各路调至叠加电流峰值对应的0.644 V。
            inputs_v = torch.tensor([[.21, .29, .41, .49, .61, .69, .81, .91]])
            first_v = model.layers[0](inputs_v)
            second_v = model.layers[1](first_v)
            scale = float(0.644 / second_v[0, 0])
            model.layers[1].resistance_logits.fill_(torch.tensor(scale).logit().item())
            model.layers[1].bias_logits.fill_(torch.tensor(scale).logit().item())
            output_v = model(inputs_v)
            self.assertGreater(float(output_v.min()), 0.9999)
            self.assertLessEqual(float(output_v.max()), 1.0)
            # 同一输入的最大电压高于最高动作档，可通过末层统一缩放实现0.74 V。
            scale = float(0.74 / output_v[0, 0])
            model.layers[-1].resistance_logits.fill_(torch.tensor(scale).logit().item())
            model.layers[-1].bias_logits.fill_(torch.tensor(scale).logit().item())
            torch.testing.assert_close(model(inputs_v), torch.full((1, 8), 0.74), atol=1e-6, rtol=0)
            # 随机权重也遵守同一输入域的范围。
            for layer in model.layers:
                layer.resistance_logits.normal_(0.0, 3.0)
                layer.bias_logits.normal_(0.0, 3.0)
            self.assertLessEqual(float(model(noisy_v, quantized=True).max()), 1.0)

    def test_balanced_hidden_scaling_bound_and_reachability(self):
        scaling = code.balanced_hidden_scaling()
        self.assertEqual(scaling["layer_output_divisors"], (12.7895, 12.7895, 16.5243))
        self.assertAlmostEqual(scaling["layer_raw_upper_V"][-1], 16.524239125227687, places=9)
        self.assertAlmostEqual(scaling["minimum_single_board_max_output_V"], 16.524239125227687 / 16.5243,
                               places=8)
        self._check_balanced_reachability(code.make_model())

    def test_legacy_balanced_hidden_scaling_bound_and_reachability(self):
        scaling = code.balanced_hidden_scaling(architecture=code._LEGACY_BALANCED_HIDDEN)
        self.assertEqual(scaling["layer_output_divisors"], (12.7895, 12.7895, 16.6979))
        self.assertAlmostEqual(scaling["minimum_single_board_max_output_V"], 0.7822912091715051, places=8)
        model = code.make_model(architecture=code._LEGACY_BALANCED_HIDDEN)
        for layer in model.layers:
            torch.testing.assert_close(layer.basis_shifts_v, torch.tensor(code.BASIS_SHIFTS_V))
        self._check_balanced_reachability(model)

    def _check_balanced_reachability(self, model):
        self.assertLess(model.layers[0].output_divisor, code.LAYER_OUTPUT_DIVISOR)
        self.assertLess(model.layers[1].output_divisor, code.LAYER_OUTPUT_DIVISOR)

        grid_v = torch.tensor(code.INPUT_LEVELS_V)
        boards_v = torch.stack([grid_v[torch.arange(9) != blank] for blank in range(9)])
        signs = torch.tensor([[(-1.0 if (mask >> bit) & 1 else 1.0) for bit in range(8)]
                              for mask in range(256)])
        noisy_v = (boards_v[:, None, :] + code.INPUT_NOISE_LIMIT_V * signs).reshape(-1, 8)
        with torch.no_grad():
            # 每层最大参数，覆盖所有空白位置和噪声边界；同时检查内部电压及末层。
            for layer in model.layers:
                layer.resistance_logits.fill_(100.0)
                layer.bias_logits.fill_(100.0)
            for quantized in (False, True):
                _, traces = model(noisy_v, quantized=quantized, return_traces=True)
                for trace in traces:
                    self.assertGreaterEqual(float(trace["output_voltage_V"].min()), 0.0)
                    self.assertLessEqual(float(trace["output_voltage_V"].max()), 1.0)

            # 构造每个标称位置在噪声区间中总电流最小的电压；九种空白均能达到0.74 V。
            def minimum_current_input(level):
                low, high = level - code.INPUT_NOISE_LIMIT_V, level + code.INPUT_NOISE_LIMIT_V
                candidates = [low, high] + [i * code.DIODE_LUT_STEP_V for i in range(code.DIODE_LUT_POINT_COUNT)
                                            if low <= i * code.DIODE_LUT_STEP_V <= high]
                return min(candidates, key=code._basis_sum_at_voltage_ma)

            def set_uniform_scale(layer, scale):
                logit = torch.tensor(scale).clamp(0.0, 1.0).logit().item()
                layer.resistance_logits.fill_(logit)
                layer.bias_logits.fill_(logit)

            grid = [minimum_current_input(level) for level in code.INPUT_LEVELS_V]
            for blank in range(9):
                inputs_v = torch.tensor([[v for i, v in enumerate(grid) if i != blank]])
                for layer in model.layers:
                    set_uniform_scale(layer, 1.0)
                value_v = inputs_v
                # 各层输出独立可调，选取下一层最有利的输入电压。
                for index, layer in enumerate(model.layers[:-1]):
                    maximum = float(layer(value_v)[0, 0])
                    if index == 1 and model.architecture == code.ARCHITECTURE:
                        # 末层平移间隔为0.12 V时，叠加电流在0.5625 V达到峰值。
                        peak_v = 0.5625
                        self.assertGreaterEqual(maximum, peak_v)
                    else:
                        candidates = [maximum] + [i * code.DIODE_LUT_STEP_V
                                                  for i in range(code.DIODE_LUT_POINT_COUNT)
                                                  if i * code.DIODE_LUT_STEP_V <= maximum]
                        peak_v = max(candidates, key=code._basis_sum_at_voltage_ma)
                    set_uniform_scale(layer, peak_v / maximum)
                    value_v = layer(value_v)
                maximum = float(model.layers[-1](value_v)[0, 0])
                self.assertGreaterEqual(maximum, 0.74)
                if model.architecture == code.ARCHITECTURE:
                    self.assertAlmostEqual(maximum, 16.524239125227687 / 16.5243, places=5)
                set_uniform_scale(model.layers[-1], 0.74 / maximum)
                torch.testing.assert_close(model(inputs_v), torch.full((1, 8), 0.74), atol=2e-6, rtol=0)

            for layer in model.layers:
                layer.resistance_logits.normal_(0.0, 3.0)
                layer.bias_logits.normal_(0.0, 3.0)
            _, traces = model(noisy_v, quantized=True, return_traces=True)
            for trace in traces:
                self.assertLessEqual(float(trace["output_voltage_V"].max()), 1.0)

    def test_training_gradient_and_noise(self):
        torch.manual_seed(42)
        model = code.make_model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 984)
        levels_v = torch.tensor(code.INPUT_LEVELS_V)
        inputs_v = torch.stack([levels_v[torch.randperm(9)[:8]] for _ in range(512)])
        noisy_v, noise_v = training.add_training_noise(inputs_v, 0.003, torch)
        self.assertLessEqual(float(noise_v.abs().max()), 0.01)
        self.assertLessEqual(float((noisy_v - inputs_v).abs().max()), 0.010001)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for quantized in (False, True):
            optimizer.zero_grad()
            loss = (model(noisy_v, quantized=quantized) - 0.42).square().mean()
            loss.backward()
            for parameter in model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
                self.assertGreater(float(parameter.grad.abs().max()), 0.0)
            optimizer.step()

    def test_export_and_checkpoint_roundtrip(self):
        # 以结构标识区分平移网络和其他模型，覆盖三层及五层检查点。
        architectures = [*code._SHIFTED_ARCHITECTURES.items(), (3, code._LEGACY_BALANCED_HIDDEN),
                         (3, code._LEGACY_LAST_LAYER_SCALED),
                         (3, code._LEGACY_THREE_LAYER_SHIFTED), *code._ARCHITECTURES_BY_LAYER_COUNT.items()]
        inputs_v = torch.stack([torch.tensor(code.INPUT_LEVELS_V)[torch.randperm(9)[:8]] for _ in range(4)])
        with tempfile.TemporaryDirectory() as directory:
            for layer_count, architecture in architectures:
                model = code.make_model(layer_count=layer_count, architecture=architecture)
                checkpoint = code.checkpoint_metadata(layer_count=layer_count, architecture=architecture)
                checkpoint["state_dict"] = model.state_dict()
                path = Path(directory) / "model.pt"
                torch.save(checkpoint, path)
                _, restored, _ = code.load_predictor(path)
                torch.testing.assert_close(model(inputs_v), restored(inputs_v), rtol=0, atol=0)
                export_path = Path(directory) / "parameters.json"
                code.export_parameters(model, export_path)
                exported = json.loads(export_path.read_text(encoding="utf-8"))
                self.assertEqual(exported["architecture"], architecture)
                if code._is_shifted_architecture(layer_count, architecture):
                    self.assertEqual(exported["resistance_axes"], ["input", "output", "basis"])
                    if code._uses_per_layer_divisors(architecture):
                        if architecture == code.ARCHITECTURE:
                            self.assertEqual(exported["format_version"], 11)
                            self.assertEqual(exported["layer_output_divisors"], [12.7895, 12.7895, 16.5243])
                            self.assertEqual(exported["layer_basis_shifts_V"],
                                             [list(code.BASIS_SHIFTS_V), list(code.BASIS_SHIFTS_V),
                                              list(code.FINAL_BASIS_SHIFTS_V)])
                            self.assertEqual(exported["layer_basis_sum_max_mA"][:2], [code.BASIS_SUM_MAX_MA] * 2)
                            self.assertAlmostEqual(exported["layer_basis_sum_max_mA"][2], 1.9405298906534612,
                                                   places=10)
                            self.assertNotIn("basis_shifts_V", exported)
                            self.assertNotIn("basis_sum_max_mA", exported)
                        elif architecture == code._LEGACY_BALANCED_HIDDEN:
                            self.assertEqual(exported["format_version"], 10)
                            self.assertEqual(exported["layer_output_divisors"], [12.7895, 12.7895, 16.6979])
                            self.assertEqual(exported["basis_shifts_V"], list(code.BASIS_SHIFTS_V))
                        else:
                            self.assertEqual(exported["format_version"], 9)
                            self.assertEqual(exported["layer_output_divisors"],
                                             [code.LAYER_OUTPUT_DIVISOR, code.LAYER_OUTPUT_DIVISOR, 10.9586])
                        invalid = copy.deepcopy(checkpoint)
                        invalid["layer_output_divisors"][-1] = 9.0
                        with self.assertRaises(ValueError):
                            code._validate_checkpoint(invalid)
                    else:
                        self.assertEqual(exported["format_version"], 8)
                        self.assertEqual(exported["layer_output_divisor"], code.LAYER_OUTPUT_DIVISOR)
                        self.assertEqual(model.layers[-1].output_divisor, code.LAYER_OUTPUT_DIVISOR)
                    value_v = inputs_v
                    for layer, parameters in zip(model.layers, exported["layers"]):
                        resistance = torch.tensor(parameters["resistance_kOhm"])
                        bias_v = torch.tensor(parameters["bias_voltage_V"])
                        next_v, trace = layer(value_v, quantized=True, return_trace=True)
                        manual_v = (torch.einsum("bid,iod->bo", trace["diode_current_mA"], resistance)
                                    + bias_v) / parameters["output_divisor"]
                        torch.testing.assert_close(manual_v, next_v)
                        value_v = next_v
                    invalid = copy.deepcopy(checkpoint)
                    if architecture == code.ARCHITECTURE:
                        invalid["layer_basis_sum_max_mA"][-1] = code.BASIS_SUM_MAX_MA
                        with self.assertRaises(ValueError):
                            code._validate_checkpoint(invalid)
                        invalid = copy.deepcopy(checkpoint)
                        invalid["layer_basis_shifts_V"][-1] = list(code.BASIS_SHIFTS_V)
                    else:
                        invalid["basis_shifts_V"][1] = 0.3
                    with self.assertRaises(ValueError):
                        code._validate_checkpoint(invalid)


if __name__ == "__main__":
    unittest.main()
