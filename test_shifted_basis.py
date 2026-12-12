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
    def test_shift_matches_original_curve(self):
        layer = code.make_model().layers[0]
        # 电压网格包含边界及每个平移起点，单位V。
        grid_v = torch.linspace(0.0, 1.0, 2001)
        inputs_v = grid_v[:, None].expand(-1, code.NODE_COUNT)
        _, trace = layer(inputs_v, return_trace=True)
        currents_ma = trace["diode_current_mA"][:, 0]
        original_ma = torch.tensor(code.DIODE_CURRENT_LUT_MA)
        for basis, shift_v in enumerate(code.BASIS_SHIFTS_V):
            offset = round(shift_v / code.DIODE_LUT_STEP_V)
            expected_ma = torch.zeros_like(grid_v)
            expected_ma[offset:] = original_ma[:len(grid_v) - offset]
            torch.testing.assert_close(currents_ma[:, basis], expected_ma, atol=2e-6, rtol=2e-5)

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
        expected_v[:, 3] = layer.diode_lookup(inputs_v[:, 2] - 0.8) / code.LAYER_OUTPUT_DIVISOR
        expected_v[:, 5] = 1.0 / code.LAYER_OUTPUT_DIVISOR
        torch.testing.assert_close(output_v, expected_v)

    def test_fixed_compression_bound(self):
        layer = code.make_model().layers[0]
        with torch.no_grad():
            layer.resistance_logits.fill_(100.0)
            layer.bias_logits.fill_(100.0)
            grid_v = torch.linspace(0.0, 1.0, 2001)[:, None].expand(-1, 8)
            output_v = layer(grid_v)
        self.assertLessEqual(float(output_v.max()), 1.0 + 1e-6)
        self.assertAlmostEqual(float(output_v.max()), 1.0, places=5)

    def test_training_gradient_and_noise(self):
        torch.manual_seed(42)
        model = code.make_model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 984)
        inputs_v = 0.1 + 0.8 * torch.rand(512, 8)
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
        architectures = [*code._SHIFTED_ARCHITECTURES.items(), *code._ARCHITECTURES_BY_LAYER_COUNT.items()]
        inputs_v = torch.rand(4, 8)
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
                if architecture == code._SHIFTED_ARCHITECTURES.get(layer_count):
                    self.assertEqual(exported["resistance_axes"], ["input", "output", "basis"])
                    layer = exported["layers"][0]
                    resistance = torch.tensor(layer["resistance_kOhm"])
                    bias_v = torch.tensor(layer["bias_voltage_V"])
                    _, trace = model.layers[0](inputs_v, return_trace=True)
                    manual_v = (torch.einsum("bid,iod->bo", trace["diode_current_mA"], resistance)
                                + bias_v) / exported["layer_output_divisor"]
                    torch.testing.assert_close(manual_v, model.layers[0](inputs_v, quantized=True))
                    invalid = copy.deepcopy(checkpoint)
                    invalid["basis_shifts_V"][1] = 0.3
                    with self.assertRaises(ValueError):
                        code._validate_checkpoint(invalid)


if __name__ == "__main__":
    unittest.main()
