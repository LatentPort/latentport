"""Optional MLX numerical qualification; no model or network access."""
import importlib.util
import os
import unittest
from unittest.mock import patch

from latentport.lptune.bundle import transform
from latentport.lptune.mlx_operator import MLXLPTune, transform_mlx, transform_mlx_cache

HAS_MLX = importlib.util.find_spec("mlx") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


@unittest.skipUnless(HAS_MLX and HAS_NUMPY, "optional MLX and NumPy required")
class MLXOperatorTests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        import numpy as np

        self.mx, self.np = mx, np
        self.device = mx.default_device()
        rng = np.random.default_rng(415)
        self.source = rng.standard_normal((2, 3, 5, 7), dtype=np.float32)
        self.source[0, 0, 0, :] = 0
        self.b = rng.standard_normal(self.source.shape, dtype=np.float32) * np.float32(.03)
        self.g = rng.standard_normal(self.source.shape[:-1] + (1,), dtype=np.float32) * np.float32(.2)

    def tearDown(self):
        self.mx.set_default_device(self.device)

    def _parity(self, device):
        mx, np = self.mx, self.np
        mx.set_default_device(device)
        for shape in (self.source, self.source[0]):
            b = self.b if shape.ndim == 4 else self.b[0]
            g = self.g if shape.ndim == 4 else self.g[0]
            a, bias, gain = map(mx.array, (shape, b, g))
            for strength in (0., .5, 1., 1.25):
                got = transform_mlx(a, bias, gain, strength=strength)
                mx.eval(got)
                expect = transform(shape, b, g, strength=strength)
                np.testing.assert_allclose(np.array(got), expect, atol=2e-7, rtol=2e-6)
                np.testing.assert_array_equal(np.array(a), shape)
                np.testing.assert_array_equal(np.array(bias), b)
                np.testing.assert_array_equal(np.array(gain), g)
                self.assertTrue(np.isfinite(np.array(got)).all())
                if not strength:
                    self.assertIs(got, a)

    def test_cpu_reference_and_immutability(self):
        self._parity(self.mx.cpu)

    def test_metal_reference_and_immutability(self):
        if not self.mx.is_available(self.mx.gpu):
            self.skipTest("Metal GPU unavailable")
        self._parity(self.mx.gpu)

    def test_cache_precision_preserved(self):
        mx, np = self.mx, self.np
        for dtype in (mx.float16, mx.bfloat16):
            a = mx.array(self.source).astype(dtype)
            b, g = mx.array(self.b), mx.array(self.g)
            fp32 = np.array(a.astype(mx.float32))
            reference = transform(fp32, self.b, self.g)
            expected = mx.array(reference).astype(dtype)
            got = transform_mlx(a, b, g)
            mx.eval(got, expected)
            self.assertEqual(got.dtype, dtype)
            np.testing.assert_allclose(np.array(got.astype(mx.float32)),
                                       np.array(expected.astype(mx.float32)), rtol=1e-3, atol=1e-4)
            np.testing.assert_array_equal(np.array(a.astype(mx.float32)), fp32)

    def test_bad_layout_and_precision(self):
        mx = self.mx
        a, b, g = map(mx.array, (self.source, self.b, self.g))
        for args in ((a, b, g.swapaxes(-1, -2)),
                     (a, b[0], g),
                     (a, b.astype(mx.float16), g),
                     (a.astype(mx.int32), b, g),
                     (a, b, g.astype(mx.float16)),
                     (self.source, b, g),
                     (a[:0], b[:0], g[:0])):
            with self.subTest(args=tuple(getattr(v, "shape", ()) for v in args)):
                with self.assertRaises(ValueError):
                    transform_mlx(*args)

    def test_invalid_strength_before_computation(self):
        a, b, g = map(self.mx.array, (self.source, self.b, self.g))
        for strength in (-1., float("nan"), float("inf"), float("-inf"), 1e100):
            with self.assertRaises(ValueError):
                transform_mlx(a, b, g, strength=strength)

    def test_metal_cache_axis_transpose_non_square(self):
        mx, np = self.mx, self.np
        if not mx.is_available(mx.gpu):
            self.skipTest("Metal GPU unavailable")
        mx.set_default_device(mx.gpu)
        canonical, b, g = self.source[0], self.b[0], self.g[0]
        # Non-square K/V axes ensure the test detects incorrect orientation.
        raw = canonical.swapaxes(-1, -2)[None]
        state, bias, gain = map(mx.array, (raw, b, g))
        expected = transform(canonical, b, g).swapaxes(-1, -2)[None]
        actual = transform_mlx_cache(state, bias, gain)
        mx.eval(actual)
        np.testing.assert_allclose(np.array(actual), expected, atol=2e-7, rtol=2e-6)
        np.testing.assert_array_equal(np.array(state), raw)
        self.assertIs(transform_mlx_cache(state, bias, gain, strength=0), state)
        with self.assertRaises(ValueError):
            transform_mlx_cache(mx.concatenate([state, state]), bias, gain)

    def test_verified_bundle_rejects_missing_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                MLXLPTune(directory)

    @unittest.skipUnless(os.getenv("LPTUNE_MLX_BUNDLE"), "set a verified local adapter bundle")
    def test_actual_verified_qwen4_adapter_on_metal(self):
        mx, np = self.mx, self.np
        if not mx.is_available(mx.gpu):
            self.skipTest("Metal GPU unavailable")
        mx.set_default_device(mx.gpu)
        adapter = MLXLPTune(os.environ["LPTUNE_MLX_BUNDLE"])
        rng = np.random.default_rng(83)
        canonical = rng.standard_normal((32, 128, 128), dtype=np.float32)
        state = mx.array(canonical.swapaxes(-1, -2)[None])
        self.assertEqual(len(adapter.layers), 30)
        for index, layer in enumerate(adapter.layers):
            with self.subTest(layer=layer):
                result = adapter.edit(layer, state)
                mx.eval(result)
                bias, gain = np.array(adapter._bias[index]), np.array(adapter._gain[index])
                expected = transform(canonical, bias, gain).swapaxes(-1, -2)[None]
                np.testing.assert_allclose(np.array(result), expected, atol=3e-7, rtol=2e-6)
                np.testing.assert_array_equal(np.array(state), canonical.swapaxes(-1, -2)[None])
        with self.assertRaises(ValueError):
            adapter.edit(3, state)

    def test_no_adapter_download_or_model_load(self):
        a, b, g = map(self.mx.array, (self.source, self.b, self.g))
        with patch("latentport.lptune.bundle.urlopen", side_effect=AssertionError("network")), \
             patch("latentport.lptune.bundle.resolve", side_effect=AssertionError("bundle resolution")):
            result = transform_mlx(a, b, g)
            self.mx.eval(result)
        self.assertEqual(result.shape, a.shape)


if __name__ == "__main__":
    unittest.main()
