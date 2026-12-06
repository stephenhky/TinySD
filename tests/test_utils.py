import builtins
import sys
import types
import unittest
from unittest import mock

from diffusers import StableDiffusionXLPipeline
import torch

from tinysd.utils import (
    _device_type,
    _empty_device_cache,
    _ensure_text_model_attr,
    _get_tpu_device,
    _is_sdxl_pipeline,
    _is_tpu_available,
    _offload_modules_to_cpu,
    _temporary_modules_on_device,
    _tpu_synchronize,
)


def _ensure_privateuse1_tpu() -> torch.device:
    try:
        return torch.device("tpu:0")
    except RuntimeError:
        torch.utils.rename_privateuse1_backend("tpu")
        return torch.device("tpu:0")


class TestIsSdxlPipeline(unittest.TestCase):
    def test_sdxl_instance(self):
        pipe = mock.MagicMock(spec=StableDiffusionXLPipeline)
        self.assertTrue(_is_sdxl_pipeline(pipe))

    def test_duck_typed_sdxl(self):
        pipe = types.SimpleNamespace(tokenizer_2=object(), text_encoder_2=object())
        self.assertTrue(_is_sdxl_pipeline(pipe))

    def test_missing_second_encoder(self):
        self.assertFalse(_is_sdxl_pipeline(types.SimpleNamespace(tokenizer_2=object(), text_encoder_2=None)))
        self.assertFalse(_is_sdxl_pipeline(types.SimpleNamespace(tokenizer_2=None, text_encoder_2=object())))
        self.assertFalse(_is_sdxl_pipeline(types.SimpleNamespace()))


class TestEnsureTextModelAttr(unittest.TestCase):
    def test_none_is_noop(self):
        _ensure_text_model_attr(None)  # should not raise

    def test_adds_self_property(self):
        class Encoder:
            pass

        enc = Encoder()
        _ensure_text_model_attr(enc)
        self.assertIs(enc.text_model, enc)

    def test_existing_attr_kept(self):
        class Encoder:
            def __init__(self):
                self.text_model = "inner"

        enc = Encoder()
        _ensure_text_model_attr(enc)
        self.assertEqual(enc.text_model, "inner")


class TestLowMemoryModuleOffloading(unittest.TestCase):
    def test_temporary_modules_on_device_restores_to_cpu(self):
        mod = torch.nn.Linear(2, 2)
        holder = types.SimpleNamespace(text_encoder=mod, other="not_a_module")
        calls = []

        def fake_to(dev, *a, **kw):
            calls.append(str(dev))
            return mod

        with mock.patch.object(mod, "to", side_effect=fake_to):
            with _temporary_modules_on_device(holder, ("text_encoder", "other"), "cuda", enabled=True):
                self.assertEqual(calls, ["cuda"])
            self.assertEqual(calls, ["cuda", "cpu"])

    def test_offload_modules_to_cpu(self):
        mod = torch.nn.Linear(2, 2, device="meta")
        holder = types.SimpleNamespace(text_encoder=mod)
        with mock.patch.object(mod, "to", return_value=mod) as mock_to:
            moved = _offload_modules_to_cpu(holder, ("text_encoder", "missing"))
        self.assertTrue(moved)
        mock_to.assert_called_once_with("cpu")


class TestTorchTpuHelpers(unittest.TestCase):
    def test_device_type_normalization(self):
        tpu_dev = _ensure_privateuse1_tpu()
        self.assertIsNone(_device_type(None))
        self.assertEqual(_device_type("tpu"), "tpu")
        self.assertEqual(_device_type("TPU:1"), "tpu")
        self.assertEqual(_device_type(tpu_dev), "tpu")
        self.assertEqual(_device_type("cuda:1"), "cuda")
        self.assertEqual(_device_type(torch.device("cpu")), "cpu")

    def test_get_tpu_device_missing_vs_abi_mismatch(self):
        with mock.patch.dict(sys.modules, {"torch_tpu": None}):
            with self.assertRaises(RuntimeError) as missing_ctx:
                _get_tpu_device()
            self.assertIn("not installed", str(missing_ctx.exception))
            self.assertFalse(_is_tpu_available())

        real_import = builtins.__import__

        def abi_broken_import(name, *args, **kwargs):
            if name == "torch_tpu":
                raise ImportError("undefined symbol: _ZN5torch8autograd10deleteNodeE")
            return real_import(name, *args, **kwargs)

        with mock.patch.dict(sys.modules, {}, clear=False):
            sys.modules.pop("torch_tpu", None)
            with mock.patch.object(builtins, "__import__", side_effect=abi_broken_import):
                with self.assertRaises(RuntimeError) as abi_ctx:
                    _get_tpu_device()
                self.assertIn("versions or C++ ABIs do not match", str(abi_ctx.exception))

    def test_get_tpu_device_and_accelerator_availability(self):
        _ensure_privateuse1_tpu()
        fake_tpu_mod = types.SimpleNamespace()
        fake_accel = types.SimpleNamespace(
            is_available=mock.MagicMock(return_value=True),
            current_accelerator=mock.MagicMock(return_value=torch.device("tpu")),
            synchronize=mock.MagicMock(),
            empty_cache=mock.MagicMock(),
        )
        with mock.patch.dict(sys.modules, {"torch_tpu": fake_tpu_mod}), \
             mock.patch.object(torch, "accelerator", fake_accel, create=True):
            self.assertTrue(_is_tpu_available())
            self.assertEqual(_get_tpu_device("tpu"), torch.device("tpu"))
            self.assertEqual(_get_tpu_device("tpu:1"), torch.device("tpu:1"))

            _tpu_synchronize()
            fake_accel.synchronize.assert_called_once_with()

            _empty_device_cache(torch.device("tpu:0"))
            fake_accel.empty_cache.assert_called_once_with()

    def test_temporary_modules_on_tpu_syncs_before_offload(self):
        tpu_dev = _ensure_privateuse1_tpu()
        mod = torch.nn.Linear(2, 2)
        holder = types.SimpleNamespace(text_encoder=mod)
        events = []

        def fake_to(dev, *a, **kw):
            events.append(f"to:{dev}")
            return mod

        with mock.patch("tinysd.utils._tpu_synchronize", side_effect=lambda: events.append("sync")):
            with mock.patch.object(mod, "to", side_effect=fake_to):
                with _temporary_modules_on_device(
                    holder, ("text_encoder",), tpu_dev, enabled=True
                ):
                    events.append("body")
        self.assertEqual(events[:4], ["to:tpu:0", "body", "sync", "to:cpu"])


if __name__ == "__main__":
    unittest.main()
