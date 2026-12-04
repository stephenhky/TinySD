import os
import sys
import types
import unittest
from unittest import mock

from diffusers import StableDiffusionXLPipeline
import torch

from tinysd.utils import (
    _device_type,
    _ensure_text_model_attr,
    _get_xla_device,
    _inference_context,
    _is_sdxl_pipeline,
    _is_tpu_available,
    _offload_modules_to_cpu,
    _temporary_modules_on_device,
    _xla_sync,
)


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


class TestTpuXlaHelpers(unittest.TestCase):
    def test_device_type_normalization(self):
        self.assertIsNone(_device_type(None))
        self.assertEqual(_device_type("tpu"), "xla")
        self.assertEqual(_device_type("TPU:1"), "xla")
        self.assertEqual(_device_type("xla:0"), "xla")
        self.assertEqual(_device_type(torch.device("xla:0")), "xla")
        self.assertEqual(_device_type("cuda:1"), "cuda")
        self.assertEqual(_device_type(torch.device("cpu")), "cpu")

    def test_get_xla_device_and_missing_torch_xla(self):
        with mock.patch.dict(sys.modules, {"torch_xla": None}):
            with self.assertRaises(RuntimeError):
                _get_xla_device()
            self.assertFalse(_is_tpu_available())

        fake_xla = types.SimpleNamespace(
            device=mock.MagicMock(side_effect=lambda idx=None: torch.device(f"xla:{0 if idx is None else idx}"))
        )
        with mock.patch.dict(sys.modules, {"torch_xla": fake_xla}):
            with mock.patch.dict(os.environ, {"PJRT_DEVICE": "TPU"}, clear=False):
                self.assertTrue(_is_tpu_available())
                self.assertEqual(_get_xla_device("tpu"), torch.device("xla:0"))
                self.assertEqual(_get_xla_device("tpu:2"), torch.device("xla:2"))
            with mock.patch.dict(os.environ, {"PJRT_DEVICE": "CPU"}, clear=False):
                self.assertFalse(_is_tpu_available())

    def test_xla_sync_prefers_top_level_sync_with_xm_fallback(self):
        fake_xla = types.SimpleNamespace(sync=mock.MagicMock())
        with mock.patch.dict(sys.modules, {"torch_xla": fake_xla}):
            _xla_sync()
        fake_xla.sync.assert_called_once_with()

        fake_xm = types.SimpleNamespace(mark_step=mock.MagicMock())
        fake_xla_legacy = types.SimpleNamespace()
        fake_core = types.SimpleNamespace(xla_model=fake_xm)
        with mock.patch.dict(
            sys.modules,
            {
                "torch_xla": fake_xla_legacy,
                "torch_xla.core": fake_core,
                "torch_xla.core.xla_model": fake_xm,
            },
        ):
            _xla_sync()
        fake_xm.mark_step.assert_called_once_with()

    def test_inference_context_avoids_inference_mode_on_xla(self):
        with _inference_context(True, "cuda"):
            self.assertTrue(torch.is_inference_mode_enabled())
        with _inference_context(True, torch.device("xla:0")):
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertFalse(torch.is_grad_enabled())

    def test_temporary_modules_on_xla_syncs_before_offload(self):
        mod = torch.nn.Linear(2, 2)
        holder = types.SimpleNamespace(text_encoder=mod)
        events = []

        def fake_to(dev, *a, **kw):
            events.append(f"to:{dev}")
            return mod

        with mock.patch("tinysd.utils._xla_sync", side_effect=lambda: events.append("sync")):
            with mock.patch.object(mod, "to", side_effect=fake_to):
                with _temporary_modules_on_device(
                    holder, ("text_encoder",), torch.device("xla:0"), enabled=True
                ):
                    events.append("body")
        # Module moves to xla:0, runs body, syncs lazy ops before moving back to cpu
        self.assertEqual(events[:4], ["to:xla:0", "body", "sync", "to:cpu"])


if __name__ == "__main__":
    unittest.main()
