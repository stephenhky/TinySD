import types
import unittest
from unittest import mock

from diffusers import StableDiffusionXLPipeline
import torch

from tinysd.utils import (
    _ensure_text_model_attr,
    _is_sdxl_pipeline,
    _offload_modules_to_cpu,
    _temporary_modules_on_device,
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


if __name__ == "__main__":
    unittest.main()
