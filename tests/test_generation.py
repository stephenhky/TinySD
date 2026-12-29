import types
import unittest
from unittest import mock

import torch
from compel import ReturnedEmbeddingsType

from tinysd import generation as gen


def _sd_pipe():
    pipe = mock.MagicMock()
    pipe.tokenizer_2 = None
    pipe.text_encoder_2 = None
    pipe.return_value = types.SimpleNamespace(images=["img"])
    return pipe


def _xl_pipe():
    pipe = mock.MagicMock()
    pipe.return_value = types.SimpleNamespace(images=["img"])
    return pipe


class TestGenerateImage(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(gen, "Compel")
        self.compel_cls = patcher.start()
        self.addCleanup(patcher.stop)
        sd_patcher = mock.patch.object(gen, "CompelForSD", None)
        sd_patcher.start()
        self.addCleanup(sd_patcher.stop)
        sdxl_patcher = mock.patch.object(gen, "CompelForSDXL", None)
        sdxl_patcher.start()
        self.addCleanup(sdxl_patcher.stop)
        self.compel = self.compel_cls.return_value
        self.compel.pad_conditioning_tensors_to_same_length.side_effect = lambda tensors: tensors

    def test_sd_path(self):
        self.compel.side_effect = lambda p: f"emb[{p}]"
        pipe = _sd_pipe()
        images = gen.generate_image("(cat:1.2)", "[ugly]", pipe, height=64, width=32, steps=5, guidance_scale=3.0)
        self.assertEqual(images, ["img"])
        _, ckw = self.compel_cls.call_args
        self.assertEqual(ckw["returned_embeddings_type"], ReturnedEmbeddingsType.LAST_HIDDEN_STATES_NORMALIZED)
        self.assertFalse(ckw["truncate_long_prompts"])
        _, kw = pipe.call_args
        self.assertEqual(kw["prompt_embeds"], "emb[(cat)1.2]")
        self.assertEqual(kw["negative_prompt_embeds"], "emb[(ugly)-]")
        self.assertEqual((kw["height"], kw["width"], kw["num_inference_steps"]), (64, 32, 5))
        self.assertEqual(kw["guidance_scale"], 3.0)
        self.assertIsNone(kw["generator"])
        self.assertNotIn("pooled_prompt_embeds", kw)

    def test_clip_skip_uses_penultimate(self):
        gen.generate_image("a", "b", _sd_pipe(), clip_skip=2)
        _, ckw = self.compel_cls.call_args
        self.assertEqual(ckw["returned_embeddings_type"], ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NORMALIZED)

    def test_conversion_can_be_disabled(self):
        self.compel.side_effect = lambda p: p
        pipe = _sd_pipe()
        gen.generate_image("(cat:1.2)", "[ugly]", pipe, convert_a1111_syntax=False)
        _, kw = pipe.call_args
        self.assertEqual(kw["prompt_embeds"], "(cat:1.2)")
        self.assertEqual(kw["negative_prompt_embeds"], "[ugly]")

    def test_list_prompts_converted(self):
        self.compel.side_effect = lambda p: p
        pipe = _sd_pipe()
        gen.generate_image(["(a:2)", "[b]"], ["(c:0.5)", "d"], pipe)
        _, kw = pipe.call_args
        self.assertEqual(kw["prompt_embeds"], ["(a)2", "(b)-"])
        self.assertEqual(kw["negative_prompt_embeds"], ["(c)0.5", "d"])

    def test_seed_single(self):
        pipe = _sd_pipe()
        gen.generate_image("a", "b", pipe, seed=123)
        g = pipe.call_args.kwargs["generator"]
        self.assertIsInstance(g, torch.Generator)
        self.assertEqual(g.initial_seed(), 123)

    def test_seed_batch(self):
        pipe = _sd_pipe()
        gen.generate_image(["a", "b", "c"], ["n", "n", "n"], pipe, seed=10)
        gens = pipe.call_args.kwargs["generator"]
        self.assertEqual([g.initial_seed() for g in gens], [10, 11, 12])

    def test_sdxl_path(self):
        self.compel.side_effect = lambda p: (f"emb[{p}]", f"pool[{p}]")
        pipe = _xl_pipe()
        images = gen.generate_image("a", "b", pipe)
        self.assertEqual(images, ["img"])
        _, ckw = self.compel_cls.call_args
        self.assertEqual(ckw["tokenizer"], [pipe.tokenizer, pipe.tokenizer_2])
        self.assertEqual(ckw["text_encoder"], [pipe.text_encoder, pipe.text_encoder_2])
        self.assertEqual(ckw["requires_pooled"], [False, True])
        self.assertEqual(
            ckw["returned_embeddings_type"], ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED
        )
        _, kw = pipe.call_args
        self.assertEqual(kw["prompt_embeds"], "emb[a]")
        self.assertEqual(kw["pooled_prompt_embeds"], "pool[a]")
        self.assertEqual(kw["negative_prompt_embeds"], "emb[b]")
        self.assertEqual(kw["negative_pooled_prompt_embeds"], "pool[b]")
        self.assertEqual(kw["output_type"], "pil")
        self.assertNotIn("cross_attention_kwargs", kw)

    def test_multivector_textual_inversion_expanded(self):
        self.compel.side_effect = lambda p: f"emb[{p}]"
        pipe = _sd_pipe()
        pipe.tokenizer.added_tokens_encoder = {
            "EasyNegative": 49408,
            "EasyNegative_1": 49409,
            "EasyNegative_2": 49410,
            "badhandv4": 49411,
            "badhandv4_1": 49412,
        }
        gen.generate_image("portrait", "(EasyNegative:0.8), badhandv4, blurry", pipe)
        _, kw = pipe.call_args
        self.assertEqual(
            kw["negative_prompt_embeds"],
            "emb[(EasyNegative EasyNegative_1 EasyNegative_2)0.8, badhandv4 badhandv4_1, blurry]",
        )

    def test_lora_scale_forwarded_and_default_used(self):
        pipe = _sd_pipe()
        pipe._tinysd_lora_scale = 0.6
        gen.generate_image("a", "b", pipe)
        self.assertEqual(pipe.call_args.kwargs["cross_attention_kwargs"], {"scale": 0.6})

        gen.generate_image("a", "b", pipe, lora_scale=0.35)
        self.assertEqual(pipe.call_args.kwargs["cross_attention_kwargs"], {"scale": 0.35})

    def test_face_conditioning_preserves_compel_text_prompts(self):
        import PIL.Image

        self.compel.side_effect = lambda p: (f"emb[{p}]", f"pool[{p}]")
        pipe = _xl_pipe()
        pipe._tinysd_face_adapter_mode = "clip"
        pipe._tinysd_face_scale = 0.6
        pipe._execution_device = torch.device("cpu")
        pipe.dtype = torch.float32

        ref1 = PIL.Image.new("RGB", (64, 64))
        ref2 = PIL.Image.new("RGB", (64, 64))
        gen.generate_image(
            "1girl, (tokyo street:1.2)",
            "[blurry]",
            pipe,
            face_images=[ref1, ref2],
            face_scale=0.75,
            crop_face=False,
        )
        pipe.set_ip_adapter_scale.assert_called_once_with(0.75)
        _, kw = pipe.call_args
        self.assertEqual(kw["prompt_embeds"], "emb[1girl, (tokyo street)1.2]")
        self.assertEqual(kw["negative_prompt_embeds"], "emb[(blurry)-]")
        self.assertEqual(len(kw["ip_adapter_image"]), 1)
        self.assertEqual(len(kw["ip_adapter_image"][0]), 2)

    def test_face_enabled_pipe_allows_text_only_call(self):
        self.compel.side_effect = lambda p: f"emb[{p}]"
        pipe = _sd_pipe()
        pipe._tinysd_face_adapter_mode = "faceid"
        pipe._execution_device = torch.device("cpu")
        pipe.dtype = torch.float32

        gen.generate_image("portrait", "blurry", pipe)
        pipe.set_ip_adapter_scale.assert_called_once_with(0.0)
        _, kw = pipe.call_args
        self.assertIn("ip_adapter_image_embeds", kw)

    def test_face_images_without_loaded_adapter_raises(self):
        import PIL.Image

        pipe = _sd_pipe()
        with self.assertRaises(ValueError):
            gen.generate_image("portrait", "blurry", pipe, face_images=PIL.Image.new("RGB", (32, 32)))

    def test_low_memory_clears_faceid_plus_clip_embeds_after_call(self):
        import PIL.Image
        from tinysd.face import PreparedFaceConditioning

        self.compel.side_effect = lambda p: f"emb[{p}]"
        pipe = _sd_pipe()
        pipe._tinysd_face_adapter_mode = "faceid_plus"
        pipe._tinysd_low_memory = True
        pipe._execution_device = torch.device("cpu")
        pipe.dtype = torch.float32
        proj_layer = types.SimpleNamespace(clip_embeds=None, shortcut_scale=1.0)
        pipe.unet.encoder_hid_proj.image_projection_layers = [proj_layer]
        pipe.encode_image.return_value = (torch.ones((1, 257, 1280)), torch.zeros((1, 257, 1280)))

        prep = PreparedFaceConditioning(
            mode="faceid_plus",
            source_names=["ref.png"],
            cropped_faces=[PIL.Image.new("RGB", (224, 224))],
            id_embeds=torch.ones((1, 1, 512)),
        )
        gen.generate_image("portrait", "blurry", pipe, face_images=prep)
        self.assertIsNone(proj_layer.clip_embeds)

    def test_tpu_generation_uses_inference_mode_in_low_memory(self):
        try:
            tpu_dev = torch.device("tpu:0")
        except RuntimeError:
            torch.utils.rename_privateuse1_backend("tpu")
            tpu_dev = torch.device("tpu:0")

        observed_inference_mode = []

        def fake_compel(p):
            observed_inference_mode.append(torch.is_inference_mode_enabled())
            return f"emb[{p}]"

        self.compel.side_effect = fake_compel
        pipe = _sd_pipe()
        pipe._execution_device = tpu_dev
        pipe.dtype = torch.bfloat16
        pipe._tinysd_low_memory = True

        images = gen.generate_image("cat", "blurry", pipe, steps=4, seed=42)
        self.assertEqual(images, ["img"])
        self.assertEqual(observed_inference_mode, [True, True])
        self.assertNotIn("callback_on_step_end", pipe.call_args.kwargs)

    def test_sdxl_uses_compel_for_sdxl_when_available(self):
        compel_sdxl_cls = mock.MagicMock()
        compel_sdxl_cls.return_value.side_effect = (
            lambda pos, negative_prompt=None: types.SimpleNamespace(
                embeds=f"emb[{pos}]",
                pooled_embeds=f"pool[{pos}]",
                negative_embeds=f"emb[{negative_prompt}]",
                negative_pooled_embeds=f"pool[{negative_prompt}]",
            )
        )
        pipe = _xl_pipe()
        with mock.patch.object(gen, "CompelForSDXL", compel_sdxl_cls):
            images = gen.generate_image("a", "b", pipe)
        self.assertEqual(images, ["img"])
        compel_sdxl_cls.assert_called_once_with(pipe)
        self.compel_cls.assert_not_called()
        _, kw = pipe.call_args
        self.assertEqual(kw["prompt_embeds"], "emb[a]")
        self.assertEqual(kw["pooled_prompt_embeds"], "pool[a]")
        self.assertEqual(kw["negative_prompt_embeds"], "emb[b]")
        self.assertEqual(kw["negative_pooled_prompt_embeds"], "pool[b]")

    def test_sd_uses_compel_for_sd_when_available_and_no_clip_skip(self):
        compel_sd_cls = mock.MagicMock()
        compel_sd_cls.return_value.side_effect = (
            lambda pos, negative_prompt=None: types.SimpleNamespace(
                embeds=f"emb[{pos}]",
                negative_embeds=f"emb[{negative_prompt}]",
            )
        )
        pipe = _sd_pipe()
        with mock.patch.object(gen, "CompelForSD", compel_sd_cls):
            images = gen.generate_image("a", "b", pipe)
        self.assertEqual(images, ["img"])
        compel_sd_cls.assert_called_once_with(pipe)
        self.compel_cls.assert_not_called()
        _, kw = pipe.call_args
        self.assertEqual(kw["prompt_embeds"], "emb[a]")
        self.assertEqual(kw["negative_prompt_embeds"], "emb[b]")

    def test_sd_clip_skip_uses_compel_even_when_compel_for_sd_available(self):
        compel_sd_cls = mock.MagicMock()
        pipe = _sd_pipe()
        with mock.patch.object(gen, "CompelForSD", compel_sd_cls):
            gen.generate_image("a", "b", pipe, clip_skip=2)
        compel_sd_cls.assert_not_called()
        _, ckw = self.compel_cls.call_args
        self.assertEqual(ckw["returned_embeddings_type"], ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NORMALIZED)


if __name__ == "__main__":
    unittest.main()
