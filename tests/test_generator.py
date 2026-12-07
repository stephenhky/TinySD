import unittest
from pathlib import Path
from unittest import mock

from tinysd import generator as gmod
from tinysd.schemas import StableDiffusionOutput


class TestSDImageGenerator(unittest.TestCase):
    def setUp(self):
        p1 = mock.patch.object(gmod, "get_stable_diffusion_pipeline")
        p2 = mock.patch.object(gmod, "generate_image")
        self.get_pipe = p1.start()
        self.gen_image = p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        self.gen_image.side_effect = lambda *a, **kw: [f"img-seed-{kw['seed']}"]

    def test_init_forwards_arguments(self):
        g = gmod.SDImageGenerator(
            "model", Path("/x/lora.safetensors"), "/y/vae.safetensors",
            text_encoder_id="e", tokenizer_id="t", cuda=False,
            text_inversion_embedding_path="emb.pt", scheduler_name="DDIM",
            variant="fp16", is_sdxl=True, text_inversion_token="tok_neg", lora_scale=0.7,
        )
        args, kwargs = self.get_pipe.call_args
        self.assertEqual(args, ("model", "/x/lora.safetensors", Path("/y/vae.safetensors")))
        self.assertEqual(
            kwargs,
            dict(
                text_encoder_id="e",
                tokenizer_id="t",
                cuda=False,
                text_inversion_embedding_path="emb.pt",
                scheduler_name="DDIM",
                variant="fp16",
                is_sdxl=True,
                text_inversion_token="tok_neg",
                lora_scale=0.7,
            ),
        )
        self.assertEqual(g._lora_file_name, "lora.safetensors")
        self.assertEqual(g._vae_file_name, "vae.safetensors")
        self.assertIs(g._pipe, self.get_pipe.return_value)

    def test_empty_strings_and_multiple_loras(self):
        g = gmod.SDImageGenerator("model", [Path("/x/l1.safetensors"), "/y/l2.safetensors"], "")
        args, _ = self.get_pipe.call_args
        self.assertEqual(args, ("model", ["/x/l1.safetensors", "/y/l2.safetensors"], None))
        self.assertEqual(g._lora_file_name, "l1.safetensors, l2.safetensors")
        self.assertIsNone(g._vae_file_name)

    def test_init_string_lora_and_path_vae(self):
        g = gmod.SDImageGenerator("model", "/x/lora.pt", Path("/y/vae.pt"))
        self.assertEqual(g._lora_file_name, "lora.pt")
        self.assertEqual(g._vae_file_name, "vae.pt")

    def test_init_none_paths(self):
        g = gmod.SDImageGenerator("model", None, None)
        self.assertIsNone(g._lora_file_name)
        self.assertIsNone(g._vae_file_name)

    def test_generate_images_with_seed(self):
        self.get_pipe.return_value._tinysd_device = "cuda"
        g = gmod.SDImageGenerator("model", "/x/lora.pt", None)
        out = g.generate_images("pos", "neg", height=64, width=128, steps=4, guidance_scale=5.0,
                                seed=7, nbimages=3, clip_skip=2)
        self.assertIsInstance(out, StableDiffusionOutput)
        self.assertEqual(out.images, ["img-seed-7", "img-seed-8", "img-seed-9"])
        self.assertEqual(self.gen_image.call_count, 3)
        args, kwargs = self.gen_image.call_args
        self.assertEqual(args, ("pos", "neg", g._pipe))
        self.assertEqual(kwargs["clip_skip"], 2)
        self.assertEqual(
            (out.base_model_id, out.lora_file_name, out.vae_file_name, out.positive_prompt,
             out.negative_prompt, out.height, out.width, out.steps, out.guidance_scale, out.seed,
             out.device),
            ("model", "lora.pt", None, "pos", "neg", 64, 128, 4, 5.0, 7, "cuda"),
        )

    def test_output_device_defaults_to_none_for_backward_compat(self):
        out = StableDiffusionOutput(
            base_model_id="m",
            lora_file_name=None,
            vae_file_name=None,
            positive_prompt="p",
            negative_prompt="n",
            height=64,
            width=64,
            steps=1,
            guidance_scale=7.5,
            seed=1,
        )
        self.assertIsNone(out.device)

    def test_generate_images_without_seed(self):
        g = gmod.SDImageGenerator("model", None, None)
        out = g.generate_images("pos", "neg", nbimages=2)
        self.assertEqual(out.images, ["img-seed-None", "img-seed-None"])
        self.assertIsNone(out.seed)

    def test_face_adapter_and_multi_image_caching(self):
        import PIL.Image

        pipe = self.get_pipe.return_value
        pipe._tinysd_face_adapter_mode = "clip"
        pipe._tinysd_face_default_combine = "mean"

        g = gmod.SDImageGenerator(
            "RunDiffusion/Juggernaut-XL-v9",
            None,
            None,
            device="auto",
            face_adapter="plus-face",
            face_scale=0.65,
        )
        _, init_kw = self.get_pipe.call_args
        self.assertEqual(init_kw["device"], "auto")
        self.assertEqual(init_kw["face_adapter"], "plus-face")
        self.assertEqual(init_kw["face_scale"], 0.65)

        refs = [PIL.Image.new("RGB", (64, 64)), PIL.Image.new("RGB", (64, 64))]
        with mock.patch.object(g, "prepare_face", wraps=g.prepare_face) as spy_prep:
            out = g.generate_images(
                "1girl, cafe",
                "blurry",
                seed=10,
                nbimages=3,
                face_images=refs,
                face_scale=0.7,
                crop_face=False,
            )
            spy_prep.assert_called_once()

        self.assertEqual(out.face_adapter_name, "plus-face")
        self.assertEqual(out.face_image_names, "pil_image_0, pil_image_1")
        self.assertEqual(out.face_scale, 0.7)
        self.assertEqual(self.gen_image.call_count, 3)

    def test_low_memory_forwarded_and_prepares_face_for_single_image(self):
        import PIL.Image

        pipe = self.get_pipe.return_value
        pipe._tinysd_face_adapter_mode = "clip"
        pipe._tinysd_face_default_combine = "mean"

        g = gmod.SDImageGenerator(
            "RunDiffusion/Juggernaut-XL-v9",
            None,
            None,
            face_adapter="plus-face",
            low_memory=True,
        )
        _, init_kw = self.get_pipe.call_args
        self.assertTrue(init_kw["low_memory"])

        with mock.patch.object(g, "prepare_face", wraps=g.prepare_face) as spy_prep:
            g.generate_images(
                "1girl",
                "blurry",
                nbimages=1,
                face_images=PIL.Image.new("RGB", (64, 64)),
                crop_face=False,
            )
            spy_prep.assert_called_once()
        self.assertTrue(self.gen_image.call_args.kwargs["low_memory"])


class TestPublicApi(unittest.TestCase):
    def test_package_exports(self):
        import tinysd
        for name in tinysd.__all__:
            self.assertTrue(hasattr(tinysd, name), name)

    def test_legacy_sd_module_reexports(self):
        from tinysd import sd
        from tinysd.generator import SDImageGenerator
        from tinysd.prompt import convert_a1111_to_compel
        self.assertIs(sd.SDImageGenerator, SDImageGenerator)
        self.assertIs(sd.convert_a1111_to_compel, convert_a1111_to_compel)
        for name in ("get_stable_diffusion_pipeline", "generate_image", "set_scheduler",
                     "SCHEDULERS", "MODEL_ID_ALIASES", "StableDiffusionOutput"):
            self.assertTrue(hasattr(sd, name), name)


if __name__ == "__main__":
    unittest.main()
