import os
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

import PIL.Image
import torch

from tinysd import face as fmod


class TestFaceAdapterSpecs(unittest.TestCase):
    def test_presets_for_sd15_and_sdxl(self):
        pf_sd15 = fmod.resolve_face_adapter_spec("plus-face", is_sdxl=False)
        self.assertEqual(pf_sd15.repo_id, "h94/IP-Adapter")
        self.assertEqual(pf_sd15.subfolder, "models")
        self.assertEqual(pf_sd15.weight_name, "ip-adapter-plus-face_sd15.safetensors")
        self.assertEqual(pf_sd15.mode, "clip")

        pf_xl = fmod.resolve_face_adapter_spec("ip-adapter-plus-face", is_sdxl=True)
        self.assertEqual(pf_xl.subfolder, "sdxl_models")
        self.assertEqual(pf_xl.weight_name, "ip-adapter-plus-face_sdxl_vit-h.safetensors")
        self.assertEqual(pf_xl.image_encoder_subfolder, "models/image_encoder")

        fid_xl = fmod.resolve_face_adapter_spec("faceid", is_sdxl=True)
        self.assertEqual(fid_xl.mode, "faceid")
        self.assertEqual(fid_xl.weight_name, "ip-adapter-faceid_sdxl.bin")
        self.assertEqual(fid_xl.lora_weight_name, "ip-adapter-faceid_sdxl_lora.safetensors")
        self.assertEqual(fid_xl.default_combine, "mean")

        port_xl = fmod.resolve_face_adapter_spec("faceid-portrait", is_sdxl=True)
        self.assertEqual(port_xl.default_combine, "stack")
        self.assertIsNone(port_xl.lora_weight_name)

        p2_xl = fmod.resolve_face_adapter_spec("faceid-plusv2", is_sdxl=True)
        self.assertEqual(p2_xl.mode, "faceid_plus")
        self.assertTrue(p2_xl.shortcut)
        self.assertEqual(p2_xl.image_encoder_repo, "h94/IP-Adapter")

    def test_custom_file_and_hub_subpath(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom = os.path.join(tmp, "my_faceid_plusv2_custom.bin")
            with open(custom, "wb") as fh:
                fh.write(b"x")
            spec = fmod.resolve_face_adapter_spec(Path(custom), is_sdxl=True)
            self.assertEqual(spec.mode, "faceid_plus")
            self.assertTrue(spec.shortcut)
            self.assertEqual(spec.weight_name, "my_faceid_plusv2_custom.bin")

        hub_spec = fmod.resolve_face_adapter_spec("org/repo/sub/ip-adapter-face_sdxl.safetensors", is_sdxl=True)
        self.assertEqual(hub_spec.repo_id, "org/repo")
        self.assertEqual(hub_spec.subfolder, "sub")
        self.assertEqual(hub_spec.weight_name, "ip-adapter-face_sdxl.safetensors")
        self.assertEqual(hub_spec.mode, "clip")

    def test_unknown_preset_raises(self):
        with self.assertRaises(ValueError):
            fmod.resolve_face_adapter_spec("nonexistent-preset", is_sdxl=False)


class TestMultiPhotoFaceConditioning(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.img1_path = os.path.join(self.tmp.name, "girl_front.png")
        self.img2_path = os.path.join(self.tmp.name, "girl_side.png")
        PIL.Image.new("RGB", (128, 128), color=(200, 150, 140)).save(self.img1_path)
        PIL.Image.new("RGB", (160, 120), color=(190, 140, 130)).save(self.img2_path)

    def test_clip_single_and_multi_photo(self):
        single = fmod.prepare_face_conditioning(self.img1_path, mode="clip", crop_face=False)
        self.assertEqual(single.source_names, ["girl_front.png"])
        self.assertEqual(len(single.cropped_faces), 1)

        multi = fmod.prepare_face_conditioning(
            [Path(self.img1_path), PIL.Image.new("RGBA", (96, 96), color=(10, 20, 30, 255))],
            mode="clip",
            crop_face=False,
        )
        self.assertEqual(multi.source_names, ["girl_front.png", "pil_image_1"])
        self.assertEqual(len(multi.cropped_faces), 2)
        self.assertEqual(multi.cropped_faces[1].mode, "RGB")

        pipe = types.SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
        kw = fmod.build_pipeline_face_kwargs(pipe, multi, batch_size=2, guidance_scale=7.0)
        self.assertIn("ip_adapter_image", kw)
        self.assertEqual(len(kw["ip_adapter_image"]), 1)
        self.assertEqual(len(kw["ip_adapter_image"][0]), 2)

    def test_faceid_mean_and_stack_pooling_with_partial_miss(self):
        v1 = torch.zeros(512)
        v1[0] = 3.0
        v2 = torch.zeros(512)
        v2[1] = 4.0

        fake_face_1 = types.SimpleNamespace(bbox=[10, 10, 90, 90], normed_embedding=v1.numpy(), kps=None)
        fake_face_2 = types.SimpleNamespace(bbox=[5, 5, 80, 80], normed_embedding=v2.numpy(), kps=None)

        fake_app = mock.MagicMock()
        # 1st photo -> face_1, 2nd photo -> face_2, 3rd photo -> no face even after padding retry
        fake_app.get.side_effect = [[fake_face_1], [fake_face_2], [], []]

        img3 = PIL.Image.new("RGB", (64, 64))
        with mock.patch.object(fmod, "_get_insightface_analyzer", return_value=fake_app):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                prep_mean = fmod.prepare_face_conditioning(
                    [self.img1_path, self.img2_path, img3],
                    mode="faceid",
                    combine="mean",
                )
            self.assertTrue(any("No face detected in 1" in str(w.message) for w in caught))

        self.assertEqual(prep_mean.id_embeds.shape, (1, 1, 512))
        norm = torch.linalg.vector_norm(prep_mean.id_embeds[0, 0]).item()
        self.assertAlmostEqual(norm, 1.0, places=5)
        # Equal unit contributions from axis 0 and axis 1 -> [1/sqrt(2), 1/sqrt(2), 0, ...]
        self.assertAlmostEqual(prep_mean.id_embeds[0, 0, 0].item(), 2 ** -0.5, places=5)
        self.assertAlmostEqual(prep_mean.id_embeds[0, 0, 1].item(), 2 ** -0.5, places=5)

        fake_app.get.side_effect = [[fake_face_1], [fake_face_2]]
        with mock.patch.object(fmod, "_get_insightface_analyzer", return_value=fake_app):
            prep_stack = fmod.prepare_face_conditioning(
                [self.img1_path, self.img2_path],
                mode="faceid",
                combine="stack",
            )
        self.assertEqual(prep_stack.id_embeds.shape, (1, 2, 512))

        pipe = types.SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
        kw_cfg = fmod.build_pipeline_face_kwargs(pipe, prep_stack, batch_size=2, guidance_scale=7.5)
        self.assertEqual(kw_cfg["ip_adapter_image_embeds"][0].shape, (2, 2, 512))
        self.assertTrue(torch.all(kw_cfg["ip_adapter_image_embeds"][0][0] == 0))

        kw_nocfg = fmod.build_pipeline_face_kwargs(pipe, prep_mean, batch_size=2, guidance_scale=1.0)
        self.assertEqual(kw_nocfg["ip_adapter_image_embeds"][0].shape, (1, 1, 512))

    def test_faceid_plus_populates_projection_clip_embeds(self):
        prep = fmod.PreparedFaceConditioning(
            mode="faceid_plus",
            source_names=["a.jpg", "b.jpg"],
            cropped_faces=[
                PIL.Image.new("RGB", (224, 224)),
                PIL.Image.new("RGB", (224, 224)),
            ],
            id_embeds=torch.ones((1, 1, 512)),
            combine="mean",
        )
        proj_layer = types.SimpleNamespace(clip_embeds=None, shortcut_scale=1.0)
        pipe = mock.MagicMock()
        pipe._execution_device = torch.device("cpu")
        pipe.dtype = torch.float32
        pipe.unet.encoder_hid_proj.image_projection_layers = [proj_layer]
        pipe.encode_image.return_value = (torch.ones((2, 257, 1280)), torch.zeros((2, 257, 1280)))

        kw = fmod.build_pipeline_face_kwargs(
            pipe, prep, batch_size=3, guidance_scale=6.0, shortcut_scale=0.8
        )
        # 2 * batch_size = 6, M = 1 (mean), seq = 257, dim = 1280
        self.assertEqual(proj_layer.clip_embeds.shape, (6, 1, 257, 1280))
        self.assertEqual(proj_layer.shortcut_scale, 0.8)
        self.assertEqual(kw["ip_adapter_image_embeds"][0].shape, (2, 1, 512))

    def test_low_memory_downscales_cpu_insightface_and_caches_clip_embeds(self):
        big = PIL.Image.new("RGB", (2400, 1800), color=(180, 120, 110))
        prep_clip = fmod.prepare_face_conditioning(big, mode="clip", crop_face=False, low_memory=True)
        self.assertLessEqual(max(prep_clip.cropped_faces[0].size), 512)

        pipe = mock.MagicMock()
        pipe._execution_device = torch.device("cpu")
        pipe.dtype = torch.float32
        pipe.image_encoder = torch.nn.Linear(2, 2)
        pipe.unet.encoder_hid_proj.image_projection_layers = [types.SimpleNamespace()]
        pipe.encode_image.return_value = (torch.ones((1, 257, 1280)), torch.zeros((1, 257, 1280)))

        kw1 = fmod.build_pipeline_face_kwargs(pipe, prep_clip, batch_size=1, guidance_scale=7.0, low_memory=True)
        self.assertIn("ip_adapter_image_embeds", kw1)
        self.assertEqual(kw1["ip_adapter_image_embeds"][0].shape, (2, 1, 257, 1280))
        self.assertEqual(pipe.encode_image.call_count, 1)

        # Second call reuses cached CPU CLIP tensors without re-running encode_image
        kw2 = fmod.build_pipeline_face_kwargs(pipe, prep_clip, batch_size=1, guidance_scale=7.0, low_memory=True)
        self.assertEqual(pipe.encode_image.call_count, 1)
        self.assertEqual(kw2["ip_adapter_image_embeds"][0].shape, (2, 1, 257, 1280))

        # FaceID low_memory uses cpu_only=True and evicts analyzer cache after extraction
        v = torch.zeros(512)
        v[0] = 1.0
        fake_face = types.SimpleNamespace(bbox=[0, 0, 50, 50], normed_embedding=v.numpy(), kps=None)
        fake_app = mock.MagicMock()
        fake_app.get.return_value = [fake_face]
        fmod._FACE_ANALYZER_CACHE["dummy"] = object()
        with mock.patch.object(fmod, "_get_insightface_analyzer", return_value=fake_app) as mock_get:
            fmod.prepare_face_conditioning(self.img1_path, mode="faceid", low_memory=True)
        mock_get.assert_called_once_with(cpu_only=True)
        self.assertEqual(len(fmod._FACE_ANALYZER_CACHE), 0)

    def test_tpu_encode_clip_faces_uses_bfloat16(self):
        try:
            tpu_dev = torch.device("tpu:0")
        except RuntimeError:
            torch.utils.rename_privateuse1_backend("tpu")
            tpu_dev = torch.device("tpu:0")

        prep_clip = fmod.prepare_face_conditioning(self.img1_path, mode="clip", crop_face=False)
        observed_inference_mode = []

        def fake_encode_image(faces, device, num_images, output_hidden_state):
            observed_inference_mode.append(torch.is_inference_mode_enabled())
            return (torch.ones((1, 257, 1280)), torch.zeros((1, 257, 1280)))

        pipe = mock.MagicMock()
        pipe._execution_device = tpu_dev
        pipe.dtype = torch.bfloat16
        img_enc = torch.nn.Linear(2, 2)
        pipe.image_encoder = img_enc
        pipe.unet.encoder_hid_proj.image_projection_layers = [types.SimpleNamespace()]
        pipe.encode_image.side_effect = fake_encode_image

        orig_to = torch.Tensor.to

        def fake_tensor_to(tensor, *args, **kwargs):
            dev = kwargs.get("device", args[0] if args else None)
            dt = kwargs.get("dtype", None)
            if isinstance(dev, torch.device) and dev.type == "tpu":
                return orig_to(tensor, dtype=dt) if dt is not None else tensor
            return orig_to(tensor, *args, **kwargs)

        with mock.patch.object(img_enc, "to", return_value=img_enc), \
             mock.patch.object(torch.Tensor, "to", fake_tensor_to):
            kw = fmod.build_pipeline_face_kwargs(
                pipe, prep_clip, batch_size=1, guidance_scale=7.0, low_memory=True
            )
        self.assertEqual(observed_inference_mode, [True])
        self.assertEqual(kw["ip_adapter_image_embeds"][0].dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
