import json
import os
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

import torch

from tinysd import pipeline as pl


class TestGetStableDiffusionPipeline(unittest.TestCase):
    def setUp(self):
        patches = {
            "sd_cls": mock.patch.object(pl, "StableDiffusionPipeline"),
            "xl_cls": mock.patch.object(pl, "StableDiffusionXLPipeline"),
            "set_scheduler": mock.patch.object(pl, "set_scheduler"),
            "vae_cls": mock.patch.object(pl, "AutoencoderKL"),
            "load_file": mock.patch.object(pl, "load_file"),
            "safe_open": mock.patch.object(pl, "safe_open"),
            "hf_download": mock.patch.object(pl, "hf_hub_download"),
            "list_repo_files": mock.patch.object(pl, "list_repo_files"),
            "auto_model": mock.patch.object(pl, "AutoModel"),
            "auto_tok": mock.patch.object(pl, "AutoTokenizer"),
            "clip_vision": mock.patch.object(pl, "CLIPVisionModelWithProjection"),
            "cuda_avail": mock.patch.object(torch.cuda, "is_available", return_value=False),
        }
        self.m = {k: p.start() for k, p in patches.items()}
        for p in patches.values():
            self.addCleanup(p.stop)
        self.sd_pipe = self.m["sd_cls"].from_pretrained.return_value
        self.sd_pipe.tokenizer_2 = None
        self.sd_pipe.text_encoder_2 = None
        self.xl_pipe = self.m["xl_cls"].from_pretrained.return_value
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _touch(self, name, content=b""):
        path = os.path.join(self.tmp.name, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(content)
        return path

    def test_sd15_from_pretrained_cpu(self):
        pipe = pl.get_stable_diffusion_pipeline("some/sd-model", None, None)
        self.assertIs(pipe, self.sd_pipe)
        self.m["sd_cls"].from_pretrained.assert_called_once_with(
            "some/sd-model", torch_dtype=torch.float32, safety_checker=None
        )
        self.m["set_scheduler"].assert_called_once_with(self.sd_pipe, "Euler")
        self.sd_pipe.to.assert_not_called()

    def test_alias_resolved_and_stripped(self):
        pl.get_stable_diffusion_pipeline("  runwayml/stable-diffusion-v1-5 ", None, None)
        args, _ = self.m["sd_cls"].from_pretrained.call_args
        self.assertEqual(args[0], "stable-diffusion-v1-5/stable-diffusion-v1-5")

    def test_xl_selected_without_safety_checker(self):
        pipe = pl.get_stable_diffusion_pipeline("stabilityai/stable-diffusion-xl-base-1.0", None, None)
        self.assertIs(pipe, self.xl_pipe)
        _, kwargs = self.m["xl_cls"].from_pretrained.call_args
        self.assertNotIn("safety_checker", kwargs)

    def test_sdxl_cuda_without_custom_vae_enables_force_upcast(self):
        self.m["cuda_avail"].return_value = True
        moved = self.xl_pipe.to.return_value
        pl.get_stable_diffusion_pipeline("stabilityai/stable-diffusion-xl-base-1.0", None, None, cuda=True)
        moved.vae.register_to_config.assert_called_once_with(force_upcast=True)
        self.sd_pipe.to.return_value.vae.register_to_config.assert_not_called()

    def test_fp16_variant_fallback_for_fp16_only_repo(self):
        self.m["cuda_avail"].return_value = True
        self.m["xl_cls"].from_pretrained.side_effect = [
            OSError(
                "Error no file named model.safetensors, or pytorch_model.bin, found in directory "
                "/root/.cache/huggingface/hub/models--RunDiffusion--Juggernaut-XL-v9/text_encoder."
            ),
            self.xl_pipe,
        ]
        moved = self.xl_pipe.to.return_value
        pipe = pl.get_stable_diffusion_pipeline("RunDiffusion/Juggernaut-XL-v9", None, None, cuda=True)
        self.assertIs(pipe, moved)
        self.assertEqual(self.m["xl_cls"].from_pretrained.call_count, 2)
        _, second_kwargs = self.m["xl_cls"].from_pretrained.call_args
        self.assertEqual(second_kwargs["variant"], "fp16")
        self.assertEqual(second_kwargs["torch_dtype"], torch.float16)

    def test_explicit_variant_passed_directly(self):
        pl.get_stable_diffusion_pipeline("RunDiffusion/Juggernaut-XL-v9", None, None, variant="fp16")
        self.m["xl_cls"].from_pretrained.assert_called_once_with(
            "RunDiffusion/Juggernaut-XL-v9", torch_dtype=torch.float32, variant="fp16"
        )

    def test_single_file_hub_repo_fallback(self):
        self.m["cuda_avail"].return_value = True
        self.m["sd_cls"].from_pretrained.side_effect = OSError(
            "cyberdelia/CyberRealistic does not appear to have a file named model_index.json."
        )
        self.m["list_repo_files"].return_value = [
            "README.md",
            "CyberRealistic_V9_FP32.safetensors",
            "CyberRealistic_V9_FP16.safetensors",
            "CyberRealistic_V9_inpainting.safetensors",
        ]
        downloaded = self._touch("CyberRealistic_V9_FP16.safetensors")
        self.m["hf_download"].return_value = downloaded
        single_pipe = self.m["sd_cls"].from_single_file.return_value
        moved = single_pipe.to.return_value

        pipe = pl.get_stable_diffusion_pipeline("cyberdelia/CyberRealistic", None, None, cuda=True)
        self.m["hf_download"].assert_called_once_with(
            repo_id="cyberdelia/CyberRealistic", filename="CyberRealistic_V9_FP16.safetensors"
        )
        self.m["sd_cls"].from_single_file.assert_called_once_with(
            downloaded, torch_dtype=torch.float16, safety_checker=None
        )
        self.assertIs(pipe, moved)

    def test_hub_file_subpath_resolved(self):
        downloaded = self._touch("Juggernaut-XL_v9.safetensors")
        self.m["hf_download"].return_value = downloaded
        pl.get_stable_diffusion_pipeline(
            "RunDiffusion/Juggernaut-XL-v9/Juggernaut-XL_v9.safetensors", None, None
        )
        self.m["hf_download"].assert_called_once_with(
            repo_id="RunDiffusion/Juggernaut-XL-v9", filename="Juggernaut-XL_v9.safetensors"
        )
        self.m["xl_cls"].from_single_file.assert_called_once_with(downloaded, torch_dtype=torch.float32)

    def test_helloworld_and_sdxl_mismatch_fallback(self):
        pl.get_stable_diffusion_pipeline("stablediffusionapi/leosams-helloworld-v32", None, None)
        self.m["xl_cls"].from_pretrained.assert_called_once()

        self.m["xl_cls"].from_pretrained.reset_mock()
        self.m["sd_cls"].from_pretrained.side_effect = ValueError(
            "Pipeline expected {'feature_extractor', 'unet'}, but only {'unet'} were passed."
        )
        pl.get_stable_diffusion_pipeline("org/custom-unlabeled-model", None, None)
        self.m["xl_cls"].from_pretrained.assert_called_once_with(
            "org/custom-unlabeled-model", torch_dtype=torch.float32
        )

    def test_safetensors_header_detects_sdxl_even_without_xl_in_name(self):
        ckpt = self._touch("custom_portrait_model.safetensors", content=b"nonempty")
        cm = mock.MagicMock()
        cm.__enter__.return_value.keys.return_value = [
            "conditioner.embedders.0.transformer.text_model.embeddings.weight",
            "conditioner.embedders.1.model.token_embedding.weight",
        ]
        self.m["safe_open"].return_value = cm
        pl.get_stable_diffusion_pipeline(ckpt, None, None)
        self.m["xl_cls"].from_single_file.assert_called_once_with(ckpt, torch_dtype=torch.float32)

    def test_parent_dir_with_xl_does_not_force_sdxl_on_sd15_file(self):
        ckpt = self._touch("sub_xl_folder/chilloutmix.safetensors")
        pl.get_stable_diffusion_pipeline(ckpt, None, None)
        self.m["sd_cls"].from_single_file.assert_called_once()
        self.m["xl_cls"].from_single_file.assert_not_called()

    def test_local_diffusers_dir_reads_model_index_json(self):
        model_dir = os.path.join(self.tmp.name, "my_local_dir")
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "model_index.json"), "w", encoding="utf-8") as fh:
            json.dump({"_class_name": "StableDiffusionXLPipeline"}, fh)
        pl.get_stable_diffusion_pipeline(model_dir, None, None)
        self.m["xl_cls"].from_pretrained.assert_called_once()

    def test_single_file_checkpoint(self):
        ckpt = self._touch("model.safetensors")
        pipe = pl.get_stable_diffusion_pipeline(ckpt, None, None)
        self.m["sd_cls"].from_single_file.assert_called_once()
        self.m["sd_cls"].from_pretrained.assert_not_called()
        self.assertIs(pipe, self.m["sd_cls"].from_single_file.return_value)

    def test_cuda_moves_pipe_and_uses_fp16(self):
        self.m["cuda_avail"].return_value = True
        moved = self.sd_pipe.to.return_value
        pipe = pl.get_stable_diffusion_pipeline("some/sd-model", None, None, cuda=True)
        _, kwargs = self.m["sd_cls"].from_pretrained.call_args
        self.assertEqual(kwargs["torch_dtype"], torch.float16)
        self.sd_pipe.to.assert_called_once_with("cuda")
        self.assertIs(pipe, moved)

    def test_cuda_flag_false_stays_on_cpu(self):
        self.m["cuda_avail"].return_value = True
        pl.get_stable_diffusion_pipeline("some/sd-model", None, None, cuda=False)
        self.sd_pipe.to.assert_not_called()

    def test_custom_scheduler_name_forwarded(self):
        pl.get_stable_diffusion_pipeline("some/sd-model", None, None, scheduler_name="DDIM")
        self.m["set_scheduler"].assert_called_once_with(self.sd_pipe, "DDIM")

    def test_text_encoder_and_tokenizer(self):
        pl.get_stable_diffusion_pipeline("some/sd-model", None, None, text_encoder_id="enc", tokenizer_id="tok")
        self.m["auto_model"].from_pretrained.assert_called_once_with("enc", torch_dtype=torch.float32)
        self.m["auto_tok"].from_pretrained.assert_called_once_with("tok")
        _, kwargs = self.m["sd_cls"].from_pretrained.call_args
        self.assertIs(kwargs["text_encoder"], self.m["auto_model"].from_pretrained.return_value)
        self.assertIs(kwargs["tokenizer"], self.m["auto_tok"].from_pretrained.return_value)

    def test_only_one_of_encoder_tokenizer_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pl.get_stable_diffusion_pipeline("some/sd-model", None, None, text_encoder_id="enc")
        self.assertTrue(any("tokenizer_id" in str(w.message) for w in caught))
        self.m["auto_model"].from_pretrained.assert_not_called()
        _, kwargs = self.m["sd_cls"].from_pretrained.call_args
        self.assertNotIn("text_encoder", kwargs)

    def test_vae_single_file(self):
        vae = self._touch("vae.safetensors")
        pipe = pl.get_stable_diffusion_pipeline("some/sd-model", None, Path(vae))
        self.m["vae_cls"].from_single_file.assert_called_once_with(vae, torch_dtype=torch.float32)
        self.assertIs(pipe.vae, self.m["vae_cls"].from_single_file.return_value)

    def test_vae_single_file_fallback_to_state_dict(self):
        vae = self._touch("vae.safetensors")
        self.m["vae_cls"].from_single_file.side_effect = RuntimeError("bad")
        original_vae = self.sd_pipe.vae
        pl.get_stable_diffusion_pipeline("some/sd-model", None, vae)
        self.m["load_file"].assert_called_once_with(vae)
        original_vae.load_state_dict.assert_called_once_with(self.m["load_file"].return_value, strict=False)

    def test_vae_pt_fallback_uses_torch_load(self):
        vae = self._touch("vae.pt")
        self.m["vae_cls"].from_single_file.side_effect = RuntimeError("bad")
        original_vae = self.sd_pipe.vae
        with mock.patch.object(torch, "load", return_value={"state_dict": {"w": 1}}) as mock_tload:
            pl.get_stable_diffusion_pipeline("some/sd-model", None, vae)
        mock_tload.assert_called_once()
        original_vae.load_state_dict.assert_called_once_with({"w": 1}, strict=False)

    def test_vae_pretrained(self):
        pipe = pl.get_stable_diffusion_pipeline("some/sd-model", None, "some/vae-repo")
        self.m["vae_cls"].from_pretrained.assert_called_once_with("some/vae-repo", torch_dtype=torch.float32)
        self.assertIs(pipe.vae, self.m["vae_cls"].from_pretrained.return_value)

    def test_empty_vae_string_skipped(self):
        pl.get_stable_diffusion_pipeline("some/sd-model", None, "")
        self.m["vae_cls"].from_pretrained.assert_not_called()
        self.m["vae_cls"].from_single_file.assert_not_called()

    def test_lora_file(self):
        lora = self._touch("my_lora.safetensors")
        pl.get_stable_diffusion_pipeline("some/sd-model", Path(lora), None, lora_scale=0.65)
        self.sd_pipe.load_lora_weights.assert_called_once_with(self.tmp.name, weight_name="my_lora.safetensors")
        self.assertEqual(self.sd_pipe._tinysd_lora_scale, 0.65)

    def test_lora_dir_with_default_weights(self):
        self._touch("pytorch_lora_weights.safetensors")
        pl.get_stable_diffusion_pipeline("some/sd-model", self.tmp.name, None)
        self.sd_pipe.load_lora_weights.assert_called_once_with(
            self.tmp.name, weight_name="pytorch_lora_weights.safetensors"
        )

    def test_lora_dir_with_single_custom_safetensors(self):
        lora_dir = os.path.join(self.tmp.name, "custom_lora")
        os.makedirs(lora_dir, exist_ok=True)
        self._touch("custom_lora/add_detail.safetensors")
        pl.get_stable_diffusion_pipeline("some/sd-model", lora_dir, None)
        self.sd_pipe.load_lora_weights.assert_called_once_with(lora_dir, weight_name="add_detail.safetensors")

    def test_lora_repo_id(self):
        pl.get_stable_diffusion_pipeline("some/sd-model", "user/lora-repo", None)
        self.sd_pipe.load_lora_weights.assert_called_once_with("user/lora-repo")

    def test_multiple_loras_and_weights(self):
        l1 = self._touch("add_detail.safetensors")
        l2 = self._touch("korean_doll.safetensors")
        pl.get_stable_diffusion_pipeline("some/sd-model", [l1, l2], None, lora_scale=[0.5, 0.4])
        self.assertEqual(self.sd_pipe.load_lora_weights.call_count, 2)
        self.sd_pipe.set_adapters.assert_called_once_with(["lora_0", "lora_1"], adapter_weights=[0.5, 0.4])

    def test_empty_lora_string_skipped(self):
        pl.get_stable_diffusion_pipeline("some/sd-model", "", None)
        self.sd_pipe.load_lora_weights.assert_not_called()

    def test_textual_inversion_uses_filename_stem_and_custom_token(self):
        pl.get_stable_diffusion_pipeline(
            "some/sd-model", None, None, text_inversion_embedding_path="/models/ng_deepnegative_v1_75t.pt"
        )
        self.sd_pipe.load_textual_inversion.assert_called_once_with(
            "/models/ng_deepnegative_v1_75t.pt", token="ng_deepnegative_v1_75t"
        )

        self.sd_pipe.load_textual_inversion.reset_mock()
        pl.get_stable_diffusion_pipeline(
            "some/sd-model", None, None, text_inversion_embedding_path="EasyNegative.safetensors"
        )
        self.sd_pipe.load_textual_inversion.assert_called_once_with(
            "EasyNegative.safetensors", token="EasyNegative"
        )

        self.sd_pipe.load_textual_inversion.reset_mock()
        pl.get_stable_diffusion_pipeline(
            "some/sd-model",
            None,
            None,
            text_inversion_embedding_path="emb.pt",
            text_inversion_token="custom_neg",
        )
        self.sd_pipe.load_textual_inversion.assert_called_once_with("emb.pt", token="custom_neg")

    def test_multiple_textual_inversions(self):
        pl.get_stable_diffusion_pipeline(
            "some/sd-model",
            None,
            None,
            text_inversion_embedding_path=["ng_deepnegative_v1_75t.pt", "badhandv4.pt"],
        )
        self.assertEqual(
            self.sd_pipe.load_textual_inversion.call_args_list,
            [
                mock.call("ng_deepnegative_v1_75t.pt", token="ng_deepnegative_v1_75t"),
                mock.call("badhandv4.pt", token="badhandv4"),
            ],
        )

    def test_sdxl_dual_encoder_textual_inversion(self):
        emb = self._touch("unaestheticXL.safetensors", content=b"nonempty")
        clip_l_tensor = object()
        clip_g_tensor = object()
        self.m["load_file"].return_value = {"clip_l": clip_l_tensor, "clip_g": clip_g_tensor}

        pl.get_stable_diffusion_pipeline(
            "RunDiffusion/Juggernaut-XL-v9",
            None,
            None,
            text_inversion_embedding_path=emb,
        )
        self.assertEqual(
            self.xl_pipe.load_textual_inversion.call_args_list,
            [
                mock.call(
                    clip_l_tensor,
                    token="unaestheticXL",
                    text_encoder=self.xl_pipe.text_encoder,
                    tokenizer=self.xl_pipe.tokenizer,
                ),
                mock.call(
                    clip_g_tensor,
                    token="unaestheticXL",
                    text_encoder=self.xl_pipe.text_encoder_2,
                    tokenizer=self.xl_pipe.tokenizer_2,
                ),
            ],
        )

    def test_no_textual_inversion_by_default(self):
        pl.get_stable_diffusion_pipeline("some/sd-model", None, None)
        self.sd_pipe.load_textual_inversion.assert_not_called()

    def test_mps_device_auto_and_sdxl_force_upcast(self):
        moved = self.xl_pipe.to.return_value
        with mock.patch.object(torch.backends.mps, "is_available", return_value=True):
            pipe = pl.get_stable_diffusion_pipeline(
                "stabilityai/stable-diffusion-xl-base-1.0", None, None, device="auto"
            )
        self.xl_pipe.to.assert_called_once_with("mps")
        moved.vae.register_to_config.assert_called_once_with(force_upcast=True)
        self.assertIs(pipe, moved)

    def test_plus_face_adapter_sdxl_registers_vit_h_encoder(self):
        pipe = pl.get_stable_diffusion_pipeline(
            "stabilityai/stable-diffusion-xl-base-1.0",
            None,
            None,
            face_adapter="plus-face",
            face_scale=0.7,
        )
        self.m["clip_vision"].from_pretrained.assert_called_once_with(
            "h94/IP-Adapter",
            torch_dtype=torch.float32,
            subfolder="models/image_encoder",
        )
        pipe.register_modules.assert_called_once_with(
            image_encoder=self.m["clip_vision"].from_pretrained.return_value
        )
        pipe.load_ip_adapter.assert_called_once_with(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
            image_encoder_folder=None,
        )
        pipe.set_ip_adapter_scale.assert_called_once_with(0.7)
        self.assertEqual(pipe._tinysd_face_adapter_mode, "clip")

    def test_faceid_coexists_with_user_lora(self):
        user_lora = self._touch("skin_detail_xl.safetensors")
        self.xl_pipe.unet.peft_config = None
        pipe = pl.get_stable_diffusion_pipeline(
            "stabilityai/stable-diffusion-xl-base-1.0",
            user_lora,
            None,
            lora_scale=0.5,
            face_adapter="faceid",
            face_scale=0.65,
            face_lora_scale=0.9,
        )
        self.assertEqual(
            pipe.load_lora_weights.call_args_list,
            [
                mock.call(
                    "h94/IP-Adapter-FaceID",
                    weight_name="ip-adapter-faceid_sdxl_lora.safetensors",
                    adapter_name="faceid_0",
                ),
                mock.call(
                    self.tmp.name,
                    weight_name="skin_detail_xl.safetensors",
                    adapter_name="lora_0",
                ),
            ],
        )
        pipe.set_adapters.assert_called_once_with(["faceid_0", "lora_0"], adapter_weights=[0.9, 0.5])
        self.assertEqual(pipe._tinysd_face_adapter_mode, "faceid")

    def test_low_memory_fp16_first_vae_tiling_and_encoder_offload(self):
        self.m["cuda_avail"].return_value = True
        moved = self.xl_pipe.to.return_value
        img_enc = self.m["clip_vision"].from_pretrained.return_value

        pipe = pl.get_stable_diffusion_pipeline(
            "stabilityai/stable-diffusion-xl-base-1.0",
            None,
            None,
            cuda=True,
            face_adapter="plus-face",
            low_memory=True,
        )
        # Base SDXL loaded with variant='fp16' and low_cpu_mem_usage=True on first try
        self.m["xl_cls"].from_pretrained.assert_called_once_with(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16,
            variant="fp16",
            low_cpu_mem_usage=True,
        )
        # Image encoder kept on CPU (not moved to cuda) and loaded with low_cpu_mem_usage=True
        img_enc.to.assert_not_called()
        moved.enable_vae_slicing.assert_called_once_with()
        moved.enable_vae_tiling.assert_called_once_with()
        moved.load_ip_adapter.assert_called_once_with(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
            image_encoder_folder=None,
            low_cpu_mem_usage=True,
        )
        self.assertTrue(pipe._tinysd_low_memory)

    def _tpu_device(self) -> torch.device:
        try:
            return torch.device("tpu:0")
        except RuntimeError:
            torch.utils.rename_privateuse1_backend("tpu")
            return torch.device("tpu:0")

    def test_tpu_device_uses_bfloat16_skips_sdxl_force_upcast_and_syncs(self):
        tpu_dev = self._tpu_device()
        moved = self.xl_pipe.to.return_value
        with mock.patch.object(pl, "_get_tpu_device", return_value=tpu_dev) as mock_get_tpu, \
             mock.patch.object(pl, "_tpu_synchronize") as mock_sync:
            pipe = pl.get_stable_diffusion_pipeline(
                "stabilityai/stable-diffusion-xl-base-1.0",
                None,
                None,
                device="tpu",
            )
        mock_get_tpu.assert_called_once_with("tpu")
        self.m["xl_cls"].from_pretrained.assert_called_once_with(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.bfloat16,
        )
        self.xl_pipe.to.assert_called_once_with(tpu_dev)
        moved.vae.register_to_config.assert_not_called()
        mock_sync.assert_called_once_with()
        self.assertEqual(pipe._tinysd_device, "tpu:0")
        self.assertIs(pipe, moved)

    def test_auto_device_selects_tpu_when_cuda_and_mps_unavailable(self):
        tpu_dev = self._tpu_device()
        moved = self.sd_pipe.to.return_value
        with mock.patch.object(torch.backends.mps, "is_available", return_value=False), \
             mock.patch.object(pl, "_is_tpu_available", return_value=True), \
             mock.patch.object(pl, "_get_tpu_device", return_value=tpu_dev), \
             mock.patch.object(pl, "_tpu_synchronize"):
            pipe = pl.get_stable_diffusion_pipeline("some/sd-model", None, None, device="auto")
        _, kwargs = self.m["sd_cls"].from_pretrained.call_args
        self.assertEqual(kwargs["torch_dtype"], torch.bfloat16)
        self.sd_pipe.to.assert_called_once_with(tpu_dev)
        self.assertIs(pipe, moved)

    def test_tpu_low_memory_prefers_fp16_variant_and_casts_to_bfloat16(self):
        tpu_dev = self._tpu_device()
        with mock.patch.object(pl, "_get_tpu_device", return_value=tpu_dev), \
             mock.patch.object(pl, "_tpu_synchronize"):
            pl.get_stable_diffusion_pipeline(
                "stabilityai/stable-diffusion-xl-base-1.0",
                None,
                None,
                device="tpu",
                low_memory=True,
            )
        self.m["xl_cls"].from_pretrained.assert_called_once_with(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.bfloat16,
            variant="fp16",
            low_cpu_mem_usage=True,
        )


if __name__ == "__main__":
    unittest.main()
