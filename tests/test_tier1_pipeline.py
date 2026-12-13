import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_episode
import vast_manager


class TestTier1Pipeline(unittest.TestCase):
    def test_pro_workflow_schema_and_wiring(self) -> None:
        wf_path = ROOT / "workflows" / "wf_i2v_wan22_14b_pro.json"
        wf = json.loads(wf_path.read_text(encoding="utf-8"))

        vae_node = wf["15"]
        self.assertEqual(vae_node["class_type"], "VAEDecodeTiled")
        for req in ("samples", "vae", "tile_size", "overlap", "temporal_size", "temporal_overlap"):
            self.assertIn(req, vae_node["inputs"])

        rife_node = wf["16"]
        self.assertEqual(rife_node["class_type"], "RIFE VFI")
        for req in (
            "ckpt_name",
            "frames",
            "clear_cache_after_n_frames",
            "multiplier",
            "fast_mode",
            "ensemble",
            "scale_factor",
            "dtype",
            "torch_compile",
            "batch_size",
        ):
            self.assertIn(req, rife_node["inputs"])
        self.assertEqual(rife_node["inputs"]["frames"], ["15", 0])
        self.assertEqual(rife_node["inputs"]["ckpt_name"], "rife49.pth")

        vhs_node = wf["17"]
        self.assertEqual(vhs_node["class_type"], "VHS_VideoCombine")
        self.assertEqual(vhs_node["inputs"]["images"], ["16", 0])
        self.assertEqual(vhs_node["inputs"]["frame_rate"], "{{OUTPUT_FPS}}")
        self.assertEqual(vhs_node["inputs"]["crf"], 16)

    def test_render_and_sampling_params_pro_vs_economy(self) -> None:
        self.assertEqual(
            run_episode.render_params_for_mode("i2v_14b", 1080, 1920, 24, {}, quality_tier="pro"),
            (720, 1280, 16),
        )
        self.assertEqual(
            run_episode.render_params_for_mode("i2v_14b", 1920, 1080, 24, {}, quality_tier="pro"),
            (1280, 720, 16),
        )
        self.assertEqual(
            run_episode.render_params_for_mode("i2v_14b", 1080, 1920, 24, {}, quality_tier="economy"),
            (480, 832, 16),
        )
        self.assertEqual(
            run_episode.sampling_params_for_tier("i2v_14b", quality_tier="pro"),
            {"steps": 6, "split_step": 3, "rife_multiplier": 2},
        )
        self.assertEqual(
            run_episode.sampling_params_for_tier("i2v_14b", quality_tier="economy"),
            {"steps": 4, "split_step": 2, "rife_multiplier": 1},
        )
        self.assertEqual(run_episode.workflow_key_for_item("i2v_14b", "pro"), "i2v_14b_pro")
        self.assertEqual(run_episode.workflow_key_for_item("i2v_14b", "economy"), "i2v_14b")

    def test_required_modes_and_shot_filter(self) -> None:
        ep = {
            "episode_id": "test_ep",
            "keyframe_engine": "z_image",
            "segments": [
                {
                    "id": "seg_1",
                    "visuals": [
                        {"id": "shot_1", "mode": "i2v_14b", "sfx_prompt": "wind"},
                        {"id": "shot_2", "mode": "i2v_14b", "sfx_prompt": "hum"},
                    ],
                }
            ],
        }
        self.assertEqual(
            vast_manager.compute_required_modes(ep, "animate", cli_quality="pro"),
            ["i2v_14b", "rife", "sfx"],
        )
        self.assertEqual(
            vast_manager.compute_required_modes(ep, "animate", cli_quality="economy"),
            ["i2v_14b", "sfx"],
        )
        self.assertEqual(
            vast_manager.compute_required_modes(ep, "keyframes", cli_quality="pro"),
            ["keyframe_zimage"],
        )
        self.assertEqual(
            run_episode.required_workflow_keys(ep, "animate", allowed_shots={"shot_1"}, cli_quality="pro"),
            ["i2v_14b_pro", "sfx_v2a"],
        )
        self.assertEqual(
            run_episode.required_workflow_keys(ep, "animate", allowed_shots={"shot_1"}, cli_quality="economy"),
            ["i2v_14b", "sfx_v2a"],
        )
        self.assertEqual(
            run_episode.required_workflow_keys(ep, "animate", allowed_shots={"shot_1"}, cli_quality="cinema"),
            ["i2v_14b_cinema", "sfx_v2a"],
        )

    def test_opsi2_cinema_workflow_fast_gpu_and_timeout(self) -> None:
        wf_cinema = json.loads((ROOT / "workflows" / "wf_i2v_wan22_14b_cinema.json").read_text(encoding="utf-8"))
        # Native Wan2.2 14B Cinema has NO LightX2V 4-step LoRA and uses cfg=3.5 + RIFE bfloat16
        class_types = [n["class_type"] for n in wf_cinema.values()]
        self.assertNotIn("LoraLoaderModelOnly", class_types)
        self.assertEqual(wf_cinema["13"]["inputs"]["cfg"], 3.5)
        self.assertEqual(wf_cinema["16"]["inputs"]["dtype"], "bfloat16")
        self.assertEqual(wf_cinema["16"]["inputs"]["batch_size"], 4)
        self.assertEqual(
            run_episode.sampling_params_for_tier("i2v_14b", quality_tier="cinema"),
            {"steps": 20, "split_step": 10, "rife_multiplier": 2},
        )

        wf_pro = json.loads((ROOT / "workflows" / "wf_i2v_wan22_14b_pro.json").read_text(encoding="utf-8"))
        self.assertEqual(wf_pro["16"]["inputs"]["dtype"], "bfloat16")
        self.assertEqual(wf_pro["16"]["inputs"]["batch_size"], 4)

        fast_cands = vast_manager.gpu_candidates_for_tier({}, gpu_tier="fast")
        self.assertEqual(fast_cands[0], ("H100_SXM", 1.65))
        self.assertEqual(fast_cands[1], ("H100_PCIE", 1.65))

        ep_12 = {
            "episode_id": "ep_12",
            "segments": [{"id": "s1", "visuals": [{"id": f"v{i}", "mode": "i2v_14b"} for i in range(12)]}],
        }
        self.assertEqual(vast_manager.compute_dynamic_timeout_minutes(ep_12, "animate", cfg_timeout_min=90, cli_quality="pro"), 121)
        self.assertEqual(vast_manager.compute_dynamic_timeout_minutes(ep_12, "animate", cfg_timeout_min=90, cli_quality="cinema"), 169)
        self.assertEqual(vast_manager.compute_dynamic_timeout_minutes(ep_12, "animate", cfg_timeout_min=90, cli_quality="cinema", gpu_name="H100_SXM"), 169)
        self.assertEqual(vast_manager.compute_dynamic_timeout_minutes(ep_12, "animate", cfg_timeout_min=90, cli_quality="cinema", gpu_name="L40S"), 313)

    def test_qwen_image_edit_workflow_and_dual_keyframe_routing(self) -> None:
        wf_q = json.loads((ROOT / "workflows" / "wf_keyframe_qwen_edit.json").read_text(encoding="utf-8"))
        self.assertEqual(wf_q["1"]["inputs"]["unet_name"], "qwen_image_edit_2511_fp8mixed.safetensors")
        self.assertEqual(wf_q["2"]["inputs"]["lora_name"], "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors")
        self.assertEqual(wf_q["5"]["inputs"]["clip_name"], "qwen_2.5_vl_7b_fp8_scaled.safetensors")
        self.assertEqual(wf_q["5"]["inputs"]["type"], "qwen_image")
        self.assertEqual(wf_q["6"]["inputs"]["vae_name"], "qwen_image_vae.safetensors")
        self.assertEqual(wf_q["7"]["inputs"]["image"], "{{REF_IMAGE}}")
        self.assertEqual(wf_q["8"]["class_type"], "TextEncodeQwenImageEditPlus")
        self.assertEqual(wf_q["8"]["inputs"]["image1"], ["7", 0])
        self.assertEqual(wf_q["11"]["inputs"]["steps"], 8)

        ep_hybrid = {
            "episode_id": "test_hybrid",
            "keyframe_engine": "z_image",
            "subject_refs": {"huygens": "assets/refs/huygens.jpg"},
            "segments": [
                {
                    "id": "s1",
                    "visuals": [
                        {"id": "v_env", "mode": "i2v_14b", "generate_keyframe_prompt": "Orange clouds on Titan"},
                        {"id": "v_probe", "mode": "i2v_14b", "subject_ref": "huygens", "generate_keyframe_prompt": "Same probe descending"},
                    ],
                }
            ],
        }
        self.assertEqual(run_episode.resolve_subject_ref(ep_hybrid, ep_hybrid["segments"][0]["visuals"][1]), "assets/refs/huygens.jpg")
        self.assertEqual(run_episode.keyframe_wkey_for_item(ep_hybrid, ep_hybrid["segments"][0]["visuals"][0]), "keyframe_zimage")
        self.assertEqual(run_episode.keyframe_wkey_for_item(ep_hybrid, ep_hybrid["segments"][0]["visuals"][1]), "keyframe_qwen_edit")
        self.assertEqual(
            vast_manager.compute_required_modes(ep_hybrid, "keyframes"),
            ["keyframe_qwen_edit", "keyframe_zimage"],
        )
        self.assertEqual(
            vast_manager.compute_required_modes(ep_hybrid, "keyframes", allowed_shots={"v_env"}),
            ["keyframe_zimage"],
        )
        self.assertEqual(
            vast_manager.compute_required_modes(ep_hybrid, "keyframes", allowed_shots={"v_probe"}),
            ["keyframe_qwen_edit"],
        )
        self.assertEqual(
            run_episode.required_workflow_keys(ep_hybrid, "keyframes"),
            ["keyframe_qwen_edit", "keyframe_zimage"],
        )


if __name__ == "__main__":
    unittest.main()
