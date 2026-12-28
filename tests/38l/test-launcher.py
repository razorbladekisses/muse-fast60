"""Check launcher placement, inherited flags and memory policy without loading weights."""
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("muse_38l_launcher", ROOT / "src/38l/run.py")
launch = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = launch
SPEC.loader.exec_module(launch)

PRIMARY = "GPU-01234567-89ab-cdef-0123-456789abcdef"
SECONDARY = "GPU-89123456-789a-bcde-f012-3456789abcde"
OTHER = "GPU-23145678-9abc-def0-1234-56789abcdef0"


def parse(*flags):
    return launch.parser().parse_args(["--models", str(ROOT / "fixture-dummy"), "--dry-run", *flags])


def pair(free=8000, secondary="NVIDIA GeForce RTX 3050", capacity=8192):
    return [
        launch.Card(1, SECONDARY, secondary, capacity, free),
        launch.Card(2, PRIMARY, "NVIDIA GeForce RTX 3060", 12288, 12000),
        launch.Card(0, OTHER, "NVIDIA GeForce GTX 1650 SUPER", 4096, 4000),
    ]


def projector(path, name="muse-glimmer", *, vision=True):
    def string(value):
        return struct.pack("<Q", len(value)) + value

    body = b"GGUF" + struct.pack("<IQQ", 3, 1, 2)
    body += string(b"clip.projector_type") + struct.pack("<I", 8) + string(name.encode("ascii"))
    body += string(b"clip.has_vision_encoder") + struct.pack("<I?", 7, vision)
    body += string(b"example.weight") + struct.pack("<IQIQ", 1, 1, 0, 0)
    body += bytes((-len(body)) % 32 + 32)
    path.write_bytes(body)
    return path


class Launch(unittest.TestCase):
    def test_parent_parity_and_top_level_delegate(self):
        result = subprocess.run([sys.executable, "-B", str(ROOT / "src/run.py"), "iq3", "38l",
                                 "--models", str(ROOT / "fixture-dummy"), "--dry-run"],
                                cwd=ROOT, check=True, capture_output=True, text=True)
        cfg = json.loads(result.stdout)
        upstream = launch.base.parser().parse_args(["--models", str(ROOT / "fixture-dummy"), "--dry-run"])
        parent = launch.base.configure(upstream, free_fn=lambda _: None)
        self.assertEqual(cfg["command"][1:], parent["command"][1:])
        self.assertIn("build-38l", Path(cfg["command"][0]).parts)
        self.assertEqual({k: v for k, v in cfg["settings"].items() if not k.startswith("MUSE_38L")},
                         parent["settings"])
        self.assertEqual(len(cfg["enabled"]), 34)
        self.assertEqual(set(cfg["dual_gpu_features"]), launch.DEFAULT)
        self.assertEqual(cfg["devices"], "0,1")
        self.assertFalse(cfg["hardware_verified"])

    def test_device_order(self):
        cfg = launch.configure(parse("--devices", "2,1"), probe=pair)
        self.assertEqual(cfg["devices"], f"{PRIMARY},{SECONDARY}")
        self.assertTrue(cfg["hardware_verified"])
        self.assertEqual(cfg["selector"], "cpu")
        ids = launch.resolve_devices(f"{PRIMARY},{SECONDARY.lower()}", pair)
        self.assertEqual([card.uuid for card in ids], [PRIMARY, SECONDARY])
        for invalid in ("1,2", "0,1", "2,2", "2,0", "2,1,0", "2", "2,7", "0x2,1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                launch.resolve_devices(invalid, pair)
        with self.assertRaisesRegex(ValueError, "RTX 3050 8 GiB"):
            launch.resolve_devices("2,1", lambda: pair(free=6000, capacity=6144))
        args = parse()
        args.dry_run = False
        with self.assertRaisesRegex(ValueError, "Supply --devices"):
            launch.configure(args)

    def test_opt_in_and_parent_flags(self):
        args = parse("--only-38l", "attn,quant,persist", "--38l-share", "15",
                     "--selector", "cpu", "--greedy", "--validate", "--disable", "23,29")
        cfg = launch.configure(args)
        self.assertEqual(cfg["dual_gpu_features"], ["attn", "quant", "persist"])
        self.assertEqual(cfg["settings"]["MUSE_38L_SHARE"], "15")
        self.assertEqual(cfg["settings"]["MUSE_38L_VALIDATE"], "1")
        self.assertEqual(cfg["settings"]["MUSE_38KN_VALIDATE"], "1")
        self.assertNotIn("reuse", cfg["enabled"])
        self.assertNotIn("refresh-cost", cfg["enabled"])
        self.assertIn("--temp", cfg["command"])
        for options in (["--only-38l", "unknown"], ["--only-38l", "quant"],
                        ["--only-38l", "kv", "--38l-tp-mib", "2048"],
                        ["--device-rounds"]):
            with self.subTest(options=options), self.assertRaises(ValueError):
                launch.configure(parse(*options))
        cfg = launch.configure(parse("--device-rounds", "--only-38l", "kv"))
        self.assertEqual(cfg["settings"]["MUSE_38KN_DEVICE_ROUNDS"], "1")
        self.assertEqual(cfg["settings"]["MUSE_38L_TP"], "0")
        self.assertEqual(launch.configure(parse("--disable-38l", "tp"))["dual_gpu_features"], ["kv"])

    def test_all_switches_and_vision(self):
        with tempfile.TemporaryDirectory() as folder:
            path = projector(Path(folder) / "synthetic.gguf")
            args = parse("--devices", "2,1", "--only-38l", "all", "--mmproj", str(path),
                         "--image-max-tokens", "512", "--validate")
            cfg = launch.configure(args, probe=pair)
            self.assertEqual(cfg["dual_gpu_features"], list(launch.FEATURES))
            self.assertEqual(len(cfg["enabled"]), 34)
            self.assertEqual(cfg["command"][-2:], ["--image-max-tokens", "512"])
            for feature in (*launch.FEATURES, "vision", "validate"):
                self.assertEqual(cfg["settings"]["MUSE_38L_" + feature.upper()], "1")

    def test_nvml_budget(self):
        cfg = launch.configure(parse("--devices", "2,1"), probe=lambda: pair(free=800))
        self.assertEqual(cfg["settings"]["MUSE_38L_TP_MIB"], "416")
        self.assertEqual(cfg["settings"]["MUSE_38L_KV_MIB"], "128")
        cfg = launch.configure(parse("--devices", "2,1"), probe=lambda: pair(free=450))
        self.assertEqual(cfg["dual_gpu_features"], ["kv"])
        self.assertEqual(cfg["settings"]["MUSE_38L_KV_MIB"], "194")
        self.assertIn("tp", cfg["dual_gpu_memory_disabled"])

    def test_vision_placement_and_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = projector(Path(folder) / "mmproj fixture.gguf")
            cfg = launch.configure(parse("--devices", "2,1", "--mmproj", str(path)), probe=pair)
            self.assertEqual(cfg["vision_device"], "CUDA1")
            self.assertNotIn("--no-mmproj", cfg["command"])
            self.assertEqual(cfg["command"][-4:], ["--mmproj", str(path), "--mmproj-device", "CUDA1"])
            args = cfg["command"]
            self.assertEqual(args[args.index("--device") + 1], "CUDA0")
            self.assertEqual(args[args.index("--spec-draft-device") + 1], "CUDA0")
            self.assertEqual(cfg["settings"]["MUSE_38L_VISION"], "1")
            self.assertEqual(cfg["settings"]["MUSE_38L_TP_MIB"], "3072")
            self.assertEqual(cfg["settings"]["MUSE_38L_KV_MIB"], "512")
            cfg = launch.configure(parse("--mmproj", str(path), "--image-max-tokens", "512"))
            self.assertEqual(cfg["command"][-2:], ["--image-max-tokens", "512"])
            with self.assertRaisesRegex(ValueError, "requires --mmproj"):
                launch.configure(parse("--image-max-tokens", "512"))
            for flags in ([], ["--only-38l", "none"]):
                with self.assertRaisesRegex(ValueError, "CUDA1 has"):
                    launch.configure(parse("--devices", "2,1", "--mmproj", str(path), *flags),
                                     probe=lambda: pair(free=800))
            projector(path, "wrong-family")
            with self.assertRaisesRegex(ValueError, "Muse Glimmer"):
                launch.configure(parse("--mmproj", str(path)))
            projector(path, vision=False)
            with self.assertRaisesRegex(ValueError, "Muse Glimmer"):
                launch.configure(parse("--mmproj", str(path)))

    def test_mirror_ceiling_preserves_layer_coverage(self):
        from types import SimpleNamespace
        # Eleven bytes per 256 channels makes exact alignment easy to check.
        tensors = {}
        for i in range(52):
            for name, dims in (("ffn_gate", (6656, 19968)), ("ffn_up", (6656, 19968)),
                               ("ffn_down", (19968, 6656)), ("attn_gate", (6656, 4096)),
                               ("attn_q", (6656, 4096)), ("attn_output", (4096, 6656))):
                blocks = dims[0 if name == "ffn_down" else 1] // 256
                tensors[f"blk.{i}.{name}.weight"] = SimpleNamespace(dims=dims, size=11 * blocks)
        plan = launch.shard_plan(tensors, {"tp", "balance"}, 38, 52 * 3 * 33 * 11)
        self.assertEqual(plan["layers"], 52)
        self.assertEqual(plan["ceiling_percent"], 42)
        self.assertEqual(plan["mirror_bytes"], 52 * 3 * 33 * 11)
        plan = launch.shard_plan(tensors, {"tp", "balance"}, 38, 52 * 3 * 25 * 11)
        self.assertEqual(plan["layers"], 52)
        self.assertEqual(plan["ceiling_percent"], 32)
        plan = launch.shard_plan(tensors, {"tp"}, 38, 51 * 3 * 30 * 11)
        self.assertEqual(plan["layers"], 51)
        self.assertEqual(plan["ceiling_percent"], 38)
        plan = launch.shard_plan(tensors, {"attn"}, 38, 52 * (2 * 6 + 10) * 11)
        self.assertEqual(plan["mirror_bytes"], 52 * (2 * 6 + 10) * 11)
        self.assertEqual(plan["layers"], 52)
        self.assertEqual(launch.count_channels(19968, 38), 7680)
        self.assertEqual(launch.shard_plan(tensors, {"tp", "attn"}, 38, 1)["layers"], 0)

    def test_runtime_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "llama-server.exe"
            gpu = path.parent / "ggml-cuda.dll"
            gpu.write_bytes(b"MUSE_38L")
            with self.assertRaisesRegex(ValueError, "muse_38l_runtime_v1"):
                launch.check_runtime(path, vision=False)
            gpu.write_bytes(b"muse_38l_runtime_v1")
            launch.check_runtime(path, vision=False)
            with self.assertRaises(FileNotFoundError):
                launch.check_runtime(path, vision=True)
            (path.parent / "mtmd.dll").write_bytes(b"MUSE_38L_VISION")
            launch.check_runtime(path, vision=True)


if __name__ == "__main__":
    unittest.main()
