"""Test the 38k-next launch contract without opening a model or a GPU."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "38k-next"))
import run as launcher
import preflight
import calibrate_draft as gguf


def parse(*extra):
    return launcher.parser().parse_args(["--models", str(ROOT / "missing-fixtures"), "--dry-run", *extra])


class Launch(unittest.TestCase):
    def test_memory_guard(self):
        import check
        with patch.object(check, "windows_commit_mib", side_effect=[2048, 512, 2050, 20]) as read, \
             patch.object(check.time, "sleep") as pause, \
             patch.object(check.time, "monotonic", side_effect=[0, 0, 2, 0, 11]), \
             patch("builtins.print"):
            check.wait_for_commit(0)
            read.assert_not_called()
            check.wait_for_commit(10)
            pause.assert_not_called()
            check.wait_for_commit(10)
            pause.assert_called_once_with(4)
            with self.assertRaises(TimeoutError):
                check.wait_for_commit(10)

    def test_switches(self):
        self.assertEqual(len(launcher.IDS), 36)
        self.assertEqual(launcher.ALL, set(range(1, 37)))
        for name, n in launcher.IDS.items():
            options = ["--draft-calibration-output", str(ROOT / "absent.imatrix")] if n == 31 else []
            for key in (name, str(n)):
                self.assertEqual(launcher.select(parse("--only", key, *options)), {n})
                self.assertNotIn(n, launcher.select(parse("--disable", key)))
        for invalid in ("-1", "0", "1-9", "37", "junk", "1,", "", "none,3", "0x10"):
            with self.assertRaises(ValueError):
                launcher.parse_list(invalid)

    def test_header_contracts(self):
        for target, count in ((True, 731), (False, 81)):
            metadata = dict(preflight.TARGET_METADATA if target else gguf.MODEL_METADATA)
            tensors = {}
            for name, dims, kinds in preflight.target_shapes() if target else preflight.draft_shapes():
                tensors[name] = gguf.Tensor(name, dims, min(kinds), 0)
            index = gguf.Index(metadata, {}, tensors, 32, 32, 0, 0)
            verify = lambda: preflight.validate_index(index, target=target)
            self.assertEqual(verify()["tensors"], count)
            metadata["general.architecture"] = (gguf.STRING, "wrong")
            with self.assertRaises(ValueError):
                verify()
            metadata.update(preflight.TARGET_METADATA if target else gguf.MODEL_METADATA)
            name = "blk.51.attn_v.weight" if target else "selector_predecessor.weight"
            saved = tensors.pop(name)
            with self.assertRaises(ValueError):
                verify()
            for kind, dims in ((999, saved.dims), (saved.kind, tuple(reversed(saved.dims)))):
                tensors[name] = gguf.Tensor(name, dims, kind, 0)
                with self.assertRaises(ValueError):
                    verify()
            tensors[name] = saved
            tensors["extra"] = saved
            with self.assertRaises(ValueError):
                verify()

    def test_runtime_versions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            server = root / "llama-server.exe"
            for name, markers in launcher.RUNTIME.items():
                (root / name).write_bytes(" ".join(("MUSE_38KN_MASK", *markers)).encode("ascii"))
            launcher.check_runtime(server)
            with self.assertRaises(ValueError):
                launcher.check_runtime(server, device_rounds=True)
            with (root / "ggml-cuda.dll").open("ab") as gpu:
                gpu.write(b" muse_38kn_burst_arm_v1 muse_38kn_rounds_read_v1")
            with self.assertRaises(ValueError):
                launcher.check_runtime(server, device_rounds=True)
            with (root / "ggml-cuda.dll").open("ab") as gpu:
                gpu.write(b" muse_38kn_burst_greedy_v1")
            launcher.check_runtime(server, device_rounds=True)
            (root / "llama.dll").write_bytes(b"MUSE_38KN_MASK")
            with self.assertRaises(ValueError):
                launcher.check_runtime(server)

    def test_live_tuning(self):
        with self.assertRaises(ValueError):
            launcher.select(parse("--live-tune", "--disable", "3"))
        p = launcher.configure(parse("--only", "tune", "--live-tune"), lambda _: None)
        self.assertEqual(p["settings"]["MUSE_38KN_LIVE_TUNE"], "1")
        self.assertNotIn("MUSE_38KN_DEVICE_ROUNDS", p["settings"])

    def test_rounds(self):
        for flags in ("none", "5", "36", "1,4,36"):
            with self.assertRaises(ValueError):
                launcher.select(parse("--device-rounds", "--only", flags))
        for flags in ("5,36", "persistent,device-loop"):
            config = launcher.configure(parse("--only", flags, "--device-rounds"), lambda _: None)
            self.assertEqual(config["settings"]["MUSE_38KN_DEVICE_ROUNDS"], "1")

    def test_parent_control(self):
        args = parse("--only", "none", "--greedy")
        with patch.dict(os.environ, {"MUSE_38KN": "1", "MUSE_38KN_MASK": "fffffffff",
                                     "LLAMA_ARG_N_GPU_LAYERS": "0", "MUSE_38KN_VALIDATE": "1"}):
            child = launcher.configure(args)
            base = json.loads(sp.check_output(
                [sys.executable, "-B", str(ROOT / "src/run.py"), "iq3", "38k", "--dry-run",
                 "--models", str(args.models), "--38k-greedy"], text=True))
        self.assertNotEqual(child["command"][0], base["command"][0])
        self.assertEqual(child["command"][1:], base["command"][1:])
        self.assertEqual(child["settings"], base["settings"])
        self.assertEqual(child["enabled"], [])
        self.assertEqual(child["devices"], base["devices"])
        self.assertNotIn("MUSE_38KN_MASK", child["settings"])

    def test_model_safety(self):
        with tempfile.TemporaryDirectory() as td:
            existing = Path(td) / "existing file"
            existing.write_bytes(b"untouched")
            for extra in (["--only", "31"], ["--only", "all"], ["--only", "1", "--selector", "gpu"],
                          ["--only", "none", "--validate"], ["--only", "23", "--rotated-int8"],
                          ["--devices", "0,1"], ["--port", "65536"], ["--incremental-slots"],
                          ["--draft-calibration-output", str(existing)], ["--calibrated-draft", str(existing)],
                          ["--only", "1", "--draft-calibration-output", str(existing)]):
                with self.assertRaises((ValueError, OSError), msg=extra):
                    launcher.configure(parse(*extra), lambda _: None)
            self.assertEqual(existing.read_bytes(), b"untouched")

    def test_all(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "new calibration.imatrix"
            p = launcher.configure(parse("--only", "all", "--draft-calibration-output", str(path),
                                         "--slot-save-path", td, "--incremental-slots", "--greedy",
                                         "--validate"), lambda _: 12200)
            self.assertFalse(path.exists())
        self.assertEqual(p["settings"]["MUSE_38KN_MASK"], "fffffffff")
        self.assertEqual(p["settings"]["MUSE_38KN_DRAFT_IMATRIX"], str(path))
        self.assertEqual(p["settings"]["MUSE_38KN_INCREMENTAL_SLOTS"], "1")
        self.assertEqual(p["settings"]["MUSE_38KN_DEVICE_ROUNDS"], "1")
        self.assertEqual(p["settings"]["MUSE_38KN_LIVE_TUNE"], "1")
        self.assertTrue(all(p["settings"][f"MUSE_{version}_VALIDATE"] == "1"
                            for version in ("38I", "38J", "38K", "38KN")))
        self.assertEqual(p["command"][p["command"].index("--temp")+1], "0")

    def test_auto(self):
        for free, expected in [(None, "cpu"), (0, "cpu"), (launcher.MIN_FREE_MIB-1, "cpu"),
                               (launcher.MIN_FREE_MIB, "gpu"), (24576, "gpu")]:
            p = launcher.configure(parse(), lambda _: free)
            self.assertEqual(p["selector"], expected)
            self.assertEqual(set(p["enabled"]), {launcher.FEATURES[i-1] for i in launcher.AUTO})
            cmd = p["command"]
            self.assertEqual(cmd[cmd.index("-otd")+1], launcher.GPU_OVERRIDE if expected == "gpu"
                             else launcher.CPU_OVERRIDE)
            self.assertEqual(cmd[cmd.index("-c")+1], "1048576")
            self.assertEqual(cmd[cmd.index("-np")+1], "1")
            self.assertIn("--no-mmproj", cmd)
            self.assertNotIn("--temp", cmd)
            self.assertNotIn("MUSE_38KN_DRAFT_IMATRIX", p["settings"])
            self.assertNotIn("MUSE_38KN_INCREMENTAL_SLOTS", p["settings"])
            self.assertNotIn("MUSE_38KN_DEVICE_ROUNDS", p["settings"])
            self.assertNotIn("MUSE_38KN_LIVE_TUNE", p["settings"])
            self.assertIn("build-38k-next", cmd[0])

    def test_calibrated_launch(self):
        # The GGUF parser and numerical conversion have separate generated fixtures.
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "assistant.gguf"
            out.write_bytes(b"placeholder")
            with patch("calibrate_draft.validate_calibrated_draft") as validate:
                info = launcher.configure(parse("--calibrated-draft", str(out)), lambda _: 0)
                validate.assert_called_once_with(out.resolve())
            cmd = info["command"]
            self.assertEqual(cmd[cmd.index("-md")+1], str(out.resolve()))
            self.assertEqual(cmd.count("--check-tensors"), 1)
            self.assertEqual(info["settings"]["MUSE_38KN_CALIBRATED_DRAFT"], "1")
            self.assertIn("calibration", info["enabled"])
            self.assertNotIn("rotated-int8", info["enabled"])

    def test_selector_override(self):
        for extra, expected in (([], True), (["--disable", "12"], False), (["--only", "none"], False)):
            config = launcher.configure(parse("--selector", "cpu", *extra), lambda _: 16000)
            self.assertEqual(config["selector"], "cpu")
            self.assertEqual(config["selector_cache_eligible"], expected)
        with patch("run.subprocess.run", return_value=sp.CompletedProcess(
                [], 0, "GPU-2222, 4000, 3200\nGPU-1111, 12288, 12200\n")):
            with patch("run.cuda_device_uuid", return_value="gpu-1111"):
                self.assertEqual(launcher.memory_info("0"), 12200)
            with patch("run.cuda_device_uuid", return_value=None):
                self.assertIsNone(launcher.memory_info("0"))
            self.assertEqual(launcher.memory_info("GPU-2222"), 3200)

    def test_cli(self):
        p = json.loads(sp.check_output([sys.executable, "-B", str(launcher.HERE/"run.py"),
            "--models", "example folder", "--only", "13,round-cost,15,copy", "--selector", "cpu",
            "--dry-run"], text=True))
        self.assertEqual(p["enabled"], ["depth", "round-cost", "gating", "copy"])
        self.assertEqual(int(p["settings"]["MUSE_38KN_MASK"],16), 0x47000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
