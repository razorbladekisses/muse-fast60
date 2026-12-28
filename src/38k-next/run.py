"""Launch the isolated text-only 38k-next build on one CUDA device."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
SERVER = SRC.parent / "build-38k-next" / "bin" / "llama-server.exe"
FEATURES = (
    "repack", "lookup", "tune", "head", "persistent", "graphs", "fusion", "prefill",
    "scratch", "schedule", "selector", "selector-cache", "depth", "round-cost", "gating",
    "sample-tree", "tree", "overlap", "copy", "sampler", "question", "prefetch", "reuse",
    "topk", "keys", "compact", "vram", "refresh-overlap", "refresh-cost", "slots",
    "calibration", "packed-iq3", "rotated-int8", "pipeline", "multi-layer", "device-loop",
)
IDS = {name: i for i, name in enumerate(FEATURES, 1)}
ALL = frozenset(IDS.values())
# Changing the draft needs either a calibrated artifact or an output path.
# Rotation changes rounding and requires explicit selection.
AUTO = ALL - {31, 33}
CPU_OVERRIDE = r"^selector_(predecessor|successor)\.weight$=CPU,^fc\.weight$=CUDA0"
GPU_OVERRIDE = CPU_OVERRIDE.replace("=CPU,", "=CUDA0,")
# Allow for model, KV, transient workspace and the two exact selector tables.
# Only grant the optional 197.3125 MiB placement on a sufficiently free device.
MIN_FREE_MIB = 11780 + 198 + 96


def parse_list(value):
    answer = set()
    for part in value.lower().split(","):
        item = part.strip()
        if item in IDS:
            answer.add(IDS[item])
        elif re.fullmatch(r"[0-9]{1,2}", item) and int(item) in ALL:
            answer.add(int(item))
        else:
            raise ValueError(f"Unknown 38k-next feature {part!r}. Use --list to inspect valid choices.")
    return answer


def select(args):
    if args.only is None:
        chosen = set(AUTO)
        if args.calibrated_draft or args.draft_calibration_output:
            chosen.add(31)
        if args.rotated_int8:
            chosen.add(33)
        if args.disable is not None:
            chosen -= parse_list(args.disable)
    elif args.only == "none":
        chosen = set()
    elif args.only == "all":
        chosen = set(ALL)
    else:
        chosen = parse_list(args.only)
    if args.rotated_int8 and 33 not in chosen:
        raise ValueError("--rotated-int8 requires feature 33.")
    if 31 in chosen and not (args.calibrated_draft or args.draft_calibration_output):
        raise ValueError("Feature 31 requires --calibrated-draft or --draft-calibration-output.")
    if 31 not in chosen and (args.calibrated_draft or args.draft_calibration_output):
        raise ValueError("Draft calibration requires feature 31.")
    if args.selector == "gpu" and 11 not in chosen:
        raise ValueError("--selector gpu requires feature 11.")
    if args.incremental_slots and (30 not in chosen or not args.slot_save_path):
        raise ValueError("--incremental-slots requires feature 30 and --slot-save-path.")
    if args.live_tune and 3 not in chosen:
        raise ValueError("--live-tune requires feature 3.")
    if args.device_rounds and not {5, 36} <= chosen:
        raise ValueError("--device-rounds requires features 5 and 36.")
    if args.validate and not chosen:
        raise ValueError("Use --only none without --validate for the 38k control.")
    return chosen


def memory_info(device):
    """Conservative preflight. Ambiguous device mapping leaves the tables on host."""
    if not re.fullmatch(r"(?:[0-9]{1,3}|GPU-[a-fA-F0-9-]{1,40})", device):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.total,memory.free", "--format=csv,noheader,nounits"],
            timeout=5, check=True, capture_output=True, text=True,
        )
        cards = []
        for row in result.stdout.splitlines():
            uid, total, free = (x.strip() for x in row.split(","))
            if not 0 <= int(free) <= int(total):
                return None
            cards.append((uid, int(total), int(free)))
        if device.startswith("GPU-"):
            matched = [c for c in cards if c[0].startswith(device)]
        elif int(device) < len(cards):
            # Numeric CUDA ordinals can differ from the NVML order. In a mixed
            # rig resolve the physical card using the CUDA driver, without a context.
            if len(cards) == 1:
                matched = cards
            else:
                physical = cuda_device_uuid(device)
                matched = [c for c in cards if c[0].lower() == physical]
        else:
            return None
        if len(matched) == 1:
            return matched[0][2]
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        return None
    return None


def cuda_device_uuid(device):
    import ctypes
    import uuid
    if os.name != "nt":
        return None
    # Match the exact environment the server will inherit. No model allocation.
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)
        ident = ctypes.create_string_buffer(16)
        dev = ctypes.c_int()
        if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(dev), 0):
            return None
        if driver.cuDeviceGetUuid(ctypes.byref(ident), dev):
            return None
        return "gpu-" + str(uuid.UUID(bytes=ident.raw))
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def parent_config(args):
    call = [sys.executable, "-B", str(SRC / "run.py"), "iq3", "38k",
            "--38k-next-runtime", "--dry-run", "--models", str(args.models.resolve()),
            "--port", str(args.port), "--server", str(args.server.resolve()), "--devices", args.devices]
    for flag, value in (("--key-file", args.key_file), ("--slot-save-path", args.slot_save_path),
                        ("--gsq-exclude", args.gsq_exclude), ("--adaptive-refresh", args.adaptive_refresh)):
        if value is not None:
            call += [flag, str(value)]
    for flag, active in (("--verify-runtime", args.verify_runtime or not args.dry_run),
                         ("--38k-greedy", args.greedy), ("--38k-full-prefill", args.full_prefill),
                         ("--38k-validate", args.validate), ("--gsq-audit", args.gsq_audit)):
        if active:
            call.append(flag)
    result = subprocess.run(call, stdout=subprocess.PIPE, text=True)
    if result.returncode:
        raise ValueError("The 38k launcher rejected the base configuration.")
    return json.loads(result.stdout)


RUNTIME = {
    "ggml-cuda.dll": ("MUSE_38KN_LIVE_TUNE", "muse_38kn_selector_cache_type_v1"),
    "llama-server-impl.dll": ("MUSE_38KN_DEVICE_ROUNDS", "muse_38kn_burst_receipt", "muse_38kn_burst_relabel", "muse_38kn_slot_restore"),
    "llama.dll": ("muse_38kn_greedy_ith", "muse_38kn_draft_lookahead", "muse_38kn_burst_receipt", "muse_38kn_burst_relabel", "muse_38kn_slot_restore"),
    "llama-common.dll": ("muse_38kn_greedy_ith", "common_speculative_accept_external", "common_sampler_muse_reasoning"),
}


def check_runtime(server, device_rounds=False):
    import mmap
    for name, features in RUNTIME.items():
        path = server.parent / name
        if name == "ggml-cuda.dll" and device_rounds:
            features += ("muse_38kn_burst_arm_v1", "muse_38kn_rounds_read_v1", "muse_38kn_burst_greedy_v1")
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for marker in ("MUSE_38KN_MASK", *features):
                if data.find(marker.encode("ascii")) == -1:
                    raise ValueError(f"{name} lacks {marker}. Rebuild the full 38k-next server.")


def check_model(path, spec, role):
    if path.name != spec[role] or not path.is_file() or path.stat().st_size != spec[role + "_size"]:
        raise ValueError(f"Missing or incompatible {role} file {path}")
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError(f"Invalid GGUF header in {path}")


def configure(args, free_fn=memory_info):
    chosen = select(args)
    if not 1 <= args.port <= 65535:
        raise ValueError("Use a port from 1 to 65535.")
    if not re.fullmatch(r"(?:[0-9]{1,3}|GPU-[a-fA-F0-9-]{1,40})", args.devices):
        raise ValueError("Choose one CUDA device ID or UUID.")
    if not args.dry_run and (not args.key_file or not args.key_file.is_file() or not args.key_file.stat().st_size):
        raise ValueError("Supply a nonempty --key-file.")
    info = parent_config(args)
    command = info["command"]
    env = info["settings"]
    if args.verify_runtime or not args.dry_run:
        check_runtime(Path(command[0]), args.device_rounds or args.only == "all")
    if args.verify_models or not args.dry_run:
        from preflight import inspect_model
        target = json.loads((SRC / "iq3/profiles.json").read_text(encoding="utf8"))["presets"]["38k"]
        target_path = Path(command[command.index("-m") + 1])
        check_model(target_path, target, "target")
        info["model_index"] = {"target": inspect_model(target_path, target=True)}
        if not args.calibrated_draft:
            draft = json.loads((SRC / "iq2/profiles.json").read_text(encoding="utf8"))
            draft_path = Path(command[command.index("-md") + 1])
            check_model(draft_path, draft, "fast_draft")
            info["model_index"]["draft"] = inspect_model(draft_path, target=False)
    if args.calibrated_draft:
        from calibrate_draft import validate_calibrated_draft
        path = args.calibrated_draft.resolve(strict=True)
        validate_calibrated_draft(path)
        env["MUSE_38KN_CALIBRATED_DRAFT"] = "1"
        command[command.index("-md") + 1] = str(path)
        if "--check-tensors" not in command:
            command.append("--check-tensors")
    if args.draft_calibration_output:
        path = args.draft_calibration_output.absolute()
        if not path.parent.is_dir() or os.path.lexists(path):
            raise ValueError("Choose a fresh calibration file in an existing folder.")
        env["MUSE_38KN_DRAFT_IMATRIX"] = str(path)
    if args.incremental_slots:
        env["MUSE_38KN_INCREMENTAL_SLOTS"] = "1"
    if args.live_tune or args.only == "all":
        env["MUSE_38KN_LIVE_TUNE"] = "1"
    if args.device_rounds or args.only == "all":
        env["MUSE_38KN_DEVICE_ROUNDS"] = "1"
    placement = "cpu"
    if 11 in chosen and args.selector != "cpu":
        if args.selector == "gpu":
            placement = "gpu"
        else:
            free = free_fn(args.devices)
            if free is not None and free >= MIN_FREE_MIB:
                placement = "gpu"
    idx = command.index("-otd") + 1
    if command[idx] != CPU_OVERRIDE:
        raise ValueError("Unexpected draft tensor placement in the parent profile.")
    if placement == "gpu":
        command[idx] = GPU_OVERRIDE
    if chosen:
        # Only the extended build inherits the 38j verification and draft paths.
        parent = json.loads((SRC / "iq3/profiles.json").read_bytes())["presets"]["38j"]["env"]
        env.update({k: v for k, v in parent.items() if k == "MUSE_38J" or k.startswith("MUSE_38J_")})
        if args.validate:
            env["MUSE_38J_VALIDATE"] = "1"
        env["MUSE_38KN"] = "1"
        env["MUSE_38KN_MASK"] = f"{sum(1 << (i - 1) for i in chosen):09x}"
        if args.validate:
            env["MUSE_38KN_VALIDATE"] = "1"
    info["selector"] = placement
    info["selector_cache_eligible"] = placement == "cpu" and 12 in chosen
    info["profile"] = "38k-next"
    info["enabled"] = [FEATURES[i - 1] for i in sorted(chosen)]
    return info


def parser():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--key-file", type=Path)
    ap.add_argument("--server", type=Path, default=SERVER)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--devices", default="0")
    ap.add_argument("--slot-save-path", type=Path)
    ap.add_argument("--incremental-slots", action="store_true")
    ap.add_argument("--selector", choices=("auto", "gpu", "cpu"), default="auto")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--live-tune", action="store_true",
                    help="Learn from completed projections during normal eager execution (3).")
    ap.add_argument("--device-rounds", action="store_true",
                    help="Permit fresh GPU history proposals in eligible greedy chains (5 and 36).")
    ap.add_argument("--full-prefill", action="store_true")
    ap.add_argument("--gsq-audit", action="store_true")
    ap.add_argument("--gsq-exclude")
    ap.add_argument("--adaptive-refresh", choices=("on", "off", "pages", "checks"))
    ap.add_argument("--rotated-int8", action="store_true")
    calibration = ap.add_mutually_exclusive_group()
    calibration.add_argument("--calibrated-draft", type=Path)
    calibration.add_argument("--draft-calibration-output", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-runtime", action="store_true")
    ap.add_argument("--verify-models", action="store_true",
                    help="Check installed model metadata and tensor layouts in a dry run.")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--list", action="store_true", help="Print the switch IDs without loading the model.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--only", help="Comma-separated switch names/IDs, none for the base, or all with calibration.")
    group.add_argument("--disable", help="Remove these names/IDs from auto mode.")
    return ap


def main():
    ap = parser()
    args = ap.parse_args()
    if args.list:
        for i, name in enumerate(FEATURES, 1):
            print(f"{i:2}  {name:20} {'auto' if i in AUTO else 'opt-in'}")
        return 0
    if args.models is None:
        ap.error("Supply --models.")
    try:
        config = configure(args)
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        ap.error(str(error))
    if args.dry_run:
        print(json.dumps(config))
        return 0
    command = config["command"]
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_", "CUDA_VISIBLE_DEVICES"))}
    env.update(config["settings"])
    env["CUDA_VISIBLE_DEVICES"] = args.devices
    print("38k-next enabled", ", ".join(config["enabled"]) or "none (38k control)", flush=True)
    placement = config["selector"]
    if config["selector_cache_eligible"]:
        placement += " (host-backed, CUDA row cache eligible)"
    print("Selector placement", placement, flush=True)
    return subprocess.run(command, cwd=Path(command[0]).parent, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
