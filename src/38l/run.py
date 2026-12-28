"""Launch Muse 38l with an RTX 3060 and an RTX 3050."""
from argparse import Namespace
import csv
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SERVER = HERE.parents[1] / "build-38l" / "bin" / "llama-server.exe"
PARENT = HERE.parent / "38k-next"
sys.path.insert(0, str(PARENT))
parent_spec = spec_from_file_location("muse_38kn_launch", PARENT / "run.py")
base = module_from_spec(parent_spec)
parent_spec.loader.exec_module(base)

CUDA_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
CUDA_INDEX = re.compile(r"[0-9]{1,3}")

FEATURES = ("tp", "attn", "quant", "persist", "overlap", "graphs", "kv", "balance")
DEFAULT = {"tp", "overlap", "graphs", "kv", "balance"}
PROJECTIONS = {"tp", "attn"}
TRANSPORT = {"quant", "persist", "overlap", "graphs", "balance"}
MIB = 1 << 20


@dataclass(frozen=True)
class Card:
    index: int
    uuid: str
    name: str
    total_mib: int
    free_mib: int


def probe_cards():
    # NVML indices are resolved to full UUIDs before setting CUDA visibility.
    report = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free",
         "--format=csv,noheader,nounits"],
        check=True, timeout=5, capture_output=True, text=True,
    )
    cards = []
    for index, uid, name, total, free in csv.reader(report.stdout.splitlines(), skipinitialspace=True):
        capacity, available = int(total), int(free)
        if not CUDA_UUID.fullmatch(uid) or not 0 <= available <= capacity:
            raise ValueError("Unexpected GPU information from nvidia-smi.")
        cards.append(Card(int(index), uid, name.strip(), capacity, available))
    return cards


def resolve_devices(devices, probe):
    ids = [s.strip() for s in devices.split(",")]
    if len(ids) != 2 or any(not (CUDA_INDEX.fullmatch(x) or CUDA_UUID.fullmatch(x)) for x in ids):
        raise ValueError("--devices expects two nvidia-smi indices or full GPU UUIDs in 3060,3050 order.")
    cards = probe()
    pair = []
    for identifier in ids:
        if CUDA_INDEX.fullmatch(identifier):
            matches = [card for card in cards if card.index == int(identifier)]
        else:
            matches = [card for card in cards if card.uuid.lower() == identifier.lower()]
        if len(matches) != 1:
            raise ValueError(f"GPU {identifier} does not identify one installed device.")
        pair.append(matches[0])
    if pair[0].uuid.lower() == pair[1].uuid.lower():
        raise ValueError("Choose two different GPUs.")
    for card, model, typical_mib in zip(pair, ("RTX 3060", "RTX 3050"), (12288, 8192)):
        if (not re.fullmatch(rf"(?:NVIDIA )?GeForce {model}", card.name, re.IGNORECASE)
                or not typical_mib - 256 <= card.total_mib <= typical_mib + 128):
            raise ValueError(f"Expected a desktop {model} {typical_mib // 1024} GiB in this position. "
                             f"Found {card.name} ({card.total_mib} MiB).")
    return pair


def check_projector(path):
    from calibrate_draft import BOOL, BoundedReader, MAX_HEADER, STRING

    with path.open("rb") as stream:
        reader = BoundedReader(stream, min(path.stat().st_size, MAX_HEADER))
        if reader.read(4) != b"GGUF" or reader.unpack("I") != (3,):
            raise ValueError(f"Expected a version 3 vision projector GGUF at {path}.")
        tensors, fields = reader.unpack("QQ")
        if not 0 < tensors <= 32768 or not 0 < fields <= 4096:
            raise ValueError(f"Invalid vision projector header at {path}.")
        wanted = {"clip.projector_type", "clip.vision.projector_type", "clip.has_vision_encoder"}
        metadata = {}
        for _ in range(fields):
            key = reader.string(4096)
            kind, = reader.unpack("I")
            value = reader.value(kind, key in wanted)
            if key in wanted:
                if key in metadata:
                    raise ValueError(f"Duplicate vision projector metadata {key}.")
                metadata[key] = (kind, value)
    projector = metadata.get("clip.vision.projector_type", metadata.get("clip.projector_type"))
    if projector != (STRING, "muse-glimmer") or metadata.get("clip.has_vision_encoder") != (BOOL, True):
        raise ValueError(f"Expected a Muse Glimmer vision projector GGUF at {path}.")


def check_runtime(server, vision):
    import mmap

    required = {"ggml-cuda.dll": b"muse_38l_runtime_v1"}
    if vision:
        required["mtmd.dll"] = b"MUSE_38L_VISION"
    for name, marker in required.items():
        path = server.parent / name
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as binary:
            if binary.find(marker) < 0:
                raise ValueError(f"{name} lacks {marker.decode('ascii')}. Rebuild 38l.")


def features(args):
    raw = args.only_38l if args.only_38l is not None else args.disable_38l
    if raw is None:
        return DEFAULT.copy()
    names = {item.strip().lower() for item in raw.split(",")}
    if names == {"all"} and args.only_38l is not None:
        return set(FEATURES)
    if names == {"none"} and args.only_38l is not None:
        return set()
    if bad := names.difference(FEATURES):
        raise ValueError(f"Unknown 38l feature {', '.join(repr(x) for x in sorted(bad))}.")
    if args.only_38l is None:
        chosen = DEFAULT - names
        if not chosen & PROJECTIONS:
            chosen -= TRANSPORT
        return chosen
    if names & TRANSPORT and not names & PROJECTIONS:
        raise ValueError("Select tp or attn to enable projection transport options.")
    return names


def budgets(args, chosen, projector, pair):
    # This preliminary split leaves space for the vision backend and for
    # CUDA transport. The allocator checks current availability again.
    if args.share_38l is not None and not chosen & PROJECTIONS:
        raise ValueError("--38l-share requires tp or attn.")
    if args.tp_mib_38l is not None and not chosen & PROJECTIONS:
        raise ValueError("--38l-tp-mib requires tp or attn.")
    if args.kv_mib_38l is not None and "kv" not in chosen:
        raise ValueError("--38l-kv-mib requires kv.")
    tp = args.tp_mib_38l or (3072 if projector else 4352)
    kv = args.kv_mib_38l or (512 if projector else 1024)
    if pair is None or (not chosen and projector is None):
        return tp, kv
    reserve = 256
    if projector:
        reserve = 1024 + (projector.stat().st_size + MIB - 1) // MIB
    free = pair[1].free_mib
    if projector and free < reserve:
        raise ValueError(f"CUDA1 has {free} MiB free. Vision needs its weights and encoder workspace.")
    available = max(0, free - reserve)
    if chosen & PROJECTIONS:
        # Preserve a minimal KV allocation if it fits alongside projections.
        kv_floor = 128 if "kv" in chosen and available >= 384 else 0
        tp = min(tp, available - kv_floor)
        if tp >= 256:
            available -= tp
        else:
            tp = 256
            chosen.difference_update(PROJECTIONS | TRANSPORT)
    if "kv" in chosen:
        kv = min(kv, available)
        if kv < 128:
            kv = 128
            chosen.remove("kv")
    return tp, kv


def count_channels(total, percent):
    return 256 * ((total * percent + 12800) // 25600)


def shard_plan(tensors, chosen, share, budget):
    """Prefer all complete layers over adaptive headroom. Use GGUF block sizes."""
    # Group gate/up/down so projection placement cannot strand a partial FFN.
    names = []
    if "tp" in chosen:
        names.extend(("ffn_up", "ffn_gate", "ffn_down"))
    if "attn" in chosen:
        names.extend(("attn_q", "attn_gate", "attn_output"))
    layers = []
    for i in range(52):
        sizes = {}
        for name in names:
            tensor = tensors[f"blk.{i}.{name}.weight"]
            total = tensor.dims[0 if name == "ffn_down" else 1]
            blocks = total // 256
            if total % 256 or not blocks or tensor.size % blocks:
                raise ValueError(f"Invalid projection alignment in layer {i} ({name}).")
            sizes[total] = sizes.get(total, 0) + tensor.size // blocks
        layers.append(sizes)
    extra = 6 if "balance" in chosen else 0
    low = max(15, share - extra)
    high = min(50, share + extra)
    best = None
    for pct in range(high, low - 1, -1):
        used = count = 0
        for sizes in layers:
            need = sum(size * (count_channels(total, pct) // 256) for total, size in sizes.items())
            if used + need > budget:
                break
            used += need
            count += 1
        if best is None or count > best["layers"]:
            best = dict(layers=count, nominal_percent=share, ceiling_percent=pct, mirror_bytes=used)
        if count == len(layers):
            break
    return best


def plan_from_header(path, chosen, share, budget):
    from preflight import gguf, TARGET_METADATA, validate_index
    with Path(path).open("rb") as stream:
        index = gguf.read_index(stream, TARGET_METADATA)
    validate_index(index, target=True)
    return shard_plan(index.tensors, chosen, share, budget)


def bounded_int(minimum, maximum):
    def convert(value):
        from argparse import ArgumentTypeError
        try:
            number = int(value)
        except ValueError as error:
            raise ArgumentTypeError("Expected an integer.") from error
        if not minimum <= number <= maximum:
            raise ArgumentTypeError(f"Expected an integer from {minimum} to {maximum}.")
        return number
    return convert


def parser():
    cli = base.parser()
    cli.description = __doc__
    cli.set_defaults(server=SERVER, devices=None)
    for action in cli._actions:
        if action.dest == "devices":
            action.help = "Two nvidia-smi indices or full UUIDs in 3060,3050 order. Required for a live launch."
    cli.add_argument("--mmproj", type=Path, help="Local Muse Glimmer vision projector GGUF for CUDA1.")
    cli.add_argument("--image-max-tokens", type=bounded_int(1, 2**31 - 1),
                     help="Override the inherited vision token cap for each image.")
    control = cli.add_mutually_exclusive_group()
    control.add_argument("--only-38l", help="Comma-separated 38l features, all, or none. See --list.")
    control.add_argument("--disable-38l", help="Comma-separated 38l features to remove from defaults.")
    cli.add_argument("--38l-share", dest="share_38l", type=bounded_int(15, 50),
                     help="Initial percentage of eligible projection rows for CUDA1 (default 38).")
    cli.add_argument("--38l-kv-mib", dest="kv_mib_38l", type=bounded_int(128, 4096),
                     help="Secondary KV budget in MiB (1024 by default or 512 with vision).")
    cli.add_argument("--38l-tp-mib", dest="tp_mib_38l", type=bounded_int(256, 6144),
                     help="Secondary projection budget in MiB (4352 by default or 3072 with vision).")
    return cli


def configure(args, probe=probe_cards):
    pair = None
    if args.devices is not None:
        pair = resolve_devices(args.devices, probe)
        primary, secondary = [card.uuid for card in pair]
        free = pair[0].free_mib
    elif args.dry_run:
        primary, secondary = "0", "1"
        free = None
    else:
        raise ValueError("Supply --devices with the 3060 and 3050 in that order.")
    projector = None
    if args.mmproj is not None:
        projector = args.mmproj.resolve(strict=True)
        check_projector(projector)
    elif args.image_max_tokens is not None:
        raise ValueError("--image-max-tokens requires --mmproj.")
    chosen = features(args)
    requested = chosen.copy()
    tp_mib, kv_mib = budgets(args, chosen, projector, pair)
    if chosen & PROJECTIONS and (args.device_rounds or args.only == "all"):
        raise ValueError("38k-next device rounds and split projections require separate configurations. "
                         "Use --only-38l kv with device rounds.")

    # The inherited placement probe and all existing 38k-next checks see the
    # primary alone. The child receives both devices in the resolved order.
    upstream = Namespace(**{**vars(args), "devices": primary})
    info = base.configure(upstream, free_fn=lambda _: free)
    command = info["command"]
    for option in ("--device", "--spec-draft-device"):
        if command[command.index(option) + 1] != "CUDA0":
            raise ValueError(f"{option} must use CUDA0 in 38l.")
    if "--split-mode" in command or "--tensor-split" in command:
        raise ValueError("The 38l graph must control the target split.")
    if args.verify_runtime or not args.dry_run:
        check_runtime(Path(command[0]), projector is not None)

    plan = None
    if chosen & PROJECTIONS and (args.verify_models or not args.dry_run):
        target = command[command.index("-m") + 1]
        plan = plan_from_header(target, chosen, args.share_38l or 38, tp_mib * MIB)
        if not plan["layers"]:
            chosen.difference_update(PROJECTIONS | TRANSPORT)
        info["projection_plan"] = plan
    settings = info["settings"]
    if plan:
        settings["MUSE_38L_TP_LAYERS"] = str(plan["layers"])
        settings["MUSE_38L_MIRROR_PCT"] = str(plan["ceiling_percent"])
    settings["MUSE_38L"] = "1"
    settings.update({f"MUSE_38L_{feature.upper()}": str(int(feature in chosen)) for feature in FEATURES})
    settings["MUSE_38L_SHARE"] = str(args.share_38l or 38)
    settings["MUSE_38L_KV_MIB"] = str(kv_mib)
    settings["MUSE_38L_TP_MIB"] = str(tp_mib)
    if args.validate:
        settings["MUSE_38L_VALIDATE"] = "1"
    if projector is not None:
        command.remove("--no-mmproj")
        command += ["--mmproj", str(projector), "--mmproj-device", "CUDA1"]
        if args.image_max_tokens is not None:
            command += ["--image-max-tokens", str(args.image_max_tokens)]
        settings["MUSE_38L_VISION"] = "1"
    info.update(
        profile="38l",
        parent_profile="38k-next",
        devices=f"{primary},{secondary}",
        hardware_verified=args.devices is not None,
        vision_device="CUDA1" if projector is not None else None,
        dual_gpu_features=[feature for feature in FEATURES if feature in chosen],
        dual_gpu_memory_disabled=[feature for feature in FEATURES if feature in requested - chosen],
    )
    return info


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.list:
        for index, name in enumerate(base.FEATURES, 1):
            print(f"{index:2}  {name:20} {'auto' if index in base.AUTO else 'opt-in'}")
        print("\n38l dual-GPU features")
        for name in FEATURES:
            print(f"    {name:20} {'auto' if name in DEFAULT else 'opt-in'}")
        return 0
    if args.models is None:
        cli.error("Supply --models.")
    try:
        info = configure(args)
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        cli.error(str(error))
    if args.dry_run:
        print(json.dumps(info))
        return 0
    command = info["command"]
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(
        ("MUSE_", "LLAMA_ARG_", "GGML_CUDA_", "LLAMA_KV_", "CUDA_VISIBLE_DEVICES"))}
    env.update(info["settings"])
    env["CUDA_VISIBLE_DEVICES"] = info["devices"]
    if plan := info.get("projection_plan"):
        print(f"38l projection budget covers {plan['layers']}/52 layers, "
              f"{plan['mirror_bytes'] / MIB:.1f} MiB of mirrors at a {plan['ceiling_percent']}% ceiling.",
              flush=True)
    disabled = info["dual_gpu_memory_disabled"]
    if disabled:
        print("38l disabled due to CUDA1 memory", ", ".join(disabled), flush=True)
    return subprocess.run(command, cwd=Path(command[0]).parent, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
