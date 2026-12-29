"""Dependency-free driver detection before setup, runtime checks after setup."""
import ctypes as C
import importlib.metadata as metadata
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from cw_archive import FILES
from release_assets import SCENE, POLICY


def driver():
    """Use the driver API without a toolkit. Honor CUDA_VISIBLE_DEVICES."""
    try:
        lib = C.CDLL("libcuda.so.1")
        def query(function, *args):
            value = C.c_int()
            code = function(C.byref(value), *args)
            if code:
                raise RuntimeError(f"{function.__name__} returned {code}")
            return value.value
        version = query(lib.cuDriverGetVersion)
        code = lib.cuInit(0)
        if code:
            return version, [], f"cuInit returned {code}"
        devices = []
        for index in range(query(lib.cuDeviceGetCount)):
            gpu = query(lib.cuDeviceGet, index)
            name = C.create_string_buffer(256)
            lib.cuDeviceGetName(name, len(name), gpu)
            # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and MINOR
            major = query(lib.cuDeviceGetAttribute, 75, gpu)
            minor = query(lib.cuDeviceGetAttribute, 76, gpu)
            devices.append((name.value.decode(errors="replace"), major * 10 + minor))
        return version, devices, ""
    except (OSError, AttributeError, RuntimeError) as exc:
        return 0, [], str(exc)


def wheel(version, capability):
    # Conservative deployment matrix. The runtime also tests a real CUDA kernel.
    if 75 <= capability <= 90 and version >= 12060:
        return "cu126"
    if capability in (100, 120) and version >= 12080:
        return "cu128"
    return "cpu"


def backend(request, verbose=False):
    if request == "cpu" and not verbose:
        return "cpu"
    version, devices, error = driver()
    selected = wheel(version, devices[0][1]) if devices else "cpu"
    if verbose:
        print("NVIDIA driver CUDA API:", f"{version//1000}.{version%1000//10}" if version else "unavailable")
        if error:
            print("Driver probe:", error)
        for i, (name, cc) in enumerate(devices):
            print(f"cuda:{i} {name}, compute {cc//10}.{cc%10}, wheel {wheel(version,cc)}")
        print("Driver and first visible GPU:", selected if selected != "cpu" else "no supported CUDA pairing detected")
    if request == "cuda" and selected == "cpu":
        raise SystemExit("No supported CUDA driver/GPU pairing. Run ./demo.sh doctor or choose --device cpu.")
    return "cpu" if request == "cpu" else selected


def cuda_probe(torch):
    if not torch.cuda.is_available():
        return "PyTorch CUDA unavailable"
    try:
        x = torch.ones((2, 2), device="cuda")
        if (x @ x)[0, 0].item() != 2:
            return "CUDA computation failed"
        return ""
    except (RuntimeError, OSError, AssertionError) as exc:
        return str(exc).splitlines()[0]


def terminal_warning(message, stream):
    if stream.isatty() and "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb":
        return f"\033[1;31m{message}\033[0m"
    return message


class WarningFormatter(logging.Formatter):
    def format(self, record):
        message = super().format(record)
        return terminal_warning(message, sys.stderr) if record.levelno >= logging.WARNING else message


def select_device(torch, request):
    if request != "cpu":
        failure = cuda_probe(torch)
        if not failure:
            return "cuda"
        if request == "cuda":
            raise SystemExit(f"{failure}. Check ./demo.sh doctor and rerun ./setup.sh --device cuda.")
        print(terminal_warning(f"{failure}. Falling back to CPU.", sys.stdout), flush=True)
    print(terminal_warning("WARNING: CPU inference can be much slower than real time. A full lap may take hours.", sys.stdout), flush=True)
    return "cpu"


def render_probe():
    import mujoco as mj
    model = mj.MjModel.from_xml_string("<mujoco/>")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with mj.Renderer(model, height=32, width=32) as renderer:
        renderer.update_scene(data)
        renderer.render()


def doctor():
    print("System:", platform.system(), platform.machine(), platform.python_version())
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.free,memory.total",
                                     "--format=csv"], capture_output=True, text=True, timeout=6)
            print(result.stdout.strip() or "nvidia-smi query failed")
        except (OSError, subprocess.TimeoutExpired):
            print("nvidia-smi unavailable")
    installed_target = backend("auto", verbose=True)
    ready = True
    try:
        import torch
        print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda or "none")
        print("torch.cuda.is_available():", torch.cuda.is_available())
        issue = cuda_probe(torch)
        if issue and installed_target != "cpu":
            print("Driver detected but CUDA not usable in this environment. Try ./setup.sh --device cuda.")
        print("CUDA execution:", issue or "available")
        if not issue:
            free, total = torch.cuda.mem_get_info()
            print(f"VRAM cuda:0: {free//2**20} MiB free / {total//2**20} MiB total")
        else:
            print("PyTorch VRAM: unavailable")
        for package in ("torchvision", "lerobot", "mujoco", "transformers", "torchcodec", "numpy"):
            print(package, metadata.version(package))
    except (ImportError, OSError, RuntimeError, metadata.PackageNotFoundError) as exc:
        print("Incomplete inference dependencies:", exc)
        ready = False
    folder = POLICY.path.parent / "policy"
    files = {
        "Scene archive": SCENE.path.is_file() and SCENE.path.stat().st_size == SCENE.size,
        "Simulation assets": Path("outputs/cw7/mujoco_scene.xml").is_file() and any(Path("outputs/cw7/assets").glob("*.stl")),
        "V2-7500 archive": POLICY.path.is_file() and POLICY.path.stat().st_size == POLICY.size,
        "Restored policy": all((folder/name).is_file() for name in FILES)
            and all((folder/"tokenizer"/Path(line.split()[-1]).name).is_file()
                    for line in Path("docs/tokenizer.sha256").read_text().splitlines()),
        "FFmpeg": bool(shutil.which("ffmpeg")),
    }
    for label, ok in files.items():
        print(label + ":", "present" if ok else "missing or incomplete")
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        render = subprocess.run([sys.executable, __file__, "render"], timeout=20, capture_output=True)
        ok = render.returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    print("Rendering:", os.environ["MUJOCO_GL"], "passed" if ok else "failed or unavailable")
    marker = Path(".venv-fresh/drivearm-ready")
    ready = ready and ok and all(files.values()) and marker.is_file() and marker.read_text().strip() == "ready"
    print("Live inference preflight:", "ready for ./demo.sh smoke" if ready else "incomplete, run ./setup.sh")
    print("Presence check only. Setup checks hashes. Smoke runs the actual model.")
    return 0 if ready else 1


if __name__ == "__main__":
    if sys.argv[1] == "doctor":
        sys.exit(doctor())
    elif sys.argv[1] == "render":
        render_probe()
    else:
        print(backend(sys.argv[1]))
