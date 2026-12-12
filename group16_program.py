"""Set up and start the Group 16 inspection application."""
RUN_ON_GPU = False
PORT = 8501
DATASET_DIRECTORY = "Dataset"

import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
CPU_WHEELS = "https://download.pytorch.org/whl/cpu"
GPU_WHEELS = "https://download.pytorch.org/whl/cu128"
TORCH = ("torch==2.7.1", "torchvision==0.22.1")


def runtime_environment():
    cache = RUNTIME / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    temporary = RUNTIME / "tmp"
    temporary.mkdir(exist_ok=True)
    return dict(os.environ, HF_HOME=str(cache/"huggingface"), TORCH_HOME=str(cache/"torch"),
                XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache/"matplotlib"),
                TMPDIR=str(temporary), TEMP=str(temporary), TMP=str(temporary),
                OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
                PIP_NO_CACHE_DIR="1", PYTHONUTF8="1", PYTHONNOUSERSITE="1")


def prepare_environment(mode, env):
    specification = (ROOT/"requirements.txt").read_text(encoding="utf-8").encode("utf-8")
    index = (GPU_WHEELS if mode == "cuda" else CPU_WHEELS) if sys.platform != "darwin" else ""
    build = (sys.implementation.cache_tag, sys.platform, sys.executable, index, mode, TORCH)
    digest = hashlib.sha256(specification + repr(build).encode()).hexdigest()[:16]
    folder = RUNTIME/f"launcher-{mode}-{digest}"
    python = folder/("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = folder/".ready"
    if marker.is_file() and python.is_file():
        print(f"Using existing {mode.upper()} environment.", flush=True)
        return python

    print(f"Setting up the isolated {mode.upper()} environment. Internet access is required.", flush=True)
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(folder)
    pip = [str(python), "-m", "pip", "--disable-pip-version-check"]
    wheel_args = ["--index-url", index] if index else []
    subprocess.run(pip + ["install", *wheel_args, *TORCH], check=True, env=env)
    subprocess.run(pip + ["install", "-r", str(ROOT/"requirements.txt")], check=True, env=env)
    subprocess.run(pip + ["check"], check=True, env=env)
    subprocess.run([str(python), "-c",
                    "import cv2, streamlit, torch, torchvision; from inspection.models import PatchCore"],
                   cwd=ROOT, check=True, env=env)
    marker.touch()
    return python


def resolve_device(env):
    warning = ""
    if RUN_ON_GPU:
        if sys.platform in ("win32", "linux"):
            try:
                check = subprocess.run(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    capture_output=True, check=True, text=True, timeout=10)
                if not check.stdout.strip():
                    raise RuntimeError("No NVIDIA device detected")
                python = prepare_environment("cuda", env)
                subprocess.run([str(python), "-c",
                    "import torch; assert torch.version.cuda and torch.cuda.is_available(); "
                    "assert (torch.ones(2, device='cuda') + 1).cpu()[0].item() == 2"],
                    check=True, env=env)
                return python, "cuda", ""
            except (OSError, RuntimeError, subprocess.SubprocessError):
                warning = "NVIDIA CUDA could not be used. The application is running on CPU."
        else:
            warning = "NVIDIA CUDA is available only on supported Linux and Windows systems. Using CPU."
        print(warning, flush=True)
    return prepare_environment("cpu", env), "cpu", warning


def open_when_ready(url, process):
    for _ in range(90):
        if process.poll() is not None:
            return
        try:
            with urllib.request.urlopen(url+"/_stcore/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(1)


def main():
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Install 64-bit Python 3.12 and run this command with that version.")
    env = runtime_environment()
    try:
        python, device, warning = resolve_device(env)
    except (OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Setup failed: {error}\nCheck internet access, free disk space, and the README troubleshooting steps.") from error
    dataset = ROOT/DATASET_DIRECTORY
    if not dataset.is_dir() or not any(p.is_dir() for p in dataset.iterdir()):
        print(f"Dataset folder has no category directories: {dataset}. See the instructions in the app.")
    if not any((ROOT/"results").glob("*/memory_bank.pt")):
        print("No bundled models found. Imported categories can be prepared inside the app.")
    if "--setup-only" in sys.argv[1:]:
        return 0
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", PORT))
        except OSError as error:
            raise SystemExit(f"Port {PORT} is in use. Close the other application or change PORT at the top of this file.") from error
    env.update(GROUP16_DATASET=str(dataset), GROUP16_DEVICE=device, GROUP16_DEVICE_WARNING=warning)
    command = [str(python), "-m", "streamlit", "run", str(ROOT/"inspection/ui/app.py"),
               "--server.address", "127.0.0.1", "--server.port", str(PORT),
               "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    url = f"http://localhost:{PORT}"
    print(f"Opening {url}. Press Ctrl+C here to stop the application.", flush=True)
    process = subprocess.Popen(command, cwd=ROOT, env=env)
    if "--no-browser" not in sys.argv[1:]:
        threading.Thread(target=open_when_ready, args=(url, process), daemon=True).start()
    try:
        return process.wait()
    except KeyboardInterrupt:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        return 0


if __name__ == "__main__":
    sys.exit(main())
