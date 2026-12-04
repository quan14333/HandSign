"""Check an isolated HandSign GPU venv after installing requirements via pip."""

import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from pip._vendor.packaging.requirements import Requirement

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


PACKAGES = {
    "numpy": "numpy", "opencv-contrib-python": "cv2", "mediapipe": "mediapipe",
    "fastdtw": "fastdtw", "Pillow": "PIL", "torch": "torch",
    "transformers": "transformers", "huggingface-hub": "huggingface_hub",
    "fastapi": "fastapi", "uvicorn": "uvicorn", "python-multipart": "python_multipart",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="store_true", help="Load actual local VideoMAE checkpoint on CUDA")
    args = parser.parse_args()
    root = Path(sys.prefix).resolve()
    errors = []
    versions = {}
    source_paths = {}
    venv_config = root / "pyvenv.cfg"
    if sys.prefix == sys.base_prefix or not venv_config.is_file():
        errors.append("Interpreter is not in an isolated virtual environment")
    elif "include-system-site-packages = false" not in venv_config.read_text().lower():
        errors.append("System site packages are enabled")
    if any(".venv-handsign" in path.lower() for path in sys.path):
        errors.append("The CPU environment appears on sys.path")
    requirements = Path(__file__).resolve().parents[1] / "requirements.txt"
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        try:
            installed = importlib.metadata.version(requirement.name)
            if installed not in requirement.specifier:
                errors.append(f"{requirement.name} {installed} violates {requirement.specifier}")
        except importlib.metadata.PackageNotFoundError:
            # The module/import check below also reports the absent package.
            pass
    for distribution, module_name in PACKAGES.items():
        try:
            versions[distribution] = importlib.metadata.version(distribution)
            module = importlib.import_module(module_name)
            source = Path(module.__file__).resolve()
            source_paths[distribution] = str(source)
            if root not in source.parents:
                errors.append(f"{distribution} imports from outside GPU venv: {source}")
        except Exception as exc:
            errors.append(f"{distribution}: {type(exc).__name__}: {exc}")
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        try:
            cv2 = sys.modules["cv2"]
            cv2.cvtColor(numpy.zeros((2, 2, 3), dtype=numpy.uint8), cv2.COLOR_BGR2RGB)
            from fastdtw import fastdtw
            fastdtw([0.0, 1.0], [0.0, 1.0])
        except (KeyError, ImportError, RuntimeError) as exc:
            errors.append(f"OpenCV/DTW smoke: {type(exc).__name__}: {exc}")
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if not torch.cuda.is_available():
                errors.append("CUDA is not available")
            else:
                torch.cuda.synchronize()
                assert (torch.ones(1, device="cuda") + 1).item() == 2
        except Exception as exc:
            errors.append(f"CUDA tensor smoke: {type(exc).__name__}: {exc}")
    pip = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    if pip.returncode:
        errors.append("pip check: " + pip.stdout.strip() + " " + pip.stderr.strip())
    if args.model and not errors:
        try:
            from recognizer import _load_model
            _, model, _ = _load_model()
            if next(model.parameters()).device.type != "cuda":
                errors.append("VideoMAE model was not placed on CUDA")
        except Exception as exc:
            errors.append(f"VideoMAE load: {type(exc).__name__}: {exc}")
    print(json.dumps({"status": "PASS" if not errors else "FAIL", "python": sys.executable,
                      "venv": str(root), "versions": versions, "sources": source_paths,
                      "cuda_runtime": getattr(getattr(torch, "version", None), "cuda", None),
                      "errors": errors}, ensure_ascii=True, indent=2))
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
