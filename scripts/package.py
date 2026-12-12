"""Export the exact clean Git tree and validate the submission ZIP."""
from hashlib import file_digest
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent/"Group16_FinalProject_Code.zip"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    if git("status", "--porcelain"):
        raise SystemExit("Commit and validate the submission tree before packaging.")
    files = set(filter(None, git("ls-tree","-r","--name-only","-z","HEAD").decode().split("\0")))
    for name in files:
        file = PurePosixPath(name)
        forbidden = {".venv", ".runtime", ".git", "data", "__pycache__"}
        if ((name.startswith("Dataset/") and name!="Dataset/.gitkeep")
                or forbidden.intersection(file.parts[:1])
                or file.suffix.lower() in {".zip",".tar",".gz",".xz",".pth",".safetensors",".key",".pem"}
                or file.name.endswith("_maps.npz")):
            raise SystemExit(f"Unexpected file in the submission tree: {name}")
    prefix = ROOT.name+"/"
    temporary = ARCHIVE.with_suffix(".zip.tmp")
    git("archive","--format=zip",f"--prefix={prefix}",f"--output={temporary}","HEAD")
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None or {n[len(prefix):] for n in archive.namelist() if not n.endswith("/")} != files:
            raise SystemExit("The ZIP does not match the committed submission tree.")
    temporary.replace(ARCHIVE)
    with ARCHIVE.open("rb") as stream:
        print(f"{len(files)} files | {ARCHIVE.stat().st_size} bytes | SHA-256 {file_digest(stream,'sha256').hexdigest()}")


if __name__ == "__main__":
    main()
