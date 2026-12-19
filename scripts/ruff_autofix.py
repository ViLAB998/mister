import hashlib
from pathlib import Path
import subprocess
import sys


def digest(files: list[str]) -> dict[str, str]:
    return {file: hashlib.sha256(Path(file).read_bytes()).hexdigest() for file in files}


def main(files: list[str]) -> int:
    if not files:
        return 0
    before = digest(files)
    lint = subprocess.run(["ruff", "check", "--fix", "--no-cache", *files], check=False)
    subprocess.run(["ruff", "format", "--no-cache", *files], check=False)
    changed = [file for file, value in digest(files).items() if value != before[file]]
    if changed and subprocess.run(["git", "add", "--", *changed], check=False).returncode:
        print(f"Ruff fixed {', '.join(changed)}: stage the changes and commit again")
        return 1
    return lint.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
