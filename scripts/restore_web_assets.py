"""Restore pinned public competition assets without replacing source code."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://github.com/qiaoanqi/metasurface-web/releases/download/"
       "competition-web-v1.0.0/ai_metasurface_web_bundle_v1.zip")
ZIP_SHA256 = "e05312f3364036c4542c86b5b008d4168c21d4fbd68be0254d530ddc766e4044"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    assets = json.loads((ROOT / "protocols/web_assets_v1.json").read_text(encoding="utf-8"))
    missing = []
    for name, expected in assets.items():
        target = ROOT / name
        if not target.is_file():
            missing.append(name)
        elif digest(target) != expected:
            raise ValueError(f"Local file differs, move it aside before restoring: {name}")
    if not missing:
        print(f"Verified {len(assets)} files")
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        staging = Path(directory)
        archive = args.zip or staging / "web.zip"
        if args.zip is None:
            with urlopen(URL, timeout=90) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
        if digest(archive) != ZIP_SHA256:
            raise ValueError("Unexpected ZIP checksum")
        with ZipFile(archive) as source:
            for name in missing:
                item = staging / name
                item.parent.mkdir(parents=True, exist_ok=True)
                with source.open(name) as stream, item.open("wb") as output:
                    shutil.copyfileobj(stream, output)
                if digest(item) != assets[name]:
                    raise ValueError(f"Checksum mismatch: {name}")
        for name in missing:
            target = ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(target)
    print(f"Restored {len(missing)} verified assets")


if __name__ == "__main__":
    main()
