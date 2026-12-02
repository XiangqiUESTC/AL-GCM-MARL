"""Install the six paper maps into an existing StarCraft II installation."""
import argparse
import hashlib
import io
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


STANDARD = "https://raw.githubusercontent.com/oxwhirl/smac/d6aab33f76abc3849c50463a8592a84f59a5ef84/smac/env/starcraft2/maps/SMAC_Maps/"
EXTENDED = "https://raw.githubusercontent.com/chenf-ai/MATTAR/a095307dcad7bfe2cf94bc7c330d756743dc6ea9/new_maps.zip"
HASHES = {
    "MMM2": "797df232260bc50678cc5b48438b606056b2dd799469c872a2635e98d4f5c1d6",
    "MMM3": "78f92ee0bcc6a9346bd6d9275f0efa4f657bac6b35d8d4591a32a4d5e6755cf0",
    "MMM4": "030e7ae507aa00ec628e9fb9d5000e37a5a6cde02c229c163ab42c8a5b199cf6",
    "3s5z_vs_3s6z": "9265fe0a54ca05680ad4a9d67adadb3fa90544fca3f2aab7fe6681b3227fecf9",
    "5m_vs_6m": "ca31d3f570e173b9ed2d8e681b700d2ac754abe62fdafc947432985bc0afb9d7",
    "27m_vs_30m": "ce84853869c37ce6fdd8266e883a95ce6d10c5fdaa0bf1eb4dc4c149db313f18",
}


def download(url):
    with urlopen(url, timeout=90) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sc2path", default=os.environ.get("SC2PATH"))
    args = parser.parse_args()
    if not args.sc2path:
        parser.error("Set SC2PATH or pass --sc2path pointing to StarCraftII.")
    target = Path(args.sc2path) / "Maps" / "SMAC_Maps"
    target.mkdir(parents=True, exist_ok=True)
    extended = None
    for name, digest in HASHES.items():
        path = target / (name + ".SC2Map")
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Existing map has a different checksum: {path}")
            print("Verified", path.name)
            continue
        if name in ("MMM3", "MMM4"):
            if extended is None:
                extended = download(EXTENDED)
            with ZipFile(io.BytesIO(extended)) as archive:
                content = archive.read("new_maps/" + path.name)
        else:
            content = download(STANDARD + path.name)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path.name}")
        with path.open("xb") as handle:
            handle.write(content)
        print("Installed", path.name)


if __name__ == "__main__":
    main()
