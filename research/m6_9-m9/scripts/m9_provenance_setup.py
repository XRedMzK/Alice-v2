"""Install the pinned M9 intake encoder from the publisher or an offline snapshot."""
import argparse
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from alice.runtime.m9_provenance import BASE, digest, release


def install(offline):
    source = release()["base"]
    BASE.mkdir(parents=True, exist_ok=True)
    for name, expected in source["files"].items():
        target = BASE / name
        if target.is_file() and digest(target) == expected:
            continue
        url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{name}?download=true"
        incoming = (offline / name).open("rb") if offline else urlopen(url, timeout=120)
        with incoming, NamedTemporaryFile(dir=BASE, prefix=".download-", delete=False) as temp:
            staged = Path(temp.name)
            try:
                shutil.copyfileobj(incoming, temp, length=2**20)
                temp.flush()
                os.fsync(temp.fileno())
                if digest(staged) != expected:
                    raise ValueError(f"M9 encoder digest differs for {name}")
                staged.replace(target)
            finally:
                staged.unlink(missing_ok=True)
    return BASE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", type=Path, help="Read all encoder artifacts from this local directory")
    print(install(parser.parse_args().offline))
