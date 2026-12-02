"""Verify and install the pinned Russian extractive physical-bearer model."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import stat

from scripts.m9_scene_setup import _check_file, _download, _installer, _publish, _sync

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'models/m9-extractive-bearer'
RELEASE = ROOT / 'configs/m9/extractive-bearer-v1/release.json'
RELEASE_SHA256 = '878f4e91ca6e8e458930de69a980cca361aba0572797db77f30e79f57079c491'


def release():
    data = RELEASE.read_bytes()
    if hashlib.sha256(data).hexdigest() != RELEASE_SHA256:
        raise ValueError('Unrecognized physical-bearer release manifest')
    return json.loads(data)


def _inventory(directory, files):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('Expected an installed physical-bearer model directory')
    for path in directory.iterdir():
        if path.name not in files or not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f'Unexpected physical-bearer asset {path}')


def verify(directory=None):
    directory = BASE if directory is None else Path(directory)
    files = release()['files']
    _inventory(directory, files)
    for name, description in files.items():
        _check_file(directory / name, description)
    return directory


def install(offline: Path | None = None):
    manifest = release()
    files = manifest['files']
    with _installer(BASE) as work:
        if BASE.exists() or BASE.is_symlink():
            _inventory(BASE, files)
            try:
                return verify()
            except (FileNotFoundError, ValueError):
                pass
        stage = work / 'staging'
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir()
        try:
            for name, spec in files.items():
                if offline is None:
                    uri = f"{manifest['source']}/resolve/{manifest['revision']}/{name}?download=true"
                    source = _download({**spec, 'uri': uri, 'name': name}, work)
                else:
                    source = offline / name
                target = stage / name
                if not stat.S_ISREG(source.lstat().st_mode):
                    raise ValueError(f'Expected a regular physical-bearer asset at {source}')
                shutil.copyfile(source, target)
                _check_file(target, spec)
                target.chmod(0o444)
                _sync(target)
            _sync(stage)
            _publish(stage, BASE)
            for name in files:
                (work / name).unlink(missing_ok=True)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return BASE


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', type=Path, help='Copy artifacts from a publisher snapshot already on disk')
    parser.add_argument('--verify', action='store_true', help='Verify the installed artifacts')
    args = parser.parse_args()
    print(verify() if args.verify else install(args.offline))
