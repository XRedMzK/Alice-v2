"""Install or verify the pinned local M9 scene observer and its CUDA engine."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import errno
import fcntl
from functools import cache
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import tarfile
from threading import Lock
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'models/m9-scene'
RELEASE = ROOT / 'configs/m9/scene-v1/release.json'
RELEASE_SHA256 = 'aa082401d5a9d6712e84873628545cb1ae3c496b8ebe66483de68ef0b8e1527d'
SECONDARY_BASE = ROOT / 'models/m9-scene-secondary'
SECONDARY_RELEASE = RELEASE.with_name('secondary-release.json')
SECONDARY_RELEASE_SHA256 = '2876d53901378ea9d3924b2e7b4d8ff8e1d6d7d156eb574691ff1a65b4ecfb4f'
CHUNK = 2**20


@dataclass(frozen=True)
class SceneAssets:
    model: Path
    server: Path
    library_dirs: tuple[Path, ...]


def release():
    raw = RELEASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RELEASE_SHA256:
        raise ValueError('Unrecognized M9 scene release manifest')
    return json.loads(raw)


def secondary_release():
    raw = SECONDARY_RELEASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SECONDARY_RELEASE_SHA256:
        raise ValueError('Unrecognized M9 secondary scene model manifest')
    manifest = json.loads(raw)
    if manifest['primary_release_sha256'] != RELEASE_SHA256:
        raise ValueError('Secondary model requires a different scene engine release')
    release()
    return manifest


def _check_file(path, spec):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != spec['size']:
        raise ValueError(f'Wrong type or size for scene asset {path}')
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != spec['sha256']:
            raise ValueError(f'Wrong SHA-256 for scene asset {path}')


def _libraries(manifest):
    if (platform.system(), platform.machine()) != ('Linux', 'x86_64'):
        raise OSError('The pinned M9 scene engine requires Linux x86_64')
    dirs = []
    for name, package in manifest['python_runtime'].items():
        dist = distribution(name)
        if dist.version != package['version']:
            raise ValueError(f"M9 scene requires {name}=={package['version']}")
        for relative, spec in package['files'].items():
            path = Path(dist.locate_file(relative)).absolute()
            _check_file(path, spec)
            if path.parent not in dirs:
                dirs.append(path.parent)
    return tuple(dirs)


def _check_engine(folder, entries):
    if folder.is_symlink() or set(item.name for item in folder.iterdir()) != set(entries):
        raise ValueError(f'Unexpected engine inventory in {folder}')
    for name, spec in entries.items():
        path = folder / name
        if 'target' in spec:
            if not path.is_symlink() or os.readlink(path) != spec['target']:
                raise ValueError(f'Wrong engine library link {path}')
        else:
            _check_file(path, spec)
    if not os.access(folder / 'llama-server', os.X_OK):
        raise ValueError('M9 scene server is not executable')


def _verify_tree(directory, manifest):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f'Expected an installed M9 scene directory at {directory}')
    _check_engine(directory / 'bin', manifest['engine']['files'])
    _check_file(directory / 'model.gguf', manifest['model'])


@cache
def _verified_assets(pid: int) -> SceneAssets:
    # A child created by fork inherits Python caches. Its PID starts a fresh verification.
    manifest = release()
    _verify_tree(BASE, manifest)
    libraries = _libraries(manifest)
    return SceneAssets(BASE / 'model.gguf', BASE / 'bin/llama-server', (BASE / 'bin', *libraries))


def verified_assets() -> SceneAssets:
    """Fully verify local assets once per OS process without fetching or starting inference."""
    return _verified_assets(os.getpid())


def _secondary_file(directory):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f'Expected an installed secondary model directory at {directory}')
    if set(os.listdir(directory)) - {'model.gguf'}:
        raise ValueError(f'Unexpected content in secondary model directory {directory}')
    target = directory / 'model.gguf'
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f'Expected a regular secondary model at {target}')
    return target


@cache
def _secondary_verify_lock(pid: int):
    # Give a fork child its own lock even if the parent's first hash is still running.
    return Lock()


@cache
def _verified_secondary_model(pid: int) -> Path:
    manifest = secondary_release()
    target = _secondary_file(SECONDARY_BASE)
    _check_file(target, manifest['model'])
    return target


def verified_secondary_model() -> Path:
    """Verify the optional GGUF once per process. The engine comes from verified_assets()."""
    pid = os.getpid()
    with _secondary_verify_lock(pid):
        return _verified_secondary_model(pid)


def _download(spec, cache_dir):
    target = cache_dir / spec['name']
    offset = target.stat().st_size if target.exists() else 0
    if offset != spec['size']:
        resume = 0 < offset < spec['size']
        headers = {'Range': f'bytes={offset}-'} if resume else {}
        with urlopen(Request(spec['uri'], headers=headers), timeout=120) as response:
            if response.status == 206:
                if response.headers.get('Content-Range') != f"bytes {offset}-{spec['size'] - 1}/{spec['size']}":
                    raise OSError('Unexpected partial response from scene asset publisher')
                mode = 'ab' if resume else 'wb'
            elif response.status == 200:
                mode, offset = 'wb', 0
            else:
                raise OSError(f'Unexpected scene asset HTTP status {response.status}')
            with target.open(mode) as output:
                while chunk := response.read(CHUNK):
                    offset += len(chunk)
                    if offset > spec['size']:
                        raise ValueError('Scene asset download exceeded its registered size')
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
    try:
        _check_file(target, spec)
    except ValueError:
        if target.stat().st_size >= spec['size']:
            target.unlink()
        raise
    return target


def _model_file(source, target):
    info = source.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'Expected a regular GGUF file at {source}')
    if not info.st_mode & 0o222 and info.st_dev == target.parent.stat().st_dev:
        try:
            os.link(source, target)
            return
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EXDEV, errno.EPERM, errno.EMLINK):
                raise
    # A writable offline source must remain independent of the verified installation.
    shutil.copyfile(source, target)


def _unpack(archive, folder, spec):
    _check_file(archive, spec)
    folder.mkdir()
    members = spec['files']
    expected = {spec['prefix'] + name: name for name in members}
    seen = set()
    with tarfile.open(archive, 'r|gz') as source:
        for entry in source:
            if entry.name not in expected:
                continue
            name = expected[entry.name]
            item = members[name]
            if name in seen:
                raise ValueError(f'Duplicate registered engine member {name}')
            seen.add(name)
            if 'target' in item:
                if not entry.issym() or entry.linkname != item['target'] or entry.linkname not in members:
                    raise ValueError(f'Unexpected engine link {name}')
                (folder / name).symlink_to(entry.linkname)
            else:
                if not entry.isreg() or entry.size != item['size']:
                    raise ValueError(f'Unexpected engine member {name}')
                with source.extractfile(entry) as incoming, (folder / name).open('xb') as output:
                    shutil.copyfileobj(incoming, output, CHUNK)
                (folder / name).chmod(0o755 if name == 'llama-server' else 0o644)
    if seen != set(members):
        raise ValueError('Scene engine archive is incomplete')


def _sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(stage, target):
    if not target.exists():
        stage.rename(target)
    else:
        # Linux atomically replaces a populated directory without an unavailable window.
        libc = ctypes.CDLL(None, use_errno=True)
        at_fdcwd, rename_exchange = -100, 2
        if libc.renameat2(at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(target), rename_exchange):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    _sync(target.parent)


@contextmanager
def _installer(directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    work = directory.parent / ('.' + directory.name + '-installer')
    work.mkdir(mode=0o700, exist_ok=True)
    if work.is_symlink() or work.stat().st_uid != os.getuid() or work.stat().st_mode & 0o077:
        raise PermissionError(f'Expected a private installer directory at {work}')
    with (work / 'lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield work


def _install(directory, offline, manifest):
    with _installer(directory) as work:
        stage = work / 'staging'
        if stage.exists():
            shutil.rmtree(stage)
        if directory.is_symlink():
            raise ValueError(f'Refusing to replace a symlink at {directory}')
        if directory.exists():
            try:
                _verify_tree(directory, manifest)
                for spec in (manifest['model'], manifest['engine']):
                    (work / spec['name']).unlink(missing_ok=True)
                return directory
            except (ValueError, FileNotFoundError, NotADirectoryError):
                # Avoid discarding unrelated user files when repairing an older installation.
                if not directory.is_dir() or set(os.listdir(directory)) - {'model.gguf', 'bin'}:
                    raise ValueError(f'Unexpected content in scene destination {directory}')
                old_bin = directory / 'bin'
                if old_bin.is_dir() and not old_bin.is_symlink() and set(os.listdir(old_bin)) - manifest['engine']['files'].keys():
                    raise ValueError(f'Unexpected files in {old_bin}')
        stage.mkdir(mode=0o700)
        try:
            if offline and (offline / 'bin').is_dir() and (offline / 'model.gguf').is_file():
                _check_engine(offline / 'bin', manifest['engine']['files'])
                shutil.copytree(offline / 'bin', stage / 'bin', symlinks=True)
                _model_file((offline / 'model.gguf').resolve(strict=True), stage / 'model.gguf')
            else:
                model, engine = manifest['model'], manifest['engine']
                archive = (offline / engine['name']).resolve(strict=True) if offline else _download(engine, work)
                _unpack(archive, stage / 'bin', engine)
                source = (offline / model['name']).resolve(strict=True) if offline else _download(model, work)
                if offline:
                    _model_file(source, stage / 'model.gguf')
                else:
                    os.link(source, stage / 'model.gguf')
            _verify_tree(stage, manifest)
            for path in (stage / 'bin').iterdir():
                if not path.is_symlink():
                    _sync(path)
            for path in (stage / 'bin', stage / 'model.gguf', stage):
                _sync(path)
            _publish(stage, directory)
            for spec in (manifest['model'], manifest['engine']):
                (work / spec['name']).unlink(missing_ok=True)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        return directory


def install(offline: Path | None = None):
    manifest = release()
    _libraries(manifest)
    return _install(BASE, offline, manifest)


def install_secondary(offline: Path | None = None):
    """Atomically publish only the second GGUF, reusing the primary release's engine."""
    spec = secondary_release()['model']
    directory = SECONDARY_BASE
    with _installer(directory) as work:
        stage = work / 'staging'
        if stage.exists():
            shutil.rmtree(stage)
        if directory.exists() or directory.is_symlink():
            target = _secondary_file(directory)
            try:
                _check_file(target, spec)
            except (FileNotFoundError, ValueError):
                pass  # Repair this one registered file from verified bytes.
            else:
                (work / spec['name']).unlink(missing_ok=True)
                return target
        stage.mkdir(mode=0o700)
        try:
            staged = stage / 'model.gguf'
            if offline is None:
                os.link(_download(spec, work), staged)
            else:
                source = offline
                if source.is_dir():
                    published = source / spec['name']
                    source = published if published.is_file() else source / 'model.gguf'
                _model_file(source.resolve(strict=True), staged)
            _check_file(staged, spec)
            if staged.stat().st_mode & 0o222:
                staged.chmod(0o444)
            _sync(staged)
            _sync(stage)
            _publish(stage, directory)
            (work / spec['name']).unlink(missing_ok=True)
            _verified_secondary_model.cache_clear()
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return directory / 'model.gguf'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--secondary', action='store_true', help='Prepare only the optional Gemma GGUF for the shared engine')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--offline', type=Path, help='Publisher/restore directory, or the GGUF itself with --secondary')
    group.add_argument('--verify', action='store_true', help='Verify local installed bytes, including CUDA libraries for the primary engine')
    args = parser.parse_args()
    if args.secondary:
        print(verified_secondary_model() if args.verify else install_secondary(args.offline))
    else:
        print(verified_assets().model.parent if args.verify else install(args.offline))


if __name__ == '__main__':
    main()
