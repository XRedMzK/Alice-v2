"""M9 scene model and its executable backend are one verified publication."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import tarfile

import pytest

from scripts import m9_scene_setup as setup


def signature(data):
    return {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


@pytest.fixture
def release_pair(tmp_path):
    offline = tmp_path / 'offline'
    offline.mkdir()
    model = offline / 'small.gguf'
    model.write_bytes(b'GGUF sample')
    server, lib = b'engine executable', b'engine shared lib'
    archive = offline / 'engine.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for name, content in [('release/llama-server', server), ('release/libcore.so.1', lib), ('release/../../escape', b'wrong')]:
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            tar.addfile(entry, io.BytesIO(content))
        link = tarfile.TarInfo('release/libcore.so')
        link.type, link.linkname = tarfile.SYMTYPE, 'libcore.so.1'
        tar.addfile(link)
    engine = {'name': archive.name, **signature(archive.read_bytes()), 'prefix': 'release/', 'files': {
        'llama-server': signature(server), 'libcore.so.1': signature(lib), 'libcore.so': {'target': 'libcore.so.1'}}}
    return tmp_path / 'installed', offline, {'model': {'name': model.name, **signature(model.read_bytes())}, 'engine': engine}


def test_offline_archive_and_restored_release(release_pair):
    target, offline, release = release_pair
    setup._install(target, offline, release)
    original = offline / 'small.gguf'
    assert (target / 'model.gguf').stat().st_ino != original.stat().st_ino
    assert not (target.parent / 'escape').exists()
    assert os.access(target / 'bin/llama-server', os.X_OK)
    original.write_bytes(b'bad update!')
    setup._verify_tree(target, release)
    clone = target.with_name('restored')
    setup._install(clone, target, release)
    setup._verify_tree(clone, release)
    assert os.readlink(clone / 'bin/libcore.so') == 'libcore.so.1'


def test_parallel_install_reuses_readonly_model(release_pair):
    target, offline, release = release_pair
    model = offline / 'small.gguf'
    blob = offline / 'model-blob'
    model.rename(blob)
    model.symlink_to(blob.name)
    blob.chmod(0o444)
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(lambda _:setup._install(target, offline, release), range(3))) == [target] * 3
    assert (target / 'model.gguf').samefile(model)
    assert model.stat().st_mode & 0o777 == 0o444


def test_repair_preserves_failed_input_and_refuses_unknown_files(release_pair):
    target, offline, release = release_pair
    setup._install(target, offline, release)
    server = target / 'bin/llama-server'
    server.write_bytes(b'broken')
    good = (offline / 'engine.tar.gz').read_bytes()
    (offline / 'engine.tar.gz').write_bytes(b'truncated')
    with pytest.raises(ValueError, match='size'):
        setup._install(target, offline, release)
    assert server.read_bytes() == b'broken'
    (offline / 'engine.tar.gz').write_bytes(good)
    setup._install(target, offline, release)
    setup._verify_tree(target, release)
    (target / 'bin/foreign.so').write_bytes(b'unregistered backend')
    with pytest.raises(ValueError, match='Unexpected'):
        setup._install(target, offline, release)
    assert (target / 'bin/foreign.so').exists()


def test_tampered_symlink_and_registered_member_hash(release_pair):
    target, offline, release = release_pair
    setup._install(target, offline, release)
    link = target / 'bin/libcore.so'
    link.unlink()
    link.symlink_to('../../outside')
    with pytest.raises(ValueError, match='link'):
        setup._verify_tree(target, release)
    release['engine']['files']['libcore.so.1']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='SHA-256'):
        setup._install(target, offline, release)
    assert os.readlink(link) == '../../outside'


def test_truncated_download_resumes_and_checks_digest(tmp_path, monkeypatch):
    data = b'GGUF partial sample'
    spec = {'name': 'model', 'uri': 'https://example.invalid/model', **signature(data)}
    (tmp_path / 'model').write_bytes(data[:3])
    class Response(io.BytesIO):
        status = 206
        headers = {'Content-Range': f'bytes 3-{len(data)-1}/{len(data)}'}
    def serve(request, timeout):
        assert request.get_header('Range') == 'bytes=3-'
        return Response(data[3:])
    monkeypatch.setattr(setup, 'urlopen', serve)
    assert setup._download(spec, tmp_path).read_bytes() == data
    (tmp_path / 'model').write_bytes(b'X' * len(data))
    with pytest.raises(ValueError, match='SHA-256'):
        setup._download(spec, tmp_path)
    assert not (tmp_path / 'model').exists()
