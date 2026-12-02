"""The optional Gemma check publishes only a verified model file for the primary scene engine."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import sys
import threading

import pytest

from scripts import m9_scene_setup as setup


@pytest.fixture
def secondary(tmp_path, monkeypatch):
    directory = tmp_path / 'installed'
    catalog = tmp_path / 'secondary.json'
    incoming = tmp_path / 'publisher'
    incoming.mkdir()
    path = incoming / 'weights.gguf'
    contents = b'GGUF synthetic test model'
    path.write_bytes(contents)
    spec = {'name': path.name, 'sha256': hashlib.sha256(contents).hexdigest(), 'size': len(contents),
            'uri': 'https://example.invalid/weights.gguf'}
    catalog.write_text(json.dumps({'primary_release_sha256': setup.RELEASE_SHA256, 'model': spec}))
    monkeypatch.setattr(setup, 'SECONDARY_BASE', directory)
    monkeypatch.setattr(setup, 'SECONDARY_RELEASE', catalog)
    monkeypatch.setattr(setup, 'SECONDARY_RELEASE_SHA256', hashlib.sha256(catalog.read_bytes()).hexdigest())
    monkeypatch.setattr(setup, '_libraries', lambda *_: pytest.fail('Secondary model attempted to verify the engine'))
    setup._verified_secondary_model.cache_clear()
    yield path, directory
    setup._verified_secondary_model.cache_clear()


def test_fixed_secondary_release_matches_publisher_and_primary_pin():
    pinned = setup.secondary_release()
    spec = pinned['model']
    assert spec['name'] == 'gemma-4-31B-it-Q4_K_M.gguf'
    assert spec['size'] == 18323733440
    assert spec['sha256'] == '38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84'
    assert '/resolve/c1ac76e99d5513b141e8adde7288b85c3f9c32ec/' in spec['uri']
    assert setup.release()['engine']['sha256'] == 'da2f9a80dadb5fa37e087a7cf215d2bbd096fb92b3a78f74fb1157dbe82ee246'
    assert setup.RELEASE_SHA256 == pinned['primary_release_sha256']


def test_changed_manifest_or_incompatible_primary_pin_is_refused(secondary, monkeypatch):
    catalog = setup.SECONDARY_RELEASE
    contents = json.loads(catalog.read_bytes())
    contents['primary_release_sha256'] = '0' * 64
    catalog.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match='manifest'):
        setup.secondary_release()
    monkeypatch.setattr(setup, 'SECONDARY_RELEASE_SHA256', hashlib.sha256(catalog.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='engine release'):
        setup.secondary_release()


def test_parallel_offline_setup_reuses_immutable_hf_blob_but_copies_writable_inputs(secondary, monkeypatch):
    path, directory = secondary
    original = path.with_name('blob')
    path.rename(original)
    original.chmod(0o444)
    path.symlink_to(original.name)
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(lambda _: setup.install_secondary(path.parent), range(3))) == [directory/'model.gguf'] * 3
    target = setup.verified_secondary_model()
    assert target.samefile(original) and set(directory.iterdir()) == {target}
    restored = path.parent / 'restore'
    restored.mkdir()
    writable = restored / 'model.gguf'
    writable.write_bytes(original.read_bytes())
    other = directory.with_name('other')
    monkeypatch.setattr(setup, 'SECONDARY_BASE', other)
    copy = setup.install_secondary(restored)
    assert copy == other/'model.gguf' and not copy.samefile(writable)
    assert not copy.stat().st_mode & 0o222 and writable.stat().st_mode & 0o222
    writable.write_bytes(b'changed')
    assert setup.verified_secondary_model().read_bytes() == original.read_bytes()


def test_repair_refuses_unknown_content_symlink_targets_and_wrong_exact_size_bytes(secondary):
    path, directory = secondary
    target = setup.install_secondary(path)
    target.chmod(0o644)
    correct = path.read_bytes()
    target.write_bytes(b'broken')
    path.write_bytes(bytes(len(correct)))
    with pytest.raises(ValueError, match='SHA-256'):
        setup.install_secondary(path)
    assert target.read_bytes() == b'broken'
    path.write_bytes(correct)
    foreign = directory / 'unrelated'
    foreign.touch()
    with pytest.raises(ValueError, match='Unexpected content'):
        setup.install_secondary(path)
    assert foreign.is_file()
    foreign.unlink()
    target.unlink()
    target.symlink_to(path)
    with pytest.raises(ValueError, match='regular'):
        setup.install_secondary(path)
    target.unlink()
    target.mkdir()
    (target/'user-file').touch()
    with pytest.raises(ValueError, match='regular'):
        setup.install_secondary(path)
    assert (target/'user-file').is_file()


def test_interrupted_online_download_resumes_without_exposing_partial_model(secondary, monkeypatch):
    path, directory = secondary
    contents = path.read_bytes()
    class Response(io.BytesIO):
        def __init__(self, status, data, headers):
            super().__init__(data)
            self.status = status
            self.headers = headers

    requests = []
    def respond(request, timeout):
        requests.append(request.get_header('Range'))
        if len(requests)==1:
            return Response(200, contents[:5], {})
        return Response(206, contents[5:], {'Content-Range': f'bytes 5-{len(contents)-1}/{len(contents)}'})

    monkeypatch.setattr(setup, 'urlopen', respond)
    with pytest.raises(ValueError, match='size'):
        setup.install_secondary()
    assert not directory.exists()
    saved = directory.parent / ('.' + directory.name + '-installer') / path.name
    assert saved.read_bytes() == contents[:5]
    target = setup.install_secondary()
    assert target.read_bytes() == contents and requests == [None, 'bytes=5-'] and not saved.exists()
    assert set(directory.iterdir()) == {target}


def test_verify_cli_uses_only_the_selected_model(secondary, monkeypatch, capsys):
    path, directory = secondary
    monkeypatch.setattr(sys, 'argv', ['m9_scene_setup', '--secondary', '--offline', str(path)])
    setup.main()
    monkeypatch.setattr(sys, 'argv', ['m9_scene_setup', '--secondary', '--verify'])
    setup.main()
    assert capsys.readouterr().out.splitlines() == [str(directory/'model.gguf')] * 2
    assert setup.verified_secondary_model() == directory/'model.gguf'
    assert setup._verified_secondary_model.cache_info().hits == 1


def test_simultaneous_first_verifications_hash_weights_once(secondary, monkeypatch):
    path, _ = secondary
    target = setup.install_secondary(path)
    entered, release = threading.Event(), threading.Event()
    check = setup._check_file
    counts = []

    def slow_check(selected, spec):
        counts.append(selected)
        entered.set()
        assert release.wait(4)
        check(selected, spec)

    monkeypatch.setattr(setup, '_check_file', slow_check)
    with ThreadPoolExecutor(max_workers=5) as pool:
        first = pool.submit(setup.verified_secondary_model)
        try:
            assert entered.wait(4)
            queued = [pool.submit(setup.verified_secondary_model) for _ in range(4)]
        finally:
            release.set()
        assert all(future.result(4) == target for future in [first, *queued])
    assert counts == [target]
