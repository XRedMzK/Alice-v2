"""Exercise the real observer host and its resource locks against a local CPU test process."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import threading

import pytest

from alice.runtime import m9_scene_host as host
from alice.runtime.m9_acquisition import Observation
from alice.runtime.m9_executive import Executive
from scripts import m9_scene_setup as setup
from test_m9_executive import Probe, policy, until


SERVER = '''
import json
from http.server import BaseHTTPRequestHandler
import os
from pathlib import Path
import socketserver
import sys
import time

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        marker = Path(__file__).with_name('fault')
        self.send_json([] if marker.exists() and marker.read_text() == 'invalid_health' else {'status': 'ok'})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        marker = Path(__file__).with_name('fault')
        if marker.exists():
            if marker.read_text() == 'bad_status':
                self.wfile.write(b'bad HTTP status\\r\\n')
            if marker.read_text() == 'timeout':
                time.sleep(5)
            if marker.read_text() == 'malformed':
                self.send_json({'choices': []})
            return
        data = json.loads(payload['messages'][1]['content'])
        if 'проверяемое утверждение' in data:
            requests = Path(__file__).with_name('witness-requests')
            with requests.open('a') as stream:
                print(json.dumps({'pid': os.getpid(), 'payload': payload}), file=stream)
            literal = json.dumps({'цитата': data['реплика'], 'вывод': '1'})
        else:
            literal = json.dumps({'field': 'fact', 'span': 'SocketFixture'})
        self.send_json({'choices': [{'finish_reason': 'stop', 'message': {'content': literal}}]})

address = sys.argv[sys.argv.index('--host') + 1]
with socketserver.UnixStreamServer(address, Handler) as server:
    server.serve_forever()
'''


@pytest.fixture
def observer(tmp_path, monkeypatch):
    worker = tmp_path / 'llama-server'
    worker.write_text(f'#!{sys.executable}\n' + SERVER)
    worker.chmod(0o755)
    monkeypatch.setattr(setup, 'verified_assets', lambda: setup.SceneAssets(tmp_path/'unused', worker, (tmp_path,)))
    with tempfile.TemporaryDirectory(prefix='m9h-') as short_dir:
        monkeypatch.setattr(tempfile, 'tempdir', short_dir)
        monkeypatch.setenv('TMPDIR', short_dir)
        monkeypatch.setattr(host, 'device_lock_path', lambda kind: Path(short_dir)/kind)
        scene = host.SceneHost()
        try:
            yield scene, tmp_path / 'fault'
        finally:
            scene.close()


def test_two_source_readings_use_one_private_server(observer, tmp_path):
    from alice.runtime.m9_source_witness import witness_payloads

    scene, _ = observer
    text = 'Ты читаешь слово Мелодия на своём личном жетоне.'
    args = (text, 'fact', 'Мелодия', 'Мелодия')
    first, second = scene.assess(*args)
    assert (first.interpretation, second.interpretation) == ('support', 'unknown')
    assert first.evidence == second.evidence == text
    records = [json.loads(line) for line in (tmp_path / 'witness-requests').read_bytes().splitlines()]
    assert len(records) == 2 and {r['pid'] for r in records} == {scene._process.pid}
    assert tuple(r['payload'] for r in records) == witness_payloads(*args)
    assert all(not r['payload']['chat_template_kwargs']['enable_thinking'] for r in records)


@pytest.mark.parametrize('fault', ['disconnect', 'bad_status', 'malformed', 'invalid_health', 'timeout'])
def test_observer_failure_leaves_durable_turn_for_same_id_retry(observer, tmp_path, monkeypatch, fault):
    scene, marker = observer
    backend = Probe()
    backend.observation = lambda text: Observation(*scene.extract(text))
    marker.write_text(fault)
    if fault == 'timeout':
        request = host._request
        def tight_timeout(path, endpoint, data=None, *, timeout):
            return request(path, endpoint, data, timeout=.1 if data is not None else timeout)
        monkeypatch.setattr(host, '_request', tight_timeout)
    source, eid = 'Тестовая метка SocketFixture.', 'recover-socket'
    with Executive(tmp_path/'owner', backend, policy(idle_seconds=60, sleep_seconds=60)) as executive:
        with pytest.raises((ValueError, RuntimeError, OSError)):
            executive.chat(source, eid)
        assert executive.status()['inbox'] == 1 and not backend.rows
        assert scene._process is None
        with host._lease('residency', nonblocking=True):
            pass
        marker.unlink()
        reply = executive.chat(source, eid)
        assert reply['acquired'] and executive.chat(source, eid) == reply
        assert list(backend.rows) == [eid] and executive.status()['inbox'] == 0


def test_warm_host_yields_residency_to_native_start_in_another_process(observer, tmp_path, monkeypatch):
    scene, _ = observer
    monkeypatch.setattr(host, 'IDLE_RELEASE_SECONDS', 30)
    text = 'SocketFixture'
    assert scene.extract(text) == ('fact', text)
    old = scene._process
    assert scene.extract(text) == ('fact', text) and scene._process is old
    acquired, release = tmp_path/'native-ready', tmp_path/'native-can-finish'
    waiter_code = '''
from alice.runtime.m9_scene_host import model_load_slot
from alice.runtime import m9_scene_host
from pathlib import Path
import os,sys,time
m9_scene_host.device_lock_path = lambda kind: Path(os.environ['TMPDIR']) / kind
with model_load_slot():
    Path(sys.argv[1]).touch()
    deadline=time.monotonic()+8
    while not Path(sys.argv[2]).is_file() and time.monotonic()<deadline:
        time.sleep(.01)
'''
    waiter = subprocess.Popen([sys.executable, '-c', waiter_code, acquired, release], cwd=host.ROOT,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    try:
        until(host._waiting_for_device)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(scene.extract, text)
            try:
                until(acquired.exists)
                assert old.poll() is not None and not future.done()
            finally:
                release.touch()
            assert future.result(5) == ('fact', text) and scene._process.pid != old.pid
        assert waiter.wait(5) == 0
    finally:
        release.touch()
        if waiter.poll() is None:
            waiter.kill()
            waiter.wait(5)


def test_quiet_observer_releases_warm_gpu_lease_at_idle_deadline(observer, monkeypatch):
    scene, _ = observer
    monkeypatch.setattr(host, 'IDLE_RELEASE_SECONDS', .15)
    assert scene.extract('SocketFixture') == ('fact', 'SocketFixture')
    child = scene._process
    with pytest.raises(BlockingIOError):
        with host._lease('residency', nonblocking=True):
            pass
    until(lambda: scene._process is None)
    assert child.poll() is not None
    with host._lease('residency', nonblocking=True):
        pass


def test_closed_host_cannot_launch_another_child(observer):
    scene, _ = observer
    assert scene.extract('SocketFixture') == ('fact', 'SocketFixture')
    child = scene._process
    scene.close()
    with pytest.raises(RuntimeError, match='closed'):
        scene.extract('SocketFixture')
    assert child.poll() is not None and scene._process is None


def test_close_during_server_start_drains_inflight_and_rejects_queued_turn(observer, monkeypatch):
    scene, _ = observer
    checking, resume = threading.Event(), threading.Event()
    request = host._request

    def hold_health(path, endpoint, data=None, *, timeout):
        if endpoint == '/health':
            checking.set()
            assert resume.wait(5)
        return request(path, endpoint, data, timeout=timeout)

    monkeypatch.setattr(host, '_request', hold_health)
    with ThreadPoolExecutor(max_workers=3) as threads:
        inflight = threads.submit(scene.extract, 'SocketFixture')
        try:
            assert checking.wait(5)
            closing = threads.submit(scene.close)
            assert scene._closed.wait(5) and not closing.done()
            queued = threads.submit(scene.extract, 'SocketFixture')
        finally:
            resume.set()
        assert inflight.result(5) == ('fact', 'SocketFixture')
        closing.result(5)
        with pytest.raises(RuntimeError, match='closed'):
            queued.result(5)
    assert scene._process is None
    with host._lease('residency', nonblocking=True):
        pass


def test_observer_stays_warm_when_request_thread_exits(observer, monkeypatch):
    scene, _ = observer
    monkeypatch.setattr(host, 'IDLE_RELEASE_SECONDS', 30)
    with ThreadPoolExecutor(max_workers=1) as threads:
        assert threads.submit(scene.extract, 'SocketFixture').result(5) == ('fact', 'SocketFixture')
        child = scene._process
    # Wait for Linux to finish thread teardown and deliver any parent-death signal.
    with pytest.raises(subprocess.TimeoutExpired):
        child.wait(.2)
    assert scene.extract('SocketFixture') == ('fact', 'SocketFixture') and scene._process is child


def test_close_in_fork_child_preserves_parents_private_socket(observer, monkeypatch):
    scene, _ = observer
    monkeypatch.setattr(host, 'IDLE_RELEASE_SECONDS', 30)
    assert scene.extract('SocketFixture') == ('fact', 'SocketFixture')
    child = scene._process
    pid = os.fork()
    if pid == 0:
        try:
            scene.close()
        finally:
            os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0
    assert scene._socket.is_socket() and scene.extract('SocketFixture') == ('fact', 'SocketFixture')
    assert scene._process is child


def test_open_fork_child_does_not_retain_parents_released_residency(observer):
    scene, _ = observer
    assert scene.extract('SocketFixture') == ('fact', 'SocketFixture')
    reader, writer = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(writer)
        # Stay alive past the parent's close without ever touching SceneHost.
        select.select([reader], [], [], 5)
        os._exit(0)
    os.close(reader)
    try:
        scene.close()
        with host._lease('residency', nonblocking=True):
            pass
    finally:
        os.close(writer)
        os.waitpid(pid, 0)


def test_execed_server_shares_only_residency_lock_until_exit(observer):
    scene, _ = observer
    assert scene.extract('SocketFixture') == ('fact', 'SocketFixture')
    process = scene._process
    held = {fd.resolve() for fd in Path(f'/proc/{process.pid}/fd').iterdir()}
    assert host.device_lock_path('scene-residency') in held
    assert held.isdisjoint({host.device_lock_path('scene-admission'), host.device_lock_path('gpu')})
    scene.close()
    assert process.poll() is not None


def test_request_releases_immediately_if_native_loader_arrives_during_inference(observer, monkeypatch):
    scene, _ = observer
    entered, resume = threading.Event(), threading.Event()
    request = host._request

    def hold_post(path, endpoint, data=None, *, timeout):
        if data is not None:
            entered.set()
            assert resume.wait(5)
        return request(path, endpoint, data, timeout=timeout)

    def native_load():
        with host.model_load_slot():
            return True

    monkeypatch.setattr(host, 'IDLE_RELEASE_SECONDS', 30)
    monkeypatch.setattr(host, '_request', hold_post)
    with ThreadPoolExecutor(max_workers=2) as threads:
        active = threads.submit(scene.extract, 'SocketFixture')
        try:
            assert entered.wait(5)
            child = scene._process
            waiter = threads.submit(native_load)
            until(host._waiting_for_device)
        finally:
            resume.set()
        assert active.result(5) == ('fact', 'SocketFixture')
        assert waiter.result(2) and child.poll() is not None


def test_next_owner_reclaims_only_crashed_servers_socket(observer, tmp_path):
    scene, _ = observer
    ready = tmp_path/'ready.json'
    code = '''
from pathlib import Path
import json,os,sys,time
from scripts import m9_scene_setup
from alice.runtime import m9_scene_host as host
folder=Path(sys.argv[1])
m9_scene_setup.verified_assets = lambda: m9_scene_setup.SceneAssets(folder/'unused', folder/'llama-server', (folder,))
host.device_lock_path = lambda kind: Path(os.environ['TMPDIR']) / kind
host.IDLE_RELEASE_SECONDS = 30
scene=host.SceneHost()
scene.extract('SocketFixture')
(folder/'ready.json').write_text(json.dumps(str(scene._socket)))
time.sleep(30)
'''
    owner = subprocess.Popen([sys.executable, '-c', code, tmp_path], cwd=host.ROOT,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    try:
        until(ready.exists, limit=12)
        old = Path(json.loads(ready.read_text()))
        parent = old.parent.parent
        unrelated = parent/'run-external'
        unrelated.mkdir(mode=0o700)
        other_file = unrelated/'keep'
        other_file.write_text('unrelated')
        owner.kill()
        owner.wait(5)
        assert scene.extract('SocketFixture') == ('fact', 'SocketFixture')
        assert not old.parent.exists() and scene._socket.is_socket() and scene._socket != old
        assert other_file.read_text() == 'unrelated'
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(5)
