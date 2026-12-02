"""Owner-process local, stateless literal observer on the single M9 GPU."""
from __future__ import annotations

import atexit
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
import ctypes
import errno
import fcntl
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata


ROOT = Path(__file__).resolve().parents[2]
FIELDS = ('preference', 'name', 'color', 'place', 'fact')
SCHEMA = {'type': 'object', 'properties': {'field': {'type': 'string', 'enum': ['none', *FIELDS]},
                                          'span': {'type': 'string'}},
          'required': ['field', 'span'], 'additionalProperties': False}
IDLE_RELEASE_SECONDS = 4
_lock_fds = set()
_fork_lock = threading.Lock()


def _after_fork():
    # A fork duplicates flock's open file description. An unrelated long-lived
    # child must not keep its parent's GPU reservation alive.
    for fd in _lock_fds:
        os.close(fd)
    _lock_fds.clear()
    _fork_lock.release()


os.register_at_fork(before=_fork_lock.acquire, after_in_parent=_fork_lock.release, after_in_child=_after_fork)


def bounded_turn(text):
    if not isinstance(text, str) or not text.strip() or len(text.encode('utf-8', 'surrogatepass')) > 2048:
        return False
    return (not any(unicodedata.category(char) in {'Cc', 'Cf', 'Cs', 'Zl', 'Zp'} for char in text)
            and not any(marker in text for marker in ('<|', '|>', '<think>', '</think>')))


def device_lock_path(kind):
    if kind not in ('gpu', 'scene-admission', 'scene-residency'):
        raise ValueError('Unknown M9 device lock')
    return Path('/tmp') / f'alice-m9-{os.getuid()}-{kind}.lock'


@contextmanager
def device_lock_fd(kind):
    path = device_lock_path(kind)
    pid = os.getpid()
    with _fork_lock:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        _lock_fds.add(fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError('Invalid local M9 device lock')
        yield fd
    finally:
        if os.getpid() == pid:
            with _fork_lock:
                _lock_fds.remove(fd)
                os.close(fd)


@contextmanager
def _lease(kind, *, nonblocking=False):
    with device_lock_fd(f'scene-{kind}') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield fd


@contextmanager
def model_load_slot():
    """A new native runtime can reserve its weights before an auxiliary model fits itself."""
    with _lease('admission'), _lease('residency'):
        yield


def _waiting_for_device():
    try:
        with _lease('admission', nonblocking=True):
            return False
    except BlockingIOError:
        return True


def _remove_socket_dir(directory):
    socket_file = directory / 'observer.sock'
    if any(entry != socket_file for entry in directory.iterdir()):
        return
    try:
        if stat.S_ISSOCK(socket_file.lstat().st_mode):
            socket_file.unlink()
    except FileNotFoundError:
        pass
    try:
        directory.rmdir()
    except OSError as exc:
        if exc.errno != errno.ENOTEMPTY:
            raise


@contextmanager
def _socket_directory():
    # Called under exclusive residency. An owner killed by SIGKILL cannot
    # clean its socket; its successor may remove it once the server is gone.
    base = device_lock_path('scene-residency').with_suffix('.sockets')
    base.mkdir(mode=0o700, exist_ok=True)
    info = base.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError('Invalid private observer socket directory')
    for old in base.glob('run-*'):
        info = old.lstat()
        if stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077:
            _remove_socket_dir(old)
    pid = os.getpid()
    directory = Path(tempfile.mkdtemp(dir=base, prefix='run-'))
    try:
        yield directory
    finally:
        if os.getpid() == pid:
            _remove_socket_dir(directory)


class _Connection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__('localhost', timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(os.fspath(self.path))


def _request(path, endpoint, data=None, *, timeout):
    connection = _Connection(path, timeout)
    try:
        body = json.dumps(data).encode() if data is not None else None
        connection.request('POST' if body is not None else 'GET', endpoint, body,
                           {'Content-Type': 'application/json'})
        reply = connection.getresponse()
        if reply.status != 200:
            raise RuntimeError(f'Local observer returned HTTP {reply.status}')
        result = reply.read(65537)
        if len(result) > 65536:
            raise RuntimeError('Local observer exceeded its response limit')
        return json.loads(result)
    except http.client.HTTPException as exc:
        raise RuntimeError('Invalid local observer HTTP response') from exc
    finally:
        connection.close()


def _terminate(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def _server_process(command, env, cwd, residency):
    # Linux ties PR_SET_PDEATHSIG to the specific OS thread that spawned the
    # process. A short-lived request thread must not evict the warm observer.
    pid = os.getpid()
    ready = Future()

    def launch():
        try:
            # If Alice is killed, the kernel keeps this flock until the
            # resident server itself exits, including the fork/exec window.
            process = subprocess.Popen(command, env=env, cwd=cwd, pass_fds=(residency,), stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except BaseException as exc:
            ready.set_exception(exc)
            return
        ready.set_result(process)
        process.wait()

    launcher = threading.Thread(target=launch, name='m9-scene-server', daemon=True)
    launcher.start()
    try:
        yield ready.result()
    finally:
        if os.getpid() == pid:
            try:
                if ready.exception() is None:
                    _terminate(ready.result())
            finally:
                launcher.join()


def _structured_payload(instruction, data, schema, *, think):
    return {'messages': [{'role': 'system', 'content': instruction},
                         {'role': 'user', 'content': json.dumps(data, ensure_ascii=False)}],
            'seed': 245, 'temperature': 0, 'cache_prompt': False, 'stream': False, 'max_tokens': 384 if think else 128,
            'chat_template_kwargs': {'enable_thinking': think},
            'response_format': {'type': 'json_schema', 'json_schema': {
                'name': 'answer', 'strict': True, 'schema': schema}}}


def _payload(instruction, text):
    return _structured_payload(instruction, {'реплика': text}, SCHEMA, think=True)


def _completed_content(result):
    choices = result.get('choices') if isinstance(result, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise RuntimeError('Local observer returned an invalid choice list')
    choice = choices[0]
    if choice.get('finish_reason') == 'length':
        return None
    if choice.get('finish_reason') != 'stop':
        raise RuntimeError('Local observer did not complete its decision')
    message = choice.get('message')
    if not isinstance(message, dict) or not isinstance(message.get('content'), str):
        raise RuntimeError('Local observer returned an invalid message')
    return message['content']


def _literal(result, source):
    content = _completed_content(result)
    if content is None:
        return None
    decision = json.loads(content)
    if not isinstance(decision, dict) or set(decision) != {'field', 'span'}:
        raise ValueError('Invalid literal-observer output')
    domain, span = decision['field'], decision['span']
    if domain == 'none':
        return None
    if domain not in FIELDS or not isinstance(span, str):
        raise ValueError('Unknown literal-observer field or span type')
    span = span.strip()
    return (domain, span) if span and span in source else None


class SceneHost:
    """Keep warm weights for consecutive turns. Each process owns a private 0700 socket directory."""

    def __init__(self):
        self._instruction = (ROOT / 'configs/m9/scene-v1/observer.txt').read_text()
        self._lock = threading.Lock()
        self._timer = None
        self._resources = None
        self._process = None
        self._socket = None
        self._owner_pid = os.getpid()
        self._closed = threading.Event()

    def _start(self):
        from scripts.m9_scene_setup import verified_assets
        from alice.runtime.m9_neural import _device_slot

        assets = verified_assets()
        with ExitStack() as resources:
            with _lease('admission'):
                residency = resources.enter_context(_lease('residency'))
            directory = resources.enter_context(_socket_directory())
            address = directory / 'observer.sock'
            command = [str(assets.server), '--model', str(assets.model), '--host', str(address),
                       '--no-webui', '--no-slots', '--parallel', '1', '--ctx-size', '4096',
                       '--fit', 'on', '--fit-target', '1792', '--threads', '6', '--threads-batch', '6',
                       '--reasoning', 'on', '--reasoning-budget', '224', '--cache-ram', '0', '--no-context-shift']
            env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_ARG_')}
            env.update(CUDA_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=os.pathsep.join(map(str, assets.library_dirs)))
            with _device_slot():
                helper = [sys.executable, str(Path(__file__).resolve()), str(self._owner_pid), *command]
                process = resources.enter_context(_server_process(helper, env, assets.server.parent, residency))
                deadline = time.monotonic() + 150
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(f'Pinned local observer stopped at startup ({process.returncode})')
                    try:
                        health = _request(address, '/health', timeout=1)
                        if not isinstance(health, dict):
                            raise ValueError('Invalid local observer health response')
                        if health.get('status') == 'ok':
                            break
                    except (OSError, RuntimeError):
                        pass
                    time.sleep(.2)
                else:
                    raise TimeoutError('Local observer did not start within 150 seconds')
            self._process, self._socket = process, address
            self._resources = resources.pop_all()
            atexit.register(self.close)

    def _stop(self):
        if self._resources is not None:
            try:
                self._resources.close()
            finally:
                self._resources = self._process = self._socket = None
                atexit.unregister(self.close)

    def _expire(self):
        with self._lock:
            if self._timer is threading.current_thread():
                self._stop()
                self._timer = None

    def extract(self, text):
        if not bounded_turn(text):
            return None
        result, = self._completions((_payload(self._instruction, text),),
                                    lambda index, reply: _literal(reply, text))
        return result

    def assess(self, text, domain, span, value):
        from alice.runtime.m9_source_witness import parse_reading, witness_payloads

        payloads = witness_payloads(text, domain, span, value)
        return self._completions(payloads, lambda index, reply: parse_reading(text, span, index, reply))

    def _completions(self, payloads, decode):
        if self._owner_pid != os.getpid():
            raise RuntimeError('Local observer belongs to another process')
        from alice.runtime.m9_neural import _device_slot

        with self._lock:
            if self._closed.is_set():
                raise RuntimeError('Local observer is closed')
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self._process is not None and (self._process.poll() is not None or _waiting_for_device()):
                self._stop()
            if self._process is None:
                self._start()
            try:
                results = []
                for index, payload in enumerate(payloads):
                    with _device_slot():
                        reply = _request(self._socket, '/v1/chat/completions', payload, timeout=240)
                    results.append(decode(index, reply))
                return tuple(results)
            except Exception:
                self._stop()
                raise
            finally:
                if self._process is not None:
                    if self._closed.is_set() or _waiting_for_device():
                        self._stop()
                    else:
                        self._timer = threading.Timer(IDLE_RELEASE_SECONDS, self._expire)
                        self._timer.daemon = True
                        self._timer.start()

    def close(self):
        if self._owner_pid != os.getpid():
            return
        self._closed.set()
        with self._lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None
            self._stop()


if __name__ == '__main__':
    # Install parent-death handling after exec of this single-threaded helper.
    # This also covers a host SIGKILL while native weights are resident.
    parent_pid = int(sys.argv[1])
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot bind local observer to its host')
    if os.getppid() != parent_pid:
        sys.exit(1)
    os.execv(sys.argv[2], sys.argv[2:])
