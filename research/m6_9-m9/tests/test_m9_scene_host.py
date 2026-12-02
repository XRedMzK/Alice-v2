"""Verify the observer transport, process lifetime, and cross-process GPU residency protocol."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from alice.runtime import m9_scene_host as host


def test_local_payload_contains_only_instruction_and_this_turn():
    payload = host._payload('contract', 'Утверждение «Свет».')
    assert payload['messages'][0] == {'role': 'system', 'content': 'contract'}
    assert json.loads(payload['messages'][1]['content']) == {'реплика': 'Утверждение «Свет».'}
    assert payload['max_tokens'] == 384 and not payload['cache_prompt'] and not payload['stream']
    assert payload['response_format']['json_schema']['schema']['properties']['field']['enum'] == ['none', *host.FIELDS]


@pytest.mark.parametrize(('response','stop','expected'), [
    ({'field': 'fact', 'span': 'Утро'}, 'stop', ('fact', 'Утро')),
    ({'field': 'name', 'span': 'Солнце'}, 'stop', None),
    ({'field': 'none', 'span': ''}, 'stop', None),
    ({'field': 'fact', 'span': 'Утро'}, 'length', None),
])
def test_observer_is_bounded_by_literal_source(response, stop, expected):
    result = {'choices': [{'finish_reason': stop, 'message': {'content': json.dumps(response)}}]}
    assert host._literal(result, 'Вижу на твоём жетоне «Утро».') == expected


def test_waiter_gets_residency_before_current_owner_can_start_again(monkeypatch,tmp_path):
    monkeypatch.setattr(host, 'device_lock_path', lambda kind: tmp_path/kind)
    native_loaded = threading.Event()
    with host._lease('residency'):
        def load():
            with host.model_load_slot():
                native_loaded.set()
        waiter = threading.Thread(target=load, daemon=True)
        waiter.start()
        deadline = time.monotonic() + 2
        while not host._waiting_for_device() and time.monotonic() < deadline:
            time.sleep(.01)
        assert host._waiting_for_device() and not native_loaded.is_set()
    assert native_loaded.wait(2)
    waiter.join(2)
    assert not host._waiting_for_device()


def test_device_lock_names_are_identical_across_process_tempdirs(tmp_path, monkeypatch):
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    for kind in ('gpu', 'scene-admission', 'scene-residency'):
        assert host.device_lock_path(kind) == Path('/tmp') / f'alice-m9-{os.getuid()}-{kind}.lock'
    with pytest.raises(ValueError):
        host.device_lock_path('../other')


def test_abrupt_host_exit_also_terminates_resident_child(tmp_path):
    marker = tmp_path/'ready'
    child_command = 'from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); time.sleep(30)'
    runner = ('import os,subprocess,sys,time; '
              'p=subprocess.Popen([sys.executable,sys.argv[1],str(os.getpid()),sys.executable,"-c",sys.argv[2],sys.argv[3]]); '
              'print(p.pid,flush=True); time.sleep(30)')
    parent = subprocess.Popen([sys.executable, '-c', runner, host.__file__, child_command, str(marker)],
                              stdout=subprocess.PIPE,text=True)
    child = None
    try:
        child = int(parent.stdout.readline())
        deadline = time.monotonic()+4
        while not marker.exists() and time.monotonic()<deadline:
            time.sleep(.02)
        assert marker.exists()
        parent.kill()
        parent.wait(3)
        status = Path(f'/proc/{child}/stat')
        deadline = time.monotonic()+3
        while status.exists() and time.monotonic()<deadline:
            try:
                if status.read_text().split(') ',1)[1].startswith('Z '):
                    break
            except FileNotFoundError:
                break
            time.sleep(.02)
        else:
            assert not status.exists()
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
        if child is not None:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
