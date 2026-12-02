"""Cold inbox recovery, retransmission and resource backoff on the ordinary Executive path."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import sqlite3
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace

import pytest

from alice.memory.neural import MemoryCapacityError, MemoryCompatibilityError
from alice.runtime.m9_acquisition import classify_utterance
from alice.runtime.m9_executive import DeferredTurn, Executive, Policy
from alice.runtime.m9_neural import NeuralBackend
from test_m9_executive import until
from test_m9_neural import TinyRuntime


NOTICE = 'Ты любишь торты'
SECOND = 'Ты любишь пироги'
QUESTION = 'Обычный следующий вопрос?'
IDLE = Policy(idle_seconds=.04, sleep_seconds=.04, retry_seconds=.05, context_turns=2)


def backend_for(root, *, capacity=32):
    backend = NeuralBackend(root/'weights', runtime=TinyRuntime(), fast_capacity=capacity)
    backend._assessor = SimpleNamespace(classify=classify_utterance)
    return backend


@pytest.mark.parametrize('stage', ['observation', 'generate'])
def test_cold_pending_reply_does_not_block_independent_signed_publication(tmp_path, stage):
    def unavailable(*_args, **_kwargs):
        raise OSError('per-turn component unavailable')

    before = backend_for(tmp_path)
    with Executive(tmp_path, before, Policy(idle_seconds=60)) as executive:
        original = executive.chat(NOTICE, 'original')
        setattr(before, stage, unavailable)
        with pytest.raises(OSError):
            executive.chat(QUESTION, 'waiting')
        assert executive.status()['pending'] == executive.status()['inbox'] == 1

    cold = backend_for(tmp_path)
    normal = getattr(cold, stage)
    setattr(cold, stage, unavailable)
    with Executive(tmp_path, cold, IDLE) as executive:
        until(lambda: bool(executive.status()['version']))
        state = executive.status()
        assert state['pending'] == 0 and state['seen'] == state['inbox'] == 1
        assert [r['id'] for r in executive.journal.pending()] == ['waiting']
        assert any(r.get('stage') == 'inbox' and r['detail'] == 'per-turn component unavailable'
                   for r in state['background'])
        assert executive.chat(NOTICE, 'original') == original
        setattr(cold, stage, normal)
        until(lambda: executive.status()['inbox'] == 0)
        received = executive.chat(QUESTION, 'waiting')
        assert not received['acquired'] and executive.chat(QUESTION, 'waiting') == received
        assert executive.status()['seen'] == 1


def test_deferred_retransmissions_allow_sleep_and_restore_the_original_signed_ticket(tmp_path):
    backend = backend_for(tmp_path, capacity=1)
    proposals = []
    def classify(text):
        proposals.append(text)
        return classify_utterance(text)
    backend._assessor = SimpleNamespace(classify=classify)
    with Executive(tmp_path, backend, IDLE) as executive:
        assert executive.chat(NOTICE, 'first')['acquired']
        with pytest.raises(DeferredTurn):
            executive.chat(SECOND, 'second')
        saved, = executive.journal.pending()
        assert saved['write_intent'] is not None
        with pytest.raises(MemoryCompatibilityError, match='different user text'):
            executive.chat('Ты любишь кексы', 'second')

        # A reliable sender retries faster than every inactivity window. A real
        # new user message still preempts SLEEP through the ordinary waiting path.
        deadline = time.monotonic()+4
        attempts = 0
        while time.monotonic() < deadline:
            try:
                reply = executive.chat(SECOND, 'second')
                break
            except DeferredTurn:
                attempts += 1
                time.sleep(.005)
        else:
            pytest.fail('Repeated delivery prevented the publication needed to free W_fast')
        assert attempts and reply['acquired'] and executive.chat(SECOND, 'second') == reply
        until(lambda: executive.status()['pending'] == 0)
        state = executive.status()
        assert state['seen'] == 2 and state['inbox'] == 0 and proposals == [NOTICE, SECOND]
        assert any(t['to'] == 'SLEEP' for t in state['transitions'])


@pytest.mark.parametrize(('field', 'changed', 'error'), [
    ('body', 'Changed source', 'source differs'),
    ('write_intent', 'incomplete{', 'Invalid serialized pending acquisition'),
])
def test_cold_inbox_integrity_failure_keeps_signed_bank_unpublished(tmp_path, field, changed, error):
    backend = backend_for(tmp_path)
    with Executive(tmp_path, backend, Policy(idle_seconds=60)) as executive:
        assert executive.chat(NOTICE, 'signed')['acquired']
        executive.journal.enqueue('bad', QUESTION, 32, 32)
        with sqlite3.connect(executive.journal.live) as db:
            db.execute(f'UPDATE turns SET {field}=? WHERE id=?', (changed, 'bad'))
    with Executive(tmp_path, backend_for(tmp_path), IDLE) as cold:
        until(lambda: bool(cold.status()['background']))
        report = cold.status()
        assert error in report['background'][-1]['detail']
        assert report['version'] is None and report['inbox'] == report['seen'] == report['pending'] == 1


def test_slow_failed_inbox_respects_backoff_from_end_of_attempt(tmp_path):
    backend = backend_for(tmp_path)
    with Executive(tmp_path, backend, Policy(idle_seconds=60)) as original:
        original.journal.enqueue('waiting', QUESTION, 32, 32)
    starts, ends = [], []
    twice = Event()
    def slow_failure(_):
        starts.append(time.monotonic())
        time.sleep(.07)
        ends.append(time.monotonic())
        if len(ends) == 2:
            twice.set()
        raise OSError('source evaluator unavailable')
    cold = backend_for(tmp_path)
    cold.observation = slow_failure
    with Executive(tmp_path, cold, IDLE):
        assert twice.wait(4)
    assert starts[1]-ends[0] >= IDLE.retry_seconds*.9


def test_archive_full_retry_allows_signed_publication_and_restores_original_admission(tmp_path):
    policy = Policy(idle_seconds=.04, sleep_seconds=.04, context_turns=1, queue_limit=1, retry_seconds=.06)
    with Executive(tmp_path, backend_for(tmp_path), policy) as executive:
        assert executive.chat(NOTICE, '1')['acquired']
        executive.journal.archive.mkdir()
        executive.chat(QUESTION, '2')
        attempts = 0

        def retried_while_full():
            nonlocal attempts
            with pytest.raises(MemoryCapacityError):
                executive.chat(QUESTION, '3' if attempts % 2 == 0 else '4')
            attempts += 1
            return executive.status()['version']

        until(retried_while_full)
        state = executive.status()
        assert attempts > 1 and state['inbox'] == state['pending'] == 0 and state['seen'] == 1
        assert state['archive_error'] and state['active_ids'] == ['1', '2'] and state['archived'] == 0
        executive.journal.archive.rmdir()
        received = executive.chat(QUESTION, '3')
        assert received['event_id'] == '3' and not received['acquired']
        assert executive.chat(QUESTION, '3') == received
        assert executive.status()['archive_error'] is None and executive.status()['archived'] == 2


def test_returning_a_stored_reply_repeatedly_leaves_maintenance_eligible(tmp_path):
    with Executive(tmp_path, backend_for(tmp_path), IDLE) as executive:
        received = executive.chat(NOTICE, 'notice')

        def replay():
            assert executive.chat(NOTICE, 'notice') == received
            return executive.status()['version']

        until(replay)
        state = executive.status()
        assert state['inbox'] == state['pending'] == 0 and state['seen'] == 1


def test_queue_limit_and_shutdown_include_passive_reply_retries(tmp_path, monkeypatch):
    policy = Policy(idle_seconds=60, queue_limit=1)
    with Executive(tmp_path, backend_for(tmp_path), policy) as executive:
        received = executive.chat(NOTICE, 'notice')
        result = executive.journal.result
        entered, release = Event(), Event()

        def slow_receipt(event_id):
            entered.set()
            assert release.wait(4)
            return result(event_id)

        monkeypatch.setattr(executive.journal, 'result', slow_receipt)
        with ThreadPoolExecutor(max_workers=2) as pool:
            replay = pool.submit(executive.chat, NOTICE, 'notice')
            try:
                assert entered.wait(4) and executive.waiting == 0
                with pytest.raises(MemoryCapacityError):
                    executive.chat(NOTICE, 'notice')
                closing = pool.submit(executive.close)
                until(lambda: executive.closed)
                assert not closing.done()
            finally:
                release.set()
            assert replay.result(timeout=4) == received
            closing.result(timeout=4)


def test_two_jsonl_owners_with_the_same_delivery_id_and_lost_reply_on_restart(tmp_path):
    # Substitute the CPU model weights. Keep the actual CLI, Executive, signed
    # MemoryStore and durable owner journals intact through a hard process kill.
    bootstrap = '''
from types import SimpleNamespace
from alice.runtime import m9_neural
from alice.runtime.m9_acquisition import classify_utterance
from scripts import m9_chat
from test_m9_neural import TinyRuntime
real = m9_neural.NeuralBackend
def build(store, seed):
    backend = real(store, runtime=TinyRuntime(), fast_capacity=1)
    backend._assessor = SimpleNamespace(classify=classify_utterance)
    return backend
m9_neural.NeuralBackend = build
m9_chat.main()
'''
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               PYTHONPATH=os.pathsep.join(map(str, (repo, repo/'tests'))))

    def receive(proc):
        assert select.select([proc.stdout], [], [], 15)[0], 'CLI response timed out'
        line = proc.stdout.readline()
        assert line, f'CLI exited unexpectedly ({proc.poll()})'
        return json.loads(line)

    @contextmanager
    def owner(directory):
        with subprocess.Popen([sys.executable, '-c', bootstrap, '--jsonl', '--store', str(directory),
                               '--idle-seconds', '.35', '--sleep-seconds', '.1'], cwd=repo, env=env,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                assert receive(proc)['type'] == 'ready'
                yield proc
            finally:
                if proc.poll() is None:
                    proc.stdin.close()
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(5)

    def send(proc, message):
        proc.stdin.write(json.dumps(message)+'\n')
        proc.stdin.flush()

    def deliver(proc, message):
        send(proc,message)
        return receive(proc)

    a, b = tmp_path/'owner-a', tmp_path/'owner-b'
    lost = {'text': QUESTION, 'event_id': 'reply-lost'}
    with owner(a) as left, owner(b) as right:
        assert deliver(left, {'text':NOTICE, 'event_id':'first'})['acquired']
        left_request = {'text':SECOND, 'event_id':'same-id'}
        assert deliver(left, left_request)['error'] == 'DeferredTurn'
        right_reply = deliver(right, {'text':NOTICE, 'event_id':'same-id'})
        assert right_reply['acquired']
        assert deliver(right, {'status':True})['seen'] == 1
        deadline = time.monotonic()+8
        while time.monotonic() < deadline:
            message = deliver(left, left_request)
            if message['type'] == 'reply':
                break
            assert message['error'] == 'DeferredTurn'
            time.sleep(.01)
        else:
            pytest.fail('CLI retransmissions prevented automatic capacity recovery')
        assert message['acquired'] and deliver(left, left_request) == message
        assert deliver(left, {'status':True})['seen'] == 2

        # Lose the actual transport reply after the SQLite commit, before this
        # sender has consumed any of its bytes; a cold retransmission must replay it.
        send(left,lost)
        database, = a.rglob('active.sqlite3')
        with sqlite3.connect(database) as db:
            def stored():
                row = db.execute('SELECT reply FROM turns WHERE id=?', (lost['event_id'],)).fetchone()
                return row and row[0]
            until(stored)
            committed = json.loads(stored())
        left.kill()
        left.wait(5)
    with owner(a) as cold:
        assert deliver(cold,lost) == {'type':'reply', **committed}
        assert deliver(cold, {'status':True})['seen'] == 2
