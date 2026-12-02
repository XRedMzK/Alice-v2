"""Run repository pytest with a real external free-disk reserve and isolated writes."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / '.scratch/m696-fs-tools'
EXPERIMENTS = ROOT / 'experiments/m6_9_6'
EXTERNAL = Path(os.environ.get('ALICE_M696_EXTERNAL', tempfile.gettempdir()))
SIZE = 160 * 1024**3
MINIMUM = 100 * 1024**3
DISK_FIXTURE_MODULES = (
    'm51_corpus', 'm54_resources', 'm54_supervisor', 'm55_resources', 'm55_supervisor',
    'm56_resources', 'm56_supervisor', 'm57_interrupted_resources', 'm57_resources',
    'm57_supervisor', 'm651_engine_v1', 'm65_ddn_engine_v3',
)
DISK_FIXTURE_TESTS = tuple(f'tests/test_{name}.py' for name in DISK_FIXTURE_MODULES)
PARSER = LOCAL / 'm51-parser-deps'
TEST_UMASK = 0o022
FUSE_PREFIX = LOCAL / 'extracted-1.47.4'
FUSE_EXECUTABLE = FUSE_PREFIX / 'usr/bin/fuse2fs'
FUSE_ENV = {**os.environ, 'LD_LIBRARY_PATH': str(FUSE_PREFIX / 'usr/lib/x86_64-linux-gnu')}
POOL_EXECUTABLE = LOCAL / 'mergerfs-extracted/usr/bin/mergerfs'
POOL_OPTIONS = 'minfreespace=8G,category.create=ff'
SOURCES = (
    '.git', '.gitattributes', '.gitignore', '.venv', 'README.md', 'pyproject.toml', 'alice-v2-refactored.json',
    'requirements-engine.lock', 'requirements-environment.lock', 'requirements-native-environment.lock',
    'requirements-native.lock', 'alice', 'checkpoints', 'configs', 'data', 'docs', 'experiments',
    'human-dataset-collecion', 'licenses', 'models', 'research', 'scripts', 'tests', 'training',
)
PROBE = '''
import json, os, pathlib, shutil
root = pathlib.Path.cwd()
private = root / '.scratch' / 'mode-test'
private.write_text('mode and durability check\\n', encoding='utf-8')
private.write_text('truncate\\n', encoding='utf-8')
with private.open('a', encoding='utf-8') as stream:
    stream.write('append\\n')
    stream.flush()
    os.fsync(stream.fileno())
truncate_and_append = private.read_text(encoding='utf-8') == 'truncate\\nappend\\n'
with private.open('rb') as stream:
    os.fsync(stream.fileno())
private.chmod(0o640)
link = private.with_name('symlink-test')
link.symlink_to(private.name)
readonly_sources = [str(p) for p in (root / 'alice', root / 'data', root / 'models', root / 'experiments')
                    if os.statvfs(p).f_flag & os.ST_RDONLY]
print(json.dumps({'root': str(root), 'uid': os.getuid(), 'free_bytes': shutil.disk_usage(root).free,
                  'mode': oct(private.stat().st_mode & 0o777), 'symlink': link.is_symlink(),
                  'readonly_sources': readonly_sources, 'truncate_and_append': truncate_and_append}))
'''


def checked_command(command, *, log=None, capture=False, timeout=60):
    if capture:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        if proc.returncode:
            raise RuntimeError(f'{Path(command[0]).name}: {proc.stderr.strip()}')
        return proc.stdout.strip()
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=log, timeout=timeout)


def wait_mount(daemon, directory):
    for _ in range(300):
        if directory.is_mount():
            return
        if daemon.poll() is not None:
            raise RuntimeError(f'FUSE daemon exited before {directory} was mounted ({daemon.returncode})')
        time.sleep(0.1)
    raise RuntimeError(f'FUSE did not expose {directory}')


def unmount(daemon, directory):
    if directory.is_mount():
        checked_command(['fusermount3', '-u', str(directory)], capture=True)
    if daemon.poll() is None:
        try:
            daemon.wait(timeout=10)
        except subprocess.TimeoutExpired:
            daemon.terminate()
            daemon.wait(timeout=5)


def namespace(stage, temporary):
    command = ['bwrap', '--ro-bind', '/', '/', '--unshare-user', '--unshare-pid', '--unshare-ipc',
               '--unshare-net', '--die-with-parent', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
               '--bind', str(stage), str(ROOT), '--chdir', str(ROOT)]
    for name in SOURCES:
        path = str(ROOT / name)
        command.extend(('--ro-bind', path, path))
    if PARSER.is_dir():
        command.extend(('--ro-bind', str(PARSER), '/tmp/alice-m51-python-deps'))
    if temporary is not None:
        command.extend(('--bind', str(temporary), str(ROOT / '.fast-pytest')))
    scratch = ROOT / ('.scratch' if temporary is None else '.fast-pytest')
    env = {'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': 'data/m6_2/runtime-site:data/m6_1/runtime-site:.',
           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
           'XDG_CACHE_HOME': str(scratch / 'cache'), 'TMPDIR': str(scratch / 'tmp'),
           'TOKENIZERS_PARALLELISM': 'false', 'PATH': f'{ROOT}/.venv/bin:/usr/bin:/bin'}
    for key, value in env.items():
        command.extend(('--setenv', key, value))
    return [*command, '--', str(ROOT / '.venv/bin/python'), '-B']


def run_suite(output, stage, temporary, name, selector, timeout):
    scratch = ROOT / ('.scratch' if temporary is None else '.fast-pytest')
    host_scratch = stage / '.scratch' if temporary is None else temporary
    command = namespace(stage, temporary)
    baseline = {'selectors': selector, 'temporary_free_bytes': shutil.disk_usage(host_scratch).free}
    begin = time.monotonic()
    with (output / f'{name}.log').open('x') as log:
        proc = subprocess.run([*command, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                               '--basetemp', str(scratch / 'pytest'), '--junitxml', str(scratch / 'result.xml'),
                               *selector], stdin=subprocess.DEVNULL, stdout=log, stderr=log, timeout=timeout,
                              umask=TEST_UMASK)
    baseline.update(seconds=time.monotonic() - begin, exit_code=proc.returncode)
    junit = host_scratch / 'result.xml'
    if junit.is_file():
        exported = output / f'{name}.xml'
        shutil.copyfile(junit, exported)
        tests = ElementTree.parse(exported).getroot().findall('testsuite')
        baseline['junit_counts'] = {name: sum(int(suite.get(name, 0)) for suite in tests)
                                    for name in ('tests', 'failures', 'errors', 'skipped')}
    return baseline


def run(output, mode, timeout, disk_modules, storage):
    output = output.absolute()
    if not output.is_relative_to(EXPERIMENTS) or output.resolve() != output or output.exists() or output == EXPERIMENTS:
        raise ValueError('Use a new local M6.9.6 result directory')
    if not EXTERNAL.is_mount():
        raise ValueError('Expected the separately mounted local disk')
    output.mkdir()
    result = {'kind': 'alice.m696.full-regression-isolated.v3', 'status': 'BLOCKED',
              'required_free_bytes': MINIMUM, 'original_workspace': str(ROOT),
              'original_free_bytes': shutil.disk_usage(ROOT).free,
              'external_free_bytes': shutil.disk_usage(EXTERNAL).free, 'image_size_bytes': SIZE,
              'docker_or_system_install': False, 'source_mounts_readonly': list(SOURCES),
              'm51_hash_pinned_parser': PARSER.is_dir(), 'pytest_umask': oct(TEST_UMASK), 'suites': {},
              'mode': mode, 'pytest_timeout_seconds': timeout, 'storage': storage}
    image_dir = mount = daemon = local_temp = pool = pool_daemon = None
    try:
        if result['external_free_bytes'] <= SIZE + MINIMUM:
            raise ValueError('External filesystem cannot back the entire image with a separate safety reserve')
        image_dir = Path(tempfile.mkdtemp(prefix='.alice-m696-pytest-', dir=EXTERNAL))
        image = image_dir / 'ephemeral.ext4'
        image.touch(exist_ok=False)
        os.truncate(image, SIZE)
        mount = Path(tempfile.mkdtemp(prefix='m696-pytest-mount-', dir=LOCAL))
        with (output / 'filesystem.log').open('x') as log:
            options = f'root_owner={os.getuid()}:{os.getgid()},nodiscard,lazy_itable_init=1,lazy_journal_init=1'
            checked_command(['mkfs.ext4', '-q', '-F', '-m', '0', '-T', 'largefile', '-J', 'size=4',
                             '-E', options, str(image)], log=log, timeout=120)
            version = subprocess.check_output([str(FUSE_EXECUTABLE), '-V'], env=FUSE_ENV,
                                              text=True, stderr=subprocess.STDOUT, timeout=20)
            result['fuse2fs_version'] = version.strip().splitlines()
            daemon = subprocess.Popen([str(FUSE_EXECUTABLE), '-f', '-o', 'rw', str(image), str(mount)],
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=FUSE_ENV)
            wait_mount(daemon, mount)
        result['image_mount'] = checked_command(['findmnt', '-T', str(mount), '-no', 'FSTYPE,OPTIONS'], capture=True)
        local_temp = Path(tempfile.mkdtemp(prefix='m696-pytest-temp-', dir=LOCAL))
        backing = mount
        if storage == 'pool':
            fast_branch, helpers, pool = (local_temp / name for name in ('nvme-branch', 'helpers', 'pool'))
            slow_branch = mount / 'external-branch'
            for path in (fast_branch, slow_branch, helpers, pool):
                path.mkdir()
            (helpers / 'mergerfs-fusermount').symlink_to('/usr/bin/fusermount3')
            env = {**os.environ, 'PATH': f'{helpers}:' + os.environ.get('PATH', '/usr/bin:/bin')}
            with (output / 'pool.log').open('x') as log:
                pool_daemon = subprocess.Popen([str(POOL_EXECUTABLE), '-f', '-o', POOL_OPTIONS,
                                                f'{fast_branch}:{slow_branch}', str(pool)],
                                               stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env)
                wait_mount(pool_daemon, pool)
            backing = pool
            result['pool'] = {'options': POOL_OPTIONS, 'fast_branch_free_bytes': shutil.disk_usage(fast_branch).free,
                              'external_branch_free_bytes': shutil.disk_usage(slow_branch).free,
                              'aggregate_free_bytes': shutil.disk_usage(pool).free}
        stage = backing / 'workspace'
        for name in ('.scratch/cache', '.scratch/tmp', '.fast-pytest'):
            (stage / name).mkdir(parents=True)
        for name in SOURCES:
            target = stage / name
            if (ROOT / name).is_dir():
                target.mkdir()
            else:
                target.touch(exist_ok=False)
        for name in ('cache', 'tmp'):
            (local_temp / name).mkdir()
        cmd = namespace(stage, local_temp)
        probe = json.loads(checked_command([*cmd, '-c', PROBE], capture=True))
        result['verified_namespace'] = probe
        if (probe['free_bytes'] < MINIMUM or probe['mode'] != '0o640' or not probe['symlink']
                or not probe['truncate_and_append'] or len(probe['readonly_sources']) != 4
                or probe['root'] != str(ROOT)):
            raise RuntimeError('Isolated workspace disk, permissions or read-only mount probe failed')
        if pool is not None:
            fast_write = (fast_branch / 'workspace/.scratch/mode-test').is_file()
            result['pool']['probe_created_on_fast_branch'] = fast_write
            if not fast_write:
                raise RuntimeError('Storage pool no longer routes normal fixture writes to the fast branch')
        print(f"Workspace ready, actual statvfs free {probe['free_bytes']} bytes", flush=True)
        # The legacy downloader and supervisor fixtures evaluate the floor on their pytest paths.
        if mode in ('full', 'disk'):
            disk_tests = [f'tests/test_{name}.py' for name in disk_modules]
            result['suites']['disk'] = run_suite(output, stage, None, 'disk', disk_tests, timeout)
        if mode in ('full', 'repository'):
            result['suites']['repository'] = run_suite(output, stage, local_temp, 'repository',
                                                       [f'--ignore={name}' for name in DISK_FIXTURE_TESTS], timeout)
        result['pytest_exit_code'] = max(row['exit_code'] for row in result['suites'].values())
        result['status'] = 'PASS' if result['pytest_exit_code'] == 0 else 'FAIL'
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
        result['error'] = f'{type(err).__name__}: {err}'
        raise
    finally:
        try:
            if pool_daemon is not None:
                unmount(pool_daemon, pool)
            if daemon is not None:
                unmount(daemon, mount)
            result['unmounted'] = True
            if image_dir is not None:
                shutil.rmtree(image_dir)
            if mount is not None:
                mount.rmdir()
            if local_temp is not None:
                shutil.rmtree(local_temp)
        except (OSError, RuntimeError, subprocess.SubprocessError) as err:
            result['scratch_cleanup_error'] = str(err)
        with (output / 'result.json').open('x', encoding='utf-8') as data:
            json.dump(result, data, ensure_ascii=False, indent=2)
            data.write('\n')
    return result.get('pytest_exit_code', 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', choices=('full', 'disk', 'repository'), default='full')
    parser.add_argument('--timeout', type=int, default=3600)
    parser.add_argument('--disk-module', choices=DISK_FIXTURE_MODULES, action='append')
    parser.add_argument('--storage', choices=('ext4', 'pool'), default='pool')
    args = parser.parse_args()
    if args.timeout < 1 or (args.disk_module is not None and args.mode != 'disk'):
        parser.error('A positive timeout is required and explicit disk modules require disk mode')
    raise SystemExit(run(args.output, args.mode, args.timeout, args.disk_module or DISK_FIXTURE_MODULES,
                         args.storage))
