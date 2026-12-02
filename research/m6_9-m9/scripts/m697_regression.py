"""Run and account for M6.9.7 project regressions under the qualified CPU isolation."""

import argparse
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree

from scripts import m696_full_pytest as isolation
from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import read


EXPERIMENTS = ROOT / 'experiments/m6_9_7'
REQUIRED_TESTS = ('test_m697_data.py', 'test_m697_diagnose.py', 'test_m697_evaluate.py', 'test_m697_training.py')
CUDA_NODE = 'tests/test_m69_kda_dispatch.py::test_chunk_boundary_causality_batch_isolation_and_gradient'


def collect_repository(output, stage, temporary):
    command = isolation.namespace(stage, temporary)
    collected = output / 'complete-collection.log'
    scratch = ROOT / '.fast-pytest'
    with collected.open('x', encoding='utf-8') as stream:
        run = subprocess.run([*command, '-m', 'pytest', '--collect-only', '-q', '-p', 'no:cacheprovider',
                              '--basetemp', str(scratch / 'collect-only')], stdout=stream, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, timeout=180, umask=isolation.TEST_UMASK, check=True)
    node_ids = collected_ids(collected)
    if len(set(node_ids)) != len(node_ids) or CUDA_NODE not in node_ids or len(node_ids) < 2878:
        raise ValueError('Complete collection must contain unique nodes including the archived CUDA regression')
    modules = {node.split('::', 1)[0] for node in node_ids}
    if any(f'tests/{module}' not in modules for module in REQUIRED_TESTS):
        raise ValueError('The complete project collection missed a new M6.9.7 test module')
    write_new(output / 'complete-collection.json', {'kind': 'alice.m697.complete-pytest-collection.v1',
        'exit_code': run.returncode, 'log': ref(collected), 'node_count': len(node_ids), 'node_ids': sorted(node_ids)})


def collected_ids(path):
    return [line for line in path.read_text(encoding='utf-8').splitlines()
            if line.startswith('tests/') and '.py::' in line]


def run_isolated(output, mode, timeout):
    # Redirect only the fresh output boundary. The qualified namespace, tests and disk guard stay intact.
    isolation.EXPERIMENTS = EXPERIMENTS
    original = isolation.run_suite
    if mode == 'repository':
        def with_complete_collection(output, stage, temporary, name, selector, timeout):
            collect_repository(output, stage, temporary)
            return original(output, stage, temporary, name, selector, timeout)

        isolation.run_suite = with_complete_collection
    return isolation.run(output, mode, timeout, isolation.DISK_FIXTURE_MODULES,
                         'pool' if mode == 'disk' else 'ext4')


def junit_key(node):
    from _pytest.junitxml import bin_xml_escape, mangle_test_address

    *module, name = mangle_test_address(node)
    return '.'.join(module), bin_xml_escape(name)


def junit_nodes(path):
    nodes = {}
    for row in ElementTree.parse(path).iter('testcase'):
        key = row.get('classname'), row.get('name')
        if key in nodes:
            raise ValueError(f'JUnit duplicate test identity in {path}: {key}')
        if row.find('failure') is not None:
            nodes[key] = 'failure'
        elif row.find('error') is not None:
            nodes[key] = 'error'
        elif (skip := row.find('skipped')) is not None:
            nodes[key] = f"skip:{skip.get('message')}"
        else:
            nodes[key] = 'pass'
    return nodes


def junit_result(directory, name, expected):
    path = directory / f'{name}.xml'
    nodes = junit_nodes(path)
    report = read(directory / 'result.json')
    scope = report['suites'][name]
    nbytes = report['verified_namespace']['free_bytes']
    clean = (nbytes >= isolation.MINIMUM and report['unmounted'] and 'scratch_cleanup_error' not in report
             and len(report['verified_namespace']['readonly_sources']) == 4
             and report['source_mounts_readonly'] == list(isolation.SOURCES)
             and (name != 'disk' or scope['temporary_free_bytes'] >= isolation.MINIMUM))
    evidence = {'receipt': ref(directory / 'result.json'), 'log': ref(directory / f'{name}.log'), 'xml': ref(path),
                'seconds': scope['seconds'], 'tests': scope['junit_counts'], 'unique_node_ids': len(nodes),
                'initial_pytest_exit_code': scope['exit_code'], 'initial_pytest_status': report['status'],
                'cpu_passed': sum(status == 'pass' for status in nodes.values()),
                'cpu_skipped': sum(status.startswith('skip:') for status in nodes.values()),
                'subtests': scope['junit_counts']['tests'] - len(nodes), 'namespace_root_free_bytes': nbytes,
                'temporary_free_bytes': scope['temporary_free_bytes'], 'storage': report['storage'],
                'namespace_verified': clean, 'unmounted': report.get('unmounted', False)}
    uncovered = sorted(expected - nodes.keys())
    unexpected = sorted(nodes.keys() - expected)
    return nodes, evidence, uncovered, unexpected


def finalized_nodes(collection, log, xml, previous):
    sources = {f'tests/{name}' for name in REQUIRED_TESTS}
    final_ids = collected_ids(collection)
    focus_ids = [node for node in final_ids if node.split('::', 1)[0] in sources]
    final_keys = set(map(junit_key, final_ids))
    focus_keys = set(map(junit_key, focus_ids))
    old_focus_modules = {f'tests.{Path(source).stem}' for source in sources}
    old_general = {key: status for key, status in previous.items()
                   if not any(key[0] == name or key[0].startswith(name + '.') for name in old_focus_modules)}
    focused = junit_nodes(xml)
    exact = (len(final_keys) == len(final_ids) and focused.keys() == focus_keys
             and old_general.keys() == final_keys - focus_keys
             and all(status == 'pass' for status in focused.values()))
    if not exact:
        raise ValueError('Final test collection and focused slices do not cover the same exact IDs')
    evidence = {'collection': ref(collection), 'log': ref(log), 'xml': ref(xml),
                'unique_nodes': len(final_ids), 'focused_nodes': len(focused),
                'added_since_full_collection': sorted(key for key in focus_keys if key not in previous),
                'removed_since_full_collection': sorted(key for key in previous if key not in final_keys),
                'replaces_pre_freeze_m697_results': True}
    return {**old_general, **focused}, evidence


def summarize(output, disk_dir, repository_dir, cuda_log, *, final=None):
    collection = repository_dir / 'complete-collection.json'
    node_ids = read(collection)['node_ids']
    disk_paths = set(isolation.DISK_FIXTURE_TESTS)
    disk_ids = [node for node in node_ids if node.split('::', 1)[0] in disk_paths]
    known, disk_known = set(map(junit_key, node_ids)), set(map(junit_key, disk_ids))
    if len(known) != len(node_ids) or len(disk_known) != len(disk_ids):
        raise ValueError('Some distinct pytest nodes have the same transformed JUnit key')
    disk_nodes, disk, disk_missing, disk_extra = junit_result(disk_dir, 'disk', disk_known)
    repo_nodes, repo, repo_missing, repo_extra = junit_result(repository_dir, 'repository', known - disk_known)
    overlap = sorted(disk_nodes.keys() & repo_nodes.keys())
    logs = cuda_log.read_text(encoding='utf-8')
    cuda_pass = re.search(r'\b1 passed(?:, [0-9]+ warnings?)? in ([0-9.]+)s', logs)
    wall = re.search(r'^real ([0-9.]+)$', logs, re.M)
    expected_gpu_skip = {junit_key(CUDA_NODE): 'skip:CUDA KDA numerical regression'}
    all_nodes = {**disk_nodes, **repo_nodes}
    evidence = None
    original_errors = {node: status for node, status in all_nodes.items() if status in ('failure', 'error')}
    if final:
        all_nodes, evidence = finalized_nodes(*final, all_nodes)
    skips = {node: status for node, status in all_nodes.items() if status.startswith('skip:')}
    error_nodes = {node: status for node, status in all_nodes.items() if status in ('failure', 'error')}
    coverage_matches = not (disk_missing or disk_extra or repo_missing or repo_extra or overlap)
    superseded_errors = sorted(node for node in original_errors if all_nodes.get(node) == 'pass')
    repository_exit_allowed = (repo['initial_pytest_exit_code'] == 0
                              or (repo['initial_pytest_exit_code'] == 1 and original_errors and not error_nodes
                                  and len(original_errors) == len(superseded_errors)))
    success = (coverage_matches and disk['namespace_verified'] and repo['namespace_verified'] and not error_nodes
               and disk['initial_pytest_exit_code'] == 0 and repository_exit_allowed
               and skips == expected_gpu_skip and cuda_pass is not None and 'CUDA available: True' in logs)
    result = {'kind': 'alice.m697.pytest-verification.v1', 'status': 'PASS' if success else 'FAIL',
              'original_workspace': str(ROOT), 'legacy_disk_threshold_bytes': isolation.MINIMUM,
              'legacy_disk_checks_bypassed': False, 'user_sources_readonly_in_test_namespace': True,
              'coverage': {'unique_nodes': len(all_nodes), 'matches_complete_collection': coverage_matches,
                           'suite_intersection': len(overlap), 'legacy_disk_fixture_module_count': len(disk_paths),
                           'cpu_passed': sum(status == 'pass' for status in all_nodes.values()), 'cpu_skipped': len(skips),
                           'subtests_passed': disk['subtests'] + repo['subtests'], 'cpu_failure_or_error': len(error_nodes),
                           'pre_freeze_failed_nodes_superseded_by_fresh_pass': superseded_errors,
                           'separate_cuda_regression_passed': int(cuda_pass is not None),
                           'unmet_nodes_by_selector': {'disk_missing': disk_missing, 'disk_extra': disk_extra,
                             'repository_missing': repo_missing, 'repository_extra': repo_extra, 'overlap': overlap},
                           'unexpected_skips': [list(node) for node in skips if node not in expected_gpu_skip]},
              'complete_collection': ref(collection), 'original_full_slices_node_count': len(node_ids),
              'final_focused_and_collection': evidence, 'disk': disk, 'repository': repo,
              'cuda_regression': {'node_id': CUDA_NODE, 'log': ref(cuda_log),
                                  'pytest_seconds': float(cuda_pass.group(1)) if cuda_pass else None,
                                  'command_wall_seconds': float(wall.group(1)) if wall else None,
                                  'cpu_skipped_node_matched': skips == expected_gpu_skip},
              'runners': [ref(Path(__file__)), ref(Path(isolation.__file__))]}
    write_new(output, result)
    return 0 if success else 1


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    isolated = commands.add_parser('isolated')
    isolated.add_argument('--mode', required=True, choices=('disk', 'repository'))
    isolated.add_argument('--output', type=Path, required=True)
    isolated.add_argument('--timeout', type=int, default=1500)
    report = commands.add_parser('summarize')
    for parameter in ('output', 'disk', 'repository', 'cuda'):
        report.add_argument(f'--{parameter}', type=Path, required=True)
    for parameter in ('final-collection', 'focused-log', 'focused-xml'):
        report.add_argument(f'--{parameter}', type=Path)
    args = cli.parse_args()
    if args.command == 'isolated':
        raise SystemExit(run_isolated(args.output, args.mode, args.timeout))
    final = args.final_collection, args.focused_log, args.focused_xml
    if any(final) and not all(final):
        cli.error('Final collection and both focused artifacts are required together')
    raise SystemExit(summarize(args.output, args.disk, args.repository, args.cuda, final=final if all(final) else None))
