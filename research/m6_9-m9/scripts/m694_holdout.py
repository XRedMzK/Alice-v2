"""Run the locked M6.9.4 evaluator with its missing JSON import supplied."""

import argparse
import json
from pathlib import Path

from scripts import m694_evaluate as evaluator
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m694_protocol import fresh_directory, load_freeze


def main(args):
    _, frozen = load_freeze(args.freeze)
    prior = read(checked_ref(ref(args.prior)))
    if (prior['lock'] != ref(args.lock) or prior['freeze'] != ref(args.freeze)
            or prior['status'] != 'FAIL' or prior['error'] != "NameError: name 'json' is not defined"):
        raise ValueError('Recovery must retain the original frozen schedule and exact endpoint lock')
    write_new(fresh_directory(args.recovery), {
        'kind': 'alice.m694.holdout-recovery.v1', 'prior': ref(args.prior),
        'freeze': ref(args.freeze), 'lock': ref(args.lock),
        'unmodified_evaluator': frozen['code']['scripts/m694_evaluate.py'], 'launcher': ref(Path(__file__)),
        'change': 'Bind the standard library json module before the unchanged holdout evaluator runs.',
    })
    evaluator.json = json
    evaluator.holdout(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'lock', 'prior', 'recovery', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    main(parser.parse_args())
