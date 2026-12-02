import math

from scripts.m694_select import ready
from training.m694_training import learning_rate


def test_schedule_keeps_first_stage_lr_and_decays_after_both_boundaries():
    cfg = {'warmup_updates': 8, 'preflight_updates': 32, 'pilot_updates': 256, 'extended_updates': 1024,
           'lr_factors': {'at_pilot_end': 0.35, 'at_extended_end': 0.10}}
    peak = 3e-5
    assert learning_rate(1, peak, cfg) == peak / 8
    assert learning_rate(8, peak, cfg) == peak
    main = [learning_rate(i, peak, cfg) for i in range(8, 1025)]
    assert main == sorted(main, reverse=True)
    assert math.isclose(learning_rate(256, peak, cfg), .35 * peak)
    assert math.isclose(learning_rate(1024, peak, cfg), .1 * peak)
    assert math.isclose(learning_rate(32, peak, cfg, preflight=True), .35 * peak)


def test_extension_requires_a_free_generation_gain_over_both_controls():
    winning = {'B_correct_change_gain_over_source': 8, 'B_correct_change_gain_over_A': 4,
               'B_both_full_gain_over_source': 4, 'B_wrong_neighbor_increase_over_source': 4}
    assert ready(winning, source_gain=8)
    assert not ready({**winning, 'B_correct_change_gain_over_source': 7}, source_gain=8)
    assert not ready({**winning, 'B_correct_change_gain_over_A': 3}, source_gain=8)
    assert not ready({**winning, 'B_both_full_gain_over_source': 3}, source_gain=8)
    assert not ready({**winning, 'B_wrong_neighbor_increase_over_source': 5}, source_gain=8)
