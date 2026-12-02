from alice.native.tokenizer import NativeTokenizer
from scripts.m697_select import conditional_probe
from training.m691_protocol import checked_ref, read
from training.m694_data import TrainingStream
from training.m694_training import packets, replay_rows
from training.m695_training import batch_sha, grounding_batch
from training.m697_protocol import ROOT, load_config, power_design
from training.m697_training import join_replay, replay_schedule


def test_original_historical_replay_is_byte_identical_to_m694():
    config, _ = load_config()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    historical = read(ROOT / config['training']['historical_recipe'])['training']
    for seed in config['training']['seeds']:
        natural = replay_schedule(config, tokenizer, seed, 'historical_replay')
        original = TrainingStream(tokenizer, seed=seed)
        old_natural = replay_rows(historical, seed, config['tokenizer'])
        for step in range(2):
            pair = original.packet(step)
            _, layouts = packets(tokenizer, pair, old_natural[step])
            replay = next(natural)[1]
            assert batch_sha(join_replay(grounding_batch(tokenizer, pair[1]), replay)) == layouts[1]['batch_sha256']


def test_power_uses_512_paired_four_record_groups():
    design = power_design(load_config()[0])
    assert design['n_paired_four_record'] == 512
    rates = [row['ni_power_at_equality'] for row in design['scenarios']]
    assert rates == sorted(rates, reverse=True)
    assert rates[1] > 0.8 > rates[2]


def test_conditional_probe_requires_one_unresolved_hard_factor():
    from scripts.m697_evaluate import critical_metric

    def panel(key, value):
        return {'grounding': {'rates': {critical_metric('similar_key_four'): {'accuracy': key},
                                        critical_metric('ru_novel_simple'): {'accuracy': value}}}}

    config, _ = load_config()
    seeds = config['training']['seeds']
    panels = {f'{arm}-{seed}': panel(key, value) for seed in seeds
              for arm, key, value in [('C', .70, .60), ('D', .83, .63)]}
    probe = conditional_probe(config, 'D', panels, seeds)
    assert probe['status'] == 'TRIGGERED' and probe['focus'] == 'hard_value'
    panels.update({f'D-{seed}': panel(.83, .70) for seed in seeds})
    assert conditional_probe(config, 'D', panels, seeds)['status'] == 'NOT_TRIGGERED'
