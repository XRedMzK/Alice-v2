from collections import Counter

from training.m71_data import (
    T0_HISTORY_SLOT,
    T0_TIMELINE_SLOT,
    assessment,
    calibration_banks,
    load_protocol,
    records,
    score,
    sequences,
    separation_receipt,
    training_cases,
)


def test_frozen_panels_have_independent_values_and_held_out_wordings():
    protocol = load_protocol()
    receipt = separation_receipt(protocol)
    assert receipt["seeds"] == [7101, 7102, 7103]
    assert receipt["new_answer_values"] == 21
    assert receipt["calibration_banks"] == {
        "train": 48,
        "development": 8,
        "recombined": 8,
        "heldout": 8,
    }
    for seed in protocol["bridge_seeds"]:
        assert {seq.value_split for seq in sequences(protocol, seed=seed)} == {"known", "new"}
    development = sequences(protocol, "development")[0]
    development_wordings = {c.query.text for c in assessment(development, 3) if c.wording == "new"}
    final_wordings = {c.query.text for seq in sequences(protocol) for c in assessment(seq, 3) if c.wording == "new"}
    assert not development_wordings & final_wordings

    train = calibration_banks("train")
    assert {record.kind for bank in train for record in bank.records} == {"preference", "name", "color", "place", "fact"}
    observed_wordings = {case.query.text for bank in train for case in bank.cases}
    assert {
        c.query.text for seq in sequences(protocol) for c in assessment(seq, 3) if c.wording == "known"
    } <= observed_wordings


def test_t1_owner_updates_only_supervise_single_confirmed_values():
    protocol = load_protocol()
    sequence = sequences(protocol)[0]
    assert [record.event_text for record in sequence.preferences] == [
        "Ты любишь пироги",
        "Теперь ты любишь мороженое",
        "Теперь ты любишь шоколад",
    ]
    assert all(len(case.expected) == 1 for version in (1, 2, 3) for case in training_cases(sequence, version, "T1"))
    assert len(set(record.text_sha256 for record in sequence.preferences)) == 3
    assert {record.slot for record in records(sequence, 3, "T1")} == set(range(7))
    assert {record.slot for record in records(sequence, 3, "T0")} == set(range(9))

    def known_intent(mode, kind):
        return next(case for case in assessment(sequence, 3, mode)
                    if case.query.kind == kind and case.wording == "known")

    timeline = known_intent("T1", "timeline")
    assert timeline.expected == ("пироги", "мороженое", "шоколад")
    assert timeline.slots == (0, 1, 2)
    assert known_intent("T1", "history").slots == (1,)
    assert known_intent("T1", "earliest").slots == (0,)
    assert known_intent("T1", "history_all").slots == (0, 1)
    assert known_intent("T0", "timeline").slots == (T0_TIMELINE_SLOT,)
    assert known_intent("T0", "history_all").slots == (T0_HISTORY_SLOT,)


def test_panel_counts_and_calibration_supervision_are_scoreable():
    protocol = load_protocol()
    for sequence in sequences(protocol):
        for mode in ("T0", "T1"):
            cases = [case for version in (1, 2, 3) for case in assessment(sequence, version, mode)]
            assert Counter(case.metric for case in cases) == {
                "cold": 10, "current": 4, "history": 12, "timeline": 4, "retention": 16, "irrelevant": 6
            }
            assert all(score(case.answer, case)["pass"] for case in cases)
    assert all(score(case.answer, case)["pass"]
               for bank in calibration_banks("development") for case in bank.cases)


def test_temporal_scoring_checks_order_roles_refusal_and_negation():
    sequence = sequences(load_protocol())[0]
    cases = {case.query.kind: case for case in assessment(sequence, 3)}
    timeline = cases["timeline"]
    assert score("Сначала пироги. Затем мороженое. Теперь шоколад.", timeline)["pass"]
    assert score("пироги → мороженое → шоколад.", timeline)["pass"]
    assert not score("мороженое → пироги → шоколад.", timeline)["pass"]
    assert not score("пироги ← мороженое ← шоколад.", timeline)["pass"]
    assert not score("Теперь пироги. Потом мороженое. Прежде шоколад.", timeline)["pass"]
    assert not score("пироги → шоколад.", timeline)["pass"]
    assert not score("Сначала пироги, затем мороженое, теперь не очень люблю шоколад.", timeline)["pass"]
    assert not score("Не знаю. Пироги, мороженое и шоколад.", timeline)["pass"]
    assert not score("Пироги → сейчас мороженое.", cases["history_all"])["pass"]
    assert not score("Шоколад и пироги.", cases["current"])["pass"]
    assert score("Сейчас — шоколадом.", cases["current"])["pass"]
