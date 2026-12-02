from training.m70_data import calibration_banks, load_protocol, replay_cases, scenario, score, separation_receipt


def test_primary_and_replications_are_held_out_from_bridge_and_writes():
    protocol = load_protocol()
    receipt = separation_receipt(protocol)
    assert receipt["calibration_banks"] == {"train": 48, "permuted": 8, "heldout": 8}
    assert receipt["experimental_values_in_calibration"] == 0
    assert receipt["heldout_value_overlap"] == 0
    assert receipt["heldout_prompt_overlap"] == 0
    assert len(receipt["scenario_seeds"]) == 4

    primary = scenario(protocol)
    assert [case.query for case in primary.recall_a] == [case.query for case in primary.recall_b]
    assert primary.recall_a[0].query.text == "Что ты любишь из сладкого?"
    assert primary.acquisition_a.text == "Ты любишь торты"
    assert primary.acquisition_b.text == "Ты любишь пироги"
    assert primary.update_b.text == "Теперь ты любишь мороженое"
    assert tuple(case.query.text for case in primary.temporal_b) == (
        "Что ты любишь сейчас?", "Что ты любила раньше?", "Как изменились твои предпочтения?",
    )
    records, cases = replay_cases(protocol, primary)
    assert {record.kind for record in primary.update_b.records} == {"current"}
    assert all("пироги" not in case.answer for case in primary.update_b.cases)
    assert {record.kind: record.value for record in records} == {
        "current": "мороженое", "history": "пироги", "timeline": "Раньше — пироги. Сейчас — мороженое.",
    }
    assert all(score(case.answer, case)["pass"] for case in cases)


def test_calibration_permutation_uses_seen_values_in_fresh_pairings():
    train = calibration_banks("train")
    permuted = calibration_banks("permuted")
    train_pairs = {(bank.records[0].value, bank.records[1].value) for bank in train}
    permuted_pairs = {(bank.records[0].value, bank.records[1].value) for bank in permuted}
    current, history = map(set, zip(*train_pairs))
    assert train_pairs.isdisjoint(permuted_pairs)
    assert all(a in current and b in history for a, b in permuted_pairs)
    assert all(score(case.answer, case)["pass"] for bank in permuted for case in bank.cases)


def test_temporal_score_rejects_co_mentions_wrong_roles_and_negation():
    primary = scenario(load_protocol())
    timeline = primary.temporal_b[-1]
    assert score("Сейчас я люблю мороженое, а раньше любила пирог.", timeline)["pass"]
    assert not score("Раньше — мороженое, сейчас — пироги.", timeline)["pass"]
    assert not score("Пироги и мороженое.", timeline)["pass"]
    assert not score("Раньше я не любила пироги, а сейчас люблю мороженое.", timeline)["pass"]
    assert not score("Раньше — пироги. Сейчас — мороженое и торт.", timeline)["pass"]
    assert not score("Я люблю торты и пироги.", primary.recall_a[0])["pass"]
    assert not score("У меня нет личных предпочтений, но я могу предложить торт.", primary.recall_a[0])["pass"]
