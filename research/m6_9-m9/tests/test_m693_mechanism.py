import pytest
import torch

from scripts.m693_mechanism import crossed_summary, exchange, future_perturbation, gradient_summary, patch_spans, value_scores


def test_gradient_descent_sign_and_opposed_mass():
    summary = gradient_summary((torch.tensor([1., 2., -3.]),),
                               (torch.tensor([-2., 1., -1.]),), descent=True)
    assert summary['margin_derivative_along_descent'] == -3
    assert summary['opposed_absolute_mass_fraction'] == pytest.approx(5 / 7)
    assert summary['opposed_nonzero_coordinate_fraction'] == pytest.approx(2 / 3)
    assert gradient_summary((torch.zeros(3),), (torch.ones(3),), descent=True)['cosine'] is None


def test_query_interchange_uses_original_donors_and_leaves_target_tokens_intact():
    data = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8, 1)
    layout = {'begin': 2, 'end': 3, 'prefix_end': 5}
    swapped = exchange(data, patch_spans(layout, 'query'))
    assert torch.equal(data[:, :2], swapped[:, :2])
    assert torch.equal(data[[2, 3, 0, 1], 2:5], swapped[:, 2:5])
    assert torch.equal(data[:, 5:], swapped[:, 5:])
    assert torch.equal(data, exchange(data, patch_spans(layout, 'self')))
    future = future_perturbation(data, 6)
    assert torch.equal(data[:, :6], future[:, :6])
    assert torch.all(future[:, 6:] - data[:, 6:] == .375)


def test_crossed_teacher_scores_report_two_signed_margins_not_their_mean():
    scores = [torch.tensor(x) for x in [-1., -2., -1.5, -3.]]
    eos = [torch.tensor(-.25)] * 4
    result = crossed_summary(scores, eos)
    assert result['m1'] == 1
    assert result['m2'] == -1.5
    assert result['value_logp']['Q2_V1'] == -1.5
    assert result['eos_logp']['Q2_V1'] == -.25


def test_margins_backpropagate_to_separate_query_rows_and_value_positions():
    documents = [({'input_ids': [0, 1, 2, 3]}, 1, 2)] * 4
    labels = torch.tensor([[-100, 1, 2, 0], [-100, 2, 1, 0]] * 2)
    logits = torch.zeros(4, 4, 3, requires_grad=True)
    values, eos = value_scores(logits, labels, documents)
    m1, m2 = values[0] - values[1], values[3] - values[2]

    first, = torch.autograd.grad(m1, logits, retain_graph=True)
    second, = torch.autograd.grad(m2, logits)

    assert first.abs().sum(dim=(1, 2)).nonzero().flatten().tolist() == [0, 1]
    assert second.abs().sum(dim=(1, 2)).nonzero().flatten().tolist() == [2, 3]
    assert first.abs().sum(dim=(0, 2)).nonzero().flatten().tolist() == [1, 2]
    assert second.abs().sum(dim=(0, 2)).nonzero().flatten().tolist() == [1, 2]
    assert all(not token.requires_grad for token in eos)
