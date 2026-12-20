import json

import pytest
import torch

from reqor.adapter import ReQORLinear
from reqor.calibration import DEFAULT_DATA, active_steps, load_prompts
from reqor.subspace import basis, factors, parse_rank


@pytest.mark.parametrize("shape", [(1, 9), (10, 31), (19, 9), (34, 34)])
@pytest.mark.parametrize("rank", ["full", 1, 4, 32])
def test_basis_matches_direct_svd(shape, rank):
    torch.manual_seed(8)
    c = torch.randn(shape)
    if len(c) > 1:
        c[-1] = c[0]
    _, s, vh = torch.linalg.svd(c.double(), full_matrices=False)
    exact = int((s**2 > max(1e-10, 1e-6 * s.max().item() ** 2)).sum())
    b, available = basis(c, rank)
    assert available == exact
    k = exact if rank == "full" else min(rank, exact)
    assert b.shape == (shape[1], k)
    torch.testing.assert_close(b.T @ b, torch.eye(k), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b @ b.T, (vh[:k].T @ vh[:k]).float(), atol=1e-4, rtol=1e-4)


def test_threshold_and_invalid_states():
    x = torch.diag(torch.tensor([1.0, 0.005, 0.0005]))
    assert basis(x, "full")[1] == 2
    assert basis(torch.zeros(3, 6), 32)[0].shape == (6, 0)
    for bad in (0, -1, "-3", "3.5", "abc", False):
        with pytest.raises(ValueError):
            parse_rank(bad)
    with pytest.raises(ValueError):
        basis(torch.tensor([[float("nan")]]), 1)


@pytest.mark.parametrize("bias", [True, False])
def test_factorized_branch(bias):
    torch.manual_seed(8)
    fp = torch.nn.Linear(6, 11, bias=bias)
    q = torch.nn.Linear(6, 11, bias=bias)
    x = torch.randn(2, 7, 6)
    with torch.inference_mode():
        b, _ = basis(torch.randn(13, 11), 4)
        fac = factors(fp.weight, q.weight, fp.bias, q.bias, b)
        patched = ReQORLinear(q, fac)
        before = q(x)
        actual = patched(x)
        expected = before + ((fp(x) - before) @ b) @ b.T
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(q(x), before)


def test_eos_mask():
    ids = torch.tensor([[5, 2, 2, 2], [7, 8, 3, 0], [3, 3, 3, 3], [6, 5, 4, 8]])
    assert active_steps(ids, [2, 3]).int().tolist() == [
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 0, 0, 0],
        [1, 1, 1, 1],
    ]
    assert active_steps(ids, None).all()
    assert active_steps(ids, 2)[0].tolist() == [True, True, False, False]


def test_data(tmp_path):
    assert len(set(load_prompts(DEFAULT_DATA, 50))) == 50
    p = tmp_path / "data.jsonl"
    rows = [{"text": "ignored"}, {"instruction": "A", "context": "B"}, {"query": "C"}, "D"]
    p.write_text("\n".join(map(json.dumps, rows)))
    assert load_prompts(p, 3, 1) == ["A\n\nContext:\nB", "C", "D"]
    with pytest.raises(ValueError, match="Requested"):
        load_prompts(p, 5)
    p.write_text('{"prompt":"test"}\n{bad')
    with pytest.raises(ValueError, match="line 2"):
        load_prompts(p, 2)
    p = p.with_suffix(".txt")
    p.write_text("A\n\nB")
    assert load_prompts(p, 2) == ["A", "B"]


def test_no_fixed_reservoir_limit():
    # A final row beyond index 1024 adds an independent direction.
    c = torch.zeros(1025, 2)
    c[:1024, 0] = 1.0
    c[-1, 1] = 1.0
    b, available = basis(c, "full")
    assert available == 2 and b.size(1) == 2
