import pytest

torch = pytest.importorskip("torch")

from wmdelay.chunking import chunked_cost, patch_planner_cost_function  # noqa: E402


def _unroll(z_init, actions):
    # Toy world model: per-candidate cumulative sum of actions plus the initial state, [H, B, D].
    return z_init.unsqueeze(0) + actions.cumsum(0)


def _objective(encodings, actions):
    return encodings[-1].pow(2).sum(-1)  # [B]


@pytest.mark.parametrize("chunk_size", [0, 1, 7, 50, 300, 1000])
def test_chunked_cost_matches_single_pass(chunk_size):
    gen = torch.Generator().manual_seed(0)
    actions = torch.randn(6, 300, 2, generator=gen)
    z_init = torch.randn(1, 2, generator=gen)
    full = _objective(_unroll(z_init, actions), actions)
    chunked = chunked_cost(_unroll, _objective, actions, z_init, chunk_size)
    assert chunked.shape == (300,)
    torch.testing.assert_close(chunked, full)


def test_chunked_cost_calls_unroll_on_chunks_only():
    sizes = []

    def unroll(z_init, actions):
        sizes.append(actions.shape[1])
        return _unroll(z_init, actions)

    chunked_cost(unroll, _objective, torch.zeros(6, 300, 2), torch.zeros(1, 2), 128)
    assert sizes == [128, 128, 44]


def test_patch_planner_cost_function_only_affects_instance():
    class Planner:
        def __init__(self):
            self.unroll, self.objective = _unroll, _objective

        def cost_function(self, actions, z_init):
            raise AssertionError("original should not be called")

    patched, other = Planner(), Planner()
    patch_planner_cost_function(patched, chunk_size=10)
    actions, z_init = torch.randn(6, 30, 2), torch.randn(1, 2)
    torch.testing.assert_close(patched.cost_function(actions, z_init), _objective(_unroll(z_init, actions), actions))
    with pytest.raises(AssertionError):
        other.cost_function(actions, z_init)


@pytest.mark.parametrize("chunk_size", [0, 1, 64, 300])
def test_patch_planner_cost_scores_in_chunks(chunk_size):
    from wmdelay.chunking import patch_planner_cost

    calls = []

    def cost(actions, z_init):
        calls.append(actions.shape[1])
        return actions.sum((0, 2)) + z_init.sum()

    class Planner:
        pass

    planner = Planner()
    patch_planner_cost(planner, cost, chunk_size)
    actions = torch.randn(6, 300, 10)
    torch.testing.assert_close(planner.cost_function(actions, torch.ones(1, 3)), actions.sum((0, 2)) + 3)
    assert sum(calls) == 300 and max(calls) == (300 if chunk_size in (0, 300) else chunk_size)
