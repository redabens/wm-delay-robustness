import numpy as np
import pytest

from wmdelay.perturb import ObservationChannel, ObsPerturbation
from wmdelay.policy_eval import (
    CSV_FIELDS,
    PIXELS_KEY,
    STATE_KEY,
    PolicyEpisodeResult,
    read_results,
    run_episode,
    summarize,
    write_csv,
)


class CountingEnv:
    """Fake gymnasium env: every pixel and the agent position equal the step index; success at ``succeed_at``."""

    def __init__(self, succeed_at: int | None = None, truncate_at: int | None = None):
        self.succeed_at = succeed_at
        self.truncate_at = truncate_at
        self.t = 0
        self.seed = None
        self.actions = []

    def _obs(self) -> dict:
        return {PIXELS_KEY: np.full((4, 4, 3), self.t, dtype=np.uint8), STATE_KEY: np.full(2, float(self.t))}

    def reset(self, seed=None):
        self.t, self.seed, self.actions = 0, seed, []
        return self._obs(), {"is_success": False}

    def step(self, action):
        self.t += 1
        self.actions.append(action)
        success = self.succeed_at is not None and self.t >= self.succeed_at
        truncated = self.truncate_at is not None and self.t >= self.truncate_at
        info = {"is_success": success, "coverage": self.t / 100}
        return self._obs(), 0.5, success, truncated, info


def _seen_steps(delay: int, steps: int = 8) -> list[int]:
    """The step index of the observation the policy received before each action."""
    seen = []

    def act(obs):
        assert int(obs[PIXELS_KEY][0, 0, 0]) == int(obs[STATE_KEY][0])  # image and position of the same step
        seen.append(int(obs[STATE_KEY][0]))
        return np.zeros(2)

    run_episode(CountingEnv(), act, ObservationChannel(ObsPerturbation(delay_steps=delay)), 3, max_steps=steps)
    return seen


def test_clean_observations_are_the_current_step():
    assert _seen_steps(delay=0) == [0, 1, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("delay", [1, 2, 4])
def test_delayed_policy_sees_the_observation_of_k_steps_earlier(delay):
    assert _seen_steps(delay) == [max(t - delay, 0) for t in range(8)]


def test_episode_stops_at_first_success_and_reports_coverage():
    env = CountingEnv(succeed_at=5)
    rollout = run_episode(env, lambda obs: np.zeros(2), ObservationChannel(ObsPerturbation()), 7, max_steps=50)
    assert rollout.success and rollout.steps == 5 and env.seed == 7
    assert rollout.reward == pytest.approx(2.5)
    assert rollout.max_coverage == pytest.approx(0.05) and rollout.final_coverage == pytest.approx(0.05)


def test_episode_stops_at_max_steps_or_truncation_without_success():
    channel = ObservationChannel(ObsPerturbation(delay_steps=2))
    rollout = run_episode(CountingEnv(), lambda obs: np.zeros(2), channel, 1, max_steps=6)
    assert not rollout.success and rollout.steps == 6
    rollout = run_episode(CountingEnv(truncate_at=4), lambda obs: np.zeros(2), channel, 1, max_steps=6)
    assert not rollout.success and rollout.steps == 4


def test_actions_reach_the_environment_unchanged():
    env = CountingEnv()
    run_episode(env, lambda obs: obs[STATE_KEY] + 1, ObservationChannel(ObsPerturbation(delay_steps=1)), 1, 3)
    assert [a.tolist() for a in env.actions] == [[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]]


def test_dropped_frames_are_counted():
    channel = ObservationChannel(ObsPerturbation(drop_prob=0.9))
    rollout = run_episode(CountingEnv(), lambda obs: np.zeros(2), channel, 1, max_steps=30)
    assert rollout.frames_dropped == channel.dropped
    assert 15 <= rollout.frames_dropped <= 29  # at most one delivery per step, none after the last step


def _result(episode: int, success: bool, coverage: float = 0.5) -> PolicyEpisodeResult:
    return PolicyEpisodeResult(
        run_id="run",
        model="diffusion_pusht",
        env="pusht",
        seed=1,
        episode=episode,
        episode_seed=1 + episode,
        success=success,
        reward=12.5,
        episode_time_s=3.0,
        obs_delay_steps=4,
        steps=100 + episode,
        max_coverage=coverage,
        final_coverage=coverage,
    )


def test_csv_round_trip_keeps_types_and_the_last_row_of_an_episode(tmp_path):
    path = write_csv([_result(1, False), _result(0, True), _result(1, True, coverage=0.9)], tmp_path / "episodes.csv")
    assert path.read_text().splitlines()[0].split(",") == CSV_FIELDS
    results = read_results(path)
    assert [r.episode for r in results] == [0, 1]
    assert results[1] == _result(1, True, coverage=0.9)
    assert not (tmp_path / "episodes.csv.tmp").exists()


def test_summarize_counts_successes_and_ignores_missing_coverage():
    summary = summarize([_result(0, True, 1.0), _result(1, False, 0.5), _result(2, False, -1.0)])
    assert summary["episodes"] == 3 and summary["successes"] == 1
    assert summary["success_rate"] == pytest.approx(1 / 3)
    assert summary["max_coverage_mean"] == pytest.approx(0.75)
    assert summary["steps_mean"] == pytest.approx(101)
    with pytest.raises(ValueError):
        summarize([])
