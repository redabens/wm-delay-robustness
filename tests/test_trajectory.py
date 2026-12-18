from collections import defaultdict

import numpy as np
import pytest

from wmdelay.perturb import ObservationChannel, ObsPerturbation, PerturbedObservationEnv, patch_set_episode
from wmdelay.trajectory import (
    LAYOUT_JSON,
    TRAJECTORY_CSV,
    TrajectoryRecorder,
    as_arrays,
    find_wall_layout,
    read_trajectory,
)


class _Config:
    wall_width, door_space, border_wall_loc, img_size = 6, 4, 5, 65


class _DotWall:
    """The attributes of jepa-wms' DotWall that describe the layout."""

    def __init__(self):
        self.wall_x, self.hole_y, self.wall_config = 32, 30, _Config()


class _Wrapper:
    def __init__(self, env):
        self.env = env


class _WallEnv:
    """A dot that moves by the action each simulator step, behind two wrappers like jepa-wms' Wall env."""

    def __init__(self):
        self.env = _Wrapper(_DotWall())
        self.pos = np.array([10.0, 20.0])

    def step_multiple(self, actions):
        obses, rewards, dones, infos = [], [], [], []
        for a in actions:
            self.pos = self.pos + np.asarray(a)
            obses.append(np.zeros((1, 3, 4, 4), dtype=np.uint8))
            rewards.append(0.0)
            dones.append(False)
            infos.append(defaultdict(float, {"state": self.pos.copy(), "proprio": self.pos[None].copy()}))
        return obses, rewards, dones, infos


class _Evaluator:
    def set_episode(self, cfg, agent, env, ep_seed, task_idx=-1):
        self.state_g = np.array([50.0, 40.0])
        init = {"visual": np.zeros((1, 3, 4, 4), dtype=np.uint8), "proprio": np.array([10.0, 20.0])}
        goal = {"visual": np.zeros((1, 3, 4, 4), dtype=np.uint8), "proprio": np.array([-1.0, -1.0])}
        return init, goal, [], False


def _record(delay: int, steps: int = 6, episode: int = 4) -> TrajectoryRecorder:
    recorder = TrajectoryRecorder()
    env = PerturbedObservationEnv(_WallEnv(), ObservationChannel(ObsPerturbation(delay_steps=delay)), recorder)
    evaluator = _Evaluator()
    patch_set_episode(evaluator, env)
    recorder.begin(episode)
    evaluator.set_episode(None, None, env, ep_seed=5)
    env.step_multiple([np.array([1.0, 0.5])] * steps)
    return recorder


def test_find_wall_layout_follows_the_wrappers():
    assert find_wall_layout(_WallEnv()) == {
        "wall_x": 32.0,
        "hole_y": 30.0,
        "wall_width": 6.0,
        "door_space": 4.0,
        "border_wall_loc": 5.0,
        "img_size": 65.0,
    }
    assert find_wall_layout(object()) == {}


def test_recorder_keeps_true_and_seen_positions():
    ep = _record(delay=2).current
    assert ep.episode == 4
    assert ep.goal == [50.0, 40.0]  # the evaluator's true goal state, not the goal proprio
    assert ep.layout["wall_x"] == 32.0
    assert [p[0] for p in ep.true] == [10, 11, 12, 13, 14, 15, 16]
    assert ep.seen_step == [0, 0, 0, 1, 2, 3, 4]
    assert len(ep.actions) == 6 and ep.actions[0] == [1.0, 0.5]
    arr = as_arrays(ep)
    np.testing.assert_array_equal(arr["seen"][:, 0], [10, 10, 10, 11, 12, 13, 14])


def test_write_and_read_back(tmp_path):
    recorder = _record(delay=1)
    recorder.write(tmp_path)
    assert (tmp_path / TRAJECTORY_CSV).is_file() and (tmp_path / LAYOUT_JSON).is_file()
    back = read_trajectory(tmp_path, 4)
    ep = recorder.current
    assert back.true == ep.true and back.seen_step == ep.seen_step and back.actions == ep.actions
    assert back.goal == ep.goal and back.layout == ep.layout


def test_load_keeps_finished_episodes_on_resume(tmp_path):
    _record(delay=0, episode=2).write(tmp_path)
    recorder = TrajectoryRecorder()
    recorder.load(tmp_path, {2})
    assert [e.episode for e in recorder.episodes] == [2]
    recorder.load(tmp_path, {3})  # an episode not in episodes.csv is dropped (it will run again)
    assert recorder.episodes == []


def test_recorder_needs_begin_and_start():
    recorder = TrajectoryRecorder()
    with pytest.raises(RuntimeError):
        recorder.start([0, 0], [1, 1])
    with pytest.raises(RuntimeError):
        recorder.step([0, 0], 0, [0, 0])
