import json
from pathlib import Path

import pytest

from wmdelay.results import EpisodeResult, write_csv


def _write_run(
    root: Path,
    model: str,
    delay: int,
    noise: float,
    successes: list[bool],
    replan: int = 2,
    complete: bool = True,
    seed_offset: int = 1,
    gpu: str = "Tesla T4",
    compensation: str = "none",
    env: str = "wall",
    seed: int = 1,
) -> Path:
    comp = "" if compensation == "none" else f"_comp{compensation}"
    run_id = f"{model}_replan{replan}_delay{delay}_noise{noise:g}{comp}_seed{seed}_ep{len(successes)}"
    run_dir = root / run_id
    rows = [
        EpisodeResult(
            run_id=run_id,
            model=model,
            env=env,
            seed=seed,
            episode=i,
            episode_seed=i + seed_offset if seed == 1 else seed * seed + i * seed,
            success=s,
            end_distance=1.0 if s else 10.0 + i,
            reward=0.0,
            episode_time_s=1.0,
            planner="cem",
            horizon=6,
            num_samples=300,
            iterations=30,
            obs_delay_steps=delay,
            obs_noise_std=noise,
            num_act_stepped=replan,
            delay_compensation=compensation,
        )
        for i, s in enumerate(successes)
    ]
    write_csv(rows, run_dir / "episodes.csv")
    summary = {
        "run_id": run_id,
        "complete": complete,
        "num_act_stepped": replan,
        "gpu": gpu,
        "delay_compensation": compensation,
        "obs_perturbation": {
            "delay_steps": delay,
            "pixel_noise_std": noise,
            "proprio_noise_std": 0.0,
            "drop_prob": 0.0,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary))
    return run_dir


@pytest.fixture
def write_run():
    """Write a finished (or unfinished) run folder with summary.json and episodes.csv; see ``_write_run``."""
    return _write_run
