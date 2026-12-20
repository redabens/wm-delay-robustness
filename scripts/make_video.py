"""Make the week-6 video (about 1 minute) and the README GIF from three replayed Wall episodes.

The same episode is shown three times, side by side: without delay, with an observation delay, and with the delay and
the delay compensation (``run_baseline.py --delay-compensation``). Each panel redraws the episode from the files that
``run_baseline.py --save-trajectory`` writes (``src/wmdelay/trajectory.py``): the wall and its door, the goal and
its success radius, the true dot and its path, and a hollow "ghost" where the planner sees the dot (the delayed
observation). Captions are fixed text; every number on screen (final distances, success counts) is read from the
run folders and from ``results/week5_compensation_seed1_5.csv`` (seeds 1 and 5 pooled; the seed-1
``week5_compensation.csv`` if it is missing), for the success-against-delay chart of the last card.

Outputs (``--out``, default ``media/``):

- ``demo.mp4``: 1920 x 1080, 30 frames per second, H.264 (needs ``ffmpeg`` on the PATH);
- ``demo.gif``: the three panels playing together, about 10 seconds, for the top of the README.

Example (after the three runs of ``notebooks/week6_video_episodes.ipynb``):
    python scripts/make_video.py --episode 4 --model-label JEPA-WM --delay 4 \\
        --clean results/video_jepa_wm_wall_replan2_ep4 \\
        --delayed results/video_jepa_wm_wall_replan2_delay4_ep4 \\
        --compensated results/video_jepa_wm_wall_replan2_delay4_comp_ep4
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wmdelay.trajectory import as_arrays, read_trajectory  # noqa: E402

SUCCESS_RADIUS = 4.5  # Wall: jepa-wms eval_state
REPO_URL = "github.com/redabens/wm-delay-robustness"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
DOT, GHOST, GOAL, WALL = "#d62728", "#257de0", "#139e85", "#2b2b2b"
MODEL_KEYS = {"DINO-WM": "dino_wm_wall", "JEPA-WM": "jepa_wm_wall"}


@dataclass
class Panel:
    title: str
    caption: str
    true: np.ndarray  # [T + 1, 2]
    seen: np.ndarray  # [T + 1, 2]
    goal: np.ndarray  # [2]
    layout: dict

    @property
    def final_distance(self) -> float:
        return float(np.linalg.norm(self.true[-1] - self.goal))

    @property
    def success(self) -> bool:
        return self.final_distance < SUCCESS_RADIUS

    @property
    def verdict(self) -> str:
        word = "Reaches the goal" if self.success else "Misses the goal"
        return f"{word} (final distance {self.final_distance:.2f})"


def load_panel(run_dir: Path, episode: int, title: str, caption: str) -> Panel:
    ep = read_trajectory(run_dir, episode)
    arr = as_arrays(ep)
    return Panel(title, caption, arr["true"], arr["seen"], arr["goal"], ep.layout)


def interpolate(path: np.ndarray, t: float) -> np.ndarray:
    """Position at fractional simulator step ``t`` (linear between steps), for smooth motion."""
    i = int(np.floor(t))
    if i >= len(path) - 1:
        return path[-1]
    a = t - i
    return (1 - a) * path[i] + a * path[i + 1]


# ---------------------------------------------------------------------------------------------------------------
# Drawing


def draw_layout(ax, layout: dict) -> None:
    """Walls and door of jepa-wms' DotWall, in its image coordinates (x = column, y = row, y pointing down)."""
    from matplotlib.patches import Rectangle

    size = float(layout.get("img_size", 65))
    border = float(layout.get("border_wall_loc", 5))
    half = float(layout.get("wall_width", 6)) // 2
    door = float(layout.get("door_space", 4))
    wall_x, hole_y = float(layout.get("wall_x", size / 2)), float(layout.get("hole_y", size / 2))
    ax.set_xlim(0, size - 1)
    ax.set_ylim(size - 1, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    kw = {"color": WALL, "linewidth": 0}
    lo, hi = border - 1, size - border  # inner edges of the border walls
    ax.add_patch(Rectangle((0, 0), size, lo, **kw))
    ax.add_patch(Rectangle((0, hi), size, size - hi, **kw))
    ax.add_patch(Rectangle((0, 0), lo, size, **kw))
    ax.add_patch(Rectangle((hi, 0), size - hi, size, **kw))
    ax.add_patch(Rectangle((wall_x - half, lo), 2 * half, (hole_y - door) - lo, **kw))
    ax.add_patch(Rectangle((wall_x - half, hole_y + door), 2 * half, hi - (hole_y + door), **kw))


class PanelArtist:
    """One episode in one axes: goal, path, true dot and the planner's ghost, updated frame by frame."""

    def __init__(self, ax, panel: Panel, *, title_size: float = 15):
        from matplotlib.patches import Circle

        self.panel, self.ax = panel, ax
        draw_layout(ax, panel.layout)
        ax.set_title(panel.title, color=TEXT, fontsize=title_size, pad=8)
        g = panel.goal
        ax.add_patch(Circle(g, SUCCESS_RADIUS, facecolor=GOAL, alpha=0.15, edgecolor=GOAL, linestyle="--"))
        ax.plot(*g, marker="*", color=GOAL, markersize=title_size, zorder=3)
        (self.path,) = ax.plot([], [], color=DOT, linewidth=1.6, alpha=0.6, zorder=2)
        (self.link,) = ax.plot([], [], color=GHOST, linewidth=1.0, linestyle=":", zorder=3)
        (self.ghost,) = ax.plot(
            [], [], marker="o", markersize=title_size * 0.9, markerfacecolor="none", markeredgecolor=GHOST,
            markeredgewidth=2.2, linestyle="none", zorder=4,
        )  # fmt: skip
        (self.dot,) = ax.plot([], [], marker="o", markersize=title_size * 0.75, color=DOT, linestyle="none", zorder=5)
        self.verdict = ax.text(
            0.5, -0.04, "", transform=ax.transAxes, ha="center", va="top", fontsize=title_size * 0.8, color=TEXT
        )

    def update(self, t: float, final: bool = False) -> None:
        p = self.panel
        cur, seen = interpolate(p.true, t), interpolate(p.seen, t)
        n = int(np.floor(t)) + 1
        pts = np.vstack([p.true[:n], cur[None]])
        self.path.set_data(pts[:, 0], pts[:, 1])
        self.dot.set_data([cur[0]], [cur[1]])
        self.ghost.set_data([seen[0]], [seen[1]])
        self.link.set_data([seen[0], cur[0]], [seen[1], cur[1]])
        if final:
            self.verdict.set_text(p.verdict)
            self.verdict.set_color(GOAL if p.success else DOT)
        else:
            self.verdict.set_text(f"simulator step {min(int(t), len(p.true) - 1)}")
            self.verdict.set_color(TEXT_2)


def legend(fig, artist: PanelArtist, fontsize: float, y: float) -> None:
    """One legend under the panels: the markers are the same in every panel."""
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", color=DOT, linestyle="none", markersize=fontsize * 0.7),
        Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=GHOST, markeredgewidth=2,
               linestyle="none", markersize=fontsize * 0.8),
        Line2D([], [], marker="*", color=GOAL, linestyle="none", markersize=fontsize),
    ]  # fmt: skip
    labels = ["true position", "where the planner sees the dot", f"goal (success within {SUCCESS_RADIUS})"]
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, y), ncol=3, frameon=False, fontsize=fontsize)


# ---------------------------------------------------------------------------------------------------------------
# Video


COMPENSATION_TABLES = ("week5_compensation_seed1_5.csv", "week5_compensation.csv")  # pooled seeds first


def compensation_rows(results: Path, model_label: str) -> dict[bool, list[tuple[int, int, int]]]:
    """(delay, successes, episodes) without (False) and with (True) compensation, from the week-5 table.

    Reads ``week5_compensation_seed1_5.csv`` (seeds 1 and 5 pooled, as in the report) when it exists, else the seed-1
    ``week5_compensation.csv``.
    """
    path = next((results / name for name in COMPENSATION_TABLES if (results / name).is_file()), None)
    rows: dict[bool, list[tuple[int, int, int]]] = {False: [], True: []}
    if path is None:
        return rows
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] != MODEL_KEYS.get(model_label):
                continue
            item = (int(row["delay_steps"]), int(row["successes"]), int(row["episodes"]))
            if row["compensated"] == "False":
                rows[False].append(item)
            elif row["compensation"] != "none" or item[0] == 0:  # delay 0 is the same run in both series
                rows[True].append(item)
    return {k: sorted(v) for k, v in rows.items()}


def draw_compensation_chart(ax, rows: dict[bool, list[tuple[int, int, int]]], model_label: str) -> None:
    for comp, style, label in ((False, "--", "without compensation"), (True, "-", "with compensation")):
        if not rows[comp]:
            continue
        x = [d for d, _, _ in rows[comp]]
        y = [s / n for _, s, n in rows[comp]]
        ax.plot(x, y, style, marker="o", color=GHOST if comp else TEXT_2, linewidth=3, markersize=11, label=label,
                markerfacecolor=GHOST if comp else "white")  # fmt: skip
        for d, s, n in rows[comp]:
            if d > 0:
                ax.annotate(f"{s}/{n}", (d, s / n), textcoords="offset points", xytext=(10, -24 if comp else 8),
                            fontsize=17, color=GHOST if comp else TEXT_2)  # fmt: skip
    ax.set_ylim(-0.05, 1.08)
    ax.set_xticks([0, 1, 2, 4])
    ax.set_xlabel("Observation delay (simulator steps)", fontsize=18, color=TEXT)
    ax.set_ylabel(f"Success rate, {model_label} on Wall", fontsize=18, color=TEXT)
    ax.tick_params(labelsize=15, colors=TEXT_2, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=17, loc="lower left")


def make_video(panels: list[Panel], args: argparse.Namespace) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    fps, per_step = args.fps, args.frames_per_step
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="white")
    writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=-1, extra_args=["-pix_fmt", "yuv420p", "-crf", "23"])
    out = args.out / "demo.mp4"

    def card(title: str, body: str = "", seconds: float = 5.0, chart: dict | None = None) -> None:
        fig.clf()
        if chart:
            ax = fig.add_axes((0.25, 0.12, 0.5, 0.6))
            draw_compensation_chart(ax, chart, args.model_label)
            fig.text(0.5, 0.88, title, ha="center", va="center", fontsize=34, color=TEXT, weight="bold")
            fig.text(0.5, 0.80, body, ha="center", va="center", fontsize=22, color=TEXT_2)
        else:
            fig.text(0.5, 0.58, title, ha="center", va="center", fontsize=40, color=TEXT, weight="bold", wrap=True)
            fig.text(0.5, 0.40, body, ha="center", va="center", fontsize=24, color=TEXT_2, wrap=True)
        for _ in range(int(seconds * fps)):
            writer.grab_frame()

    def episodes_pass(focus: int) -> None:
        """Panels 0..focus visible; panel `focus` plays the episode, the earlier ones show their end."""
        fig.clf()
        fig.text(0.5, 0.94, panels[focus].caption, ha="center", va="center", fontsize=26, color=TEXT)
        artists = []
        for i, panel in enumerate(panels):
            ax = fig.add_axes((0.03 + i * 0.325, 0.12, 0.29, 0.72))
            if i > focus:
                draw_layout(ax, panel.layout)
                ax.set_title(panel.title, color=GRID, fontsize=18, pad=8)
                ax.set_alpha(0.2)
                for patch in ax.patches:
                    patch.set_alpha(0.12)
                artists.append(None)
                continue
            a = PanelArtist(ax, panel, title_size=18)
            a.update(len(panel.true) - 1, final=True)
            artists.append(a)
        legend(fig, artists[0], fontsize=17, y=0.04)
        steps = len(panels[focus].true) - 1
        for k in range(steps * per_step + 1):
            artists[focus].update(k / per_step)
            writer.grab_frame()
        artists[focus].update(steps, final=True)
        for _ in range(int(args.hold * fps)):
            writer.grab_frame()

    with writer.saving(fig, str(out), dpi=100):
        card(
            "Planning with stale eyes",
            "Self-supervised world models under delayed observations",
            seconds=4.5,
        )
        card(
            "A robot sees the world a few steps late.",
            f"Camera latency: the planner gets the image of {args.delay} simulator steps ago,\n"
            f"so {args.model_label} plans from where the agent was, not where it is.",
            seconds=6.0,
        )
        for focus in range(len(panels)):
            episodes_pass(focus)
        chart = compensation_rows(args.results, args.model_label)
        at_delay = {comp: {d: f"{k}/{n}" for d, k, n in chart[comp]} for comp in chart}
        if args.delay in at_delay[False] and args.delay in at_delay[True]:
            body = (
                f"Delay {args.delay}: {at_delay[False][args.delay]} episodes succeed without the fix, "
                f"{at_delay[True][args.delay]} with it. No retraining."
            )
        else:
            body = "Success rate against delay, without and with compensation."
        card("Catching up in imagination restores planning", body, seconds=8.0, chart=chart)
        card("Code, results and report", REPO_URL, seconds=5.0)
    plt.close(fig)
    return out


def make_gif(panels: list[Panel], args: argparse.Namespace) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fps, per_step = 12, 3
    fig = plt.figure(figsize=(9.6, 3.9), dpi=80, facecolor="white")
    artists = []
    for i, panel in enumerate(panels):
        ax = fig.add_axes((0.01 + i * 0.333, 0.16, 0.315, 0.74))
        artists.append(PanelArtist(ax, panel, title_size=11))
    legend(fig, artists[0], fontsize=9, y=0.03)
    steps = max(len(p.true) for p in panels) - 1
    frames = steps * per_step + 1 + 2 * fps  # then hold the end 2 s

    def update(k: int):
        t = min(k / per_step, steps)
        for a in artists:
            a.update(min(t, len(a.panel.true) - 1), final=t >= steps)
        return []

    out = args.out / "demo.gif"
    FuncAnimation(fig, update, frames=frames).save(str(out), writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", type=Path, required=True, help="run folder without delay (--save-trajectory)")
    p.add_argument("--delayed", type=Path, required=True, help="run folder with the delay")
    p.add_argument("--compensated", type=Path, required=True, help="run folder with delay and compensation")
    p.add_argument("--episode", type=int, required=True, help="episode index shown (the same in the three runs)")
    p.add_argument("--delay", type=int, required=True, help="observation delay of the two delayed runs")
    p.add_argument("--model-label", default="JEPA-WM", choices=sorted(MODEL_KEYS))
    p.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "media")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--frames-per-step", type=int, default=8, help="video frames per simulator step")
    p.add_argument("--hold", type=float, default=2.5, help="seconds the end of each episode stays on screen")
    p.add_argument("--gif-only", action="store_true", help="only the GIF (no ffmpeg needed)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 14})
    d = args.delay
    panels = [
        load_panel(args.clean, args.episode, "No delay", "No delay: the planner sees the present."),
        load_panel(
            args.delayed,
            args.episode,
            f"Delay of {d} steps",
            f"{d}-step delay: the planner plans from where the dot was (blue ring) and falls short.",
        ),
        load_panel(
            args.compensated,
            args.episode,
            f"Delay of {d} steps + compensation",
            "Same stale image, but the world model first rolls it forward over the actions already sent.",
        ),
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    for panel in panels:
        print(f"{panel.title}: {panel.verdict}")
    gif = make_gif(panels, args)
    print(f"wrote {gif}")
    if args.gif_only:
        return 0
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found: install it (apt install ffmpeg, or conda install ffmpeg) or pass --gif-only")
    print(f"wrote {make_video(panels, args)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
