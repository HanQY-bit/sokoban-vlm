"""Build the fixed Sokoban benchmark while preserving the original demo data."""
import argparse
import hashlib
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from random import Random

from PIL import Image, ImageSequence

from generate import ROOT, render, successors, winning_states
from verify import solvable

BENCHMARK = ROOT / "benchmark-v1"
SPLIT_COUNTS = {"train": 160, "val": 40, "test": 40}
SEED = 3091
LEGEND = (
    "Sokoban. Dark cells are walls, light cells are floor, blue is the player, "
    "brown is the box, and the green ring is the goal. The player can push the "
    "box one square at a time and cannot pull it or enter walls."
)
QUESTIONS = {
    "single": "Can the player still push the box onto the goal from this position? Reply only YES or NO.",
    "pair": (
        "The first image is before one move and the second is after it. "
        "In which direction did the box move? Reply only UP, DOWN, LEFT, RIGHT, or STAY."
    ),
    "replay": (
        "This replay shows every step. Frame 0 is the initial position, and frame n "
        "shows the state immediately after move n. At which move does it first "
        "become impossible to ever push the box onto the goal? Reply only with "
        "that move number (1 to 6), or 0 if the position remains solvable throughout."
    ),
    "pieces": (
        "The board has 7 rows and 7 columns including the outer walls. Number rows "
        "from top to bottom and columns from left to right, both starting at 1. "
        "Give exactly six integers: player row and column, box row and column, "
        "then goal row and column. Separate the six numbers with spaces."
    ),
}
MOVE = {-7: "UP", 7: "DOWN", -1: "LEFT", 1: "RIGHT", 0: "STAY"}


def layout_key(floor):
    points = [divmod(cell, 7) for cell in floor]
    variants = []
    for swap in (False, True):
        for flip_row in (False, True):
            for flip_col in (False, True):
                coords = [(c, r) if swap else (r, c) for r, c in points]
                variants.append(tuple(sorted(
                    (6-r if flip_row else r, 6-c if flip_col else c) for r, c in coords
                )))
    return min(variants)


def sample_episode(rng, dead_step, used):
    interior = [7*y+x for y in range(1, 6) for x in range(1, 6)]
    for _ in range(100_000):
        floor = set(interior) - set(rng.sample(interior, 4))
        key = layout_key(floor)
        if key in used:
            continue
        goal = rng.choice(sorted(floor))
        wins = winning_states(floor, goal)
        starts = sorted(state for state in wins if state[1] != goal)
        if not starts:
            continue
        path = [rng.choice(starts)]
        pair_moves = []
        for step in range(1, 7):
            position = path[-1]
            should_win = dead_step == 0 or step < dead_step
            choices = [state for state in successors(floor, position)
                       if (state in wins) == should_win and state[1] != goal]
            if not choices:
                break
            path.append(rng.choice(choices))
            if path[-1][1] != position[1]:
                pair_moves.append(step)
        if len(path) == 7:
            used.add(key)
            pair_step = rng.choice(pair_moves or list(range(1, 7)))
            return floor, goal, path, pair_step
    raise RuntimeError(f"Could not generate an unused layout for dead step {dead_step}")


def generate_benchmark():
    rng = Random(SEED)
    original = json.loads((ROOT / "episodes.json").read_text())
    used = {layout_key(row["floor"]) for row in original}
    episodes = []
    for split, count in SPLIT_COUNTS.items():
        dead_steps = [0] * (count // 2) + [n % 6 + 1 for n in range(count // 2)]
        rng.shuffle(dead_steps)
        for dead_step in dead_steps:
            floor, goal, path, pair_step = sample_episode(rng, dead_step, used)
            uid = hashlib.sha256(bytes(sorted(floor))).hexdigest()[:12]
            folder = BENCHMARK / uid
            folder.mkdir(parents=True, exist_ok=True)
            frames = [render(floor, goal, state) for state in path]
            for step, frame in enumerate(frames):
                frame.save(folder / f"{step}.png")
            frames[0].save(folder / "replay.gif", save_all=True, append_images=frames[1:],
                           duration=700, loop=0)
            episodes.append({
                "id": uid, "split": split, "floor": sorted(floor), "goal": goal,
                "states": path, "first_dead_step": dead_step, "pair_step": pair_step,
            })
    manifest = BENCHMARK / "episodes.json"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(episodes, indent=2) + "\n")
    temporary.replace(manifest)


def load_episodes():
    return json.loads((BENCHMARK / "episodes.json").read_text())


def coordinates(cells):
    return " ".join(str(value + 1) for cell in cells for value in divmod(cell, 7))


def example(episode, task):
    folder = BENCHMARK / episode["id"]
    frame = episode["pair_step"]
    if task in {"single", "pieces"}:
        paths = (folder / "6.png",)
        answer = ("NO" if episode["first_dead_step"] else "YES") if task == "single" else (
            coordinates((*episode["states"][-1], episode["goal"]))
        )
    elif task == "pair":
        paths = (folder / f"{frame - 1}.png", folder / f"{frame}.png")
        answer = MOVE[episode["states"][frame][1] - episode["states"][frame - 1][1]]
    elif task == "replay":
        paths = (folder / "replay.gif",)
        answer = str(episode["first_dead_step"])
    else:
        raise ValueError(f"Unknown task: {task}")
    return paths, f"{LEGEND} {QUESTIONS[task]}", answer


def read_media(paths, task, size):
    if task == "replay":
        with Image.open(paths[0]) as replay:
            frames = [frame.convert("RGB").resize((size, size), Image.Resampling.NEAREST)
                      for frame in ImageSequence.Iterator(replay)]
            if len(frames) != 7:
                raise ValueError(f"Expected 7 frames in {paths[0]}, got {len(frames)}")
        return frames
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(image.convert("RGB").resize((size, size), Image.Resampling.NEAREST))
    return frames


def verify_benchmark():
    episodes = load_episodes()
    original = json.loads((ROOT / "episodes.json").read_text())
    layouts = {layout_key(e["floor"]) for e in original}
    counts = Counter()
    labels = Counter()
    moves = Counter()
    for e in episodes:
        floor, goal = set(e["floor"]), e["goal"]
        states = list(map(tuple, e["states"]))
        key = layout_key(floor)
        assert key not in layouts
        layouts.add(key)
        assert len(states) == 7 and all(b in successors(floor, a)
                                        for a, b in zip(states, states[1:]))
        assert solvable(floor, goal, states[0])
        first = next((step for step, state in enumerate(states)
                      if not solvable(floor, goal, state)), 0)
        assert e["first_dead_step"] == first
        paths, _, _ = example(e, "replay")
        frames = read_media(paths, "replay", 896)
        for index, actual in enumerate(frames):
            with Image.open(paths[0].parent / f"{index}.png") as png:
                assert actual.size == png.size == (896, 896)
                assert actual.tobytes() == png.tobytes()
        counts[e["split"]] += 1
        labels[e["split"], first] += 1
        moves[e["split"], example(e, "pair")[2]] += 1
    assert counts == SPLIT_COUNTS
    for split, count in counts.items():
        assert labels[split, 0] == count // 2
        assert all(labels[split, step] for step in range(1, 7))
        print(split, count, "replay labels", [labels[split, step] for step in range(7)],
              "pair labels", dict((label, moves[split, label]) for label in MOVE.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "verify", "examples"))
    args = parser.parse_args()
    if args.action == "generate":
        generate_benchmark()
    elif args.action == "verify":
        verify_benchmark()
    else:
        for row in islice((e for e in load_episodes() if e["split"] == "train"), 1):
            for task in QUESTIONS:
                paths, question, answer = example(row, task)
                print(task, *paths, question, answer, sep="\n")
