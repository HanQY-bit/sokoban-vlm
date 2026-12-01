"""Generate reproducible one-box Sokoban visual reasoning episodes."""
import json
from collections import deque
from pathlib import Path
from random import Random
from PIL import Image, ImageDraw

DIRECTIONS = (-7, 7, -1, 1)
ROOT = Path(__file__).resolve().parent / 'data'


def successors(floor, state):
    player, box = state
    for delta in DIRECTIONS:
        dest = player + delta
        if dest in floor and (dest != box or box + delta in floor):
            yield dest, box + delta if dest == box else box


def winning_states(floor, goal):
    # Reverse the legal move graph. Reachability from any solved position is exact.
    parents = {}
    for p in floor:
        for b in floor - {p}:
            for child in successors(floor, (p, b)):
                parents.setdefault(child, []).append((p, b))
    won = {(p, goal) for p in floor - {goal}}
    queue = deque(won)
    while queue:
        for state in parents.get(queue.popleft(), []):
            if state not in won:
                won.add(state)
                queue.append(state)
    return won


def render(floor, goal, state):
    image = Image.new('RGB', (896, 896), '#303948')
    pen = ImageDraw.Draw(image)
    for cell in floor:
        x, y = cell % 7 * 128, cell // 7 * 128
        pen.rectangle((x+2,y+2,x+125,y+125), fill='#eee9d9')
        if cell == goal:
            pen.ellipse((x+8,y+8,x+119,y+119), outline='#288647', width=9)
        if cell == state[1]:
            pen.rectangle((x+27,y+27,x+100,y+100), fill='#ad641e')
        if cell == state[0]:
            pen.ellipse((x+31,y+31,x+96,y+96), fill='#3366ad')
    return image


def generate(count=60):
    rng = Random(3090)
    records, layouts = [], set()
    while len(records) < count:
        i = len(records)
        cells = [7*y+x for y in range(1,6) for x in range(1,6)]
        floor = set(cells) - set(rng.sample(cells, 4))
        key = tuple(sorted(floor))
        if key in layouts:
            continue
        goal = rng.choice(key)
        won = winning_states(floor, goal)
        starts = sorted(s for s in won if s[1] != goal)
        if not starts:
            continue
        path = [rng.choice(starts)]
        for _ in range(6):
            choices = list(successors(floor, path[-1]))
            if not choices:
                break
            path.append(rng.choice(choices))
        first = next((n for n,s in enumerate(path) if s not in won), 0)
        if len(path) != 7 or bool(first) != bool(i % 2) or any(b == goal for _,b in path):
            continue
        layouts.add(key)
        folder = ROOT / f'{i:03}'
        folder.mkdir(parents=True, exist_ok=True)
        frames = [render(floor, goal, s) for s in path]
        for n, frame in enumerate(frames):
            frame.save(folder / f'{n}.png')
        frames[0].save(folder/'replay.gif', save_all=True, append_images=frames[1:], duration=700, loop=0)
        records.append(dict(id=folder.name, split=('train' if i%10<6 else 'val' if i%10<8 else 'test'), floor=key, goal=goal, states=path, first_dead_step=first, final_solvable=path[-1] in won))
    (ROOT/'episodes.json').write_text(json.dumps(records, indent=2))


if __name__ == '__main__':
    generate()
