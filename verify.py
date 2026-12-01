import json
from collections import Counter, deque
from PIL import Image
from generate import ROOT, successors


def solvable(floor, goal, start):
    queue = deque([start])
    seen = {start}
    while queue:
        state = queue.popleft()
        if state[1] == goal:
            return True
        for child in successors(floor, state):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return False


if __name__ == '__main__':
    episodes = json.loads((ROOT/'episodes.json').read_text())
    layouts = set()
    counts = Counter()
    corners_correct = 0
    for e in episodes:
        floor = set(e['floor'])
        assert tuple(sorted(floor)) not in layouts
        layouts.add(tuple(sorted(floor)))
        states = list(map(tuple, e['states']))
        for a, b in zip(states, states[1:]):
            assert b in successors(floor, a)
        first = next((i for i,s in enumerate(states) if not solvable(floor,e['goal'],s)), 0)
        assert solvable(floor,e['goal'],states[0])
        assert first == e['first_dead_step']
        assert e['final_solvable'] == (first == 0)
        with Image.open(ROOT/e['id']/'replay.gif') as gif:
            assert gif.n_frames == len(states)
        counts[e['split']] += 1
        if e['split'] == 'test':
            predicted = 0
            for i, (_,box) in enumerate(states):
                if box != e['goal'] and any(box+d not in floor for d in (-1,1)) and any(box+d not in floor for d in (-7,7)):
                    predicted = i
                    break
            corners_correct += predicted == first
    print(counts, 'corner heuristic (structured input):', corners_correct, '/', counts['test'])
