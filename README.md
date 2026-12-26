# Railways from population maps

- Practice score 53.3 across five cities. All five beat their real networks on all three tests.
- Start with a tree joining population peaks and add shortcuts where they reduce detours or protect vulnerable links. Bend tracks toward unserved homes, add short branches and tighten the best of six layouts.
- Of four changes tested separately, moving junctions and bends with the peaks fixed saved the most track, 33.0 km across the five cities.
- I expect trouble in cities where a sparse fringe has unusually direct, redundant rail links that population density alone cannot predict.

## Reproduce the practice run

Use Python 3.12. Keep `entry.py` in the root of this repository and run these commands from that directory. The scoring kit stays in a separate checkout.

```sh
git clone https://github.com/LordSecretive/beat-the-slime-mould.git kit
git -C kit checkout 867823f0b931eba8429a84e243f0974560872afa
python -m pip install -r kit/requirements.txt
python kit/score.py --run entry.py --out out
```

The kit writes `out/score.json` and `out/preview.png`. For one anonymous input, use `python entry.py city.json network.json`. The only input fields are `people` (coordinates and population) and `peaks` (coordinates in order). Distances are in kilometres. Once the dependencies are installed, the solver runs offline.

## What the search measures

Each candidate starts with a spanning tree. A proposed shortcut earns credit for the average detour it removes, the length of bridges it protects and the extra residents it serves. When testing a replacement, only the residents missed by every other link earn coverage credit. The search tries six sets of weights, always in the same order.

Moving a line can bring more homes within one kilometre. The solver tries bends first, then attaches short branches that can reach one or two cells at once. Tracks that cross can share a junction. Finally it fixes every peak and adjusts the other points to shorten the network, checking how much of the population stays within reach.

## Practice results

| City | Score | Track (km) | Residents near track | Mean detour | Track that can isolate a peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 36.2 | 333.5 | 66.79% | 1.3956 | 1.35% |
| Madrid | 54.0 | 383.5 | 74.99% | 1.3492 | 3.83% |
| Seoul | 46.9 | 516.8 | 74.85% | 1.3810 | 1.18% |
| Vienna | 51.4 | 312.9 | 69.18% | 1.4901 | 20.74% |
| Warsaw | 78.0 | 328.6 | 58.68% | 1.4076 | 20.17% |

The official scorer gave the reference solver 129.5. Lower is better. In a second run, a fresh directory for each city contained only the solver and an anonymous input before launch. All five outputs matched the first run. On a two-core Windows run with single-threaded numerical libraries, the slowest city took about 30 seconds. Hardware and numerical libraries can affect timings and rounding.

## Which changes saved track?

I ran the same five inputs with one step removed at a time. Each variant still passed all three tests in all five cities. The totals sum the city lengths reported to one decimal place by the scoring kit. Changes interact, so the savings cannot be added together.

| Step removed | Practice score | Total track (km) | Extra track (km) |
| --- | ---: | ---: | ---: |
| None | 53.3 | 1,875.3 | 0.0 |
| Final adjustment with peaks fixed | 54.1 | 1,908.3 | 33.0 |
| Search over six layouts | 54.2 | 1,907.1 | 31.8 |
| First pass over bends | 53.7 | 1,891.1 | 15.8 |
| Second pass over bends | 53.6 | 1,884.1 | 8.8 |

## Limits

The real network and the subset of peaks near real stations are unknown at design time. Population density is a rough guide to the coverage and redundancy a city needs. A dense centre with unusually direct rail service can defeat that estimate. Terrain, physical barriers, construction costs and actual timetables are outside this model.
