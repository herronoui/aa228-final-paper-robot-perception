"""AA228 Iteration 6: certified finite-horizon branch-and-bound.
Place beside iteration4.py and iteration5.py. Run python iteration6.py.
Same map, sensor, actions and cost as iteration5. No ground truth in planner.
"""
import argparse
import itertools
import math
import time
from functools import lru_cache
from statistics import median
import iteration5 as m

WORLDS = tuple(itertools.product((0, 1), repeat=len(m.OBSTACLES)))

@lru_cache(None)
def oracle_world(x, h, world):
    # Optimistic relaxation: hidden blockage is revealed for free.
    # At most h safe moves, then commit. No sensing is necessary.
    best = min(m.CRASH if any(world[i] for i in affected) else length
               for (loc, _), (length, affected) in m.ROUTE_DATA.items()
               if loc == x)
    if h:
        best = min(best, *(m.MOVE_COST[x, y] + oracle_world(y, h-1, world)
                           for y in m.NEIGHBORS[x]))
    return best


def oracle_bound(x, b, h):
    return sum(math.prod(p if v else 1-p for p, v in zip(b, world))
               * oracle_world(x, h, world) for world in WORLDS)


class Planner:
    def __init__(self, prune):
        self.prune = prune
        self.cache = {}
        self.nodes = self.hits = self.pruned = self.branches = 0

    def solve(self, x, b, h, c):
        key = (x, b, h, c)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.nodes += 1
        best, action = m.commit(x, b)
        if h:
            # Same action order and tie-breaking as Iteration 5.
            for o in m.OBSTACLES:
                if m.ACCURACY[x, o] is None:
                    continue
                self.branches += 1
                if self.prune:
                    # Oracle already knows every obstacle, so the expected
                    # relaxed value is unchanged by a noisy reading.
                    lower = c + oracle_bound(x, b, h-1)
                    if lower >= best + 1e-10:
                        self.pruned += 1
                        continue
                value = c + sum(w*self.solve(x, bp, h-1, c)[0]
                                for w, bp, _ in m.observation_branches(x, b, o))
                if value < best - 1e-10:
                    best, action = value, ('sense', o)
            for y in m.NEIGHBORS[x]:
                self.branches += 1
                move = m.MOVE_COST[x, y]
                if self.prune and move + oracle_bound(y, b, h-1) >= best + 1e-10:
                    self.pruned += 1
                    continue
                value = move + self.solve(y, b, h-1, c)[0]
                if value < best - 1e-10:
                    best, action = value, ('move', y)
        self.cache[key] = (best, action)
        return best, action


def verify(max_h):
    beliefs = [m.PRIOR, (0.05, 0.8), (0.5, 0.5), (0.9, 0.1), (0., 1.)]
    n = 0
    for x in m.POSITIONS:
        for b in beliefs:
            for c in (0., .2, 1., 3.):
                for h in range(max_h+1):
                    ref = m.solve(x, b, h, c)
                    exact = Planner(False).solve(x, b, h, c)
                    pruned = Planner(True).solve(x, b, h, c)
                    assert math.isclose(exact[0], ref[0], abs_tol=1e-9)
                    assert math.isclose(pruned[0], ref[0], abs_tol=1e-9)
                    assert oracle_bound(x,b,h) <= ref[0]+1e-9
                    n += 1
    assert Planner(True).solve('A',m.PRIOR,2,1.)[1] == ('move','B')
    print(f'All {n} optimal-cost and bound checks passed; move-to-B preserved.')


def benchmark(h,c,repeats):
    rows=[]
    for prune in (False, True):
        times=[]
        for _ in range(repeats):
            oracle_world.cache_clear()  # Include oracle setup in bounded timings.
            planner=Planner(prune)
            t=time.perf_counter()
            value,action=planner.solve('A',m.PRIOR,h,c)
            times.append((time.perf_counter()-t)*1000)
        rows.append(dict(value=value, action=action, nodes=planner.nodes,
                         hits=planner.hits, pruned=planner.pruned,
                         branches=planner.branches, ms=median(times)))
    assert math.isclose(rows[0]['value'], rows[1]['value'], abs_tol=1e-9)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--max-horizon',type=int,default=5,choices=range(2,7))
    ap.add_argument('--cost',type=float,default=1.)
    ap.add_argument('--repeats',type=int,default=5)
    ap.add_argument('--no-plot',action='store_true')
    args=ap.parse_args()
    if not math.isfinite(args.cost) or args.cost<0 or args.repeats<1:
        ap.error('Cost must be finite and nonnegative; repeats must be positive.')
    m.test_model()
    verify(min(args.max_horizon,4))
    print('\nCold-cache planning benchmark (same horizon, same action order)')
    print(' H  Exact J   Pruned J  Exact nodes  Bound nodes  Pruned branches  Exact ms  Bound ms')
    hs=list(range(1,args.max_horizon+1)); results=[]
    for h in hs:
        e,p=benchmark(h,args.cost,args.repeats); results.append((e,p))
        print(f'{h:2d} {e["value"]:8.4f} {p["value"]:10.4f} {e["nodes"]:12d} {p["nodes"]:12d} {p["pruned"]:16d} {e["ms"]:9.3f} {p["ms"]:9.3f}')
    if not args.no_plot:
        import matplotlib.pyplot as plt
        for field,label in [('nodes','Unique belief states evaluated'),('ms','Median planning time (ms)')]:
            fig,ax=plt.subplots()
            ax.plot(hs,[r[0][field] for r in results],'-o',label='Exact POMDP')
            ax.plot(hs,[r[1][field] for r in results],'-o',label='Bounded POMDP')
            ax.set(xlabel='Planning horizon',ylabel=label,xticks=hs)
            ax.grid(alpha=.25);ax.legend();fig.tight_layout()
        plt.show()

if __name__=='__main__':
    main()
