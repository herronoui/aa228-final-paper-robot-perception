"""AA228 Iteration 5: spatial, finite-horizon POMDP (known waypoint pose).
Place beside iteration4.py. Run: python iteration5.py
Headless tests: python iteration5.py --no-plot
Optional: --horizon 3 --cost 1 --trials 10000 --demo-seed 42
"""
import argparse
import math
import random
from functools import lru_cache
from statistics import mean, stdev
import iteration4 as old

# Same map and observation model as Iteration 4.
POSITIONS = old.VIEWPOINTS
OBSTACLES = tuple(old.OBSTACLES)
PRIOR = tuple(old.PRIORS[o] for o in OBSTACLES)
A, B, C = (POSITIONS[k] for k in ('A', 'B', 'C'))
GOAL = old.GOAL
CRASH = old.CRASH

# All policies share the same physical paths. From B, the robot can
# reach either detour via safe vertical segments at x=3.
PATHS = {
    'A': {r: tuple(p) for r, p in old.ROUTES.items()},
    'B': {
        'shortcut': (B, GOAL),
        'alternative': (B, (3., -2.), (6., -2.), GOAL),
        'safe_detour': (B, (3., 4.), (6., 4.), GOAL),
    },
    'C': {
        'shortcut': (C, A, B, GOAL),
        'alternative': (C, A, (0., -2.), (6., -2.), GOAL),
        'safe_detour': (C, (6., 4.), GOAL),
    },
}
# Optional viewpoint moves are guaranteed safe: no wall or potential
# obstacle intersects them. Route commitments may collide.
NEIGHBORS = {'A': ('B', 'C'), 'B': ('A',), 'C': ('A',)}
MOVE_COST = {(x, y): old.distance(POSITIONS[x], POSITIONS[y])
             for x, ys in NEIGHBORS.items() for y in ys}
ROUTE_DATA = {(x, r): (old.route_length(p),
                       tuple(OBSTACLES.index(o) for o in old.route_obstacles(p)))
              for x, routes in PATHS.items() for r, p in routes.items()}
ACCURACY = {(x, o): old.sensor_accuracy(p, old.OBSTACLES[o])
            for x, p in POSITIONS.items() for o in OBSTACLES}
POLICIES = ('never_look', 'always_look', 'information_gain',
            'greedy_voi', 'pomdp')


def route_cost(x, route, b):
    """Expected *remaining* commitment cost; 40 is terminal crash cost.
    Previously paid movement and sensing costs are added separately.
    """
    length, affected = ROUTE_DATA[x, route]
    free = math.prod(1.0 - b[i] for i in affected)
    return free * length + (1.0 - free) * CRASH


def commit(x, b):
    r = min(PATHS[x], key=lambda r: route_cost(x, r, b))
    return route_cost(x, r, b), ('commit', r)


def observation_branches(x, b, o):
    """Hypothetical reports for the planner. No simulator truth here."""
    q = ACCURACY[x, o]
    if q is None:
        return
    i = OBSTACLES.index(o)
    for z in (0, 1):
        w, p = old.posterior(b[i], z, q)
        if w > 0:
            updated = list(b)
            updated[i] = p
            yield w, tuple(updated), z


@lru_cache(maxsize=None)
def solve(x, b, h, sensing_cost):
    """Exact finite-horizon belief-tree search, no pruning yet.
    h counts optional move/sense actions; commit terminates.
    Returns (expected remaining cost, first action).
    """
    best, action = commit(x, b)
    if h == 0:
        return best, action

    # Evaluate every feasible sensing action and both hypothetical reports.
    for o in OBSTACLES:
        if ACCURACY[x, o] is None:
            continue
        value = sensing_cost + sum(
            w * solve(x, bp, h - 1, sensing_cost)[0]
            for w, bp, _ in observation_branches(x, b, o))
        if value < best - 1e-10:
            best, action = value, ('sense', o)

    # Evaluate every safe viewpoint move. Motion alone gives no observation.
    for y in NEIGHBORS[x]:
        value = MOVE_COST[x, y] + solve(y, b, h - 1, sensing_cost)[0]
        if value < best - 1e-10:
            best, action = value, ('move', y)
    return best, action


def choose(policy, x, b, h, budget, sensing_cost):
    if h == 0 or policy == 'never_look':
        return commit(x, b)[1]
    if policy == 'pomdp':
        return solve(x, b, h, sensing_cost)[1]
    if policy == 'greedy_voi':
        # Replan with lookahead 1, using the same execution budget as POMDP.
        return solve(x, b, 1, sensing_cost)[1]
    # Iteration 4 baselines: at most one reading, then commit.
    if h != budget:
        return commit(x, b)[1]
    visible = [o for o in OBSTACLES if ACCURACY[x, o] is not None]
    if not visible:
        return commit(x, b)[1]
    if policy == 'always_look':
        return 'sense', max(visible, key=lambda o: ACCURACY[x, o])
    if policy == 'information_gain':
        def gain(o):
            i = OBSTACLES.index(o)
            return old.entropy(b[i]) - sum(w * old.entropy(bp[i])
                        for w, bp, _ in observation_branches(x, b, o))
        o = max(visible, key=gain)
        return ('sense', o) if gain(o) > 1e-12 else commit(x, b)[1]
    raise ValueError(policy)


def exact_policy_cost(policy, x, b, h, budget, c):
    kind, target = choose(policy, x, b, h, budget, c)
    if kind == 'commit':
        return route_cost(x, target, b)
    if kind == 'move':
        return MOVE_COST[x, target] + exact_policy_cost(policy, target, b, h-1, budget, c)
    return c + sum(w * exact_policy_cost(policy, x, bp, h-1, budget, c)
                   for w, bp, _ in observation_branches(x, b, target))


def make_world(seed, budget):
    rng = random.Random(seed)
    truth = old.sample_world(old.PRIORS, rng)
    # Common random numbers across policies for matching observations.
    noise = {(x, o, k): rng.random() for x in POSITIONS
             for o in OBSTACLES for k in range(budget)}
    return truth, noise


def execute(policy, truth, noise, budget, c):
    """Only this simulator has hidden truth. Execute one action, then replan."""
    x, b, h = 'A', PRIOR, budget
    total = motion = 0.0
    senses = moves = 0
    counts = {}
    events = []
    while True:
        kind, target = choose(policy, x, b, h, budget, c)
        if kind == 'commit':
            path = PATHS[x][target]
            crash = old.route_collision(path, truth)
            total += CRASH if crash else old.route_length(path)
            events.append(('commit', target, path, b))
            return dict(cost=total, crash=int(crash), senses=senses,
                        moves=moves, motion=motion, events=events, route=target)
        if kind == 'move':
            events.append(('move', target, (POSITIONS[x], POSITIONS[target]), b))
            motion += MOVE_COST[x, target]
            total += MOVE_COST[x, target]
            x = target
            moves += 1
        else:
            key = (x, target)
            k = counts.get(key, 0)
            counts[key] = k + 1
            q = ACCURACY[x, target]
            z = truth[target] if noise[x, target, k] < q else 1 - truth[target]
            i = OBSTACLES.index(target)
            updated = list(b)
            _, updated[i] = old.posterior(b[i], z, q)
            b = tuple(updated)
            events.append(('sense', target, POSITIONS[x], (z, q, b)))
            total += c
            senses += 1
        h -= 1


def test_model():
    for x, routes in PATHS.items():
        for path in routes.values():
            assert path[0] == POSITIONS[x] and path[-1] == GOAL
            assert old.route_is_feasible(path)
    for x, y in MOVE_COST:
        path = (POSITIONS[x], POSITIONS[y])
        assert old.route_is_feasible(path) and not old.route_obstacles(path)
    for x in POSITIONS:
        for o in OBSTACLES:
            if ACCURACY[x, o] is not None:
                branches = list(observation_branches(x, PRIOR, o))
                assert math.isclose(sum(w for w, _, _ in branches), 1.)
                for i, p in enumerate(PRIOR):
                    assert math.isclose(sum(w*bp[i] for w, bp, _ in branches), p)
    assert commit('A', PRIOR) == (14., ('commit', 'safe_detour'))
    assert solve('A', PRIOR, 1, 1.)[1] == ('commit', 'safe_detour')
    v2, a2 = solve('A', PRIOR, 2, 1.)
    assert a2 == ('move', 'B') and v2 < 14.
    assert solve('B', PRIOR, 1, 1.)[1] == ('sense', 'O1')
    assert solve('A', PRIOR, 3, 1.)[0] <= v2 + 1e-9
    # Verify H=1 action costs against the existing Iteration 4 planner.
    _, old_scores, _ = old.choose_policies(old.START, old.PRIORS, 1.)
    assert math.isclose(solve('A', PRIOR, 1, 1.)[0], min(old_scores.values()))
    # Controlled outcomes: same policy moves/senses, then reacts to actual z.
    for blocked in (0, 1):
        truth = {'O1': blocked, 'O2': 0}
        noise = {(x, o, k): 0.0 for x in POSITIONS for o in OBSTACLES for k in range(2)}
        result = execute('pomdp', truth, noise, 2, 1.)
        assert result['moves'] == result['senses'] == 1
        assert result['route'] == ('safe_detour' if blocked else 'shortcut')
        assert result['crash'] == 0
        assert math.isclose(result['cost'], 15. if blocked else 7.)
    print('All Iteration 5 model and sequential decision tests passed!')
    print(f'Controlled case (cost=1): H=1 -> commit, J=14.0000; H=2 -> move B, J={v2:.4f}')


def experiment(budget, c, trials, seed):
    rng = random.Random(seed)
    data = {p: [] for p in POLICIES}
    for _ in range(trials):
        truth, noise = make_world(rng.randrange(2**32), budget)
        for p in POLICIES:
            data[p].append(execute(p, truth, noise, budget, c))
    summary = {}
    print(f'\nHorizon={budget} | sensing cost={c:g} | matched trials={trials}')
    print(f'{"Policy":20s} {"First action":22s} {"Exact J":>9s} {"MC J":>9s} {"Crash %":>9s} {"Senses":>8s} {"Moves":>8s}')
    for p, rows in data.items():
        expected = exact_policy_cost(p, 'A', PRIOR, budget, budget, c)
        costs = [r['cost'] for r in rows]
        mc = mean(costs)
        se = stdev(costs)/math.sqrt(trials)
        crash = 100*mean(r['crash'] for r in rows)
        senses, moves = mean(r['senses'] for r in rows), mean(r['moves'] for r in rows)
        action = ' '.join(choose(p, 'A', PRIOR, budget, budget, c))
        print(f'{p:20s} {action:22s} {expected:9.4f} {mc:9.4f} {crash:9.2f} {senses:8.3f} {moves:8.3f}')
        if abs(mc-expected) > 4*se + .01:
            print('  WARNING: MC differs from prediction by >4 standard errors; investigate.')
        summary[p] = dict(exact=expected, mc=mc, se=se, crash=crash, senses=senses, moves=moves)
    assert math.isclose(summary['pomdp']['exact'], solve('A', PRIOR, budget, c)[0])
    assert summary['pomdp']['exact'] <= min(v['exact'] for v in summary.values()) + 1e-9
    diffs = [g['cost']-p['cost'] for g,p in zip(data['greedy_voi'], data['pomdp'])]
    delta, err = mean(diffs), 1.96*stdev(diffs)/math.sqrt(trials)
    print(f'Paired MC savings vs greedy: {delta:.4f} (approx. 95% CI [{delta-err:.4f}, {delta+err:.4f}])')
    return summary


def plot_results(summary, budget, c):
    import matplotlib.pyplot as plt
    labels = ['Never', 'Always', 'IG', 'Greedy VOI', f'POMDP H={budget}']
    x = list(range(len(POLICIES)))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax.bar([i-.18 for i in x], [summary[p]['exact'] for p in POLICIES], .36, label='Exact')
    ax.bar([i+.18 for i in x], [summary[p]['mc'] for p in POLICIES], .36,
           yerr=[1.96*summary[p]['se'] for p in POLICIES], capsize=3, label='MC ± 95% CI')
    ax.set_ylabel('Expected total cost')
    ax.set_xticks(x, labels, rotation=20)
    ax.legend()
    ax2.bar(x, [summary[p]['crash'] for p in POLICIES])
    ax2.set_ylabel('Collision rate (%)')
    ax2.set_xticks(x, labels, rotation=20)
    fig.suptitle(f'Iteration 5 | H={budget} | sensing cost={c:g}')
    fig.tight_layout()


def trajectory(result, truth):
    """Replay actual actions with uniform spatial steps and sensing pauses."""
    frames = [(A, 'Start', PRIOR)]
    for kind, target, path, details in result['events']:
        if kind == 'sense':
            z, q, b = details
            for _ in range(18):
                frames.append((path, f'Sensing {target} (q={q:.2f})', frames[-1][2]))
            for _ in range(15):
                frames.append((path, f'{target} reports {"blocked" if z else "free"}', b))
            continue
        b = details
        hit = False
        message = f'Move to viewpoint {target}' if kind == 'move' else f'Commit: {target}'
        for a, end in zip(path, path[1:]):
            steps = max(1, math.ceil(old.distance(a, end)/.075))
            for i in range(1, steps+1):
                t = i/steps
                p = (a[0]+t*(end[0]-a[0]), a[1]+t*(end[1]-a[1]))
                frames.append((p, message, b))
                if kind == 'commit' and any(truth[o] and old.distance(p, old.OBSTACLES[o]) <= old.OBSTACLE_RADIUS for o in OBSTACLES):
                    hit = True
                    break
            if hit:
                break
    p, _, b = frames[-1]
    outcome = 'COLLISION' if result['crash'] else 'GOAL REACHED'
    frames.append((p, f'{outcome} | Cost={result["cost"]:.2f}', b))
    return frames


def animate(budget, c, seed):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    truth, noise = make_world(seed, budget)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    artists = []
    for ax, policy in zip(axes.flat, POLICIES):
        result = execute(policy, truth, noise, budget, c)
        for path in PATHS['A'].values():
            xs, ys = zip(*path)
            ax.plot(xs, ys, '--', color='0.75', lw=1.5)
        for path in PATHS['B'].values():
            xs, ys = zip(*path)
            ax.plot(xs, ys, ':', color='0.8', lw=1)
        ax.plot([old.WALL_X]*2, [old.WALL_Y_MIN, old.WALL_Y_MAX], color='black', lw=5)
        for label, (x,y) in POSITIONS.items():
            ax.plot(x,y,'o',color='0.6',ms=4)
            ax.text(x-.18,y+.22,label,fontsize=9)
        for o,(x,y) in old.OBSTACLES.items():
            ax.plot(x,y,marker='x' if truth[o] else 'o',color='red' if truth[o] else 'green',ms=9)
            ax.text(x+.12,y+.15,o,fontsize=9)
        ax.plot(*GOAL,'g*',ms=12)
        bot, = ax.plot([A[0]],[A[1]],'bo',ms=8)
        trail, = ax.plot([],[],color='tab:blue',lw=2)
        title = ax.set_title(policy,fontsize=10)
        belief = ax.text(.02,.02,'',transform=ax.transAxes,fontsize=9,
                         bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        ax.set(xlim=(-.6,6.6),ylim=(-2.6,4.6),aspect='equal')
        ax.grid(alpha=.2)
        artists.append((bot,trail,title,belief,policy,trajectory(result,truth)))
    axes.flat[-1].axis('off')
    axes.flat[-1].text(.05,.7,'Blue: robot and executed path\nRed X: actual blockage\nGreen dot: free obstacle\nStar: goal\nA/B/C: viewpoints\n\nGround truth is viewer-only.',transform=axes.flat[-1].transAxes,fontsize=12,va='top')
    def update(frame):
        for bot,trail,title,belief,policy,frames in artists:
            i = min(frame,len(frames)-1)
            p, msg, b = frames[i]
            bot.set_data([p[0]],[p[1]])
            xs,ys = zip(*(f[0] for f in frames[:i+1]))
            trail.set_data(xs,ys)
            title.set_text(f'{policy}\n{msg}')
            belief.set_text(' | '.join(f'{o}: {v:.2f}' for o,v in zip(OBSTACLES,b)))
        return []
    fig.suptitle(f'Iteration 5: sequential decisions | H={budget} | shared world seed={seed}')
    fig.tight_layout(rect=(0,0,1,.95))
    return FuncAnimation(fig,update,frames=max(len(a[-1]) for a in artists)+45,
                         interval=35,repeat=True,blit=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--horizon',type=int,default=2,choices=(1,2,3,4))
    ap.add_argument('--cost',type=float,default=1.)
    ap.add_argument('--trials',type=int,default=10000)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--demo-seed',type=int,default=42)
    ap.add_argument('--no-plot',action='store_true')
    a = ap.parse_args()
    if not math.isfinite(a.cost) or a.cost < 0 or a.trials < 2:
        ap.error('Cost must be finite and nonnegative; trials must be >=2.')
    test_model()
    print('\nExact POMDP lookahead comparison:')
    for h in range(1, max(3,a.horizon)+1):
        value, action = solve('A', PRIOR, h, a.cost)
        print(f'H={h}: {" ".join(action):22s} J={value:.4f}')
    summary = experiment(a.horizon,a.cost,a.trials,a.seed)
    if not a.no_plot:
        import matplotlib.pyplot as plt
        plot_results(summary,a.horizon,a.cost)
        animation = animate(a.horizon,a.cost,a.demo_seed)
        plt.show()


if __name__ == '__main__':
    main()
#teration 5 assumes known waypoint positions, independent obstacle states,
# predefined paths and guaranteed-safe viewpoint movements. 
# I added feasible connecting paths from B and accounted for previously
# incurred movement costs separately. The numerical tests and animation
# rendering passed in my environment, although I haven't tested 
# the interactive GUI on your Windows machine.