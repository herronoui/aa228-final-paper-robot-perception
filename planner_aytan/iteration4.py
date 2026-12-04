import math
import random
from statistics import mean, stdev
import sys
# ------------------------------
# 2D environment
# ------------------------------

START = (0.0, 0.0)
GOAL = (6.0, 0.0)

VIEWPOINTS = {
    "A": START,
    "B": (3.0, 0.0),
    "C": (0.0, 4.0)
}

OBSTACLE = (4.0, 0.0)

# Known vertical wall
WALL_X = 2.0
WALL_Y_MIN = 1.0
WALL_Y_MAX = 3.0

SENSOR_RANGE = 6.0


def distance(a, b):
    return math.hypot(b[0] - a[0],
                      b[1] - a[1])


def line_of_sight(position, target):
    x1, y1 = position
    x2, y2 = target

    # Check intersection with vertical wall
    if x1 == x2:
        if x1 != WALL_X:
            return True
        return (max(y1, y2) < WALL_Y_MIN
                or min(y1, y2) > WALL_Y_MAX)

    t = (WALL_X - x1) / (x2 - x1)

    if 0 <= t <= 1:
        y = y1 + t * (y2 - y1)

        if WALL_Y_MIN <= y <= WALL_Y_MAX:
            return False

    return True


def sensor_accuracy(position, target):
    d = distance(position, target)

    # Outside sensor range
    if d > SENSOR_RANGE:
        return None

    # Occluded by a known wall
    if not line_of_sight(position, target):
        return None

    # Accuracy decreases with distance
    q = 0.5 + 0.45 * math.exp(-d / 3.0)

    return q


def test_sensor():
    for name, position in VIEWPOINTS.items():
        d = distance(position, OBSTACLE)
        q = sensor_accuracy(position, OBSTACLE)

        print(f"\nViewpoint {name}")
        print(f"Position: {position}")
        print(f"Distance: {d:.2f} m")
        print(f"Visible: {line_of_sight(position, OBSTACLE)}")

        if q is None:
            print("No valid observation")
        else:
            print(f"Sensor accuracy: {q:.3f}")

    # Automated checks
    qa = sensor_accuracy(VIEWPOINTS["A"], OBSTACLE)
    qb = sensor_accuracy(VIEWPOINTS["B"], OBSTACLE)
    qc = sensor_accuracy(VIEWPOINTS["C"], OBSTACLE)

    assert 0.5 <= qa < qb <= 1.0
    assert qc is None
    assert sensor_accuracy((-10, 0), OBSTACLE) is None

    print("\nAll sensor tests passed!")


# ------------------------------
# Spatial routes and obstacles
# ------------------------------

OBSTACLES = {
    "O1": (4.0, 0.0),
    "O2": (4.0, -2.0)
}

PRIORS = {
    "O1": 0.30,
    "O2": 0.18
}

ROUTES = {
    "shortcut": [
        START,
        (3.0, 0.0),
        GOAL
    ],

    "alternative": [
        START,
        (0.0, -2.0),
        (6.0, -2.0),
        GOAL
    ],

    "safe_detour": [
        START,
        (0.0, 4.0),
        (6.0, 4.0),
        GOAL
    ]
}

CRASH = 40.0
OBSTACLE_RADIUS = 0.2


def route_length(path):
    return sum(
        distance(a, b)
        for a, b in zip(path, path[1:])
    )


def route_is_feasible(path):
    # Check every segment against known walls
    return all(
        line_of_sight(a, b)
        for a, b in zip(path, path[1:])
    )


def point_segment_distance(p, a, b):
    # Distance from a point to a path segment
    dx = b[0] - a[0]
    dy = b[1] - a[1]

    length_squared = dx**2 + dy**2

    if length_squared == 0:
        return distance(p, a)

    t = (
        (p[0] - a[0]) * dx +
        (p[1] - a[1]) * dy
    ) / length_squared

    t = max(0.0, min(1.0, t))

    closest = (
        a[0] + t * dx,
        a[1] + t * dy
    )

    return distance(p, closest)


def route_obstacles(path):
    affected = []

    for name, position in OBSTACLES.items():
        for a, b in zip(path, path[1:]):
            if point_segment_distance(
                position, a, b
            ) <= OBSTACLE_RADIUS:

                affected.append(name)
                break

    return affected


def route_blockage_probability(path, beliefs):
    # Assuming independent obstacle states
    probability_free = 1.0

    for obstacle in route_obstacles(path):
        probability_free *= (
            1.0 - beliefs[obstacle]
        )

    return 1.0 - probability_free


def expected_route_cost(path, beliefs):
    p = route_blockage_probability(path, beliefs)
    length = route_length(path)

    return (1.0 - p) * length + p * CRASH


def route_collision(path, truth):
    # Only the simulator should access truth
    return any(
        truth[obstacle]
        for obstacle in route_obstacles(path)
    )


def test_routes():
    print("\n--- SPATIAL ROUTE TEST ---")

    for name, path in ROUTES.items():
        print(f"\nRoute: {name}")
        print(f"Length: {route_length(path):.2f}")
        print(f"Feasible: {route_is_feasible(path)}")
        print(f"Obstacles: {route_obstacles(path)}")
        print(
            f"P(blocked): "
            f"{route_blockage_probability(path, PRIORS):.2f}"
        )
        print(
            f"Expected cost: "
            f"{expected_route_cost(path, PRIORS):.2f}"
        )

        assert route_is_feasible(path)

    assert math.isclose(
        route_length(ROUTES["shortcut"]), 6.0
    )

    assert math.isclose(
        route_length(ROUTES["alternative"]), 10.0
    )

    assert math.isclose(
        route_length(ROUTES["safe_detour"]), 14.0
    )

    assert route_obstacles(
        ROUTES["shortcut"]
    ) == ["O1"]

    assert route_obstacles(
        ROUTES["alternative"]
    ) == ["O2"]

    assert route_obstacles(
        ROUTES["safe_detour"]
    ) == []

    # A path crossing the known wall
    assert not route_is_feasible([
        (0.0, 2.0),
        (4.0, 2.0)
    ])

    # Hidden ground truth for testing collisions
    truth = {"O1": True, "O2": False}

    assert route_collision(
        ROUTES["shortcut"], truth
    )

    assert not route_collision(
        ROUTES["alternative"], truth
    )

    assert not route_collision(
        ROUTES["safe_detour"], truth
    )

    best = min(
        ROUTES,
        key=lambda name: expected_route_cost(
            ROUTES[name], PRIORS
        )
    )

    assert best == "safe_detour"

    print(f"\nBest route without sensing: {best}")
    print("All spatial route tests passed!")


# Part 3 

# ------------------------------
# Hidden states and observations
# ------------------------------

def sample_world(priors, rng):
    # Ground truth: accessible only to simulator
    return {
        name: int(rng.random() < p)
        for name, p in priors.items()
    }


def observe(position, obstacle, truth, rng):
    # Actual noisy sensor measurement
    q = sensor_accuracy(
        position, OBSTACLES[obstacle]
    )

    if q is None:
        return None

    actual = truth[obstacle]

    if rng.random() < q:
        return actual

    return 1 - actual


def posterior(p, z, q):
    # Same Bayesian update as Iteration 3
    if z is None:
        return 1.0, p

    l1 = q if z == 1 else 1 - q
    l0 = 1 - q if z == 1 else q

    w = p * l1 + (1 - p) * l0

    post = p * l1 / w if w else p

    return w, post


def update_beliefs(beliefs, position, obstacle, z):
    # Planner receives measurement, not ground truth
    updated = beliefs.copy()

    q = sensor_accuracy(
        position, OBSTACLES[obstacle]
    )

    if q is None or z is None:
        return updated

    _, updated[obstacle] = posterior(
        beliefs[obstacle], z, q
    )

    return updated


def test_perception():
    print("\n--- SPATIAL PERCEPTION TEST ---")

    for name, position in VIEWPOINTS.items():
        print(f"\nViewpoint {name}")

        for z in [0, 1]:
            updated = update_beliefs(
                PRIORS, position, "O1", z
            )

            report = "free" if z == 0 else "blocked"

            print(
                f"Hypothetical report: {report} | "
                f"Prior: {PRIORS['O1']:.4f} | "
                f"Posterior: {updated['O1']:.4f}"
            )

            # Observing O1 must not change O2
            assert updated["O2"] == PRIORS["O2"]

    # Verify sensor influence
    a_free = update_beliefs(
        PRIORS, VIEWPOINTS["A"], "O1", 0
    )

    b_free = update_beliefs(
        PRIORS, VIEWPOINTS["B"], "O1", 0
    )

    assert b_free["O1"] < a_free["O1"]
    assert a_free["O1"] < PRIORS["O1"]

    # No observation through the wall
    c = update_beliefs(
        PRIORS, VIEWPOINTS["C"], "O1", None
    )

    assert c == PRIORS

    # Verify Bayes probability normalization
    for position in [
        VIEWPOINTS["A"], VIEWPOINTS["B"]
    ]:
        q = sensor_accuracy(
            position, OBSTACLES["O1"]
        )

        w0, p0 = posterior(0.3, 0, q)
        w1, p1 = posterior(0.3, 1, q)

        assert math.isclose(w0 + w1, 1.0)

        assert math.isclose(
            w0 * p0 + w1 * p1, 0.3
        )

    # Verify actual simulated sensor reliability
    rng = random.Random(42)
    trials = 10000

    print("\n--- SENSOR MONTE CARLO TEST ---")

    for name in ["A", "B"]:
        position = VIEWPOINTS[name]

        correct = 0

        for _ in range(trials):
            truth = sample_world(PRIORS, rng)

            z = observe(
                position, "O1", truth, rng
            )

            correct += int(z == truth["O1"])

        measured_q = correct / trials

        expected_q = sensor_accuracy(
            position, OBSTACLES["O1"]
        )

        print(
            f"Viewpoint {name}: "
            f"Expected q={expected_q:.3f} | "
            f"Measured q={measured_q:.3f}"
        )

        assert abs(measured_q - expected_q) < 0.02

    # Occluded observations must return None
    truth = sample_world(PRIORS, rng)

    assert observe(
        VIEWPOINTS["C"], "O1", truth, rng
    ) is None

    # Prior dictionary must remain unchanged
    assert PRIORS == {"O1": 0.30, "O2": 0.18}

    print("\nAll spatial perception tests passed!")
 
 # we established bayesian belief update and planner



# adding step 4 

# ------------------------------
# Spatial decision-aware policies
# ------------------------------

SENSING_COST = 1.0


def entropy(p):
    if p == 0 or p == 1:
        return 0.0

    return (
        -p * math.log2(p)
        - (1 - p) * math.log2(1 - p)
    )


def best_route(beliefs):
    costs = {
        name: expected_route_cost(path, beliefs)
        for name, path in ROUTES.items()
        if route_is_feasible(path)
    }

    best = min(costs, key=costs.get)

    return best, costs[best]


def action_scores(position, beliefs, sensing_cost):
    _, base_cost = best_route(beliefs)

    costs = {None: base_cost}
    gains = {None: 0.0}

    for obstacle in OBSTACLES:

        q = sensor_accuracy(
            position, OBSTACLES[obstacle]
        )

        # Invisible obstacles cannot be sensed
        if q is None:
            continue

        p = beliefs[obstacle]

        expected_cost = 0.0
        expected_entropy = 0.0

        # Predict both possible measurements
        for z in [0, 1]:

            w, post = posterior(p, z, q)

            updated = beliefs.copy()
            updated[obstacle] = post

            _, future_cost = best_route(updated)

            expected_cost += w * future_cost
            expected_entropy += w * entropy(post)

        costs[obstacle] = (
            sensing_cost + expected_cost
        )

        gains[obstacle] = max(
            0.0, entropy(p) - expected_entropy
        )

    return costs, gains


def choose_policies(position, beliefs, sensing_cost):
    costs, gains = action_scores(
        position, beliefs, sensing_cost
    )

    visible = [
        obstacle for obstacle in costs
        if obstacle is not None
    ]

    # Always sense the most accurately visible obstacle
    always_action = max(
        visible,
        key=lambda obstacle: sensor_accuracy(
            position, OBSTACLES[obstacle]
        ),
        default=None
    )

    return {
        "never_look": None,

        "always_look": always_action,

        "information_gain": max(
            gains, key=gains.get
        ),

        "control_value": min(
            costs, key=costs.get
        )
    }, costs, gains


def test_policies():
    print("\n--- DECISION-AWARE POLICY TEST ---")

    for c in [1.0, 0.2]:

        actions, costs, gains = choose_policies(
            START, PRIORS, c
        )

        print(f"\nSensing cost: {c:.2f}")

        print("\nAvailable actions:")

        for action in costs:

            label = (
                "skip" if action is None
                else f"sense {action}"
            )

            print(
                f"{label:12s} | "
                f"Expected J={costs[action]:.4f} | "
                f"IG={gains[action]:.4f}"
            )

        print("\nPolicy decisions:")

        for policy, action in actions.items():

            label = (
                "skip" if action is None
                else f"sense {action}"
            )

            print(
                f"{policy:20s} | "
                f"{label:10s} | "
                f"J={costs[action]:.4f}"
            )

        # Control-value must minimize expected cost
        assert math.isclose(
            costs[actions["control_value"]],
            min(costs.values())
        )

        if c == 1.0:
            assert actions["control_value"] is None

        if c == 0.2:
            assert actions["control_value"] == "O1"

    # Occluded obstacles must not be sensing candidates
    costs, _ = action_scores(
        VIEWPOINTS["C"], PRIORS, 1.0
    )

    assert "O1" not in costs

    # Planning must not modify the original beliefs
    assert PRIORS == {"O1": 0.30, "O2": 0.18}

    print("\nAll decision-aware policy tests passed!")



# adding part 5



# ------------------------------
# Policy execution and evaluation
# ------------------------------

def execute_policy(action, beliefs, truth,
                   sensing_cost, sensor_seeds):

    updated = beliefs.copy()
    report = None
    paid_cost = 0.0

    # Execute actual sensing action
    if action is not None:

        rng = random.Random(sensor_seeds[action])

        report = observe(
            START, action, truth, rng
        )

        updated = update_beliefs(
            beliefs, START, action, report
        )

        paid_cost = sensing_cost

    # Select route using updated beliefs
    route, predicted_cost = best_route(updated)

    path = ROUTES[route]

    # Simulator evaluates actual outcome
    crash = route_collision(path, truth)

    travel_cost = (
        CRASH if crash else route_length(path)
    )

    return {
        "cost": travel_cost + paid_cost,
        "crash": int(crash),
        "sensed": int(action is not None),
        "route": route,
        "report": report
    }


def experiment(sensing_cost, trials=10000,
               seed=42):

    actions, exact_costs, _ = choose_policies(
        START, PRIORS, sensing_cost
    )

    rng = random.Random(seed)

    results = {
        policy: []
        for policy in actions
    }

    for _ in range(trials):

        # Shared hidden world for all policies
        truth = sample_world(PRIORS, rng)

        # Shared sensor randomness
        sensor_seeds = {
            obstacle: rng.randrange(2**32)
            for obstacle in OBSTACLES
        }

        for policy, action in actions.items():

            result = execute_policy(
                action,
                PRIORS,
                truth,
                sensing_cost,
                sensor_seeds
            )

            results[policy].append(result)

    summary = {}

    print(
        f"\n--- MONTE CARLO: "
        f"SENSING COST = {sensing_cost} ---"
    )

    print(
        f"{'Policy':20s} "
        f"{'Exact J':>9s} "
        f"{'MC J':>9s} "
        f"{'Crash %':>9s} "
        f"{'Sense %':>9s}"
    )

    for policy, rows in results.items():

        action = actions[policy]

        exact = exact_costs[action]

        samples = [r["cost"] for r in rows]

        mc = mean(samples)

        crash_rate = 100 * mean(
            r["crash"] for r in rows
        )

        sense_rate = 100 * mean(
            r["sensed"] for r in rows
        )

        se = stdev(samples) / math.sqrt(trials)

        summary[policy] = {
            "exact": exact,
            "mc": mc,
            "crash": crash_rate,
            "sense": sense_rate
        }

        print(
            f"{policy:20s} "
            f"{exact:9.4f} "
            f"{mc:9.4f} "
            f"{crash_rate:9.2f} "
            f"{sense_rate:9.2f}"
        )

        # Verify agreement with theoretical cost
        assert abs(mc - exact) <= 4 * se + 0.01

    print("\nAll Monte Carlo tests passed!")

    return summary



# visualization 

def plot_environment():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    # Candidate routes
    for name, path in ROUTES.items():

        xs, ys = zip(*path)

        ax.plot(
            xs, ys, "-o",
            label=(
                f"{name}: "
                f"{route_length(path):.1f} m"
            )
        )

    # Known wall
    ax.plot(
        [WALL_X, WALL_X],
        [WALL_Y_MIN, WALL_Y_MAX],
        color="black",
        linewidth=7,
        label="Known wall"
    )

    # Potential obstacle locations
    for name, (x, y) in OBSTACLES.items():

        ax.scatter(
            x, y,
            color="red",
            marker="x",
            s=120
        )

        ax.text(
            x + 0.15, y + 0.15,
            f"{name}: p={PRIORS[name]}"
        )

    # Sensing viewpoints
    for name, (x, y) in VIEWPOINTS.items():

        ax.scatter(x, y, color="blue", s=60)
        ax.text(x - 0.2, y + 0.2, name)

    ax.scatter(*START, color="blue", s=100)
    ax.scatter(*GOAL, color="green", s=150,
               marker="*")

    ax.set_title(
        "Iteration 4: Spatial Decision-Aware Perception"
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()


def plot_results(results):
    import matplotlib.pyplot as plt

    policies = list(results)

    exact = [
        results[p]["exact"] for p in policies
    ]

    mc = [
        results[p]["mc"] for p in policies
    ]

    x = list(range(len(policies)))

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        [i - 0.18 for i in x],
        exact, width=0.36,
        label="Theoretical cost"
    )

    ax.bar(
        [i + 0.18 for i in x],
        mc, width=0.36,
        label="Monte Carlo cost"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=15)
    ax.set_ylabel("Average total cost")
    ax.set_title("Policy Performance Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

#live simulation added

def animate_simulation(sensing_cost=1.0, seed=42):

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    rng = random.Random(seed)

    truth = sample_world(PRIORS, rng)

    sensor_seeds = {
        o: rng.randrange(2**32)
        for o in OBSTACLES
    }

    actions, _, _ = choose_policies(
        START, PRIORS, sensing_cost
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8)
    )

    robots = []

    for ax, (policy, action) in zip(
        axes.flat, actions.items()
    ):

        result = execute_policy(
            action, PRIORS, truth,
            sensing_cost, sensor_seeds
        )

        # Draw candidate paths
        for path in ROUTES.values():
            xs, ys = zip(*path)
            ax.plot(xs, ys, "--",
                    color="gray", alpha=0.5)

        # Draw known wall
        ax.plot(
            [WALL_X, WALL_X],
            [WALL_Y_MIN, WALL_Y_MAX],
            color="black", linewidth=6
        )

        # Draw actual obstacle states
        # Ground truth is visible to viewer only
        for o, (x, y) in OBSTACLES.items():

            ax.scatter(
                x, y,
                color="red" if truth[o] else "green",
                marker="x" if truth[o] else "o",
                s=90
            )

            ax.text(x + 0.1, y + 0.15, o)

        ax.scatter(*GOAL, marker="*",
                   color="green", s=150)

        path = ROUTES[result["route"]]

        # Generate robot movement along path
        positions = [path[0]]
        collided = False

        for a, b in zip(path, path[1:]):

            steps = max(
                1, math.ceil(distance(a, b) / 0.05)
            )

            for i in range(1, steps + 1):

                t = i / steps

                p = (
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1])
                )

                positions.append(p)

                # Stop movement at an actual blockage
                if any(
                    truth[o] and
                    distance(p, OBSTACLES[o])
                    <= OBSTACLE_RADIUS
                    for o in OBSTACLES
                ):
                    collided = True
                    break

            if collided:
                break

        # Show sensing as a short pause
        wait = 20 if action is not None else 0

        trajectory = (
            [START] * wait + positions
        )

        robot, = ax.plot(
            [START[0]], [START[1]],
            "bo", markersize=10
        )

        trail, = ax.plot(
            [], [], color="blue", linewidth=2
        )

        status = ax.set_title(policy)

        ax.set_xlim(-0.7, 6.7)
        ax.set_ylim(-2.7, 4.7)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)

        robots.append((
            robot, trail, status,
            trajectory, result,
            policy, action, wait
        ))

    def update(frame):

        for (robot, trail, status, trajectory,
             result, policy, action, wait) in robots:

            i = min(frame, len(trajectory) - 1)

            x, y = trajectory[i]

            robot.set_data([x], [y])

            xs, ys = zip(*trajectory[:i+1])
            trail.set_data(xs, ys)

            if frame < wait:

                message = f"Sensing {action}"

            elif frame >= len(trajectory) - 1:

                outcome = (
                    "COLLISION" if result["crash"]
                    else "GOAL REACHED"
                )

                message = (
                    f"{outcome} | "
                    f"Cost={result['cost']:.2f}"
                )

            else:

                message = (
                    f"Following {result['route']}"
                )

            status.set_text(
                f"{policy}\n{message}"
            )

        return []

    frames = max(
        len(r[3]) for r in robots
    ) + 40

    fig.suptitle(
        f"Iteration 4: Live Simulation | "
        f"Sensing cost = {sensing_cost}"
    )

    plt.tight_layout(rect=(0, 0, 1, 0.95))

    return FuncAnimation(
        fig, update,
        frames=frames,
        interval=30,
        repeat=True,
        blit=False
    )



if __name__ == "__main__":
    test_sensor()
    test_routes()
    test_perception()
    test_policies()
    results_high = experiment(1.0)
    results_low  = experiment(0.2)

    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        plot_environment()
        plot_results(results_high)
        plot_results(results_low)
        
        animation = animate_simulation(
            sensing_cost = 1.0,
            seed = 42
        )
        plt.show()


        #this result is not necessarily the best as can be seen from the live simulation
        # the result of "always looking" and "never looking" was
        # faster and cost was lower (sensing cost). So not the best in all situations.
        # switching to iteration5.py - new one