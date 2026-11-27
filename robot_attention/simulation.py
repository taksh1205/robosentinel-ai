"""Small, explicitly hypothetical grid navigation benchmark; no robot control."""

import numpy as np

ACTIONS = (-1, 0, 1)


class Corridor:
    """Agent chooses a lane before encountering the next obstacle row."""

    def __init__(self, seed, length=20):
        self.rng = np.random.default_rng(seed)
        self.length = length
        self.lane = 1
        self.step_number = 0
        self.masks = self.rng.integers(0, 7, size=length)

    def state(self):
        return self.lane, int(self.masks[self.step_number])

    def step(self, action):
        if action not in ACTIONS or self.step_number >= self.length:
            raise ValueError("Invalid action or completed episode")
        previous = self.lane
        self.lane = int(np.clip(self.lane + action, 0, 2))
        collision = bool(int(self.masks[self.step_number]) & (1 << self.lane))
        reward = (-5.0 if collision else 1.0) - 0.1 * abs(previous - self.lane)
        self.step_number += 1
        done = self.step_number == self.length
        return (None if done else self.state()), reward, done, collision


def train_q(episodes=1000, seed=17):
    rng = np.random.default_rng(seed)
    q = np.zeros((3, 7, 3))
    for i in range(episodes):
        env = Corridor(seed + i)
        state = env.state()
        while True:
            epsilon = max(0.05, 0.5 * (1 - i / episodes))
            a = int(rng.integers(3)) if rng.random() < epsilon else int(q[state].argmax())
            nxt, reward, done, _ = env.step(ACTIONS[a])
            q[state + (a,)] += 0.15 * (
                reward + (0 if done else 0.9 * q[nxt].max()) - q[state + (a,)]
            )
            if done:
                break
            state = nxt
    return q


def benchmark(q, seeds=range(10000, 10200)):
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("Empty test seeds")
    output = {}
    for policy in ("stay", "random", "greedy_safe", "q_learning"):
        collisions = steps = 0
        total = 0.0
        for seed in seeds:
            env = Corridor(seed)
            rng = np.random.default_rng(seed + 100000)
            while True:
                lane, mask = env.state()
                if policy == "stay":
                    a = 0
                elif policy == "random":
                    a = int(rng.choice(ACTIONS))
                elif policy == "q_learning":
                    a = ACTIONS[int(q[lane, mask].argmax())]
                else:
                    a = min(
                        ACTIONS,
                        key=lambda a: (bool(mask & (1 << int(np.clip(lane + a, 0, 2)))), abs(a)),
                    )
                _, reward, done, collision = env.step(a)
                total += reward
                collisions += collision
                steps += 1
                if done:
                    break
        output[policy] = {
            "collision_rate": collisions / steps,
            "mean_episode_reward": total / len(seeds),
            "steps": steps,
        }
    return output
