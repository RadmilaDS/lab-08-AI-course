import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return one-step returns in state-by-action order."""
    expected_next_value = (p_next @ v).T
    return np.where(mask, reward + gamma * expected_next_value, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    """Explore among legal orders or choose the best legal order."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Use the observed day's reward and the best legal next action."""
    best_next = q[next_state, mask[next_state]].max()
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
