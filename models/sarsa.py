import numpy as np
from tqdm import tqdm
from util import epsilon_greedy_policy


def train_sarsa(
        n_training_episodes,
        min_epsilon,
        max_epsilon,
        decay_rate,
        env,
        max_steps,
        gamma,
        learning_rate,
        Qtable,
):

    episode_returns = []
    for episode in tqdm(range(n_training_episodes)):
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

        state, info = env.reset()
        action = epsilon_greedy_policy(Qtable, state, epsilon, env)
        episode_return = 0.0

        for step in range(max_steps):
            next_state, reward, terminated, truncated, info = env.step(action)
            next_action = epsilon_greedy_policy(Qtable, next_state, epsilon, env)
            episode_return += reward

            td_target = reward
            if not (terminated or truncated):
                td_target += gamma * Qtable[next_state, next_action]

            td_error = td_target - Qtable[state, action]
            Qtable[state, action] += learning_rate * td_error

            if terminated or truncated:
                break

            state, action = next_state, next_action
            episode_returns.append(episode_return)

    return Qtable, episode_returns
