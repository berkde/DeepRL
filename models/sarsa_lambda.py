import numpy as np
from tqdm import tqdm
from util import epsilon_greedy_policy


def train_sarsa_lambda(
        n_training_episodes,
        min_epsilon,
        max_epsilon,
        decay_rate,
        env,
        max_steps,
        gamma,
        learning_rate,
        lambda_,
        Qtable
):
    episode_returns = []
    for episode in tqdm(range(n_training_episodes)):
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
        episode_return = 0.0
        state, info = env.reset()
        E = np.zeros_like(Qtable)
        action = epsilon_greedy_policy(Qtable, state, epsilon, env)

        for step in range(max_steps):
            next_state, reward, terminated, truncated, info = env.step(action)
            next_action = epsilon_greedy_policy(Qtable, next_state, epsilon, env)
            episode_return += reward

            td_error = reward + gamma * Qtable[next_state, next_action] - Qtable[state, action]
            E[state, action] += 1.0
            Qtable += learning_rate * td_error * E
            E *= gamma * lambda_

            if terminated or truncated:
                break

            state, action = next_state, next_action
            episode_returns.append(episode_return)

    return Qtable, episode_returns
