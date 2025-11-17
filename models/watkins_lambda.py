import numpy as np
from tqdm import tqdm

from util import epsilon_greedy_policy


def train_watkins_lambda(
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
        E = np.zeros_like(Qtable)
        state, info = env.reset()
        action = epsilon_greedy_policy(Qtable, state, epsilon, env)
        episode_return = 0.0

        for step in range(max_steps):
            next_state, reward, terminated, truncated, info = env.step(action)
            a_star = int(np.argmax(Qtable[next_state]))
            td_error = reward + gamma * Qtable[next_state, a_star] - Qtable[state, action]
            E[state, action] += 1.0
            Qtable += learning_rate * td_error * E
            a_prime = epsilon_greedy_policy(Qtable, next_state, epsilon, env)
            episode_return += reward

            if a_prime == a_star:
                E *= gamma * lambda_
            else:
                E[...] = 0.0

            if terminated or truncated:
                break

            state, action = next_state, a_prime
            episode_returns.append(episode_return)


    return Qtable, episode_returns
