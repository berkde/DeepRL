import numpy as np
from tqdm import tqdm
from util import epsilon_greedy_policy


def train_td_lambda(
        n_training_episodes,
        min_epsilon,
        max_epsilon,
        decay_rate,
        env,
        max_steps,
        gamma,
        learning_rate,
        lambda_,
        Vtable,
        policy_Q,
):

    episode_returns = []
    for episode in tqdm(range(n_training_episodes)):
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
        E = np.zeros_like(Vtable)
        state, info = env.reset()
        episode_return = 0.0

        for step in range(max_steps):
            if policy_Q is not None:
                action = epsilon_greedy_policy(policy_Q, state, epsilon, env)
            else:
                action = env.action_space.sample()

            next_state, reward, terminated, truncated, info = env.step(action)
            td_error = reward + gamma * Vtable[next_state] - Vtable[state]
            episode_return += reward

            E[state] += 1.0
            Vtable += learning_rate * td_error * E
            E *= gamma * lambda_

            if terminated or truncated:
                break

            state = next_state
            episode_returns.append(episode_return)

    return Vtable, episode_returns
