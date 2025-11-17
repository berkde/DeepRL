import numpy as np
from tqdm import tqdm
from util import epsilon_greedy_policy

def train(n_training_episodes,
          min_epsilon,
          max_epsilon,
          decay_rate,
          env,
          max_steps,
          gamma,
          learning_rate,
          Qtable):
    for episode in tqdm(range(n_training_episodes)):
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
        state, info = env.reset()

        for step in range(max_steps):
            action = epsilon_greedy_policy(Qtable, state, epsilon, env)

            new_state, reward, terminated, truncated, info = env.step(action)

            Qtable[state][action] = Qtable[state][action] + learning_rate * (
                reward + gamma * np.max(Qtable[new_state][action]) - Qtable[state][action]
            )

            if terminated or truncated:
                break

            state = new_state
    return Qtable

