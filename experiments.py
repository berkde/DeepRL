import numpy as np

from env.windyCliffEnv import WindyCliffEnv
from evaluate import evaluate_agent
from models.sarsa_lambda import train_sarsa_lambda
from models.sarsa import train_sarsa
from models.td_lambda import train_td_lambda
from models.watkins_lambda import train_watkins_lambda
from util import initialize_q_table

env = WindyCliffEnv(render_mode="rgb_array")

print("_____OBSERVATION SPACE_____")
print("Observation Space", env.observation_space)
print("Sample observation", env.observation_space.sample())

state_space = env.observation_space.n
action_space = env.action_space.n
print(f"There are {state_space} possible states")
print(f"There are {action_space} possible actions")

# Hyper-parameters
n_training_episodes = 1000
learning_rate       = 0.2
lambda_values = [0, 0.3, 0.7, 1.0]

n_values = [1, 3, 5, 10]
n_eval_episodes = 200
env_id          = "WindyCliffEnv-v0"
max_steps       = 99
gamma           = 0.90
eval_seed       = []

max_epsilon = 1.0
min_epsilon = 0.05
decay_rate  = 0.005


def run_sarsa_lambda_experiments():
    all_curves = {}

    for lambda_ in lambda_values:
        Qtable = initialize_q_table(state_space, action_space)

        Qtable, returns = train_sarsa_lambda(
            n_training_episodes,
            min_epsilon,
            max_epsilon,
            decay_rate,
            env,
            max_steps,
            gamma,
            learning_rate,
            lambda_,
            Qtable,
        )

        all_curves[lambda_] = returns

        mean_reward, std_reward = evaluate_agent(
            env, max_steps, n_eval_episodes, Qtable, eval_seed
        )
        print(f"[SARSA(λ)] λ={lambda_}: Mean_reward = {mean_reward:.2f} +/- {std_reward:.2f}")

    return all_curves

def run_watkins_lambda_experiments():
    all_curves = {}

    for lambda_ in lambda_values:
        Qtable = initialize_q_table(state_space, action_space)

        Qtable, returns = train_watkins_lambda(
            n_training_episodes,
            min_epsilon,
            max_epsilon,
            decay_rate,
            env,
            max_steps,
            gamma,
            learning_rate,
            lambda_,
            Qtable,
        )

        all_curves[lambda_] = returns

        mean_reward, std_reward = evaluate_agent(
            env, max_steps, n_eval_episodes, Qtable, eval_seed
        )
        print(f"[Watkins Q(λ)] λ={lambda_}: Mean_reward = {mean_reward:.2f} +/- {std_reward:.2f}")

    return all_curves



def run_td_lambda_experiments():
    all_curves = {}

    for lambda_ in lambda_values:
        Vtable = np.zeros(state_space)

        Vtable, returns = train_td_lambda(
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
            policy_Q=None,
        )

        all_curves[lambda_] = returns
        print(f"[TD(λ)] λ={lambda_}: last episode return = {returns[-1]:.2f}")

    return all_curves



def run_n_step_sarsa_experiments():
    all_curves = {}

    for n in n_values:
        Qtable = initialize_q_table(state_space, action_space)

        Qtable, returns = train_sarsa(
            n_training_episodes,
            min_epsilon,
            max_epsilon,
            decay_rate,
            env,
            max_steps,
            gamma,
            learning_rate,
            Qtable
        )

        all_curves[n] = returns

        mean_reward, std_reward = evaluate_agent(
            env, max_steps, n_eval_episodes, Qtable, eval_seed
        )
        print(f"[n-step SARSA] n={n}: Mean_reward = {mean_reward:.2f} +/- {std_reward:.2f}")

    return all_curves
