from experiments import (run_sarsa_lambda_experiments,
                         run_watkins_lambda_experiments,
                         run_td_lambda_experiments,
                         run_n_step_sarsa_experiments)
from visualize import training_visualize


# Train and visualize the algorithms performances

sarsa_lambda_curves   = run_sarsa_lambda_experiments()
watkins_lambda_curves = run_watkins_lambda_experiments()
td_lambda_curves      = run_td_lambda_experiments()
n_step_curves         = run_n_step_sarsa_experiments()

training_visualize(sarsa_lambda_curves,
                   "SARSA(λ) Learning Curves on Windy Cliff Environment",
                   key_label="λ")

training_visualize(watkins_lambda_curves,
                   "Watkins Q(λ) Learning Curves on Windy Cliff Environment",
                   key_label="λ")

training_visualize(td_lambda_curves,
                   "TD(λ) Prediction – Episode Returns",
                   key_label="λ")

training_visualize(n_step_curves,
                   "n-step SARSA Learning Curves on Windy Cliff Environment",
                   key_label="n")
