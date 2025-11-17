# **Windy Cliffwalking — Temporal-Difference Control Methods**

This project implements and compares major reinforcement learning TD control algorithms on the **Windy Cliffwalking environment**, including:

* **Q-Learning**
* **SARSA**
* **SARSA(λ)**
* **Watkins Q(λ)**
* **n-step SARSA**
* **TD(λ)** for value prediction

The assignment evaluates how different values of λ and n influence learning speed, convergence, and stability.

---

## **Environment: Windy Cliffwalking**

A 7×10 gridworld with:

* Upward wind in selected columns
* A cliff region with **-100** penalty
* **Start → Goal** task
* Episode ends when reaching the goal or after a step cap

Rewards:

* Step: **−1**
* Cliff: **−100** + reset to start
* Goal: **0**

Environment is implemented in `env/windyCliffEnv.py`.

---

## **Algorithms Implemented**

### Q-Learning (Off-Policy)

Learns the optimal value function via the greedy target:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]
$$

---

### SARSA (On-Policy)

Updates using the next action actually taken:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[r + \gamma Q(s',a') - Q(s,a)\right]
$$

---

### SARSA(λ)

On-policy TD control with eligibility traces (replacing traces):

**TD Error:**

$$
\delta = r + \gamma Q(s', a') - Q(s,a)
$$

**Trace update:**

$$
e(s,a) =
\begin{cases}
1, & \text{if } (s,a) \text{ is the current pair} \\
\gamma \lambda \, e(s,a), & \text{otherwise}
\end{cases}
$$

**Q-value update:**

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \, \delta \, e(s,a)
$$

---

### Watkins Q(λ)

Off-policy eligibility traces that **reset on exploratory actions**, ensuring convergence:

$$
\delta = r + \gamma \max_{a'} Q(s',a') - Q(s,a)
$$


## **Learning Curve Visualization**

Each algorithm is trained for **100,000 episodes** with ε-greedy exploration.

For SARSA(λ), we compare:

```
λ ∈ {0, 0.3, 0.7, 1.0}
```

For n-step SARSA:

```
n ∈ {1, 3, 5, 10}
```

The project includes:

* Smoothed learning curves
* Distinct colors and linestyles
* Downsampling for readability
* Episode vs. cumulative return plots

## **N-step Sarsa learning**
![n_step_SARSA_Learning_Curves_on_Windy_Cliff_Environment.png](plots/n_step_SARSA_Learning_Curves_on_Windy_Cliff_Environment.png)
---

## **Sarsa lambda learning**
![SARSA_Learning_Curves_on_Windy_Cliff_Environment.png](plots/SARSA_Learning_Curves_on_Windy_Cliff_Environment.png)

---

## **TD Prediction**
![TD_Prediction_Episode_Returns.png](plots/TD_Prediction_Episode_Returns.png)

## **Watkins Q Learning**
![Watkins_Q_Learning_Curves_on_Windy_Cliff_Environment.png](plots/Watkins_Q_Learning_Curves_on_Windy_Cliff_Environment.png)

---

##  **How to Run**

```bash
python main.py
```

Plots are saved automatically in `/plots/`.

---

# **Analysis of λ and n**

### **Impact of λ in SARSA(λ)**

The learning curves for λ ∈ {0, 0.3, 0.7, 1.0} show that:

* **Small λ (0–0.3)** → fastest and smoothest learning
* **Medium λ (0.7)** → slightly faster early learning but more oscillation
* **Large λ (1.0)** → highest variance and the slowest stabilization

All λ values eventually converge to a similar final return.

**Bias–variance trade-off:**

* Small λ → **higher bias**, **low variance**
* Large λ → **lower bias**, **higher variance**
  Intermediate λ gives the best balance in this environment.

---

### **Impact of λ in Watkins Q(λ)**

Watkins Q(λ) shows similar patterns but differences are smaller:

* Trace resets on exploratory actions make large λ less impactful.
* All λ values converge to near-identical returns.
* Intermediate λ provides slightly faster early improvement with stable behavior.

**Bias–variance:**
Same as SARSA(λ), but softened due to trace resets.

---

### **Impact of n in n-step SARSA**

Comparing n ∈ {1, 3, 5, 10}:

* **Small n (1)** → slow but stable learning
* **Medium n (3–5)** → fastest improvement
* **Large n (10)** → more variance and oscillation

Final performance is similar for all n.

**Bias–variance:**

* Small n → **high bias**, **low variance**
* Large n → **low bias**, **high variance**
  Moderate n achieves the best balance.

---

### **TD(λ) (Prediction Only)**

* λ controls how quickly value estimates react to returns.
* Low λ → smooth but slow updates
* High λ → fast but noisy updates
* Final prediction performance similar across λ values.

---

## **Summary**

The project includes:

* Brief interaction with the AI assistant
* Explanation of algorithms
* Discussion of learning curves
* Comparison of λ and n values
* Takeaways about TD learning behavior

---

## **References**

* Sutton & Barto, *Reinforcement Learning: An Introduction*
* Lecture slides from CS766 Fall 2025 (https://learn.bu.edu/ultra/courses/_216369_1/outline/file/_16624325_1)
* https://gibberblot.github.io/rl-notes/single-agent/n-step.html
* http://incompleteideas.net/book/RLbook2020.pdf
* https://huggingface.co/learn/deep-rl-course/en/unit2/hands-on
* https://learning-oreilly-com.ezproxy.bpl.org/library/view/deep-reinforcement-learning/9781835882702/
* https://learning-oreilly-com.ezproxy.bpl.org/library/view/deep-reinforcement-learning/9798868802737/html/502835_2_En_6_Chapter.xhtml
* https://learning-oreilly-com.ezproxy.bpl.org/videos/reinforcement-learning-and/9781491995006/9781491995006-video312872/
