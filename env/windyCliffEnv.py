import gymnasium as gym
from gymnasium import spaces


class WindyCliffEnv(gym.Env):
    """
    Windy cliff gridworld, similar to Sutton & Barto:

    - Agent moves on a (rows x cols) grid.
    - Start and goal on the bottom row.
    - Cells between start and goal on that row are 'cliff'.
    - In some columns, an upward wind pushes the agent up.
    """

    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(self, render_mode=None):
        super().__init__()
        self.rows = 7
        self.cols = 10
        self.start = (self.rows - 1, 0)
        self.goal = (self.rows - 1, self.cols - 1)
        self.cliff_cells = [(self.rows - 1, c) for c in range(1, self.cols - 1)]
        self.wind = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Discrete(self.rows * self.cols)
        self.render_mode = render_mode
        self.state = None
        self.max_steps = 200
        self.current_step = 0

    def _state_to_idx(self, rc):
        r, c = rc
        return r * self.cols + c

    def _idx_to_state(self, idx):
        r = idx // self.cols
        c = idx % self.cols
        return r, c

    def _in_bounds(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.start
        self.current_step = 0
        obs = self._state_to_idx(self.state)
        info = {}
        return obs, info

    def step(self, action):
        self.current_step += 1

        r, c = self.state

        if action == 0:
            r -= 1
        elif action == 1:
            c += 1
        elif action == 2:
            r += 1
        elif action == 3:
            c -= 1

        if not self._in_bounds(r, c):
            r, c = self.state

        wind_strength = self.wind[c]
        r -= wind_strength
        if r < 0:
            r = 0

        new_pos = (r, c)

        reward = -1.0
        terminated = False

        if new_pos in self.cliff_cells:
            reward = -100.0
            new_pos = self.start
        elif new_pos == self.goal:
            reward = 0.0
            terminated = True

        self.state = new_pos

        truncated = self.current_step >= self.max_steps

        obs = self._state_to_idx(self.state)
        info = {}
        return obs, reward, terminated, truncated, info
