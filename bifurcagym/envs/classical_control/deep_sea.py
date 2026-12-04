"""
bsuite's DeepSea (Osband et al. 2020, Behaviour Suite for Reinforcement Learning)
"""

from typing import Any, Dict, Tuple

import chex
from flax import struct
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from bifurcagym import spaces
from bifurcagym.envs import base_env


@struct.dataclass
class EnvState(base_env.EnvState):
    row: chex.Array
    column: chex.Array


@struct.dataclass
class EnvParams:
    move_cost: float = 0.01
    deterministic: bool = struct.field(False, default=True)


class DeepSeaDSDA(base_env.BaseEnvironment):
    """
    one_hot_obs=True gives bsuite's obs, the one hot of the cell (all zeros past the last row) for a network
                False gives the cell index, with size * size past the last row
    """
    def __init__(self, size: int = 10, mapping_seed: int = 0, randomise_actions: bool = True, one_hot_obs: bool = True,
                 **env_kwargs):
        super().__init__(**env_kwargs)
        self.size: int = size
        self.max_steps_in_ep: int = size
        self.one_hot_obs: bool = one_hot_obs

        if randomise_actions:
            mapping = np.random.RandomState(mapping_seed).binomial(1, 0.5, (size, size))
        else:
            mapping = np.ones((size, size))

        self.action_right: chex.Array = jnp.asarray(mapping, dtype=jnp.int32)

        self.requires_float64: bool = False

    @property
    def default_params(self) -> EnvParams:
        return EnvParams()

    def step_env(self,
                 input_action: chex.Numeric,
                 state: EnvState,
                 params: EnvParams,
                 key: chex.PRNGKey,
                 ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        move_key, reward_key = jrandom.split(key)
        right = self._is_right(input_action, state, params)
        moved = jnp.logical_and(right, jnp.logical_or(params.deterministic,
                                                      jrandom.uniform(move_key) > 1.0 / self.size))
        column = jnp.where(moved, state.column + 1, jnp.where(right, state.column, state.column - 1))

        new_state = EnvState(row=state.row + 1,
                             column=jnp.clip(column, 0, self.size - 1),
                             time=state.time + 1)

        reward, terminated = self.reward_and_done_function(input_action, state, new_state, params, reward_key)

        return (self.get_obs(new_state),
                self.get_obs(new_state) - self.get_obs(state),
                new_state,
                reward,
                terminated,
                {})

    def reset_env(self, params: EnvParams, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
        state = EnvState(row=jnp.asarray(0), column=jnp.asarray(0), time=0)

        return self.get_obs(state), state

    def _is_right(self, input_action: chex.Numeric, state: EnvState, params: EnvParams) -> chex.Array:
        return self.action_convert(input_action, params) == self.action_right[state.row, state.column]

    def reward_and_done_function(self,
                                 input_action_t: chex.Numeric,
                                 state_t: EnvState,
                                 state_tp1: EnvState,
                                 params: EnvParams,
                                 key: chex.PRNGKey = None,
                                 ) -> Tuple[chex.Array, chex.Array]:
        right = self._is_right(input_action_t, state_t, params)
        reward = (jnp.where(jnp.logical_and(right, state_t.column == self.size - 1), 1.0, 0.0)
                  - jnp.where(right, params.move_cost / self.size, 0.0))

        if not params.deterministic:
            reward = reward + jrandom.normal(key)

        return reward, state_tp1.row >= self.size

    def action_convert(self, action: chex.Numeric, params: EnvParams) -> chex.Numeric:
        return jnp.squeeze(action).astype(jnp.int32)

    def get_obs(self, state: EnvState, key: chex.PRNGKey = None) -> chex.Array:
        cell = jnp.where(state.row >= self.size, self.size * self.size, state.row * self.size + state.column)

        if self.one_hot_obs:  # out of range one hots to all zeros
            return jax.nn.one_hot(cell, self.size * self.size, dtype=self.observation_space(None).dtype)

        return jnp.array([cell])

    def get_state(self, obs: chex.Array, params: EnvParams) -> EnvState:
        if self.one_hot_obs:
            cell = jnp.where(obs.sum() == 0, self.size * self.size, jnp.argmax(obs))
        else:
            cell = jnp.squeeze(obs)

        past_end = cell >= self.size * self.size

        return EnvState(row=jnp.where(past_end, self.size, cell // self.size),
                        column=jnp.where(past_end, 0, cell % self.size),
                        time=-1)

    def render_traj(self, trajectory_state: EnvState, params: EnvParams, file_path: str = "../animations"):
        import matplotlib.animation as animation
        import matplotlib.pyplot as plt

        rows = np.asarray(trajectory_state.row).flatten()
        columns = np.asarray(trajectory_state.column).flatten()

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.set_title(self.name)
        ax.set_xlim(-0.5, self.size - 0.5)
        ax.set_ylim(self.size - 0.5, -0.5)
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(-0.5, self.size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.size, 1), minor=True)
        ax.grid(which="minor", color="grey", linewidth=0.5)
        ax.plot(self.size - 1, self.size - 1, marker="*", color="gold", markersize=20, label="Goal", zorder=1)
        ax.legend(loc="upper right")

        dot, = ax.plot([], [], color="purple", marker="o", markersize=12, zorder=2)

        def update(frame):
            dot.set_data([columns[frame]], [rows[frame]])

            return (dot,)

        anim = animation.FuncAnimation(fig, update, frames=len(rows), interval=100, blit=True)
        anim.save(f"{file_path}_{self.name}.gif")
        plt.close(fig)

    def action_space(self, params: EnvParams) -> spaces.Discrete:
        return spaces.Discrete(2)

    def observation_space(self, params: EnvParams) -> spaces.Box | spaces.Discrete:
        if self.one_hot_obs:
            return spaces.Box(0.0, 1.0, (self.size * self.size,))

        return spaces.Discrete(self.size * self.size + 1)
