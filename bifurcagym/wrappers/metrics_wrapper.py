import dataclasses
import jax
import jax.numpy as jnp
import jax.random as jrandom
from functools import partial
import chex
from typing import Any, Dict, Tuple
from bifurcagym.envs import EnvParams
from flax import struct


@struct.dataclass
class MetricsEnvState:
    env_state: Any
    episode_returns: chex.Array
    episode_lengths: chex.Array
    returned_episode_returns: chex.Array
    returned_episode_lengths: chex.Array
    window_reward_sum: chex.Array
    returned_window_mean_reward: chex.Array
    timestep: chex.Array

    def __getattr__(self, name):
        if name == "env_state" or name.startswith("__"):
            raise AttributeError(name)

        return getattr(self.env_state, name)


def _replace(self, **updates):
    own = {f.name for f in dataclasses.fields(self)}
    outer = {k: v for k, v in updates.items() if k in own}
    inner = {k: v for k, v in updates.items() if k not in own}

    if inner:
        outer["env_state"] = outer.get("env_state", self.env_state).replace(**inner)

    return dataclasses.replace(self, **outer)


MetricsEnvState.replace = _replace


class MetricsWrapper(object):
    """
    Logs returns for later use, inspired by PureJAXRL's LogWrapper
    https://github.com/luchris429/purejaxrl/blob/main/purejaxrl/wrappers.py

    - episodic, on every done: returned_episode_returns and returned_episode_lengths, with returned_episode flagging
      the steps they are new on;
    - windowed, whether or not episodes end metrics are given, so continuing tasks with no time limit are logged too:
      returned_window_mean_reward, flagged by returned_window.
      e.g. things like average reward tasks etc
    """

    def __init__(self, wrapped_metrics_env, window: int = 1000):
        if window < 1:
            raise ValueError(f"The metrics window must be at least one step, got {window}.")

        self._wrapped_metrics_env = wrapped_metrics_env
        self.window: int = window

    @property
    def wrapped_metrics_env(self):
        return self._wrapped_metrics_env

    @staticmethod
    def _fresh(env_state) -> MetricsEnvState:
        zero_float = jnp.zeros((), dtype=jax.dtypes.canonicalize_dtype(jnp.float64))
        zero_int = jnp.zeros((), dtype=jax.dtypes.canonicalize_dtype(jnp.int64))

        return MetricsEnvState(env_state=env_state,
                               episode_returns=zero_float,
                               episode_lengths=zero_int,
                               returned_episode_returns=zero_float,
                               returned_episode_lengths=zero_int,
                               window_reward_sum=zero_float,
                               returned_window_mean_reward=zero_float,
                               timestep=zero_int,
                               )

    @partial(jax.jit, static_argnums=(0,))
    def step(self,
             action: chex.Numeric,
             state: MetricsEnvState,
             params: EnvParams,
             key: chex.PRNGKey,
             ) -> Tuple[chex.Array, chex.Array, MetricsEnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        obs, delta_obs, env_state, reward, done, info = self._wrapped_metrics_env.step(action,
                                                                                       state.env_state,
                                                                                       params,
                                                                                       key)

        episode_return = state.episode_returns + reward
        episode_length = state.episode_lengths + 1
        timestep = state.timestep + 1
        window_sum = state.window_reward_sum + reward
        window_done = timestep % self.window == 0

        new_state = MetricsEnvState(
            env_state=env_state,
            episode_returns=jnp.where(done, 0.0, episode_return).astype(state.episode_returns.dtype),
            episode_lengths=jnp.where(done, 0, episode_length).astype(state.episode_lengths.dtype),
            returned_episode_returns=jnp.where(done, episode_return,
                                               state.returned_episode_returns).astype(state.episode_returns.dtype),
            returned_episode_lengths=jnp.where(done, episode_length,
                                               state.returned_episode_lengths).astype(state.episode_lengths.dtype),
            window_reward_sum=jnp.where(window_done, 0.0, window_sum).astype(state.window_reward_sum.dtype),
            returned_window_mean_reward=jnp.where(window_done, window_sum / self.window,
                                                  state.returned_window_mean_reward
                                                  ).astype(state.returned_window_mean_reward.dtype),
            timestep=timestep,
        )

        info = {**info,
                "returned_episode_returns": new_state.returned_episode_returns,
                "returned_episode_lengths": new_state.returned_episode_lengths,
                "returned_episode": done,
                "returned_window_mean_reward": new_state.returned_window_mean_reward,
                "returned_window": window_done,
                "timestep": timestep,
                }

        return obs, delta_obs, new_state, reward, done, info

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, params: EnvParams, key: chex.PRNGKey) -> Tuple[chex.Array, MetricsEnvState]:
        obs, env_state = self._wrapped_metrics_env.reset(params, key)

        return obs, self._fresh(env_state)

    @partial(jax.jit, static_argnums=(0,))
    def generative_step(self,
                        action: chex.Numeric,
                        gen_obs: chex.Array,
                        params: EnvParams,
                        key: chex.PRNGKey,
                        ) -> Tuple[chex.Array, chex.Array, MetricsEnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        obs, delta_obs, env_state, reward, done, info = self._wrapped_metrics_env.generative_step(action,
                                                                                                  gen_obs,
                                                                                                  params,
                                                                                                  key)

        return obs, delta_obs, self._fresh(env_state), reward, done, info

    def get_state(self, obs: chex.Array, params: EnvParams) -> MetricsEnvState:
        return self._fresh(self._wrapped_metrics_env.get_state(obs, params))

    def __getattr__(self, attr):
        if attr == "_wrapped_metrics_env":
            raise AttributeError()

        return getattr(self._wrapped_metrics_env, attr)

    def __str__(self):
        return "{}({})".format(type(self).__name__, self.wrapped_metrics_env)
