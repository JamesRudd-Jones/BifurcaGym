"""
Abstract base env for all further environments
"""

from functools import partial
from typing import Any, Dict, Tuple
import chex
from flax import struct
import jax
import jax.numpy as jnp
import jax.random as jrandom
import abc
from bifurcagym import spaces


@struct.dataclass
class EnvState:
    time: int


@struct.dataclass
class EnvParams:
    max_steps_in_ep: int = 1


def uniform_away_from_goal(key: chex.PRNGKey, low: chex.Array, high: chex.Array, dist_to_goal, exclusion: float):
    """
    Uniform sample over the box [low, high], resampled until dist_to_goal(sample) >= exclusion. Used for random starts.
    """
    def sample(carry):
        key, _ = carry
        key, _key = jrandom.split(key)
        return key, jrandom.uniform(_key, low.shape, minval=low, maxval=high, dtype=low.dtype)

    _, start = jax.lax.while_loop(lambda carry: dist_to_goal(carry[1]) < exclusion, sample, sample((key, low)))
    return start


class BaseEnvironment(abc.ABC):

    def __init__(self, **env_kwargs):
        # envs pop the kwargs they support before calling this, so anything left is a typo or unsupported option
        if env_kwargs:
            raise TypeError(f"{type(self).__name__} got unsupported env kwargs: {sorted(env_kwargs)}")

    @property
    def default_params(self) -> EnvParams:
        return EnvParams()

    @partial(jax.jit, static_argnums=(0,))
    def step(self,
             action: chex.Numeric,
             state: EnvState,
             params: EnvParams,
             key: chex.PRNGKey,
             ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        obs, delta_obs, state, reward, terminated, info = self.step_env(action, state, params, key)
        terminated = jnp.asarray(terminated, dtype=bool)
        truncated = jnp.logical_and(self.time_limit_reached(state, params), jnp.logical_not(terminated))
        done = jnp.logical_or(terminated, truncated)
        info = {**info, "terminated": terminated, "truncated": truncated}

        return obs, delta_obs, state, reward, done, info

    @partial(jax.jit, static_argnums=(0,))
    def generative_step(self,
                        action: chex.Numeric,
                        gen_obs: chex.Array,
                        params: EnvParams,
                        key: chex.PRNGKey,
                        ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        return self.step_env(action, self.get_state(gen_obs, params), params, key)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, params: EnvParams, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
        obs, state = self.reset_env(params, key)
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def apply_delta_obs(self, obs: chex.Array, delta_obs: chex.Array, params: EnvParams) -> chex.Array:
        return self.wrap_obs(obs + delta_obs, params)

    def wrap_obs(self, obs: chex.Array, params: EnvParams) -> chex.Array:
        periodic_dim = getattr(self, "periodic_dim", None)
        space = self.observation_space(params)

        if periodic_dim is None or not isinstance(space, spaces.Box):
            return obs

        low = jnp.broadcast_to(jnp.asarray(space.low, dtype=obs.dtype), obs.shape)
        high = jnp.broadcast_to(jnp.asarray(space.high, dtype=obs.dtype), obs.shape)
        periodic = jnp.broadcast_to(jnp.asarray(periodic_dim, dtype=bool), obs.shape)

        wrapped = low + jnp.remainder(obs - low, high - low)
        # remainder of a tiny negative offset rounds up which would give high outside the domain
        wrapped = jnp.where(wrapped >= high, low, wrapped)

        return jnp.where(periodic, wrapped, obs)

    def max_steps(self, params: EnvParams) -> int:
        return params.max_steps_in_ep if hasattr(params, "max_steps_in_ep") else self.max_steps_in_ep

    def time_limit_reached(self, state: EnvState, params: EnvParams) -> chex.Array:
        return jnp.asarray(state.time >= self.max_steps(params), dtype=bool)

    def step_env(self,
                 input_action: chex.Numeric,
                 state: EnvState,
                 params: EnvParams,
                 key: chex.PRNGKey,
                 ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        raise NotImplementedError

    def reset_env(self, params: EnvParams, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
        raise NotImplementedError

    def reward_and_done_function(self,
                                 input_action_t: chex.Numeric,
                                 state_t: EnvState,
                                 state_tp1: EnvState,
                                 params: EnvParams,
                                 key: chex.PRNGKey = None,
                                 )-> Tuple[chex.Array, chex.Array]:
        """
        Returns (reward, terminated), termination only, never the time limit, which step adds. So it also suits
        model-based planning, where imagined rollouts should not end because the real episode would
        """
        # TODO potential issues are any keyed random process added to the action as this may not travel to rewards correctly
        raise NotImplementedError

    def get_obs(self, state, key: chex.PRNGKey = None) -> chex.Array:
        raise NotImplementedError

    def get_state(self, obs: chex.Array, params: EnvParams) -> EnvState:
        raise NotImplementedError

    def discount(self, done: chex.Array) -> chex.Array:
        return jax.lax.select(done, 0.0, 1.0)

    def render_traj(self, state: EnvState, params: EnvParams, file_path: str):
        raise NotImplementedError

    @property
    def name(self) -> str:
        return type(self).__name__

    def action_space(self, params: EnvParams):
        raise NotImplementedError

    def observation_space(self, params: EnvParams):
        raise NotImplementedError
