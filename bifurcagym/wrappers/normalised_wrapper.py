import jax
import jax.numpy as jnp
from functools import partial
import chex
from typing import Any, Dict, Tuple
from bifurcagym.envs import EnvState, EnvParams
from bifurcagym import spaces


def _centre_and_half_range(space: spaces.Box) -> Tuple[chex.Array, chex.Array]:
    low = jnp.asarray(space.low, dtype=space.dtype)
    high = jnp.asarray(space.high, dtype=space.dtype)

    return (low + high) / 2, (high - low) / 2


class NormalisedEnvCSDA(object):
    """
    The map is centred, (obs - centre) / half_range, rather than 2 (obs - low) / range - 1 since subtracting low first
    rounds away the low bits of every obs that is small next to the bounds whereas the centred map is exact
    """
    def __init__(self, wrapped_normalised_env):

        self._wrapped_normalised_env = wrapped_normalised_env
        self.unnorm_action_space = self._wrapped_normalised_env.action_space
        self.unnorm_obs_space = self._wrapped_normalised_env.observation_space

    @property
    def wrapped_normalised_env(self):
        return self._wrapped_normalised_env

    def unnorm_obs_space_range(self, params: EnvParams):
        return self.unnorm_obs_space(params).high - self.unnorm_obs_space(params).low

    def norm_obs_space_range(self, params: EnvParams):
        return self.observation_space(params).high - self.observation_space(params).low

    def step_env(self,
                 action: chex.Numeric,
                 state: EnvState,
                 params: EnvParams,
                 key: chex.PRNGKey,
                 ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        unnorm_obs, unnorm_delta_obs, env_state, rew, done, info = self._wrapped_normalised_env.step(action,
                                                                                                     state,
                                                                                                     params,
                                                                                                     key)

        return (self.normalise_obs(unnorm_obs, params),
                self.normalise_delta_obs(unnorm_delta_obs, params),
                env_state,
                rew,
                done,
                info)

    @partial(jax.jit, static_argnums=(0,))
    def step(self,
             action: chex.Numeric,
             state: EnvState,
             params: EnvParams,
             key: chex.PRNGKey,
             ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        return self.step_env(action, state, params, key)

    @partial(jax.jit, static_argnums=(0,))
    def generative_step(self,
                        action: chex.Numeric,
                        gen_obs: chex.Array,
                        params: EnvParams,
                        key: chex.PRNGKey,
                        ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        return self.step_env(action, self.get_state(gen_obs, params), params, key)

    def reset_env(self, params: EnvParams, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
        unnorm_obs, env_state = self._wrapped_normalised_env.reset(params, key)

        return self.normalise_obs(unnorm_obs, params), env_state

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, params: EnvParams, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
        return self.reset_env(params, key)

    @partial(jax.jit, static_argnums=(0,))
    def apply_delta_obs(self, obs: chex.Array, delta_obs: chex.Array, params: EnvParams) -> chex.Array:
        unnorm_nobs = self._wrapped_normalised_env.apply_delta_obs(self.unnormalise_obs(obs, params),
                                                                   self.unnormalise_delta_obs(delta_obs, params),
                                                                   params)

        return self.normalise_obs(unnorm_nobs, params)

    def get_obs(self, state: EnvState, key: chex.PRNGKey = None, params: EnvParams = None) -> chex.Array:
        params = self.default_params if params is None else params

        return self.normalise_obs(self._wrapped_normalised_env.get_obs(state, key), params)

    def get_state(self, obs: chex.Array, params: EnvParams) -> EnvState:
        return self._wrapped_normalised_env.get_state(self.unnormalise_obs(obs, params), params)

    def target_obs(self, params: EnvParams) -> chex.Array | None:
        target = self._wrapped_normalised_env.target_obs(params)

        return None if target is None else self.normalise_obs(target, params)  # NaN free dims stay NaN

    def normalise_obs(self, obs: chex.Array, params: EnvParams) -> chex.Array:
        centre, half_range = _centre_and_half_range(self.unnorm_obs_space(params))

        return (obs - centre) / half_range

    def normalise_delta_obs(self, delta_obs: chex.Array, params: EnvParams) -> chex.Array:
        _, half_range = _centre_and_half_range(self.unnorm_obs_space(params))

        return delta_obs / half_range

    def unnormalise_obs(self, norm_obs: chex.Array, params: EnvParams) -> chex.Array:
        centre, half_range = _centre_and_half_range(self.unnorm_obs_space(params))

        return norm_obs * half_range + centre

    def unnormalise_delta_obs(self, norm_delta_obs: chex.Array, params: EnvParams) -> chex.Array:
        _, half_range = _centre_and_half_range(self.unnorm_obs_space(params))

        return norm_delta_obs * half_range

    def observation_space(self, params: EnvParams) -> spaces.Box:
        unnorm_space = self.unnorm_obs_space(params)

        return spaces.Box(low=-jnp.ones(unnorm_space.shape, dtype=unnorm_space.dtype),
                          high=jnp.ones(unnorm_space.shape, dtype=unnorm_space.dtype),
                          shape=unnorm_space.shape,
                          dtype=unnorm_space.dtype)

    def __getattr__(self, attr):
        if attr == "_wrapped_normalised_env":
            raise AttributeError()

        return getattr(self._wrapped_normalised_env, attr)

    def __str__(self):
        return "{}({})".format(type(self).__name__, self.wrapped_normalised_env)


class NormalisedEnvCSCA(NormalisedEnvCSDA):
    def __init__(self, wrapped_normalised_env):
        super().__init__(wrapped_normalised_env)

    def unnorm_action_space_range(self, params: EnvParams):
        return self.unnorm_action_space(params).high - self.unnorm_action_space(params).low

    def norm_action_space_range(self, params: EnvParams):
        return self.action_space(params).high - self.action_space(params).low

    def step_env(self,
                 action: chex.Numeric,
                 state: EnvState,
                 params: EnvParams,
                 key: chex.PRNGKey,
                 ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        return super().step_env(self.unnormalise_action(action, params), state, params, key)

    def reward_and_done_function(self,
                                 input_action_t: chex.Numeric,
                                 state_t: EnvState,
                                 state_tp1: EnvState,
                                 params: EnvParams,
                                 key: chex.PRNGKey = None,
                                 ) -> chex.Array:
        unnorm_action = self.unnormalise_action(input_action_t, params)

        return self._wrapped_normalised_env.reward_and_done_function(unnorm_action,
                                                                     state_t,
                                                                     state_tp1,
                                                                     params,
                                                                     key)

    def normalise_action(self, action: chex.Numeric, params: EnvParams) -> chex.Numeric:
        centre, half_range = _centre_and_half_range(self.unnorm_action_space(params))

        return (action - centre) / half_range

    def unnormalise_action(self, norm_action: chex.Numeric, params: EnvParams) -> chex.Numeric:
        centre, half_range = _centre_and_half_range(self.unnorm_action_space(params))

        return norm_action * half_range + centre

    def action_space(self, params: EnvParams) -> spaces.Box:
        unnorm_space = self.unnorm_action_space(params)

        return spaces.Box(low=-jnp.ones(unnorm_space.shape, dtype=unnorm_space.dtype),
                          high=jnp.ones(unnorm_space.shape, dtype=unnorm_space.dtype),
                          shape=unnorm_space.shape,
                          dtype=unnorm_space.dtype)
