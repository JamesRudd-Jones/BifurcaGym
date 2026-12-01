import jax
import jax.numpy as jnp
import jax.random as jrandom
from functools import partial
import chex
from typing import Any, Dict, Tuple
from bifurcagym.envs import EnvState, EnvParams


# Using fold in as the step gets key itself, unchanged from the unwrapped env, and split(key, n)[i] equals
# fold_in(key, i)
# Using just split would hand the reset the same randomness as a step that splits its key. 2**31 - 1 only collides with
# splits into 2**31 keys
RESET_KEY_DATA = 2 ** 31 - 1


def reset_key_from_step_key(key: chex.PRNGKey) -> chex.PRNGKey:
    return jrandom.fold_in(key, RESET_KEY_DATA)


class AutoResetWrapper(object):
    def __init__(self, wrapped_autoreset_env):
        """
        Automatically resets envs that are done, greatly inspired by the following from Gymnax
        https://github.com/RobertTLange/gymnax/blob/main/gymnax/environments/environment.py

        And from Brax:
        https://github.com/google/brax/blob/main/brax/envs/wrappers/training.py
        """

        self._wrapped_autoreset_env = wrapped_autoreset_env

    @property
    def wrapped_autoreset_env(self):
        return self._wrapped_autoreset_env

    @partial(jax.jit, static_argnums=(0,))
    def step(self,
             action: chex.Numeric,
             state: EnvState,
             params: EnvParams,
             key: chex.PRNGKey,
             ) -> Tuple[chex.Array, chex.Array, EnvState, jnp.ndarray, jnp.ndarray, Dict[Any, Any]]:
        obs_st, delta_obs_st, state_st, reward, done, info = self._wrapped_autoreset_env.step(action, state, params, key)
        obs_re, state_re = self._wrapped_autoreset_env.reset(params, reset_key_from_step_key(key))
        state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), state_re, state_st)
        obs = jax.lax.select(done, obs_re, obs_st)
        delta_obs = jax.lax.select(done, jnp.zeros_like(delta_obs_st), delta_obs_st)
        # the true next step on every step, before any reset replaces it, to bootstrap through truncation and train
        # models on, off a done these equal obs and delta_obs
        info = {**info, "real_next_obs": obs_st, "real_delta_obs": delta_obs_st}
        
        return obs, delta_obs, state, reward, done, info

    def __getattr__(self, attr):
        if attr == "_wrapped_autoreset_env":
            raise AttributeError()
        return getattr(self._wrapped_autoreset_env, attr)

    def __str__(self):
        return "{}({})".format(type(self).__name__, self.wrapped_autoreset_env)