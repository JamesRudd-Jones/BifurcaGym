import math
from functools import partial
from typing import Any, Dict, Tuple

import chex
import jax
import jax.numpy as jnp
import jax.random as jrandom

from bifurcagym.envs import EnvState, EnvParams


class ActionRepeatWrapper(object):
    def __init__(self, wrapped_action_repeat_env, action_repeat: int):
        """
        Holds each action for action_repeat steps of the wrapped env (similar to DeepMind Control Suite) so we can tune
        an algorithm's control rate while the task (base dt, episode length in seconds) stays the same.
        Beneficial as methods that use discrete actions may require a faster control rate, yet we still want to fairly
        compare between different algorithms on the same task.
        Rewards and delta_obs are summed and it stops at the first done

        The first step uses the step key unchanged, so action_repeat=1 is the wrapped env exactly
        """

        self._wrapped_action_repeat_env = wrapped_action_repeat_env
        self.action_repeat: int = action_repeat

    @property
    def wrapped_action_repeat_env(self):
        return self._wrapped_action_repeat_env

    def _repeat(self, step_fn, first, action, key):
        def _step(carry, step_key):
            obs, delta_obs, state, reward, done, info = carry
            nobs, ndelta_obs, nstate, nreward, ndone, ninfo = step_fn(action, obs, state, step_key)
            new = (nobs, delta_obs + ndelta_obs, nstate, reward + nreward, ndone, ninfo)

            return jax.tree.map(lambda old, new: jnp.where(done, old, new), carry, new), None

        # fold_in(key, i) for i >= 1, the autoreset wrapper's reset key is fold_in(key, 2 ** 31 - 1)
        keys = jax.vmap(lambda i: jrandom.fold_in(key, i))(jnp.arange(1, self.action_repeat))
        carry, _ = jax.lax.scan(_step, first, keys)

        return carry

    @partial(jax.jit, static_argnums=(0,))
    def step(self,
             action: chex.Numeric,
             state: EnvState,
             params: EnvParams,
             key: chex.PRNGKey,
             ) -> Tuple[chex.Array, chex.Array, EnvState, jnp.ndarray, jnp.ndarray, Dict[Any, Any]]:
        env = self._wrapped_action_repeat_env
        first = env.step(action, state, params, key)

        if self.action_repeat == 1:
            return first

        return self._repeat(lambda a, obs, s, k: env.step(a, s, params, k), first, action, key)

    @partial(jax.jit, static_argnums=(0,))
    def generative_step(self,
                        action: chex.Numeric,
                        gen_obs: chex.Array,
                        params: EnvParams,
                        key: chex.PRNGKey,
                        ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        env = self._wrapped_action_repeat_env
        first = env.generative_step(action, gen_obs, params, key)

        if self.action_repeat == 1:
            return first

        return self._repeat(lambda a, obs, s, k: env.generative_step(a, obs, params, k), first, action, key)

    def max_steps(self, params: EnvParams) -> int:
        return math.ceil(self._wrapped_action_repeat_env.max_steps(params) / self.action_repeat)

    @property
    def dt(self) -> float:
        return self._wrapped_action_repeat_env.dt * self.action_repeat

    def __getattr__(self, attr):
        if attr == "_wrapped_action_repeat_env":
            raise AttributeError()

        return getattr(self._wrapped_action_repeat_env, attr)

    def __str__(self):
        return "{}({}, action_repeat={})".format(type(self).__name__, self.wrapped_action_repeat_env,
                                                 self.action_repeat)
