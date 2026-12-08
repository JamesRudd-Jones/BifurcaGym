"""
Double Gyre / ABC options: random start, and ABC's opt-in Lipschitz reward (used in the L4DC 2027 experiments). Double
Gyre's only reward is the Lipschitz one since 7 Dec 2026, so it is tested here without the option
"""

import jax
import jax.numpy as jnp
import jax.random as jrandom
import pytest

import bifurcagym

FLOWS = ["DoubleGyreFlow-v0", "ABCFlow-v0"]


def _make(env_name, **kwargs):
    env, env_params = bifurcagym.make(env_name, cont_state=True, cont_action=False, **kwargs)
    return env, env_params


def _dist_to_goal(env, state, env_params):
    if hasattr(env, "_torus_dist_to_goal"):
        return env._torus_dist_to_goal(jnp.array((state.x, state.y, state.z)), env_params)
    return jnp.linalg.norm(jnp.array((state.x, state.y)) - env.target_obs(env_params)[:2])


@pytest.mark.parametrize("env_name", FLOWS)
def test_random_start_in_bounds_and_away_from_goal(env_name):
    env, env_params = _make(env_name, random_start=True)
    keys = jrandom.split(jrandom.key(0), 256)
    _, states = jax.vmap(env.reset, in_axes=(None, 0))(env_params, keys)

    dists = jax.vmap(lambda s: _dist_to_goal(env, s, env_params))(states)
    assert jnp.all(dists >= env.start_exclusion)
    assert jnp.all((states.x >= env.x_bounds[0]) & (states.x <= env.x_bounds[1]))
    assert jnp.all((states.y >= env.y_bounds[0]) & (states.y <= env.y_bounds[1]))
    assert jnp.unique(states.x).size == keys.shape[0]  # starts actually differ across keys
    assert jnp.all(states.time == 0)


@pytest.mark.parametrize("env_name", FLOWS)
def test_default_start_unchanged(env_name):
    env, env_params = _make(env_name)
    _, state = env.reset(env_params, jrandom.key(0))
    assert jnp.allclose(state.x, 0.2, atol=1e-3) and jnp.allclose(state.y, 0.2, atol=1e-3)


LIPSCHITZ = [("DoubleGyreFlow-v0", {}), ("ABCFlow-v0", {"lipschitz_reward": True})]


@pytest.mark.parametrize("env_name, kwargs", LIPSCHITZ)
def test_lipschitz_reward_is_minus_distance_and_never_terminates_early(env_name, kwargs):
    env, env_params = _make(env_name, random_start=True, **kwargs)
    key = jrandom.key(1)
    _, state = env.reset(env_params, key)

    for t in range(200):
        key, _key = jrandom.split(key)
        action = env.action_space(env_params).sample(_key)
        _, _, state, reward, done, _ = env.step(action, state, env_params, _key)
        assert jnp.allclose(reward, -_dist_to_goal(env, state, env_params))
        assert not done


@pytest.mark.parametrize("env_name, kwargs", LIPSCHITZ)
def test_lipschitz_reward_done_at_time_limit(env_name, kwargs):
    env, env_params = _make(env_name, **kwargs)
    _, state = env.reset(env_params, jrandom.key(0))
    state = state.replace(time=env.max_steps_in_ep - 1)
    _, _, _, _, done, _ = env.step(jnp.array(0), state, env_params, jrandom.key(0))
    assert done


@pytest.mark.parametrize("env_name", FLOWS)
def test_unsupported_kwarg_raises(env_name):
    with pytest.raises(TypeError, match="unsupported env kwargs"):
        _make(env_name, random_strat=True)
