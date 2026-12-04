"""
Wrapper validity. In a chaotic env a last-bit difference grows like exp(lambda_1 t), so "nearly" equal trajectories
under a fixed tolerance say nothing about whether a wrapper is correct: it either changes the dynamics or it does not.
So the wrapped state, reward and done trajectories are compared bitwise with the bare env fed exactly the action the
wrapper passes on, and the obs, delta_obs and action maps are checked to within a few ulps of their scale.
"""
import math

import bifurcagym
import chex
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from bifurcagym.wrappers import ActionRepeatWrapper, AutoResetWrapper, MetricsWrapper, autoreset_wrapper
from bifurcagym.wrappers.metrics_wrapper import MetricsEnvState
from bifurcagym.wrappers.normalised_wrapper import NormalisedEnvCSCA
from bifurcagym import analysis, spaces
from conftest import env_combinations, make_or_skip, supports_generative_step

N_STEPS = 200
ULPS = 4  # allowed error of an affine map and its inverse, in units of eps times the scale of the values


def _eps(x) -> float:
    return float(jnp.finfo(jnp.asarray(x).dtype).eps)


def _leaves(tree):
    return [np.asarray(x) for x in jax.tree.leaves(tree)]


def assert_bitwise(a, b, what: str):
    for x, y in zip(_leaves(a), _leaves(b), strict=True):
        if not np.array_equal(x, y, equal_nan=True):
            diff = np.abs(x.astype(np.complex128) - y.astype(np.complex128)) if x.dtype.kind in "fc" else x != y
            first = np.argwhere(np.reshape(diff, (diff.shape[0], -1)).any(axis=1)) if diff.ndim else [[0]]
            raise AssertionError(f"{what} differ, first at index {first[0][0]}, max difference {np.max(diff):.3e}")


def assert_ulp_close(actual, expected, scale, what: str, eps: float | None = None):
    """eps defaults to that of expected, pass the working precision's when expected is a float64 reference"""
    actual, expected = np.asarray(actual), np.asarray(expected)
    tol = ULPS * (_eps(expected) if eps is None else eps) * np.maximum(np.abs(np.asarray(scale)), 1e-300)
    err = np.abs(actual - expected)
    assert np.all(err <= tol), f"{what}: max error {np.max(err):.3e} against tolerance {np.min(tol):.3e}"


def _space_scale(space) -> chex.Array:
    """Magnitude of the largest obs inside the bounds, the scale an affine map's rounding error is relative to"""
    return jnp.maximum(jnp.abs(jnp.asarray(space.low)), jnp.abs(jnp.asarray(space.high)))


def _rollout_keys(n: int = N_STEPS):
    reset_key, action_key, step_key = jrandom.split(jrandom.key(7), 3)
    return reset_key, jrandom.split(action_key, n), jrandom.split(step_key, n)


def _scan_steps(env, params, state, actions, step_keys, action_map=lambda a: a):
    def body(s, xs):
        a, k = xs
        obs, delta_obs, ns, reward, done, _ = env.step(action_map(a), s, params, k)
        return ns, (obs, delta_obs, ns, reward, done)

    return jax.lax.scan(body, state, (actions, step_keys))[1]


class _ForcedDone:
    """
    Test hook that also ends an episode every `every` steps, so reset and episode metric paths run whatever the env's
    own time limit, including continuing tasks that have none. Every env state carries the base `time` field.
    """
    def __init__(self, env, every: int = 25):
        self._forced_env = env
        self.every = every

    def step(self, action, state, params, key):
        obs, delta_obs, next_state, reward, done, info = self._forced_env.step(action, state, params, key)
        return obs, delta_obs, next_state, reward, jnp.logical_or(done, next_state.time % self.every == 0), info

    def __getattr__(self, attr):
        if attr == "_forced_env":
            raise AttributeError()
        return getattr(self._forced_env, attr)


# # # Normalised wrapper
########################################################################################################################
@pytest.mark.parametrize("env_name, cont_state, cont_action", env_combinations())
def test_normalised_leaves_dynamics_bitwise(env_name, cont_state, cont_action):
    """Wrapped state, reward and done trajectories are bitwise the bare env's, fed the action the wrapper passes on"""
    env, params = make_or_skip(env_name, cont_state, cont_action)
    w_env, w_params = make_or_skip(env_name, cont_state, cont_action, normalised=True)
    reset_key, action_keys, step_keys = _rollout_keys()

    obs, state = env.reset(params, reset_key)
    w_obs, w_state = w_env.reset(w_params, reset_key)
    assert_bitwise(w_state, state, "reset states")

    w_actions = jax.vmap(w_env.action_space(w_params).sample)(action_keys)
    to_env_action = (lambda a: w_env.unnormalise_action(a, w_params)) if cont_action else (lambda a: a)
    bare = _scan_steps(env, params, state, w_actions, step_keys, to_env_action)
    wrapped = _scan_steps(w_env, w_params, w_state, w_actions, step_keys)

    assert_bitwise(wrapped[2], bare[2], "states")  # the scans run through dones, it is only arithmetic
    assert_bitwise(wrapped[3], bare[3], "rewards")
    assert_bitwise(wrapped[4], bare[4], "dones")


@pytest.mark.parametrize("env_name, cont_state, cont_action", env_combinations())
def test_normalised_obs_maps(env_name, cont_state, cont_action):
    """normalise_obs and its inverse are within a few ulps, and every way of getting an obs agrees with step"""
    env, params = make_or_skip(env_name, cont_state, cont_action)
    w_env, w_params = make_or_skip(env_name, cont_state, cont_action, normalised=True)
    reset_key, action_keys, step_keys = _rollout_keys()

    obs0, state = env.reset(params, reset_key)
    w_obs0, w_state = w_env.reset(w_params, reset_key)
    w_actions = jax.vmap(w_env.action_space(w_params).sample)(action_keys)
    to_env_action = (lambda a: w_env.unnormalise_action(a, w_params)) if cont_action else (lambda a: a)
    obs, delta_obs, states, _, _ = _scan_steps(env, params, state, w_actions, step_keys, to_env_action)
    w_obs, w_delta_obs, _, _, _ = _scan_steps(w_env, w_params, w_state, w_actions, step_keys)

    space = env.observation_space(params)
    w_space = w_env.observation_space(w_params)
    assert w_obs.dtype == obs.dtype == w_space.dtype == space.dtype
    chex.assert_trees_all_equal(w_space.low, -jnp.ones(space.shape, dtype=space.dtype))
    chex.assert_trees_all_equal(w_space.high, jnp.ones(space.shape, dtype=space.dtype))

    scale = jnp.maximum(jnp.abs(obs), _space_scale(space))
    half_range = (jnp.asarray(space.high) - jnp.asarray(space.low)) / 2
    norm_scale = scale / half_range
    normalise = jax.vmap(lambda o: w_env.normalise_obs(o, w_params))
    unnormalise = jax.vmap(lambda o: w_env.unnormalise_obs(o, w_params))

    assert_ulp_close(w_obs0, w_env.normalise_obs(obs0, w_params),
                     jnp.maximum(jnp.abs(obs0), _space_scale(space)) / half_range, "reset obs")
    assert_ulp_close(w_obs, normalise(obs), norm_scale, "step obs against normalise_obs of the bare obs")
    assert_ulp_close(unnormalise(w_obs), obs, scale, "unnormalise_obs of the step obs against the bare obs")
    assert_ulp_close(w_delta_obs, jax.vmap(lambda d: w_env.normalise_delta_obs(d, w_params))(delta_obs),
                     norm_scale, "step delta_obs against normalise_delta_obs of the bare delta_obs")

    # The wrapped getter gives what step returns, not the bare obs
    get_obs = jax.vmap(lambda s: w_env.get_obs(s, params=w_params))(states)
    assert_ulp_close(get_obs, w_obs, norm_scale, "wrapped get_obs against step obs")

    if supports_generative_step(env_name, cont_state):
        rebuilt = jax.vmap(lambda o: w_env.get_state(o, w_params))(w_obs)
        bare_rebuilt = jax.vmap(lambda o: env.get_state(o, params))(obs)
        for x, y in zip(_leaves(rebuilt), _leaves(bare_rebuilt)):
            if x.dtype.kind in "fc":
                assert_ulp_close(x, y, np.max(np.asarray(scale)), "get_state of the normalised obs")


@pytest.mark.parametrize("env_name, cont_state, cont_action", [c for c in env_combinations() if c.values[1:] == (True, True)])
def test_normalised_actions(env_name, cont_state, cont_action):
    env, params = make_or_skip(env_name, cont_state, cont_action)
    w_env, w_params = make_or_skip(env_name, cont_state, cont_action, normalised=True)
    space = env.action_space(params)
    low, high = jnp.asarray(space.low, space.dtype), jnp.asarray(space.high, space.dtype)
    scale = _space_scale(space)
    ones = jnp.ones(space.shape, dtype=space.dtype)

    assert_ulp_close(w_env.unnormalise_action(-ones, w_params), jnp.broadcast_to(low, space.shape), scale, "action -1")
    assert_ulp_close(w_env.unnormalise_action(ones, w_params), jnp.broadcast_to(high, space.shape), scale, "action 1")
    assert_ulp_close(w_env.unnormalise_action(0 * ones, w_params), jnp.broadcast_to((low + high) / 2, space.shape),
                     scale, "action 0")
    symmetric = jnp.broadcast_to(low == -high, space.shape)
    assert jnp.all(jnp.where(symmetric, w_env.unnormalise_action(ones, w_params) == high, True)), \
        "symmetric bounds must map exactly"

    actions = jax.vmap(w_env.action_space(w_params).sample)(jrandom.split(jrandom.key(0), 1000))
    round_trip = jax.vmap(lambda a: w_env.normalise_action(w_env.unnormalise_action(a, w_params), w_params))(actions)
    assert_ulp_close(round_trip, actions, 1.0, "action round trip")
    assert actions.dtype == space.dtype


class _BoxEnv:
    """Just the spaces, to check the normalisation arithmetic itself"""
    def __init__(self, low, high, dtype):
        self.default_params = None
        self._obs = spaces.Box(jnp.asarray(low, dtype), jnp.asarray(high, dtype), (len(low),), dtype)

    def observation_space(self, params):
        return self._obs

    def action_space(self, params):
        return self._obs


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("low, high", [((-1e6, -101.0, -0.015), (1e6, 101.0, 0.015)), ((0.0, -15.0, 0.0), (1.0, 15.0, 40.0))])
def test_normalisation_keeps_precision_of_small_values(dtype, low, high):
    """Before the centred map, obs of order 1 with bounds of 1e6 kept no correct digits in float32"""
    w_env = NormalisedEnvCSCA(_BoxEnv(low, high, dtype))
    space = w_env.unnorm_obs_space(None)
    centre = (jnp.asarray(space.low) + jnp.asarray(space.high)) / 2
    x = jrandom.uniform(jrandom.key(0), (10_000, len(low)), dtype, -3.0, 3.0) * jnp.minimum(1.0, _space_scale(space))
    x = x + centre

    for forward, backward, what in ((w_env.normalise_obs, w_env.unnormalise_obs, "obs"),
                                    (w_env.normalise_action, w_env.unnormalise_action, "action")):
        y = forward(x, None)
        assert y.dtype == dtype
        assert_ulp_close(backward(y, None), x, jnp.maximum(jnp.abs(x), jnp.abs(centre)), f"{what} round trip")
        # Against the float64 result, the one rounding of x - centre is an ulp of the larger of the two, over half_range
        half_range = (np.asarray(high) - np.asarray(low)) / 2
        exact = (np.asarray(x, np.float64) - np.asarray(centre, np.float64)) / half_range
        assert_ulp_close(y, exact, np.maximum(np.abs(np.asarray(x)), np.abs(np.asarray(centre))) / half_range,
                         f"normalised {what}", eps=_eps(y))


@pytest.mark.parametrize("env_name, cont_state, cont_action", [c for c in env_combinations() if c.values[1]])
def test_observation_bounds_fit_visited_obs(env_name, cont_state, cont_action):
    """
    The bounds set the normalisation, so they must cover what a random policy visits (>= 99% of entries per dim) and
    not dwarf it (some |normalised obs| >= 0.02 per dim, bounds of 1e6 around an attractor of size 3 gave 1e-6).
    Physical limits such as NPendulum's velocity clip of 60 are legitimately far above what a random policy reaches
    """
    env, params = make_or_skip(env_name, cont_state, cont_action, normalised=True, autoreset=True)
    reset_key, action_keys, step_keys = _rollout_keys(1000)
    _, state = env.reset(params, reset_key)
    actions = jax.vmap(env.action_space(params).sample)(action_keys)
    obs = np.asarray(_scan_steps(env, params, state, actions, step_keys)[0]).reshape(len(action_keys), -1)

    inside = np.mean(np.abs(obs) <= 1.0, axis=0)
    assert np.all(inside >= 0.99), f"fraction of obs inside the bounds per dim {inside}"
    reach = np.max(np.abs(obs), axis=0)
    assert np.all(reach >= 0.02), f"largest |normalised obs| per dim {reach}, the bounds dwarf the obs"


@pytest.mark.parametrize("env_name, cont_state, cont_action", env_combinations())
def test_normalised_generative_step(env_name, cont_state, cont_action):
    """A generative step from the normalised obs matches the bare step from the bare obs"""
    if not supports_generative_step(env_name, cont_state):
        pytest.skip(f"{env_name} has no generative step for cont_state={cont_state}")
    env, params = make_or_skip(env_name, cont_state, cont_action)
    w_env, w_params = make_or_skip(env_name, cont_state, cont_action, normalised=True)
    reset_key, action_keys, step_keys = _rollout_keys(50)
    obs, state = env.reset(params, reset_key)
    w_actions = jax.vmap(w_env.action_space(w_params).sample)(action_keys)
    to_env_action = jax.jit(lambda a: w_env.unnormalise_action(a, w_params)) if cont_action else (lambda a: a)
    space = env.observation_space(params)

    for w_action, key in zip(w_actions, step_keys):
        nobs, _, state, reward, _, _ = env.step(to_env_action(w_action), state, params, key)
        w_nobs, _, _, w_reward, _, _ = w_env.generative_step(w_action, w_env.normalise_obs(obs, w_params), w_params, key)
        # One step from a state rebuilt to within an ulp, so the error is an ulp times the one step growth
        chex.assert_trees_all_close(w_env.unnormalise_obs(w_nobs, w_params), nobs,
                                    atol=1e-9 * float(jnp.max(_space_scale(space))), rtol=0)
        chex.assert_trees_all_close(w_reward, reward, atol=1e-9, rtol=1e-9)
        obs = nobs


# # # Periodic dims, wrapped by the base env's apply_delta_obs (no wrapper layer)
########################################################################################################################
def _periodic_cases():
    return [c for c in env_combinations() if c.values[1]]


def _make_periodic_or_skip(env_name, cont_state, cont_action):
    env, params = make_or_skip(env_name, cont_state, cont_action)
    assert env is analysis.unwrap(env), "make with no options must return the bare env"
    if getattr(env, "periodic_dim", None) is None:
        pytest.skip(f"{env_name} has no periodic dims")
    space = env.observation_space(params)
    low = np.broadcast_to(np.asarray(space.low), space.shape)
    high = np.broadcast_to(np.asarray(space.high), space.shape)
    periodic = np.broadcast_to(np.asarray(env.periodic_dim, dtype=bool), space.shape)
    return env, params, low, high, periodic


@pytest.mark.parametrize("env_name, cont_state, cont_action", _periodic_cases())
def test_periodic_apply_delta_obs(env_name, cont_state, cont_action):
    env, params, low, high, periodic = _make_periodic_or_skip(env_name, cont_state, cont_action)
    reset_key, action_keys, step_keys = _rollout_keys()
    obs0, state = env.reset(params, reset_key)
    actions = jax.vmap(env.action_space(params).sample)(action_keys)
    nobs, delta_obs, _, _, _ = _scan_steps(env, params, state, actions, step_keys)
    obs = jnp.concatenate((obs0[None], nobs[:-1]))
    apply = jax.vmap(lambda o, d: env.apply_delta_obs(o, d, params))

    # The env keeps its periodic obs in [low, high), that is what makes high - low the period
    assert np.all((np.asarray(nobs) >= low) & (np.asarray(nobs) < high) | ~periodic)
    period = high - low

    # delta_obs is the change before the env wraps on periodic dims, so it differs from nobs - obs by whole periods,
    # and it is nobs - obs bitwise on the other dims
    delta, raw = np.asarray(delta_obs), np.asarray(nobs - obs)
    np.testing.assert_array_equal(delta[:, ~periodic], raw[:, ~periodic])
    eps = _eps(delta_obs)
    whole_periods = (delta - raw) / period
    assert np.all((np.abs(whole_periods - np.round(whole_periods)) <= ULPS * eps * np.maximum(1, np.abs(raw) / period))
                  | ~periodic)

    applied = np.asarray(apply(obs, delta_obs))
    np.testing.assert_array_equal(applied[:, ~periodic], np.asarray(obs + delta_obs)[:, ~periodic])
    assert_ulp_close(applied, nobs, np.maximum(np.abs(nobs), period), "apply_delta_obs against next obs")

    # Deltas that differ by whole periods land on the same obs, inside [low, high)
    k = np.random.default_rng(0).integers(-3, 4, size=delta_obs.shape)
    shifted = np.asarray(apply(obs, delta_obs + jnp.asarray(np.where(periodic, k * period, 0.0), delta_obs.dtype)))
    assert_ulp_close(shifted, nobs, 8 * np.maximum(np.abs(nobs), period), "apply_delta_obs with whole period shifts")
    assert np.all((shifted >= low) & (shifted < high) | ~periodic)


def _step_from_obs(env_name, obs, action=None):
    env, params = make_or_skip(env_name, True, True)
    obs = jnp.asarray(obs, dtype=env.observation_space(params).dtype)
    action = jnp.zeros(env.action_space(params).shape) if action is None else jnp.asarray(action)
    nobs, delta, _, _, _, _ = env.step(action, env.get_state(obs, params), params, jrandom.key(0))
    np.testing.assert_allclose(np.asarray(env.apply_delta_obs(obs, delta, params)), np.asarray(nobs), rtol=0,
                               atol=1e-12)
    return obs, np.asarray(nobs), np.asarray(delta)


@pytest.mark.parametrize("theta, theta_dot", [(3.13, 5.0),  # anticlockwise across theta = pi
                                              (-3.13, -5.0),  # clockwise
                                              (0.1, 5.0),  # no crossing
                                              ])
def test_pendulum_delta_is_the_rotation(theta, theta_dot):
    """theta's delta is theta_dot dt, the rotation, not a jump of 2 pi where the angle wraps"""
    _, nobs, delta = _step_from_obs("Pendulum-v0", (theta, theta_dot))
    np.testing.assert_allclose(delta[0], nobs[1] * 0.05, rtol=1e-12)  # no speed clip at these speeds


def test_cartpole_delta_does_not_alias_fast_spins():
    """
    A spin of over half a turn in one step is reported in full. The shortest signed difference would alias it into a
    rotation the other way, random control reached 0.45 (CartPole, at its old dt = 0.1) and 0.5 (NCartPole) of a turn
    per step
    """
    dt = bifurcagym.make("CartPole-v0", cont_state=True, cont_action=True)[0].dt
    theta_dot = 4.0 / dt  # 4 rad, past half a turn, in one step
    _, nobs, delta = _step_from_obs("CartPole-v0", (0.0, 0.0, 3.0, theta_dot))
    assert delta[2] > np.pi
    lo, hi = sorted((theta_dot, nobs[3]))
    assert 0.9 * lo * dt < delta[2] < 1.1 * hi * dt, "the delta must be the integrated rotation"


def test_map_deltas_are_the_lift():
    """The change of each map's lift before wrapping: linear in (x, y, u) for the cat map, (p', K sin theta + u) for
    the standard map, rather than a difference of wrapped points"""
    x, y, u = 0.7, 0.6, (0.01, -0.02)
    _, _, delta = _step_from_obs("CatMap-v0", (x, y), u)
    np.testing.assert_allclose(delta, (x + y + u[0], x + u[1]), rtol=0, atol=1e-15)

    env, params = make_or_skip("StandardMap-v0", True, True)
    theta, p, u = 2.0, 3.0, 0.04
    _, nobs, delta = _step_from_obs("StandardMap-v0", (theta, p), (u,))
    np.testing.assert_allclose(delta[1], params.K * np.sin(theta) + u, rtol=0, atol=1e-15)
    np.testing.assert_allclose(delta[0], nobs[1], rtol=0, atol=1e-15)  # theta moves by the new (wrapped) p


@pytest.mark.parametrize("env_name, cont_state, cont_action", _periodic_cases())
def test_periodic_wrap_edges(env_name, cont_state, cont_action):
    """Values at and just past the bounds, where remainder can round up to a full period"""
    env, params, low, high, periodic = _make_periodic_or_skip(env_name, cont_state, cont_action)
    dtype = env.observation_space(params).dtype
    period = high - low
    tiny = np.finfo(dtype).tiny
    probes = [low, high, np.nextafter(high, low), low - tiny, low - 1e-18, high + 1e-18, low + 3 * period,
              high - 5 * period, np.full_like(low, 1e6)]

    for probe in probes:
        wrapped = np.asarray(env.wrap_obs(jnp.asarray(probe, dtype), params))
        assert np.all((wrapped >= low) & (wrapped < high) | ~periodic), f"{probe} wrapped to {wrapped}"
        np.testing.assert_array_equal(wrapped[~periodic], np.asarray(probe, dtype)[~periodic])
        distance = np.abs(np.remainder(wrapped - np.asarray(probe, np.float64) + period / 2, period) - period / 2)
        assert np.all(distance[periodic] <= 8 * np.finfo(dtype).eps * np.maximum(np.abs(probe), period)[periodic])


@pytest.mark.parametrize("env_name, cont_state, cont_action", _periodic_cases())
def test_periodic_period_matches_dynamics(env_name, cont_state, cont_action):
    """
    Shifting a periodic coordinate by high - low must not change the next obs. A period from bounds that are not the
    env's own wrapping interval (CartPole had 3.14159 for pi) fails this
    """
    if not supports_generative_step(env_name, cont_state):
        pytest.skip(f"{env_name} has no generative step for cont_state={cont_state}")
    env, params, low, high, periodic = _make_periodic_or_skip(env_name, cont_state, cont_action)
    reset_key, action_keys, step_keys = _rollout_keys(50)
    obs0, state = env.reset(params, reset_key)
    actions = jax.vmap(env.action_space(params).sample)(action_keys)
    nobs = _scan_steps(env, params, state, actions, step_keys)[0]
    obs = jnp.concatenate((obs0[None], nobs[:-1]))
    period = jnp.asarray(np.where(periodic, high - low, 0.0), obs.dtype)

    def next_obs(o, a, k):
        return env.generative_step(a, o, params, k)[0]

    plain = jax.vmap(next_obs)(obs, actions, step_keys)
    for shift in (period, -period):
        moved = jax.vmap(next_obs)(obs + shift, actions, step_keys)
        # the shift itself rounds by an ulp of the period, which one step can amplify
        np.testing.assert_allclose(np.asarray(moved), np.asarray(plain), rtol=0, atol=1e-9 * float(np.max(high - low)))


# # # Autoreset wrapper
########################################################################################################################
def test_reset_key_is_independent_of_step_key_splits():
    key = jrandom.key(3)
    reset_key = jrandom.key_data(autoreset_wrapper.reset_key_from_step_key(key))
    used = [jrandom.key_data(key)]
    used += [jrandom.key_data(k) for n in range(1, 65) for k in jrandom.split(key, n)]
    used += [jrandom.key_data(jrandom.fold_in(key, i)) for i in range(4096)]
    assert not any(np.array_equal(reset_key, k) for k in used)


@pytest.mark.parametrize("env_name, cont_state, cont_action, normalised", env_combinations("normalised"))
def test_autoreset_matches_manual_reset(env_name, cont_state, cont_action, normalised):
    """Bitwise the inner env stepped and reset by hand, with dones forced so it resets several times"""
    base, params = make_or_skip(env_name, cont_state, cont_action, normalised=normalised)
    inner, i_params = _ForcedDone(base), params
    env = AutoResetWrapper(inner)
    reset_key, action_keys, step_keys = _rollout_keys(100)
    actions = jax.vmap(env.action_space(params).sample)(action_keys)

    def manual(state, xs):
        a, k = xs
        obs, delta_obs, ns, reward, done, _ = inner.step(a, state, i_params, k)
        r_obs, r_state = inner.reset(i_params, autoreset_wrapper.reset_key_from_step_key(k))
        ns = jax.tree.map(lambda x, y: jnp.where(done, x, y), r_state, ns)
        return ns, (jnp.where(done, r_obs, obs), jnp.where(done, 0, delta_obs), ns, reward, done)

    _, i_state = inner.reset(i_params, reset_key)
    _, state = env.reset(params, reset_key)
    expected = jax.lax.scan(manual, i_state, (actions, step_keys))[1]
    got = _scan_steps(env, params, state, actions, step_keys)

    assert int(jnp.sum(expected[4])) >= 2, "episodes were not short enough to test resets"
    for name, x, y in zip(("obs", "delta_obs", "states", "rewards", "dones"), got, expected):
        assert_bitwise(x, y, name)


@pytest.mark.parametrize("env_name, cont_state, cont_action, normalised", env_combinations("normalised"))
def test_autoreset_keeps_real_next_obs(env_name, cont_state, cont_action, normalised):
    """On the step that ends an episode, info holds the real next obs and delta, not the reset ones"""
    base, params = make_or_skip(env_name, cont_state, cont_action, normalised=normalised)
    env = AutoResetWrapper(base)
    _, state = base.reset(params, jrandom.key(0))
    state = state.replace(time=base.max_steps(params) - 1)
    action = base.action_space(params).sample(jrandom.key(1))

    nobs, delta_obs, _, _, done, _ = base.step(action, state, params, jrandom.key(2))
    _, _, _, _, w_done, info = env.step(action, state, params, jrandom.key(2))

    assert bool(done) and bool(w_done)
    assert_bitwise(info["real_next_obs"], nobs, "real_next_obs")
    assert_bitwise(info["real_delta_obs"], delta_obs, "real_delta_obs")
    assert bool(info["terminated"]) != bool(info["truncated"])


@pytest.mark.parametrize("env_name, cont_state, cont_action, normalised", env_combinations("normalised"))
def test_autoreset_boundary(env_name, cont_state, cont_action, normalised):
    wrapped_env, w_env_params = make_or_skip(env_name, cont_state, cont_action, normalised=normalised, autoreset=True)

    def cond_fn(val):
        return jnp.logical_and(jnp.logical_not(val[3]), val[4] < 100000)

    def step_fn(val):
        obs, state, key, _, steps = val
        key, action_key, step_key = jrandom.split(key, 3)
        action = wrapped_env.action_space(w_env_params).sample(action_key)
        next_obs, delta_obs, next_state, rew, done, info = wrapped_env.step(action, state, w_env_params, step_key)

        return next_obs, next_state, key, done, steps + 1

    key, reset_key = jrandom.split(jrandom.key(42))
    init_obs, init_state = wrapped_env.reset(w_env_params, reset_key)

    final_obs, final_state, _, hit_done, steps_taken = jax.lax.while_loop(cond_fn, step_fn,
                                                                          (init_obs, init_state, key, False, 0))

    assert hit_done, f"Environment {env_name} did not reach a done state."
    chex.assert_tree_all_finite(final_obs)

    reset_obs, _ = wrapped_env.reset(w_env_params, reset_key)
    assert final_obs.shape == reset_obs.shape and final_obs.dtype == reset_obs.dtype


# # # Metrics wrapper
########################################################################################################################
METRICS_WINDOW = 10


@pytest.mark.parametrize("env_name, cont_state, cont_action, normalised", env_combinations("normalised"))
def test_metrics(env_name, cont_state, cont_action, normalised):
    """Leaves the wrapped env bitwise unchanged, and reports exact episodic and windowed statistics"""
    base, params = make_or_skip(env_name, cont_state, cont_action, normalised=normalised)
    env = AutoResetWrapper(_ForcedDone(base, every=17))  # 17 and the window of 10 never line up, so both are tested
    m_env = MetricsWrapper(env, window=METRICS_WINDOW)
    reset_key, action_keys, step_keys = _rollout_keys(100)
    actions = jax.vmap(env.action_space(params).sample)(action_keys)

    obs, state = env.reset(params, reset_key)
    m_obs, m_state = m_env.reset(params, reset_key)
    assert_bitwise(m_obs, obs, "reset obs")
    assert_bitwise(m_state.env_state, state, "reset state")

    def scan_step(carry, xs):
        s, m_s = carry
        a, k = xs
        nobs, _, ns, reward, done, _ = env.step(a, s, params, k)
        m_nobs, _, m_ns, m_reward, m_done, m_info = m_env.step(a, m_s, params, k)
        return (ns, m_ns), (nobs, ns, reward, done, m_nobs, m_ns, m_reward, m_done, m_info)

    _, (nobs, states, rewards, dones, m_nobs, m_states, m_rewards, m_dones, m_info) = jax.lax.scan(
        scan_step, (state, m_state), (actions, step_keys))

    assert_bitwise(m_nobs, nobs, "obs")
    assert_bitwise(m_rewards, rewards, "rewards")
    assert_bitwise(m_dones, dones, "dones")
    assert_bitwise(m_states.env_state, states, "states")
    chex.assert_trees_all_equal(m_info["timestep"], jnp.arange(1, len(actions) + 1))

    rewards, dones = np.asarray(rewards, np.float64), np.asarray(dones)
    rtol = 1e-12 if m_info["returned_episode_returns"].dtype == jnp.float64 else 1e-5

    # Episodic: on each done, the reward summed and the steps counted since the previous done
    assert dones.sum() >= 2
    np.testing.assert_array_equal(np.asarray(m_info["returned_episode"]), dones)
    episode_ids = np.concatenate([np.zeros(1, dtype=int), np.cumsum(dones)[:-1]])
    episode_sums = np.bincount(episode_ids, weights=rewards)
    episode_lengths = np.bincount(episode_ids)
    np.testing.assert_allclose(np.asarray(m_info["returned_episode_returns"])[dones], episode_sums[episode_ids][dones],
                               rtol=rtol, atol=rtol)
    np.testing.assert_array_equal(np.asarray(m_info["returned_episode_lengths"])[dones],
                                  episode_lengths[episode_ids][dones])

    # Windowed: every METRICS_WINDOW steps, the mean reward over that window, regardless of dones
    window_done = np.asarray(m_info["returned_window"])
    np.testing.assert_array_equal(window_done, np.arange(1, len(actions) + 1) % METRICS_WINDOW == 0)
    window_means = rewards.reshape(-1, METRICS_WINDOW).mean(axis=1)
    np.testing.assert_allclose(np.asarray(m_info["returned_window_mean_reward"])[window_done], window_means,
                               rtol=rtol, atol=rtol)
    # Between windows the last completed mean is held, as the episodic statistics are between dones
    held = np.asarray(m_info["returned_window_mean_reward"])[METRICS_WINDOW - 1:]
    np.testing.assert_allclose(held, np.repeat(window_means, METRICS_WINDOW)[:len(held)], rtol=rtol, atol=rtol)


def test_metrics_state_behaves_as_env_state():
    """Fields are read and replaced through the metrics state, as on the env's own state"""
    import pickle

    env, params = make_or_skip("Lorenz63-v0", True, True)
    m_env, m_params = make_or_skip("Lorenz63-v0", True, True, autoreset=True, metrics=True)
    _, state = env.reset(params, jrandom.key(0))
    _, m_state = m_env.reset(m_params, jrandom.key(0))

    assert isinstance(m_state, MetricsEnvState)
    assert type(m_state.env_state) is type(state)
    for name in type(state).__dataclass_fields__:
        assert_bitwise(getattr(m_state, name), getattr(state, name), f"forwarded field {name}")

    moved = m_state.replace(x=jnp.asarray(3.0), episode_returns=jnp.asarray(1.5))
    assert float(moved.x) == 3.0 and float(moved.env_state.x) == 3.0 and float(moved.episode_returns) == 1.5
    assert type(moved.env_state) is type(state)
    assert float(jax.jit(lambda s: s.replace(x=s.x + 1.0))(moved).x) == 4.0
    with pytest.raises(TypeError):
        m_state.replace(not_a_field=0.0)
    with pytest.raises(AttributeError):
        _ = m_state.not_a_field

    assert_bitwise(pickle.loads(pickle.dumps(m_state)), m_state, "pickled state")

    # Every way of building a state gives a metrics state the wrapper can step from
    obs, _, stepped, _, _, _ = m_env.step(jnp.zeros(3), m_state, m_params, jrandom.key(1))
    for rebuilt in (m_env.get_state(obs, m_params),
                    m_env.generative_step(jnp.zeros(3), obs, m_params, jrandom.key(2))[2]):
        assert isinstance(rebuilt, MetricsEnvState)
        m_env.step(jnp.zeros(3), rebuilt, m_params, jrandom.key(3))


def test_metrics_window_must_be_positive():
    env, _ = make_or_skip("LogisticMap-v0", True, True)
    with pytest.raises(ValueError):
        MetricsWrapper(env, window=0)


# # # Action repeat wrapper
########################################################################################################################
def _manual_repeat(env, action, state, params, key, repeat):
    """The bare env held for repeat steps: first key unchanged, then fold_in(key, i), stopping at the first done"""
    obs, delta_obs, state, reward, done, info = env.step(action, state, params, key)

    for i in range(1, repeat):
        if bool(done):
            break
        obs, step_delta, state, step_reward, done, info = env.step(action, state, params, jrandom.fold_in(key, i))
        delta_obs, reward = delta_obs + step_delta, reward + step_reward

    return obs, delta_obs, state, reward, done, info


@pytest.mark.parametrize("env_name, normalised", [("Pendulum-v0", True), ("Lorenz63-v0", False), ("HenonMap-v0", True)])
def test_action_repeat_is_the_bare_env_held_for_k_steps(env_name, normalised):
    bare, params = bifurcagym.make(env_name, cont_state=True, cont_action=True, normalised=normalised)
    repeated, _ = bifurcagym.make(env_name, cont_state=True, cont_action=True, normalised=normalised, action_repeat=3)
    obs, state = bare.reset(params, jrandom.key(0))
    action = bare.action_space(params).sample(jrandom.key(1))

    for step in range(4):
        key = jrandom.key(10 + step)
        out = repeated.step(action, state, params, key)
        expected = _manual_repeat(bare, action, state, params, key, 3)
        # dynamics bitwise, obs maps (the normalised wrapper's affine maps) within ulps as for the other wrappers
        assert_bitwise(out[2:5], expected[2:5], f"{env_name} step {step} state, reward, done")
        scale = _space_scale(bare.observation_space(params))
        assert_ulp_close(out[0], expected[0], scale, f"{env_name} step {step} obs")
        assert_ulp_close(out[1], expected[1], scale, f"{env_name} step {step} delta_obs", eps=_eps(out[1]) * 3)
        # summed delta_obs is the change before wrapping, so apply_delta_obs lands on the final obs
        assert_ulp_close(bare.apply_delta_obs(obs, out[1], params), out[0], _space_scale(bare.observation_space(params)),
                         f"{env_name} apply_delta_obs", eps=_eps(out[0]) * 3)
        obs, state = out[0], out[2]


def test_action_repeat_stops_at_the_first_done_and_counts_decisions():
    bare, params = bifurcagym.make("CartPole-v0", cont_state=True, cont_action=True, swing_up=False)
    repeated, _ = bifurcagym.make("CartPole-v0", cont_state=True, cont_action=True, swing_up=False, action_repeat=50)
    _, state = bare.reset(params, jrandom.key(0))
    push = jnp.ones(1)  # full force one way, the pole falls past 12 degrees well inside 50 steps

    out = repeated.step(push, state, params, jrandom.key(1))
    expected = _manual_repeat(bare, push, state, params, jrandom.key(1), 50)

    assert bool(out[4]) and bool(out[5]["terminated"]) and not bool(out[5]["truncated"])
    assert 0 < int(out[2].time) < 50, "frozen at the step that fell, not stepped on to 50"
    assert_bitwise(out[:5], expected[:5], "repeat through a termination")
    assert repeated.max_steps(params) == math.ceil(bare.max_steps(params) / 50)
    assert repeated.dt == pytest.approx(50 * bare.dt)


def test_action_repeat_of_one_leaves_the_env_unwrapped():
    env, _ = bifurcagym.make("Pendulum-v0", cont_state=True, cont_action=True, action_repeat=1)

    assert not isinstance(env, ActionRepeatWrapper)
    with pytest.raises(ValueError):
        ActionRepeatWrapper(env, 0)
