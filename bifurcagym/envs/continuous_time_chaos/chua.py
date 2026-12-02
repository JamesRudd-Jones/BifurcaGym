import jax
import jax.numpy as jnp
import jax.random as jrandom
from bifurcagym.envs import base_env, utils
from bifurcagym import spaces
from flax import struct
from typing import Any, Dict, Tuple
import chex


@struct.dataclass
class EnvState(base_env.EnvState):
    x: jnp.ndarray  # shape (3,)


@struct.dataclass
class EnvParams:
    # typical double-scroll-ish set (dimensionless)
    alpha: float = 15.6
    beta: float = 28.0
    m0: float = -1.143
    m1: float = -0.714

    max_control: float = 0.05  # diode slope perturbation bound
    maximum_max_control: float = struct.field(False, default=0.05)  # maximum to ensure correct scaling

    @property
    def outer_equilibrium(self) -> float:
        """x of P+, where -x = f(x) on the outer branch x >= 1: (m1 + 1) x = m1 - m0"""
        return (self.m1 - self.m0) / (self.m1 + 1.0)


class ChuaCSCA(base_env.BaseEnvironment):
    """
    One common dimensionless Chua form:
      x' = alpha (y - x - f(x))
      y' = x - y + z
      z' = -beta y

    with piecewise-linear nonlinearity:
      f(x) = m1*x + 0.5*(m0 - m1)*(|x+1| - |x-1|)

    target: "p_plus" or "p_minus" (default P+), the outer equilibria (+-k, 0, -+k), k = (m1 - m0) / (m1 + 1)
    "origin" is the hovering variant: f = m0 x
    """

    def __init__(self, num_actions: int = 2, target: str = "p_plus", solver=utils.rk4_step, **env_kwargs):
        super().__init__(**env_kwargs)
        self.solver = solver

        self.target: str = target

        self.dt: float = 0.01
        self.horizon: int = 200
        self.max_steps_in_ep: int = int(200 // self.dt)
        self.num_actions: int = num_actions
        self.substeps: int = 5

        self.action_array: chex.Array = utils.action_permutations_generation(self.num_actions)

        self.requires_float64: bool = True

        self.start_point: chex.Array = jnp.array([0.1, 0.0, 0.0], dtype=jnp.float64)
        self.random_start: bool = True
        self.random_start_low: chex.Array = jnp.array([-1.0, -0.1, -1.0], dtype=jnp.float64)
        self.random_start_high: chex.Array = jnp.array([1.0, 0.1, 1.0], dtype=jnp.float64)
        # mean distance of the uncontrolled attractor from the target, 2.08 from the origin and 2.54 from P+-
        self.reward_scale: float = 2.0 if target == "origin" else 2.5

    @property
    def default_params(self) -> EnvParams:
        return EnvParams()

    def step_env(self,
                 input_action: chex.Numeric,
                 state: EnvState,
                 params: EnvParams,
                 key: chex.PRNGKey,
                 ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        u = self.action_convert(input_action, params)

        new_x = utils.integrate_explicit(self._f, state.time * self.dt, state.x, u, self.dt, self.substeps, params,
                                         solver=self.solver)
        new_state = EnvState(x=new_x, time=state.time + 1)

        reward, done = self.reward_and_done_function(input_action, state, new_state, params, key)

        obs_new = self.get_obs(new_state)
        obs_old = self.get_obs(state)

        return (obs_new,
                obs_new - obs_old,
                new_state,
                reward,
                done,
                {})

    def _f_nl(self, x: chex.Array, m0: chex.Numeric, m1: chex.Numeric) -> chex.Array:
        return m1 * x + 0.5 * (m0 - m1) * (jnp.abs(x + 1.0) - jnp.abs(x - 1.0))

    def _f(self, t: float, x: chex.Array, u: chex.Array, params: EnvParams) -> chex.Array:
        X, Y, Z = x[0], x[1], x[2]
        u = jnp.atleast_1d(u)
        m1_control = u[1] if self.num_actions > 1 else 0.0
        fx = self._f_nl(X, params.m0 + u[0], params.m1 + m1_control)
        dx = params.alpha * (Y - X - fx)
        dy = X - Y + Z
        dz = -params.beta * Y
        return jnp.array([dx, dy, dz], dtype=jnp.float64)

    def reset_env(self, params: EnvParams, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
        key, _key = jrandom.split(key)
        same_state = EnvState(x=self.start_point, time=0)
        rand_x = jrandom.uniform(_key, shape=(3,), minval=self.random_start_low, maxval=self.random_start_high, dtype=jnp.float64)
        random_state = EnvState(x=rand_x, time=0)
        state = jax.tree.map(lambda r, s: jax.lax.select(self.random_start, r, s), random_state, same_state)

        return self.get_obs(state), state

    def reward_and_done_function(self,
                                 input_action_t: chex.Numeric,
                                 state_t: EnvState,
                                 state_tp1: EnvState,
                                 params: EnvParams,
                                 key: chex.PRNGKey = None,
                                 ) -> Tuple[chex.Array, chex.Array]:
        err = state_tp1.x - self.target_obs(params)
        reward = jnp.exp(-jnp.linalg.norm(err) / self.reward_scale)

        boundary_done = jnp.linalg.norm(state_tp1.x) > 1e3

        return reward, boundary_done

    def target_obs(self, params: EnvParams) -> chex.Array:
        if self.target == "origin":
            return jnp.zeros(3, dtype=jnp.float64)

        k = params.outer_equilibrium if self.target == "p_plus" else -params.outer_equilibrium

        return jnp.array((k, 0.0, -k), dtype=jnp.float64)

    def action_convert(self, action: chex.Numeric, params: EnvParams) -> chex.Numeric:
        return jnp.clip(action, -params.max_control, params.max_control).squeeze()

    def get_obs(self, state: EnvState, key: chex.PRNGKey = None) -> chex.Array:
        return jnp.asarray(state.x)

    def get_state(self, obs: chex.Array, params: EnvParams) -> EnvState:
        return EnvState(x=jnp.asarray(obs), time=-1)

    def render_traj(self, trajectory_state: EnvState, params: EnvParams, file_path: str = "../animations"):
        import matplotlib.pyplot as plt
        import matplotlib.animation as animation
        import numpy as np

        states = np.asarray(trajectory_state.x)
        xs = states[:, 0]
        ys = states[:, 1]
        zs = states[:, 2]

        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_title(self.name)

        margin = 0.5
        ax.set_xlim(np.min(xs) - margin, np.max(xs) + margin)
        ax.set_ylim(np.min(ys) - margin, np.max(ys) + margin)
        ax.set_zlim(np.min(zs) - margin, np.max(zs) + margin)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        fixed_pt = np.asarray(self.target_obs(params))
        ax.plot([fixed_pt[0]], [fixed_pt[1]], [fixed_pt[2]], 'kx', markersize=8, label="Fixed Point")

        line, = ax.plot([], [], [], color='blue', linestyle='-', lw=1.5, alpha=0.7)
        dot, = ax.plot([], [], [], color='red', marker='o', markersize=6)

        ax.legend()

        def update(frame):
            line.set_data(xs[:frame], ys[:frame])
            line.set_3d_properties(zs[:frame])

            dot.set_data([xs[frame]], [ys[frame]])
            dot.set_3d_properties([zs[frame]])

            return line, dot

        anim = animation.FuncAnimation(fig,
                                       update,
                                       frames=states.shape[0],
                                       interval=self.dt * 1000,
                                       blit=False
                                       )

        anim.save(f"{file_path}_{self.name}.gif")
        plt.close()

    @property
    def name(self) -> str:
        return "Chua-v0"

    def action_space(self, params: EnvParams) -> spaces.Box:
        return spaces.Box(-params.maximum_max_control, params.maximum_max_control, shape=(self.num_actions,), dtype=jnp.float64)

    def observation_space(self, params: EnvParams) -> spaces.Box:
        high = jnp.array((3.0, 0.6, 5.0), dtype=jnp.float64)
        return spaces.Box(-high, high, shape=(3,), dtype=jnp.float64)


class ChuaCSDA(ChuaCSCA):
    def __init__(self, **env_kwargs):
        super().__init__(**env_kwargs)

    def action_convert(self, action: chex.Numeric, params: EnvParams) -> chex.Numeric:
        return self.action_array[action.squeeze()] * params.max_control

    def action_space(self, params: EnvParams) -> spaces.Discrete:
        return spaces.Discrete(len(self.action_array))