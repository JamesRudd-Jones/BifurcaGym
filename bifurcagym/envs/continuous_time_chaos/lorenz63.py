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
    x: jnp.ndarray


@struct.dataclass
class EnvParams:
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0

    max_control: chex.Array = struct.field(default_factory=lambda: jnp.array((2.0, 5.0, 0.5)))  # 2.0  # 5.0  # rho perturbation bound
    maximum_max_control: chex.Array = struct.field(False, default=2.0)


class Lorenz63CSCA(base_env.BaseEnvironment):
    """
    Lorenz system:
      x' = sigma (y - x)
      y' = x (rho - z) - y
      z' = x y - beta z

    target: "c_plus" or "c_minus" (default C+), the equilibria (+-sqrt(beta (rho - 1)), +-sqrt(beta (rho - 1)), rho - 1)
    where the controls act to first order to stabilise the map
    "origin" is a hovering variant
    """

    def __init__(self, random_start: bool = True, target: str = "c_plus", solver=utils.rk4_step, **env_kwargs):
        super().__init__(**env_kwargs)
        self.solver = solver

        self.target: str = target

        self.dt: float = 0.01
        self.horizon: int = 200
        self.max_steps_in_ep: int = int(200 // self.dt)
        self.num_actions: int = 3
        self.substeps: int = 5

        self.action_array: chex.Array = utils.action_permutations_generation(self.num_actions)

        self.requires_float64: bool = True

        self.start_point: chex.Array = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float64)
        self.random_start: bool = random_start
        self.random_start_low: chex.Array = jnp.array([-10.0, -10.0, 0.0], dtype=jnp.float64)
        self.random_start_high: chex.Array = jnp.array([10.0, 10.0, 30.0], dtype=jnp.float64)
        # mean distance of the uncontrolled attractor from the target, 26.2 from the origin and 17.7 from C+-
        self.reward_scale: float = 25.0 if target == "origin" else 17.5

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

    def _f(self, t: float, x: chex.Array, u: chex.Array, params: EnvParams) -> chex.Array:
        X, Y, Z = x[0], x[1], x[2]
        dx = (params.sigma + u[0]) * (Y - X)
        dy = X * ((params.rho + u[1]) - Z) - Y
        dz = X * Y - (params.beta + u[2]) * Z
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

        sign = 1.0 if self.target == "c_plus" else -1.0
        q = jnp.sqrt(params.beta * (params.rho - 1.0))

        return jnp.array((sign * q, sign * q, params.rho - 1.0), dtype=jnp.float64)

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

        margin = 2.0
        ax.set_xlim(np.min(xs) - margin, np.max(xs) + margin)
        ax.set_ylim(np.min(ys) - margin, np.max(ys) + margin)
        ax.set_zlim(np.min(zs) - margin, np.max(zs) + margin)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        fixed_pt = np.asarray(self.target_obs(params))
        ax.plot([fixed_pt[0]], [fixed_pt[1]], [fixed_pt[2]], 'kx', markersize=8, label="Fixed Point")

        line, = ax.plot([], [], [], color='blue', linestyle='-', lw=1.0, alpha=0.8)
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
        return "Lorenz63-v0"

    def action_space(self, params: EnvParams) -> spaces.Box:
        return spaces.Box(-params.maximum_max_control, params.maximum_max_control, shape=(self.num_actions,), dtype=jnp.float64)

    def observation_space(self, params: EnvParams) -> spaces.Box:
        low = jnp.array([-25.0, -35.0, -10.0], dtype=jnp.float64)
        high = jnp.array([25.0, 35.0, 60.0], dtype=jnp.float64)

        return spaces.Box(low=low, high=high, shape=(3,), dtype=jnp.float64)


class Lorenz63CSDA(Lorenz63CSCA):
    def __init__(self, **env_kwargs):
        super().__init__(**env_kwargs)

    def action_convert(self, action: chex.Numeric, params: EnvParams) -> chex.Numeric:
        return self.action_array[action.squeeze()] * params.max_control

    def action_space(self, params: EnvParams) -> spaces.Discrete:
        return spaces.Discrete(len(self.action_array))
