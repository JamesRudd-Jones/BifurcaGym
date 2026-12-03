import jax.numpy as jnp
import jax.random as jrandom
from bifurcagym.envs import base_env
from bifurcagym import spaces
from flax import struct
from typing import Any, Dict, Tuple
import chex


@struct.dataclass
class EnvState(base_env.EnvState):
    theta: jnp.ndarray
    theta_dot: jnp.ndarray


@struct.dataclass
class EnvParams:
    max_speed: float = 8.0
    maximum_max_speed: float = struct.field(False, default=8.0)
    gravity: float = 10.0
    mass: float = 1.0
    length: float = 1.0

    max_torque: float = 2.0
    maximum_max_torque: float = struct.field(False, default=2.0)


class PendulumCSDA(base_env.BaseEnvironment):
    """
    swing_up=True: starts anywhere on the circle, reward -cost, never terminates
    swing_up=False: starts near upright, reward exp(-cost) in (0, 1] and terminates past theta_threshold(params)
    """

    def __init__(self, swing_up: bool = True, **env_kwargs):
        super().__init__(**env_kwargs)
        self.swing_up: bool = swing_up

        self.dt: float = 0.05
        self.horizon: int = 200
        self.max_steps_in_ep: int = 1000

        self.periodic_dim: chex.Array = jnp.array((1, 0))  # theta wraps on [-pi, pi)

        self.action_array: chex.Array = jnp.array((0.0, 1.0, -1.0))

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
        action = self.action_convert(input_action, params)

        newthdot = (state.theta_dot + (-3 * params.gravity / (2 * params.length) * jnp.sin(state.theta + jnp.pi) +
                                       3.0 / (params.mass * params.length ** 2) * action) * self.dt)
        unnorm_newth = state.theta + newthdot * self.dt
        newth = self._angle_normalise(unnorm_newth)
        newthdot = jnp.clip(newthdot, -params.max_speed, params.max_speed)

        new_state = EnvState(theta=newth, theta_dot=newthdot, time=state.time+1)

        reward, done = self.reward_and_done_function(input_action, state, new_state, params, key)

        return (self.get_obs(new_state),
                self.get_obs(new_state.replace(theta=unnorm_newth)) - self.get_obs(state),  # rotation before wrapping
                new_state,
                reward,
                done,
                {})

    @staticmethod
    def _angle_normalise(x):
        return ((x + jnp.pi) % (2 * jnp.pi)) - jnp.pi

    def theta_threshold(self, params: EnvParams) -> chex.Numeric:
        """
        theta_ddot = 3 g / (2 l) sin(theta) + 3 u / (m l^2), torque holds the pole at rest only when
        |sin(theta)| <= 2 max_torque / (m g l), 23.6 degrees
        """
        return jnp.arcsin(jnp.minimum(2 * params.max_torque / (params.mass * params.gravity * params.length), 1.0))

    def reset_env(self, params: EnvParams, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
        high = jnp.array([jnp.pi, 1]) if self.swing_up else jnp.array([0.05, 0.05])
        init_state = jrandom.uniform(key, shape=(2,), minval=-high, maxval=high)
        state = EnvState(theta=init_state[0],
                         theta_dot=init_state[1],
                         time=0)

        return self.get_obs(state), state

    def reward_and_done_function(self,
                                 input_action_t: chex.Numeric,
                                 state_t: EnvState,
                                 state_tp1: EnvState,
                                 params: EnvParams,
                                 key: chex.PRNGKey = None,
                                 ) -> Tuple[chex.Array, chex.Array]:
        action_t = self.action_convert(input_action_t, params)
        target = self.target_obs(params)
        costs = (self._angle_normalise(state_tp1.theta - target[0]) ** 2
                 + 0.1 * (state_tp1.theta_dot - target[1]) ** 2
                 + 0.001 * (action_t ** 2))

        if self.swing_up:
            return -costs, jnp.array(False)

        # in (0, 1] as balance can fail so falling early forfeits reward
        fallen = jnp.abs(self._angle_normalise(state_tp1.theta - target[0])) > self.theta_threshold(params)

        return jnp.exp(-costs), fallen

    def target_obs(self, params: EnvParams) -> chex.Array:
        return jnp.zeros(2)  # upright at rest

    def action_convert(self, action: chex.Numeric, params: EnvParams) -> chex.Numeric:
        return self.action_array[action.squeeze()] * params.max_torque

    def get_obs(self, state: EnvState, key: chex.PRNGKey = None) -> chex.Array:
        return jnp.array([state.theta, state.theta_dot])

    def get_state(self, obs: chex.Array, params: EnvParams) -> EnvState:
        return EnvState(theta=obs[0], theta_dot=obs[1], time=-1)

    def render_traj(self, trajectory_state: EnvState, params: EnvParams, file_path: str = "../animations"):
        import matplotlib.pyplot as plt
        import matplotlib.animation as animation
        import numpy as np

        def get_coords(theta, length):
            return -length * jnp.sin(theta), length * jnp.cos(theta)

        thetas = np.asarray(trajectory_state.theta)
        lengths = np.asarray(params.length)

        max_length = np.max(lengths)

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.set_title(self.name)
        ax.set_xlim(-max_length * 1.2, max_length * 1.2)
        ax.set_xlabel("X")
        ax.set_ylim(-max_length * 1.2, max_length * 1.2)
        ax.set_ylabel("Y")
        ax.set_aspect('equal')
        ax.grid(True)
        x0, y0 = get_coords(thetas[0], lengths[0])
        line, = ax.plot([0, x0], [0, y0], lw=3, c='k')
        # time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)
        bob_radius = 0.08
        circle = ax.add_patch(plt.Circle((x0, y0), bob_radius, fc='r', zorder=3))

        def update(frame):
            x, y = get_coords(thetas[frame], lengths[frame])
            line.set_data([0, x], [0, y])
            circle.set_center((x, y))
            return line, circle

        anim = animation.FuncAnimation(fig,
                                       update,
                                       frames=thetas.shape[0],
                                       interval=self.dt * 1000,
                                       blit=True
                                       )
        anim.save(f"{file_path}_{self.name}.gif")
        plt.close()

    @property
    def name(self) -> str:
        return "Pendulum-v0"

    def action_space(self, params: EnvParams) -> spaces.Discrete:
        return spaces.Discrete(len(self.action_array))

    def observation_space(self, params: EnvParams) -> spaces.Box:
        high = jnp.array([jnp.pi, params.maximum_max_speed])
        return spaces.Box(-high, high, (2,))


class PendulumCSCA(PendulumCSDA):
    def __init__(self, **env_kwargs):
        super().__init__(**env_kwargs)

    def action_convert(self, action: chex.Numeric, params: EnvParams) -> chex.Numeric:
        return jnp.clip(action, -params.max_torque, params.max_torque).squeeze()

    def action_space(self, params: EnvParams) -> spaces.Box:
        return spaces.Box(-params.maximum_max_torque, params.maximum_max_torque, shape=(1,))
