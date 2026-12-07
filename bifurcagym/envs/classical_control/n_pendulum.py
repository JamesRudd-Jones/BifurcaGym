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
    theta: jnp.ndarray      # shape (n_links,)
    theta_dot: jnp.ndarray  # shape (n_links,)


@struct.dataclass
class EnvParams:
    # for now links are standardised to be the same
    max_speed: float = 60.0
    maximum_max_speed: float = struct.field(False, default=60.0)
    gravity: float = 10.0
    mass: float = 1.0
    length: float = 1.0

    max_torque: float = 2.0
    maximum_max_torque: float = struct.field(False, default=2.0)

    theta_threshold: float = 0.07


class NPendulumCSDA(base_env.BaseEnvironment):
    """
    N-link pendulum swing up, where control torque is applied only at the base joint (index 0)
    Angles are relative joint angles; absolute link orientation = cumsum(theta), 0 is hanging down and pi is upright
    (unlike Pendulum-v0 where 0 is upright). Episodes start near hanging and the goal is every link upright
    Links are uniform rods; the full equations of motion (including inertial coupling) come from the Lagrangian via
    autodiff, see kinetic_energy and potential_energy
    """

    def __init__(self, n_links: int=2, swing_up: bool = True, solver=utils.rk4_step, **env_kwargs):
        super().__init__(**env_kwargs)
        self.solver = solver
        self.swing_up: bool = swing_up

        self.dt: float = 0.05
        self.horizon: int = 200
        self.max_steps_in_ep: int = 1000
        self.n_links:int = n_links
        self.substeps: int = 2

        # obs is (thetas, theta_dots) so only the first n_links dims wrap
        self.periodic_dim: chex.Array = jnp.concatenate((jnp.ones(self.n_links), jnp.zeros(self.n_links)))

        self.action_array: chex.Array = jnp.array((0.0, 1.0, -1.0))

        self.requires_float64: bool = True

    @property
    def default_params(self) -> EnvParams:
        # gravity's torque at the base grows as n^2 (n m at height n L / 2), so we also scale the torque to keep the
        # ratio of 2 max_torque / (m g l) = 0.4. Therefore is 2 Nm for 1 link, 8 for 2, 18 for 3, etc etc
        max_torque = 2.0 * self.n_links ** 2
        return EnvParams(max_torque=max_torque, maximum_max_torque=max_torque)

    def step_env(self,
                 input_action: chex.Numeric,
                 state: EnvState,
                 params: EnvParams,
                 key: chex.PRNGKey,
                 ) -> Tuple[chex.Array, chex.Array, EnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        action = self.action_convert(input_action, params)

        x0 = jnp.concatenate([state.theta, state.theta_dot])

        xf = utils.integrate_explicit(self.dynamics_eom, state.time * self.dt, x0, action, self.dt, self.substeps,
                                      params, solver=self.solver)

        unwrapped_theta = xf[:self.n_links]
        new_theta_dot = xf[self.n_links:]

        new_theta = self._angle_normalise(unwrapped_theta)
        # TODO if necessary in future add quadratic air drag on the links (torque -c * theta_dot * |theta_dot|) rather than clip to prevent the explosion
        new_theta_dot = jnp.clip(new_theta_dot, -params.max_speed, params.max_speed)

        new_state = EnvState(theta=new_theta, theta_dot=new_theta_dot, time=state.time+1)

        reward, done = self.reward_and_done_function(input_action, state, new_state, params, key)

        return (self.get_obs(new_state),
                self.get_obs(new_state.replace(theta=unwrapped_theta)) - self.get_obs(state),  # before wrapping
                new_state,
                reward,
                done,
                {})

    @staticmethod
    def kinetic_energy(q: chex.Array, q_dot: chex.Array, params) -> chex.Array:
        phi = jnp.cumsum(q)
        phi_dot = jnp.cumsum(q_dot)

        L = params.length
        m = params.mass

        # Velocities of joints 0 to N-1
        v_joint_x = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(L * phi_dot * jnp.cos(phi))[:-1]])
        v_joint_y = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(L * phi_dot * jnp.sin(phi))[:-1]])

        # Velocities of centre of mass (COM) for each link
        v_com_x = v_joint_x + (L / 2) * phi_dot * jnp.cos(phi)
        v_com_y = v_joint_y + (L / 2) * phi_dot * jnp.sin(phi)

        v_sq = v_com_x ** 2 + v_com_y ** 2
        inertia = (1.0 / 12.0) * m * L ** 2  # Moment of inertia for uniform rod about COM

        # K = 1/2 m v^2 + 1/2 I w^2
        K = jnp.sum(0.5 * m * v_sq + 0.5 * inertia * phi_dot ** 2)
        return K

    @staticmethod
    def potential_energy(q: chex.Array, params) -> chex.Array:
        phi = jnp.cumsum(q)
        L = params.length
        m = params.mass

        # Y-positions of joints 0 to N-1 (y goes down negatively)
        dy = -L * jnp.cos(phi)
        joint_y = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(dy)[:-1]])

        com_y = joint_y - (L / 2) * jnp.cos(phi)

        V = jnp.sum(m * params.gravity * com_y)
        return V

    def compute_bias(self, q: chex.Array, q_dot: chex.Array, params) -> chex.Array:
        G = jax.grad(self.potential_energy, argnums=0)(q, params)
        dK_dq = jax.grad(self.kinetic_energy, argnums=0)(q, q_dot, params)

        # To get \dot{M} * \dot{q}, we take the Jacobian-vector product of momentum wrt q
        def momentum_func(q_val):
            return jax.grad(self.kinetic_energy, argnums=1)(q_val, q_dot, params)

        _, M_dot_q_dot = jax.jvp(momentum_func, (q,), (q_dot,))

        return M_dot_q_dot - dK_dq + G

    def dynamics_eom(self, t: float, x: chex.Array, u: chex.Array, params) -> chex.Array:
        n = self.n_links
        q = x[:n]
        q_dot = x[n:]

        # Apply control torque ONLY at the base joint
        tau = jnp.zeros(n).at[0].set(jnp.squeeze(u))

        M = jax.hessian(self.kinetic_energy, argnums=1)(q, q_dot, params)
        bias = self.compute_bias(q, q_dot, params)

        q_ddot = jnp.linalg.solve(M, tau - bias)

        return jnp.concatenate([q_dot, q_ddot])

    @staticmethod
    def _angle_normalise(x: jnp.ndarray) -> jnp.ndarray:
        return ((x + jnp.pi) % (2 * jnp.pi)) - jnp.pi

    def reset_env(self, params: EnvParams, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
        high_theta = jnp.pi * 0.5 if self.swing_up else 0.01
        high_thdot = 1.0 if self.swing_up else 0.01
        start = jnp.zeros(self.n_links) if self.swing_up else self.target_obs(params)[:self.n_links]
        key1, key2 = jrandom.split(key)
        theta_init = start + jrandom.uniform(key1, shape=(self.n_links,), minval=-high_theta, maxval=high_theta)
        thdot_init = jrandom.uniform(key2, shape=(self.n_links,), minval=-high_thdot, maxval=high_thdot)

        state = EnvState(theta=self._angle_normalise(theta_init),
                         theta_dot=thdot_init,
                         time=0)

        return self.get_obs(state), state

    def reward_and_done_function(self,
                                 input_action_t: chex.Numeric,
                                 state_t: EnvState,
                                 state_tp1: EnvState,
                                 params: EnvParams,
                                 key: chex.PRNGKey = None,
                                 ) -> Tuple[chex.Array, chex.Array]:
        target = self.target_obs(params)
        angle_abs_tp1 = jnp.cumsum(state_tp1.theta)
        cost_angles = jnp.sum(self._angle_normalise(angle_abs_tp1 - jnp.cumsum(target[:self.n_links])) ** 2)
        cost_vel = 0.1 * jnp.sum((state_tp1.theta_dot - target[self.n_links:]) ** 2)
        action_vec = self.action_convert(input_action_t, params)
        cost_action = 0.001 * jnp.sum(action_vec ** 2)
        cost = cost_angles + cost_vel + cost_action

        if self.swing_up:
            return -cost, jnp.array(False)

        # in (0, 1] as balance can fail so falling early forfeits reward
        deviation = self._angle_normalise(angle_abs_tp1 - jnp.cumsum(target[:self.n_links]))

        return jnp.exp(-cost), jnp.any(jnp.abs(deviation) > params.theta_threshold)

    def target_obs(self, params: EnvParams) -> chex.Array:
        return jnp.zeros(2 * self.n_links).at[0].set(jnp.pi)

    def action_convert(self, action: chex.Numeric, params: EnvParams) -> chex.Array:
        return self.action_array[action.squeeze()] * params.max_torque

    def get_obs(self, state: EnvState, key: chex.PRNGKey = None) -> chex.Array:
        return jnp.concatenate([state.theta, state.theta_dot])

    def get_state(self, obs: chex.Array, params: EnvParams) -> EnvState:
        n = self.n_links
        return EnvState(theta=obs[:n], theta_dot=obs[n:], time=-1)

    def render_traj(self, trajectory_state: EnvState, params: EnvParams, file_path: str = "../animations"):
        import matplotlib.pyplot as plt
        import matplotlib.animation as animation
        import numpy as np

        # compute link endpoints for a trajectory: theta trajectory shape (T, n_links)
        theta_traj = np.asarray(trajectory_state.theta)      # can be (T, n) or (n,) single time
        length = float(params.length)  # all links share one length

        if theta_traj.ndim == 1:
            theta_traj = theta_traj[np.newaxis, ...]
        T = theta_traj.shape[0]

        def endpoints_for_frame(theta_frame, length):
            # theta_frame: (n,)
            abs_angles = np.cumsum(theta_frame)  # absolute orientation of each link
            xs, ys = [], []
            x, y = 0.0, 0.0
            for ang in abs_angles:
                dx = length * np.sin(ang)
                dy = -length * np.cos(ang)
                x += dx
                y += dy
                xs.append(x)
                ys.append(y)
            return np.array(xs), np.array(ys)

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.set_title(self.name)
        reach = length * self.n_links
        ax.set_xlim(-reach * 1.2, reach * 1.2)
        ax.set_ylim(-reach * 1.2, reach * 1.2)
        ax.set_aspect('equal')
        ax.grid(True)

        xs0, ys0 = endpoints_for_frame(theta_traj[0], length)
        line, = ax.plot([0.0] + xs0.tolist(), [0.0] + ys0.tolist(), lw=3, c='k', marker='o')
        circle_patches = []
        bob_radius = 0.08
        for (x_i, y_i) in zip(xs0, ys0):
            circle = plt.Circle((float(x_i), float(y_i)), bob_radius, fc='r', zorder=3)
            ax.add_patch(circle)
            circle_patches.append(circle)

        def update(frame):
            xs, ys = endpoints_for_frame(theta_traj[frame], length)
            line.set_data([0.0] + xs.tolist(), [0.0] + ys.tolist())
            for (circle, x_i, y_i) in zip(circle_patches, xs, ys):
                circle.set_center((float(x_i), float(y_i)))
            return (line, *circle_patches)

        anim = animation.FuncAnimation(fig,
                                       update,
                                       frames=T,
                                       interval=self.dt * 1000,
                                       blit=True
                                       )
        anim.save(f"{file_path}_{self.name}.gif")
        plt.close()

    @property
    def name(self) -> str:
        return "NPendulum-v0"

    def action_space(self, params: EnvParams) -> spaces.Discrete:
        return spaces.Discrete(len(self.action_array))

    def observation_space(self, params: EnvParams) -> spaces.Box:
        high = jnp.concatenate([jnp.ones((self.n_links,)) * jnp.pi, jnp.ones((self.n_links,)) * params.maximum_max_speed])
        return spaces.Box(-high, high, (2 * self.n_links,))


class NPendulumCSCA(NPendulumCSDA):
    def __init__(self, **env_kwargs):
        super().__init__(**env_kwargs)

    def action_convert(self, action: chex.Numeric, params: EnvParams) -> chex.Numeric:
        return jnp.clip(action, -params.max_torque, params.max_torque).squeeze()

    def action_space(self, params: EnvParams) -> spaces.Box:
        return spaces.Box(-params.maximum_max_torque, params.maximum_max_torque, shape=(1,))
