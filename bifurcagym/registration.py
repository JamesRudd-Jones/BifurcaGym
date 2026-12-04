import jax

from bifurcagym.envs.classical_control import (acrobot,
                                               cartpole,
                                               deep_sea,
                                               n_cartpole,
                                               n_pendulum,
                                               pendulum,
                                               wet_chicken)

from bifurcagym.envs.continuous_time_chaos import (arnold_beltrami_childress_flow,
                                                   bickley_jet_flow,
                                                   chua,
                                                   double_gyre_flow,
                                                   kuramoto_sivashinsky,
                                                   lorenz63,
                                                   rossler,
                                                   )

from bifurcagym.envs.discrete_time_chaos import (cat_map,
                                                 henon_map,
                                                 ikeda_map,
                                                 logistic_map,
                                                 lozi_map,
                                                 skew_product,
                                                 standard_map,
                                                 tent_map,
                                                 )
from bifurcagym.envs.fluid_control import (fluidic_pinball,
                                           hydrogym_env,
                                           )
from bifurcagym.envs.locomotion import (mujoco_locomotion,
                                        )
from bifurcagym.wrappers import (ActionRepeatWrapper,
                                 AutoResetWrapper,
                                 MetricsWrapper,
                                 NormalisedWrapperCSDA,
                                 NormalisedWrapperCSCA,
                                 )


_selected_x64 = None


def make(env_id: str,
         cont_state: bool=False,
         cont_action: bool=False,
         normalised: bool=False,
         autoreset: bool=False,
         metrics: bool=False,
         metrics_window: int=1000,
         action_repeat: int=1,
         x64: bool=True,
         **env_kwargs):
    global _selected_x64

    if env_id not in registered_envs:
        raise ValueError(f"{env_id} is not in registered environments.")

    if _selected_x64 is not None and _selected_x64 != x64:
        raise ValueError(f"Cannot make {env_id} with x64={x64}, an env in this process already uses x64={_selected_x64}.")

    jax.config.update("jax_enable_x64", x64)



    # # # Classical Control
    ####################################################################################################################
    if env_id == "Acrobot-v0":
        if cont_state and cont_action:
            env = acrobot.AcrobotCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = acrobot.AcrobotCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "CartPole-v0":
        if cont_state and cont_action:
            env = cartpole.CartPoleCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = cartpole.CartPoleCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "NCartPole-v0":
        if cont_state and cont_action:
            env = n_cartpole.NCartPoleCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = n_cartpole.NCartPoleCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "NPendulum-v0":
        if cont_state and cont_action:
            env = n_pendulum.NPendulumCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = n_pendulum.NPendulumCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "Pendulum-v0":
        if cont_state and cont_action:
            env = pendulum.PendulumCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = pendulum.PendulumCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "WetChicken-v0":
        if cont_state and cont_action:
            env = wet_chicken.WetChickenCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = wet_chicken.WetChickenCSDA(**env_kwargs)
        elif not cont_state and not cont_action:
            env = wet_chicken.WetChickenDSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State Continuous Action version.")

    elif env_id == "DeepSea-v0":
        if not cont_state and not cont_action:
            env = deep_sea.DeepSeaDSDA(**env_kwargs)
        elif cont_state:
            raise ValueError("No Continuous State version.")
        else:
            raise ValueError("No Continuous Action version.")



    # # # Continuous Time Chaos
    ####################################################################################################################
    elif env_id == "ABCFlow-v0":
        if cont_state and cont_action:
            env = arnold_beltrami_childress_flow.ABCFlowCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = arnold_beltrami_childress_flow.ABCFlowCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "BickleyJetFlow-v0":
        if cont_state and cont_action:
            env = bickley_jet_flow.BickleyJetFlowCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = bickley_jet_flow.BickleyJetFlowCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "Chua-v0":
        if cont_state and cont_action:
            env = chua.ChuaCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = chua.ChuaCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "DoubleGyreFlow-v0":
        if cont_state and cont_action:
            env = double_gyre_flow.DoubleGyreFlowCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = double_gyre_flow.DoubleGyreFlowCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "KS-v0":
        if cont_state and cont_action:
            env = kuramoto_sivashinsky.KuramotoSivashinskyCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = kuramoto_sivashinsky.KuramotoSivashinskyCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "Lorenz63-v0":
        if cont_state and cont_action:
            env = lorenz63.Lorenz63CSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = lorenz63.Lorenz63CSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "Rossler-v0":
        if cont_state and cont_action:
            env = rossler.RosslerCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = rossler.RosslerCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")



    # # # Discrete Time Chaos
    ####################################################################################################################
    elif env_id == "HenonMap-v0":
        if cont_state and cont_action:
            env = henon_map.HenonMapCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = henon_map.HenonMapCSDA(**env_kwargs)
        elif not cont_state and not cont_action:
            env = henon_map.HenonMapDSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State Continuous Action version.")

    elif env_id == "IkedaMap-v0":
        if cont_state and cont_action:
            env = ikeda_map.IkedaMapCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = ikeda_map.IkedaMapCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "LogisticMap-v0":
        if cont_state and cont_action:
            env = logistic_map.LogisticMapCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = logistic_map.LogisticMapCSDA(**env_kwargs)
        elif not cont_state and not cont_action:
            env = logistic_map.LogisticMapDSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State Continuous Action version.")

    elif env_id == "LoziMap-v0":
        if cont_state and cont_action:
            env = lozi_map.LoziMapCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = lozi_map.LoziMapCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "CatMap-v0":
        if cont_state and cont_action:
            env = cat_map.CatMapCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = cat_map.CatMapCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "StandardMap-v0":
        if cont_state and cont_action:
            env = standard_map.StandardMapCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = standard_map.StandardMapCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "SkewProduct-v0":
        if cont_state and cont_action:
            env = skew_product.SkewProductCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = skew_product.SkewProductCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "TentMap-v0":
        if cont_state and cont_action:
            env = tent_map.TentMapCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = tent_map.TentMapCSDA(**env_kwargs)
        elif not cont_state and not cont_action:
            env = tent_map.TentMapDSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State Continuous Action version.")



    # # # Fluid Control
    ####################################################################################################################
    elif env_id == "FluidicPinball-v0":
        if cont_state and cont_action:
            env = fluidic_pinball.FluidicPinballCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = fluidic_pinball.FluidicPinballCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "HydroGym-Kolmogorov-v0":
        if cont_state and cont_action:
            env = hydrogym_env.KolmogorovFlowCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = hydrogym_env.KolmogorovFlowCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "HydroGym-Channel-v0":
        if cont_state and cont_action:
            env = hydrogym_env.ChannelFlowCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            raise ValueError("No Discrete Action version, 3^24 action combinations.")
        else:
            raise ValueError("No Discrete State version.")



    # # # Locomotion
    ####################################################################################################################
    elif env_id == "Hopper-v0":
        if cont_state and cont_action:
            env = mujoco_locomotion.HopperCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = mujoco_locomotion.HopperCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")

    elif env_id == "Walker2d-v0":
        if cont_state and cont_action:
            env = mujoco_locomotion.Walker2dCSCA(**env_kwargs)
        elif cont_state and not cont_action:
            env = mujoco_locomotion.Walker2dCSDA(**env_kwargs)
        else:
            raise ValueError("No Discrete State version.")



    # # # Other Environments
    ####################################################################################################################



    else:
        raise ValueError("Environment ID is not registered.")



    # # # Precision, some envs need float64 and importing HydroGym's channel flow enables x64 regardless of the setting
    ####################################################################################################################
    if not x64 and (env.requires_float64 or jax.config.jax_enable_x64):
        raise ValueError(f"{env_id} requires x64=True.")
    _selected_x64 = x64



    # # # Normalises the observation, action, and reward space
    ####################################################################################################################
    if normalised:
        if not cont_state and not cont_action:
            raise ValueError("Can't Normalise Discrete State Discrete Action.")
        elif cont_state and not cont_action:
            env = NormalisedWrapperCSDA(env)
        elif cont_state and cont_action:
            env = NormalisedWrapperCSCA(env)
        else:
            raise ValueError("No Normalising Wrapper for Discrete State Continuous Action.")

    # # # Holds each action for action_repeat steps, the agent's control rate on a fixed base dt
    ####################################################################################################################
    if action_repeat > 1:
        env = ActionRepeatWrapper(env, action_repeat)

    # # # Enables an autoresetting environment that works well with jax.lax.scan, but not necessary for a for loop with
    # conditionals that can't be Jitted
    ####################################################################################################################
    if autoreset:
        env = AutoResetWrapper(env)

    # # # Adds metrics for episodes and termination but also enables window metrics for avergae reward tasks (those with
    # no forced end)
    ####################################################################################################################
    if metrics:
        env = MetricsWrapper(env, window=metrics_window)

    return env, env.default_params


registered_envs = ["Acrobot-v0",
                   "CartPole-v0",
                   "NCartPole-v0",
                   "NPendulum-v0",
                   "Pendulum-v0",
                   "WetChicken-v0",
                   "DeepSea-v0",
                   "ABCFlow-v0",
                   "BickleyJetFlow-v0",
                   "Chua-v0",
                   "DoubleGyreFlow-v0",
                   "KS-v0",
                   "Lorenz63-v0",
                   "Rossler-v0",
                   "HenonMap-v0",
                   "IkedaMap-v0",
                   "LogisticMap-v0",
                   "LoziMap-v0",
                   "TentMap-v0",
                   "CatMap-v0",
                   "StandardMap-v0",
                   "SkewProduct-v0",
                   "FluidicPinball-v0",
                   "HydroGym-Kolmogorov-v0",
                   "HydroGym-Channel-v0",
                   "Hopper-v0",
                   "Walker2d-v0",
                   ]