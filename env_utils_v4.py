try:
    import gymnasium as gym
    GYM_BACKEND = "gymnasium"
except ImportError:
    import gym
    GYM_BACKEND = "gym"


def make_env(env_name, render=False, render_mode=None):
    kwargs = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    elif GYM_BACKEND == "gymnasium" and render:
        kwargs["render_mode"] = "human"
    return gym.make(env_name, **kwargs)


def reset_env(env, seed=None):
    if seed is not None:
        try:
            result = env.reset(seed=seed)
        except TypeError:
            if hasattr(env, "seed"):
                env.seed(seed)
            result = env.reset()
    else:
        result = env.reset()

    if isinstance(result, tuple):
        return result[0], result[1]
    return result, {}


def step_env(env, action):
    result = env.step(action)
    if len(result) == 5:
        next_state, reward, terminated, truncated, info = result
        done = terminated or truncated
        return next_state, reward, done, terminated, truncated, info

    next_state, reward, done, info = result
    return next_state, reward, done, done, False, info


def seed_action_space(env, seed):
    if hasattr(env, "action_space") and hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)
