import os

from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack
from dino_env import DinoEnv


def make_env():
    def _init():
        return DinoEnv()
    return _init


def main():
    TIMESTEPS = 1_000_000
    MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dino_ai")
    N_ENVS = 8

    # Check environment
    env = DinoEnv()
    check_env(env)
    env.close()

    # Parallel environments
    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)

    model = DQN("CnnPolicy", env, verbose=1)
    model.learn(total_timesteps=TIMESTEPS)

    model.save(MODEL_PATH)
    env.close()


if __name__ == "__main__":
    main()