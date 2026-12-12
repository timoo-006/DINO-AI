import os

from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from dino_env import DinoEnv

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dino_ai")


def main():

    # Same observation pipeline as in training: 4 stacked frames
    env = DummyVecEnv([DinoEnv])
    env = VecFrameStack(env, n_stack=4)

    # Load trained model
    model = DQN.load(MODEL_PATH)

    obs = env.reset()

    try:
        while True:

            # Predict best action (no random exploration)
            action, _ = model.predict(obs, deterministic=True)

            # Execute action (the VecEnv resets the game automatically after a crash)
            obs, rewards, dones, infos = env.step(action)

    except KeyboardInterrupt:
        pass

    finally:
        env.close()


if __name__ == "__main__":
    main()
