from stable_baselines3 import DQN
from dino_env import DinoEnv


def main():

    env = DinoEnv()

    # Load trained model
    model = DQN.load("dino_ai")

    obs, _ = env.reset()

    while True:

        # Predict best action
        action, _ = model.predict(obs)

        # Execute action
        obs, reward, done, truncated, info = env.step(action)

        if done:
            obs, _ = env.reset()


if __name__ == "__main__":
    main()