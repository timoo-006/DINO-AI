import os
import base64
import gymnasium as gym
import numpy as np
import cv2

from gymnasium import spaces
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.keys import Keys


class DinoEnv(gym.Env):
    """
    Chrome Dino Game — Gym environment.

    Actions:
        0 = nothing
        1 = jump
        2 = duck

    Observation:
        84x200 grayscale frame
    """

    ACTION_NOTHING = 0
    ACTION_JUMP = 1
    ACTION_DUCK = 2

    FRAME_SIZE = (84, 200)

    def __init__(self):
        super().__init__()

        # Start Chrome browser and open the Dino game
        self.driver = self._create_driver()
        game_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dino.html")
        self.driver.get(f"file://{game_path}")

        # Cache body element for sending keyboard actions
        self.body = self.driver.find_element("tag name", "body")

        # Gym action space: 3 discrete actions
        self.action_space = spaces.Discrete(3)

        # Observation: grayscale frame with shape (84, 200, 1)
        self.observation_space = spaces.Box(
            0, 255, shape=(*self.FRAME_SIZE, 1), dtype=np.uint8
        )

    def step(self, action):
        """Apply action, advance the game one step, and return environment state."""
        self._apply_action(action)

        done = self._is_crashed()
        reward = self._reward(done, action)
        observation = self._capture_frame()

        return observation, reward, done, False, {}

    def reset(self, seed=None, options=None):
        """Restart the Dino game and return the first observation."""
        super().reset(seed=seed)

        self.driver.execute_script("Runner.instance_.restart()")

        # A freshly loaded game ignores restart() and only starts on the first jump
        if not self.driver.execute_script("return Runner.instance_.activated"):
            self.body.send_keys(Keys.SPACE)

        observation = self._capture_frame()

        return observation, {}

    def close(self):
        """Clean up browser when the environment is closed."""
        self.driver.quit()

    # -----------------------
    # Private helper methods
    # -----------------------

    def _create_driver(self):
        """Create and configure the Chrome WebDriver."""
        options = Options()
        options.add_argument("--mute-audio")
        return webdriver.Chrome(options=options)

    def _capture_frame(self):
        """
        Capture the game canvas and convert it to an 84x200 grayscale frame.
        """
        data = self.driver.execute_script(
            "return document.querySelector('canvas.runner-canvas')"
            ".toDataURL('image/png').substring(22);"
        )

        img = cv2.imdecode(
            np.frombuffer(base64.b64decode(data), np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )

        img = img[150:, :]  # discard sky rows
        img = cv2.resize(img, (self.FRAME_SIZE[1], self.FRAME_SIZE[0])).astype(np.uint8)
        return np.expand_dims(img, axis=-1) # Add channel dimension -> shape (84, 200, 1)

    def _apply_action(self, action):
        """Send keyboard input to the game based on the chosen action."""
        if action == self.ACTION_JUMP:
            self.body.send_keys(Keys.SPACE)
        elif action == self.ACTION_DUCK:
            self.body.send_keys(Keys.ARROW_DOWN)

    def _is_crashed(self):
        """Check whether the Dino has crashed."""
        return self.driver.execute_script("return Runner.instance_.crashed")

    def _reward(self, done, action):
        """
        Reward function:

        +0.1  survive one step
        -0.02 unnecessary action (jump/duck)
        -1    crash
        """

        if done:
            return -1

        reward = 0.1  # survival reward

        if action in (self.ACTION_JUMP, self.ACTION_DUCK):
            reward -= 0.02

        return reward