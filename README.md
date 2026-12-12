# DINO-AI

An AI that teaches itself to play the Chrome Dino game using **reinforcement learning**.

[![DINO-AI playing the Chrome Dino game](media/preview.gif)](media/dino-ai.mp4)

▶️ [Watch the full video](media/dino-ai.mp4)

## About the project

This project was created in the **COACH module** at the **Lucerne University of Applied Sciences and Arts (HSLU)**. In COACH, students can try out new things and go deeper into their own interests. I used it to get hands-on with artificial intelligence. I had no formal introduction to reinforcement learning beforehand and learned everything I needed along the way.

The goal was to build an agent that plays the Chrome Dino game. The project counted as a success if I gained real practical experience with AI, whatever the final score turned out to be.

The full project documentation (German) is in [Projektdokumentation.pdf](Projektdokumentation.pdf).

## How it works

The agent learns by trial and error. It plays the game over and over, is rewarded for surviving and penalised for crashing, and slowly improves its strategy.

- **Environment:** [dino_env.py](dino_env.py) wraps a local, standalone copy of the game ([dino.html](dino.html)) in a custom [Gymnasium](https://gymnasium.farama.org/) environment. The game runs in Chrome, which is controlled through **Selenium WebDriver**.
- **Observation:** Each step, the game canvas is captured, the sky is cropped away, and the frame is turned into an 84×200 grayscale image. Four consecutive frames are stacked so the agent can see motion.
- **Actions:**

  | Output | Action     | Description                       |
  |--------|------------|-----------------------------------|
  | 0      | Do nothing | Skip the current frame            |
  | 1      | Jump       | Selenium sends `Space`            |
  | 2      | Duck       | Selenium sends `Arrow Down`       |

- **Reward:**

  | Situation           | Reward | Purpose                                 |
  |---------------------|--------|-----------------------------------------|
  | Survive a step      | +0.1   | Reward for every step the agent survives |
  | Jump / duck         | −0.02  | Discourages unnecessary movement        |
  | Crash               | −1     | Penalty for hitting an obstacle         |

- **Model:** A **DQN** (Deep Q-Network) with a `CnnPolicy` from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/). DQN is model-free, so the agent learns only from pixels, without knowing anything about the game's physics. Q-learning suits a small, discrete set of actions, and a convolutional network is good at picking out visual features.
- **Training:** 1,000,000 timesteps across 8 parallel environments.

## Results

After training, the agent reaches a high score of around **300**. There is plenty of room for improvement, but it is a solid result for a first attempt at reinforcement learning.

## Getting started

### Requirements

- Python 3.11+ (tested with 3.13)
- Google Chrome (Selenium Manager downloads a matching ChromeDriver automatically)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Train the agent

```bash
python train.py
```

This opens 8 Chrome windows, trains the DQN and saves the model as `dino_ai.zip`.

### Watch the agent play

```bash
python run.py
```

This loads `dino_ai.zip` and lets the agent play in a Chrome window. The game restarts automatically after every crash. Stop it with `Ctrl+C`. The trained model is not in this repository, so run `train.py` first.

## Project structure

| File                       | Purpose                                         |
|----------------------------|-------------------------------------------------|
| `dino.html`                | Standalone offline version of the Dino game     |
| `dino_env.py`              | Gymnasium environment (Selenium + OpenCV)       |
| `train.py`                 | Trains the DQN agent                            |
| `run.py`                   | Runs a trained agent                            |
| `requirements.txt`         | Python dependencies                             |
| `Projektdokumentation.pdf` | Project documentation (German)                  |
| `media/`                   | Demo video and preview GIF                      |
