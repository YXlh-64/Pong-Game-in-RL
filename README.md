# Pong Game in RL

## Introduction to Pong

Pong is one of the earliest arcade video games, originally released in 1972. It simulates table tennis (ping-pong) where two paddles hit a ball back and forth across the screen. Each player controls a paddle that can move vertically to intercept the ball. If a player misses the ball, their opponent scores a point.

In this project, we've built a reinforcement learning environment where an AI agent learns to play Pong through trial and error. The agent controls the left paddle, while the right paddle can be controlled by a human player, a scripted AI, or another trained agent.

![alt text](image.png)

## What is PPO?

**Proximal Policy Optimization (PPO)** is a state-of-the-art reinforcement learning algorithm developed by OpenAI. It's designed to train agents that learn optimal behavior through interaction with an environment.

### How PPO Works:
- **Policy-based learning**: PPO directly learns a policy (a mapping from observations to actions) rather than estimating values of states.
- **Stability**: Unlike older policy gradient methods, PPO includes safeguards to prevent the policy from changing too drastically between updates, making training more stable and reliable.
- **Sample efficiency**: PPO reuses collected experience multiple times during training, making it more data-efficient than simpler algorithms.

In our Pong environment:
- The agent observes the ball position, velocity, and paddle positions (6 values)
- It chooses from 3 actions: stay, move up, or move down
- It receives rewards: +1 for scoring, -2 for getting scored on, and +1 for successfully hitting the ball
- PPO learns to maximize cumulative rewards over time, gradually improving its gameplay



## Controls

Controls (when opponent=human):
- Arrow Up / Arrow Down on the right paddle.

## Quick Start

### Install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Train vs scripted opponent:
```bash
python play.py train --opponent scripted --timesteps 50000 --model ppo_pong
```

### Play vs human using trained model (THOSE COMING FROM INTRO TO AI WORKSHOP, PLEASE EXECUTE THE COMMAND JUST BELOW):
Assuming that the trained agent is saved as ppo_pong:
```bash
python play.py play --opponent human --model ppo_pong
```

### Train vs human (slow, requires window focus):
Here you will be training the agent by playing against you:
```bash
python play.py train --opponent human --render --timesteps 5000 --model ppo_pong_human
```
