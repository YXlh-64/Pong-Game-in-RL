# pong_selfplay.py
import argparse
import sys
import os
import tempfile
from typing import Optional

import gym
import numpy as np
import pygame
from gym import spaces
from stable_baselines3 import PPO

class PongEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        opponent: str = "scripted",  # "human" | "scripted" | "agent"
        width: int = 800,
        height: int = 600,
        paddle_width: int = 15,
        paddle_height: int = 90,
        paddle_speed: int = 7,
        ball_size: int = 15,
        ball_speed: int = 7,
        max_steps: int = 3000,
    ):
        super().__init__()
        # Screen dimensions
        self.width = width
        self.height = height
        self.paddle_width = paddle_width
        self.paddle_height = paddle_height
        self.ball_size = ball_size
        # Speeds
        self.paddle_speed = paddle_speed
        self.ball_speed = ball_speed
        # Episode config
        self.max_steps = max_steps
        self.step_count = 0
        
        # Controllers
        assert opponent in {"human", "scripted", "agent"}
        self.opponent = opponent
        self.render_mode = render_mode
        # Action space: 0 = stay, 1 = move up, 2 = move down
        self.action_space = spaces.Discrete(3)
        # Observation space: [ball_x, ball_y, ball_vx, ball_vy, agent_paddle_y, opp_paddle_y]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, -self.ball_speed, -self.ball_speed, 0, 0], dtype=np.float32),
            high=np.array(
                [
                    float(self.width),
                    float(self.height),
                    float(self.ball_speed),
                    float(self.ball_speed),
                    float(self.height),
                    float(self.height),
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        # Pygame setup only when rendering
        pygame.init()
        self.screen = None
        self.clock = None
        if self.render_mode == "human":
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Pong RL: Agent (Left) vs Opponent (Right)")
            self.clock = pygame.time.Clock()
        # State
        self.ball_pos = [0, 0]
        self.ball_vel = [0, 0]
        self.agent_paddle_y = 0
        self.opp_paddle_y = 0
        self.score = [0, 0]  # [agent_score, opponent_score]
        # Opponent model (for 'agent' opponent mode). Can be set with set_opponent_model()
        self.opp_model = None
        # RNG
        self.np_random = np.random.default_rng()
        # Initialize state
        self.reset()

    def set_opponent_model(self, model):
        """
        Attach a frozen/stable-baselines model to be used as the opponent policy.
        If set to None, environment falls back to scripted (unless opponent == 'human').
        """
        self.opp_model = model

    def _draw(self):
        if self.screen is None:
            return
        self.screen.fill((0, 0, 0))  # Black background
        # Draw center line
        for y in range(0, self.height, 30):
            pygame.draw.rect(self.screen, (80, 80, 80), (self.width // 2 - 2, y, 4, 20))
        # Draw paddles
        pygame.draw.rect(
            self.screen,
            (255, 255, 255),
            (0, self.agent_paddle_y, self.paddle_width, self.paddle_height),
        )
        pygame.draw.rect(
            self.screen,
            (255, 255, 255),
            (self.width - self.paddle_width, self.opp_paddle_y, self.paddle_width, self.paddle_height),
        )
        # Draw ball
        pygame.draw.rect(
            self.screen,
            (255, 255, 255),
            (self.ball_pos[0], self.ball_pos[1], self.ball_size, self.ball_size),
        )
        # Draw scores
        font = pygame.font.Font(None, 36)
        score_text = font.render(f"{self.score[0]} - {self.score[1]}", True, (255, 255, 255))
        self.screen.blit(score_text, (self.width // 2 - 30, 20))
        pygame.display.flip()

    def reset(self):
        # Reset ball to center with random velocity
        self.step_count = 0
        self.ball_pos = [self.width // 2, self.height // 2]
        self.ball_vel = [
            int(self.ball_speed * (1 if self.np_random.integers(0, 2) else -1)),
            int(self.ball_speed * (1 if self.np_random.integers(0, 2) else -1)),
        ]
        # Reset paddles
        self.agent_paddle_y = self.height // 2 - self.paddle_height // 2
        self.opp_paddle_y = self.height // 2 - self.paddle_height // 2
    # Do NOT reset self.score here so it persists across episodes
        return np.array(
            [
                float(self.ball_pos[0]),
                float(self.ball_pos[1]),
                float(self.ball_vel[0]),
                float(self.ball_vel[1]),
                float(self.agent_paddle_y),
                float(self.opp_paddle_y),
            ],
            dtype=np.float32,
        )

    def step(self, action: int):
        # Basic event handling to keep window responsive
        if self.render_mode == "human":
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    # Early terminate episode on window close
                    obs = self.reset()
                    return obs, 0.0, True, {"quit": True}
            pygame.event.pump()

        # Opponent control
        if self.opponent == "human" and self.render_mode == "human":
            keys = pygame.key.get_pressed()
            if keys[pygame.K_UP]:
                self.opp_paddle_y -= self.paddle_speed
            if keys[pygame.K_DOWN]:
                self.opp_paddle_y += self.paddle_speed
        elif self.opponent == "agent" and (self.opp_model is not None):
            # Build observation for opponent: same raw observation
            opp_obs = np.array(
                [
                    float(self.ball_pos[0]),
                    float(self.ball_pos[1]),
                    float(self.ball_vel[0]),
                    float(self.ball_vel[1]),
                    float(self.opp_paddle_y),
                    float(self.agent_paddle_y),  # mirror paddle positions if desired
                ],
                dtype=np.float32,
            )
            # The opponent model was trained with the agent-observation ordering (left paddle first).
            # If your model expects same ordering, we pass the raw obs; treat symmetry carefully in training.
            try:
                opp_action, _ = self.opp_model.predict(opp_obs, deterministic=True)
                opp_action = int(opp_action)
            except Exception:
                # If predict fails (model not compatible), fallback to scripted
                opp_action = None

            if opp_action == 1:
                self.opp_paddle_y -= self.paddle_speed
            elif opp_action == 2:
                self.opp_paddle_y += self.paddle_speed
        else:  # scripted opponent: track the ball with limited speed
            target = self.ball_pos[1] - self.paddle_height // 2
            if self.opp_paddle_y + self.paddle_height // 2 < self.ball_pos[1] - 5:
                self.opp_paddle_y += min(self.paddle_speed, max(0, target - self.opp_paddle_y))
            elif self.opp_paddle_y + self.paddle_height // 2 > self.ball_pos[1] + 5:
                self.opp_paddle_y -= min(self.paddle_speed, max(0, self.opp_paddle_y - target))
        # Keep opponent in bounds
        self.opp_paddle_y = int(max(0, min(self.height - self.paddle_height, self.opp_paddle_y)))

        # Agent action
        if action == 1:  # Move up
            self.agent_paddle_y -= self.paddle_speed
        elif action == 2:  # Move down
            self.agent_paddle_y += self.paddle_speed
        self.agent_paddle_y = int(max(0, min(self.height - self.paddle_height, self.agent_paddle_y)))

        # Update ball position
        self.ball_pos[0] += self.ball_vel[0]
        self.ball_pos[1] += self.ball_vel[1]

        # Ball collisions with top/bottom
        if self.ball_pos[1] <= 0:
            self.ball_pos[1] = 0
            self.ball_vel[1] = -self.ball_vel[1]
        elif self.ball_pos[1] >= self.height - self.ball_size:
            self.ball_pos[1] = self.height - self.ball_size
            self.ball_vel[1] = -self.ball_vel[1]

        # Reward and done
        reward: float = 0.0
        done = False

        # Ball collision with paddles (AABB check)
        # Agent paddle (left)
        if (
            self.ball_pos[0] <= self.paddle_width and
            self.agent_paddle_y <= self.ball_pos[1] + self.ball_size and
            self.agent_paddle_y + self.paddle_height >= self.ball_pos[1]
        ):
            self.ball_pos[0] = self.paddle_width
            self.ball_vel[0] = abs(self.ball_vel[0])
            # Add a bit of spin based on hit location
            hit_rel = (self.ball_pos[1] + self.ball_size / 2) - (self.agent_paddle_y + self.paddle_height / 2)
            self.ball_vel[1] += int(np.clip(hit_rel * 0.1, -3, 3))
            reward += 1  # small shaping for successful return

        # Opponent paddle (right)
        if (
            self.ball_pos[0] + self.ball_size >= self.width - self.paddle_width and
            self.opp_paddle_y <= self.ball_pos[1] + self.ball_size and
            self.opp_paddle_y + self.paddle_height >= self.ball_pos[1]
        ):
            self.ball_pos[0] = self.width - self.paddle_width - self.ball_size
            self.ball_vel[0] = -abs(self.ball_vel[0])
            hit_rel = (self.ball_pos[1] + self.ball_size / 2) - (self.opp_paddle_y + self.paddle_height / 2)
            self.ball_vel[1] += int(np.clip(hit_rel * 0.1, -3, 3))

        # Ball out of bounds
        if self.ball_pos[0] + self.ball_size < 0:  # Opponent scores
            self.score[1] += 1
            reward = -2.0
            done = True
        elif self.ball_pos[0] > self.width:  # Agent scores
            self.score[0] += 1
            reward = 1.0
            done = True

        # Time limit
        self.step_count += 1
        if self.step_count >= self.max_steps:
            done = True

        # Draw if rendering is enabled
        if self.render_mode == "human":
            self._draw()
            if self.clock is not None:
                self.clock.tick(self.metadata["render_fps"])

        # Observation
        obs = np.array(
            [
                float(self.ball_pos[0]),
                float(self.ball_pos[1]),
                float(self.ball_vel[0]),
                float(self.ball_vel[1]),
                float(self.agent_paddle_y),
                float(self.opp_paddle_y),
            ],
            dtype=np.float32,
        )

        # Info dictionary
        info = {"agent_score": self.score[0], "opponent_score": self.score[1]}

        return obs, reward, done, info

    def render(self, mode: str = "human"):
        if self.render_mode != "human":
            return
        # Draw and tick
        self._draw()
        if self.clock is not None:
            self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            pygame.display.quit()
        pygame.quit()


def make_env(render: bool, opponent: str) -> PongEnv:
    render_mode = "human" if render else None
    return PongEnv(render_mode=render_mode, opponent=opponent)


def train(timesteps: int, opponent: str, render: bool, model_path: str, chunk_timesteps: int = 5000):
    """
    Train a PPO agent. If opponent == 'agent', we use a simple self-play:
    - Train model for `chunk_timesteps`.
    - Save the model and use its saved copy as the frozen opponent for the next chunk.
    - Repeat until `timesteps` done.
    """
    env = make_env(render=render, opponent="agent" if opponent == "agent" else "scripted")
    try:
        model = PPO("MlpPolicy", env, verbose=1)
        trained = 0
        # temp path to store "previous" model to be used as frozen opponent
        prev_model_path = os.path.join(tempfile.gettempdir(), "ppo_pong_prev.zip")

        if opponent == "human":
            print("Warning: training against a human in real time is very slow. Use scripted or agent for faster training.")
        if opponent == "agent":
            print("Self-play mode: model will train against its previous checkpoints (frozen).")

        while trained < timesteps:
            # Set environment opponent to previous checkpoint if available (frozen)
            if opponent == "agent" and os.path.exists(prev_model_path):
                try:
                    frozen = PPO.load(prev_model_path)
                    env.set_opponent_model(frozen)
                    print(f"Using previous checkpoint {prev_model_path} as frozen opponent.")
                except Exception as e:
                    print(f"Could not load frozen opponent from {prev_model_path}: {e}")
                    env.set_opponent_model(None)
            else:
                env.set_opponent_model(None)  # use scripted

            # Decide how many timesteps to run this chunk
            remaining = timesteps - trained
            this_chunk = min(chunk_timesteps, remaining)
            print(f"Training chunk: {this_chunk} timesteps (trained so far: {trained}/{timesteps})")
            model.learn(total_timesteps=this_chunk)
            trained += this_chunk

            # Save current model as latest
            model.save(model_path)
            print(f"Saved latest model to {model_path}")

            # Also save a copy that will be used next chunk as frozen opponent
            try:
                model.save(prev_model_path)
                print(f"Saved frozen-opponent checkpoint to {prev_model_path}")
            except Exception as e:
                print(f"Failed to save frozen opponent: {e}")

        print("Training complete.")
        model.save(model_path)
        print(f"Final model saved to {model_path}")
    finally:
        env.close()


def play(model_path: str, opponent: str):
    """
    Play loop. If opponent == 'human', human controls right paddle with arrow keys.
    If opponent == 'scripted', right paddle is scripted.
    If opponent == 'agent', and a model exists at opponent_model_path it will be used as the right paddle.
    """
    # For play, choose opponent mode based on provided flag
    env = make_env(render=True, opponent="human" if opponent == "human" else ("agent" if opponent == "agent" else "scripted"))
    try:
        model = None
        try:
            model = PPO.load(model_path, env=env)
        except Exception as e:
            print(f"Failed to load model '{model_path}': {e}")
            env.close()
            sys.exit(1)

        # If playing against an 'agent' opponent, try to load an opponent model from same path + "_opponent" or fallback to scripted
        if opponent == "agent":
            # Attempt to load a frozen opponent from a companion file in temp dir (the self-play saved copy)
            prev_model_path = os.path.join(tempfile.gettempdir(), "ppo_pong_prev.zip")
            if os.path.exists(prev_model_path):
                try:
                    opp_model = PPO.load(prev_model_path)
                    env.set_opponent_model(opp_model)
                    print(f"Loaded opponent model from {prev_model_path}")
                except Exception as e:
                    print(f"Could not load opponent model: {e}. Falling back to scripted opponent.")
            else:
                print("No frozen opponent found; falling back to scripted opponent.")

        obs = env.reset()
        done = False
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = env.step(int(action))
            env.render()
            if done:
                if info.get("quit"):
                    break
                obs = env.reset()
    finally:
        env.close()


def main(argv: Optional[list[str]] = None):
    parser = argparse.ArgumentParser(description="Pong RL: train or play agent vs human/scripted/opponent-model")
    sub = parser.add_subparsers(dest="cmd", required=False)
    # Train
    p_train = sub.add_parser("train", help="Train the agent")
    p_train.add_argument("--opponent", choices=["human", "scripted", "agent"], default="scripted",
                         help="Opponent type during training. 'agent' uses simple self-play (frozen previous checkpoint).")
    p_train.add_argument("--timesteps", type=int, default=100000)
    p_train.add_argument("--render", action="store_true", help="Render during training (will be slow)")
    p_train.add_argument("--model", default="ppo_pong")
    p_train.add_argument("--chunk", type=int, default=5000, help="Chunk timesteps per self-play iteration")
    # Play
    p_play = sub.add_parser("play", help="Play using a trained model")
    p_play.add_argument("--opponent", choices=["human", "scripted", "agent"], default="human", help="Opponent when playing")
    p_play.add_argument("--model", default="ppo_pong")

    args = parser.parse_args(argv)
    if args.cmd == "play":
        play(model_path=args.model, opponent=args.opponent)
    else:
        # default to train if no subcommand
        opponent = getattr(args, "opponent", "scripted")
        timesteps = getattr(args, "timesteps", 100000)
        render = getattr(args, "render", False)
        if opponent == "human":
            render = True  # force render for human control
        model_path = getattr(args, "model", "ppo_pong")
        chunk = getattr(args, "chunk", 5000)
        train(timesteps=timesteps, opponent=opponent, render=render, model_path=model_path, chunk_timesteps=chunk)


if __name__ == "__main__":
    main()
