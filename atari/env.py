import numpy as np

import gymnasium as gym
import ale_py
gym.register_envs(ale_py)

from gymnasium.wrappers import AtariPreprocessing
from gymnasium.spaces import Box

from .preprocess import _to_chw, get_img_preprocessor

ATARI_100K_GAMES = {
    "alien": "Alien",
    "amidar": "Amidar",
    "assault": "Assault",
    "asterix": "Asterix",
    "bank_heist": "BankHeist",
    "battle_zone": "BattleZone",
    "boxing": "Boxing",
    "breakout": "Breakout",
    "chopper_command": "ChopperCommand",
    "crazy_climber": "CrazyClimber",
    "demon_attack": "DemonAttack",
    "freeway": "Freeway",
    "frostbite": "Frostbite",
    "gopher": "Gopher",
    "hero": "Hero",
    "jamesbond": "Jamesbond",
    "kangaroo": "Kangaroo",
    "krull": "Krull",
    "kung_fu_master": "KungFuMaster",
    "ms_pacman": "MsPacman",
    "pong": "Pong",
    "private_eye": "PrivateEye",
    "qbert": "Qbert",
    "road_runner": "RoadRunner",
    "seaquest": "Seaquest",
    "up_n_down": "UpNDown",
}

class EpisodicLifeEnv(gym.Wrapper):
    """Expose life losses as episode ends without resetting the ALE game.

    A life loss is terminal to the learner, but the following 'reset'
    advances the existing game with a no-op. Only an actual game over resets
    the base environment.
    """

    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.game_over = True

    def _lives(self):
        return int(self.env.unwrapped.ale.lives())

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        game_over = bool(terminated or truncated)
        lives = self._lives()
        life_lost = 0 < lives < self.lives

        self.game_over = game_over
        if life_lost and not game_over:
            terminated = True
        self.lives = lives

        info = dict(info)
        info["life_loss"] = life_lost
        info["game_over"] = game_over
        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        if self.game_over:
            obs, info = self.env.reset(seed=seed, options=options)
        else:
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(seed=seed, options=options)

        self.lives = self._lives()
        self.game_over = False
        return obs, info

class AtariEnv(gym.Env):
    """Atari-100K environment with frame preprocessing and episode tracking."""

    def __init__(
            self,
            game,
            img_size,
            processed_img_size,
            action_repeat=4,
            noop_max=30,
            repeat_action_probability=0.0,
            terminal_on_life_loss=False,
            grayscale_obs=False,
            full_action_space=False,
            render_mode=None
    ):
        """Initialize a preprocessed Atari environment.

        Args:
            game: Atari-100K game identifier.
            img_size: Intermediate image size used by Atari preprocessing.
            processed_img_size: Final square image size returned to callers.
            action_repeat: Number of frames for which each action is repeated.
            noop_max: Maximum number of no-op actions applied during reset.
            repeat_action_probability: Probability of repeating the prior action.
            terminal_on_life_loss: Whether losing a life ends a learner episode
                while preserving the underlying ALE game.
            grayscale_obs: Whether Atari preprocessing returns grayscale frames.
            full_action_space: Whether to expose the full ALE action space.
            render_mode: Optional Gymnasium rendering mode.

        Raises:
            ValueError: If ``game`` is not part of the Atari-100K benchmark.
        """
        super().__init__()
        self.render_mode = render_mode
        if game not in ATARI_100K_GAMES:
            raise ValueError(f"Unknown Atari-100K game '{game}'. Expected one of {sorted(ATARI_100K_GAMES)}")

        self.game = game
        self.img_size = img_size
        self.action_repeat = action_repeat
        self.noop_max = noop_max
        self.repeat_action_probability = repeat_action_probability
        self.terminal_on_life_loss = terminal_on_life_loss
        self.grayscale_obs = grayscale_obs
        self.full_action_space = full_action_space
        env_id = f"ALE/{ATARI_100K_GAMES[game]}-v5"

        base = gym.make(
            env_id,
            frameskip=1,
            repeat_action_probability=repeat_action_probability,
            full_action_space=full_action_space,
            render_mode=render_mode,
        )
        wrapper_kwargs = dict(
            noop_max=noop_max,
            frame_skip=action_repeat,
            screen_size=self.img_size[0],
            terminal_on_life_loss=False,
            grayscale_obs=grayscale_obs,
            scale_obs=False,
        )
        preprocessed_env = AtariPreprocessing(base, **wrapper_kwargs)
        self.env = (
            EpisodicLifeEnv(preprocessed_env)
            if terminal_on_life_loss
            else preprocessed_env
        )
        self.action_space = self.env.action_space
        self.num_actions = self.action_space.n

        self.observation_space = Box(
            low=0,
            high=255,
            shape=(3, processed_img_size, processed_img_size),
            dtype=np.uint8,
        )

        self.episode_return = 0.0
        self.episode_length = 0

        self.preprocessor = get_img_preprocessor(source='obs', target='obs', img_size=processed_img_size)

    def _process_obs(self, obs):
        """Convert and resize an environment observation."""
        batch = {'obs': _to_chw(obs)}
        batch = self.preprocessor(batch)
        return batch['obs'].cpu().numpy()

    def reset(self, seed=None, options=None):
        """Reset the environment and episode counters.

        Args:
            seed: Optional random seed for the environment.
            options: Optional environment-specific reset options.

        Returns:
            A tuple containing the processed observation and reset information.
        """
        obs, info = self.env.reset(seed=seed, options=options)
        self.episode_return = 0.0
        self.episode_length = 0
        
        return self._process_obs(obs), info
    
    def step(self, action):
        """Step the environment and update episode statistics.

        Args:
            action: Discrete action to apply.

        Returns:
            Processed observation, reward, termination flag, truncation flag,
            and environment information.
        """
        obs, reward, terminated, truncated, info = self.env.step(int(action))

        self.episode_return += float(reward)
        self.episode_length += 1

        return self._process_obs(obs), reward, terminated, truncated, info
    
    def sample_action(self):
        """Sample and return a random discrete action."""
        return int(self.action_space.sample())

    def close(self):
        """Close the wrapped Atari environment."""
        self.env.close()
