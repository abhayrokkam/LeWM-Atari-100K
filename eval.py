from functools import partial
import json
from pathlib import Path
import hydra
from omegaconf import OmegaConf

import gymnasium as gym
import numpy as np
import torch

import stable_pretraining
from atari.preprocess import normalize_obs

GAMES = [
    "pong", "boxing", "gopher",
]

@hydra.main(version_base=None, config_path='./config', config_name='config')
def run(cfg):
    """Evaluate saved models for each configured Atari game.

    Args:
        cfg: Hydra configuration containing model, checkpoint, and evaluation settings.
    """
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")

    for game in GAMES:
        OmegaConf.update(cfg, 'game', game, merge=False)

        atari_env = hydra.utils.instantiate(
            cfg.env.eval,
            noop_max=cfg.sanity_eval.get("noop_max", 1),
        )
        num_actions = atari_env.num_actions
        atari_env.close()

        OmegaConf.update(
            cfg,
            'model.action_encoder.num_actions',
            int(num_actions),
            merge=False,
        )
        OmegaConf.update(
            cfg,
            'agent.num_actions',
            int(num_actions),
            merge=False,
        )

        # Instantiate models
        world_model = hydra.utils.instantiate(cfg.model)
        agent = hydra.utils.instantiate(cfg.agent)

        # Prepare paths
        wm_ckp_dir = Path(cfg.checkpointing.wm_path)
        agent_ckp_dir = Path(cfg.checkpointing.agent_path)

        file_name = f"final.pt"
        wm_ckp_path = wm_ckp_dir / file_name
        agent_ckp_path = agent_ckp_dir / file_name

        # Load saved models
        wm_state_dict = torch.load(wm_ckp_path)
        agent_state_dict = torch.load(agent_ckp_path)
        world_model.load_state_dict(wm_state_dict)
        agent.load_state_dict(agent_state_dict)
        world_model.to(cfg.device)
        agent.to(cfg.device)

        world_model.eval()
        agent.eval()

        # Tracking
        episodes = int(cfg.eval.episodes)
        parallel_envs = int(cfg.eval.parallel_envs)
        reward_history = np.zeros(episodes, dtype=np.float64)
        length_history = np.zeros(episodes, dtype=np.int64)

        rng = np.random.default_rng(cfg.seed)
        num_envs = min(episodes, parallel_envs)
        env_fns = [
            partial(
                hydra.utils.instantiate,
                cfg.env.eval,
                noop_max=cfg.sanity_eval.get("noop_max", 1),
            )
            for _ in range(num_envs)
        ]
        eval_env = gym.vector.AsyncVectorEnv(
            env_fns,
            context="spawn",
            autoreset_mode=gym.vector.AutoresetMode.DISABLED,
        )

        episode_ids = np.arange(num_envs)
        next_episode_idx = num_envs
        episode_returns = np.zeros(num_envs, dtype=np.float64)
        episode_lengths = np.zeros(num_envs, dtype=np.int64)
        embedding_histories = [[] for _ in range(num_envs)]
        action_histories = [[] for _ in range(num_envs)]

        try:
            with torch.random.fork_rng():
                torch.manual_seed(cfg.seed)
                obs, _ = eval_env.reset(
                    seed=[int(cfg.seed + episode_idx) for episode_idx in episode_ids]
                )

                while np.any(episode_ids >= 0):
                    obs_tensor = torch.from_numpy(obs).unsqueeze(1).to(cfg.device)
                    obs_tensor = normalize_obs(obs_tensor)

                    with torch.no_grad(), torch.autocast(
                        device_type=torch.device(cfg.device).type,
                        dtype=torch.bfloat16,
                        enabled=(cfg.trainer.precision == 'bf16-mixed'),
                    ):
                        emb = world_model.encode(obs_tensor).squeeze(1)
                        context = torch.zeros_like(emb)
                        for env_idx in range(num_envs):
                            if (
                                episode_ids[env_idx] < 0
                                or len(embedding_histories[env_idx]) < cfg.history_size
                            ):
                                continue
                            history_emb = torch.stack(
                                embedding_histories[env_idx],
                                dim=0,
                            ).unsqueeze(0)
                            history_actions = torch.as_tensor(
                                action_histories[env_idx],
                                dtype=torch.long,
                                device=cfg.device,
                            ).unsqueeze(0)
                            history_act_emb = world_model.encode_action(history_actions)
                            context[env_idx] = world_model.compute_context(
                                history_emb,
                                history_act_emb,
                            )[0, -1]
                        action_logits, _, _ = agent.model.predict_act_value(emb, context)
                        actions = torch.distributions.Categorical(
                            logits=(
                                action_logits.float()
                                / cfg.sanity_eval.get("temperature", 0.5)
                            ),
                        ).sample().cpu().numpy()

                    random_actions = (
                        rng.random(num_envs)
                        < cfg.sanity_eval.get("epsilon", 0.0)
                    )
                    actions[random_actions] = rng.integers(
                        eval_env.single_action_space.n,
                        size=random_actions.sum(),
                    )

                    obs, rewards, terminated, truncated, _ = eval_env.step(actions)

                    active = episode_ids >= 0
                    episode_returns[active] += rewards[active]
                    episode_lengths[active] += 1
                    completed = active & (
                        terminated
                        | truncated
                        | (episode_lengths >= cfg.eval.per_episode_limit)
                    )

                    for env_idx in np.flatnonzero(active & ~completed):
                        embedding_histories[env_idx].append(
                            emb[env_idx].detach().clone()
                        )
                        action_histories[env_idx].append(int(actions[env_idx]))
                        embedding_histories[env_idx] = embedding_histories[env_idx][
                            -cfg.history_size:
                        ]
                        action_histories[env_idx] = action_histories[env_idx][
                            -cfg.history_size:
                        ]

                    reset_seeds = [None] * num_envs
                    for env_idx in np.flatnonzero(completed):
                        episode_idx = episode_ids[env_idx]
                        reward_history[episode_idx] = episode_returns[env_idx]
                        length_history[episode_idx] = episode_lengths[env_idx]
                        episode_returns[env_idx] = 0.0
                        episode_lengths[env_idx] = 0
                        embedding_histories[env_idx] = []
                        action_histories[env_idx] = []

                        if next_episode_idx < episodes:
                            episode_ids[env_idx] = next_episode_idx
                            reset_seeds[env_idx] = cfg.seed + next_episode_idx
                            next_episode_idx += 1
                        else:
                            episode_ids[env_idx] = -1

                    if not np.any(episode_ids >= 0):
                        break

                    reset_mask = terminated | truncated | completed
                    if np.any(reset_mask):
                        obs, _ = eval_env.reset(
                            seed=reset_seeds,
                            options={"reset_mask": reset_mask.astype(np.bool_)},
                        )
        finally:
            eval_env.close()

        result = {
            "mean_reward": float(np.mean(reward_history)),
            "reward_min": float(np.min(reward_history)),
            "reward_max": float(np.max(reward_history)),
            "reward_std": float(np.std(reward_history)),
            "mean_length": float(np.mean(length_history)),
            "length_min": int(np.min(length_history)),
            "length_max": int(np.max(length_history)),
            "length_std": float(np.std(length_history)),
            "episodes": episodes,
            "ep_rewards": reward_history.tolist(),
            "ep_lengths": length_history.tolist(),
        }

        output_path = Path(cfg.eval.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding='utf-8')

        del agent, world_model

if __name__ == "__main__":
    run()
