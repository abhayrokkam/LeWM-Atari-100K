from functools import partial
from pathlib import Path
import hydra
from omegaconf import OmegaConf

import gymnasium as gym
import random
import numpy as np
import torch

import stable_pretraining
from atari.preprocess import normalize_obs
from lewm.imagination import ImaginationEnv
from utils import build_optimizer, try_wandb_init, log_wandb

@torch.no_grad()
def collect_real_interactions(
        num_interactions,
        is_random,
        obs,
        context_observations,
        context_actions,
        history_size,
        agent,
        world_model,
        env,
        writer,
        device,
        precision,
):
    """Collect interactions from the Atari environment into replay.

    Args:
        num_interactions: Number of environment steps to collect.
        is_random: Whether to select uniformly random actions.
        obs: Observation from which collection should continue.
        context_observations: Recent observations preceding ``obs``.
        context_actions: Actions aligned with ``context_observations``.
        history_size: Maximum number of historical pairs used for context.
        agent: Policy used for non-random action selection.
        world_model: Model used to encode observations for the policy.
        env: Atari environment to step.
        writer: Replay writer that receives collected transitions.
        device: Device used for model inference.
        precision: Mixed-precision mode used for model inference.

    Returns:
        The current observation and raw state/action histories from which the next
        collection call should continue.
    """
    agent.eval()
    world_model.eval()
    device_type = torch.device(device).type
    amp_enabled = precision == 'bf16-mixed'

    for _ in range(num_interactions):
        if is_random:
            action = random.randint(0, env.num_actions - 1)
        else:
            obs_tensor = torch.from_numpy(obs).unsqueeze(0).unsqueeze(0).to(device)
            obs_tensor = normalize_obs(obs_tensor)
            with torch.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                emb = world_model.encode(obs_tensor)
                emb = emb.squeeze(1)
                if len(context_observations) == history_size:
                    history_obs = torch.from_numpy(
                        np.stack(context_observations)
                    ).unsqueeze(0).to(device)
                    history_obs = normalize_obs(history_obs)
                    history_emb = world_model.encode(history_obs)
                    history_actions = torch.as_tensor(
                        context_actions,
                        dtype=torch.long,
                        device=device,
                    ).unsqueeze(0)
                    history_act_emb = world_model.encode_action(history_actions)
                    context = world_model.compute_context(
                        history_emb,
                        history_act_emb,
                    )[:, -1]
                else:
                    context = torch.zeros_like(emb)
                action = agent.act(
                    emb,
                    context,
                    deterministic=False,
                )

        next_obs, reward, terminated, truncated, _ = env.step(int(action))

        done = int(terminated or truncated)
        writer.append(
            obs,
            action,
            reward,
            done,
        )

        context_observations.append(np.array(obs, copy=True))
        context_actions.append(int(action))
        context_observations = context_observations[-history_size:]
        context_actions = context_actions[-history_size:]

        obs = next_obs
        
        if terminated or truncated:
            obs, _ = env.reset()
            context_observations = []
            context_actions = []

    return obs, context_observations, context_actions

def train_world_model(
        world_model,
        dataset,
        num_steps,
        trainer_cfg,
        loss_weights,
        history_size,
        optimizer,
        device,
        refresh_dataset=True,
        track_metrics=True,
):
    """Train the world model for a configured number of optimizer steps.

    Args:
        world_model: World model to optimize.
        dataset: Replay-backed dataset that supplies training batches.
        num_steps: Number of optimizer steps to run.
        trainer_cfg: Configuration for precision and gradient clipping.
        loss_weights: Weights applied to the world-model loss terms.
        history_size: Number of latent/action pairs used for context.
        optimizer: Optimizer for the world-model parameters.
        device: Device used for training batches and autocasting.
        refresh_dataset: Whether to refresh the dataset before training.
        track_metrics: Whether to aggregate and return loss metrics.

    Returns:
        Mean loss metrics, or an empty dictionary when tracking is disabled.
    """
    if refresh_dataset:
        dataset.refresh()

    world_model.train()

    global_loss_tracker = None
    num_total_batches = 0

    for _ in range(num_steps):
        batch = dataset.sample_batch(dataset.batch_size)
        observations = normalize_obs(batch['obs'].to(device, non_blocking=True))
        actions = batch['action'].to(device, non_blocking=True).long()
        rewards = batch['reward'].to(device, non_blocking=True).float()
        dones = batch['done'].to(device, non_blocking=True).float()

        optimizer.zero_grad()

        with torch.autocast(
            device_type=device,
            dtype=torch.bfloat16,
            enabled=(trainer_cfg.precision == 'bf16-mixed')
        ):
            losses = world_model.loss(
                observations,
                actions,
                rewards,
                dones,
                loss_weights,
                history_size,
            )
            total_loss = losses['total_loss']
        
        total_loss.backward()

        clip_val = trainer_cfg.gradient_clip_val
        if clip_val is not None and clip_val > 0:
            torch.nn.utils.clip_grad_norm_(world_model.parameters(), clip_val)

        optimizer.step()
        world_model.update_target_encoder()

        if track_metrics:
            detached_losses = {
                name: value.detach().float()
                for name, value in losses.items()
            }

            if global_loss_tracker is None:
                global_loss_tracker = {
                    name: torch.zeros_like(value)
                    for name, value in detached_losses.items()
                }

            for name, value in detached_losses.items():
                global_loss_tracker[name].add_(value)
        
        num_total_batches += 1
    
    if not track_metrics:
        return {}

    return {
        name: float((value / num_total_batches).cpu())
        for name, value in global_loss_tracker.items()
    }

def train_agent(
        agent,
        actor_optimizer,
        critic_optimizer,
        trainer_cfg,
        imagination_env,
        track_metrics=True,
):
    """Train the actor and critic on imagined rollouts.

    Args:
        agent: Agent whose actor and critic are optimized.
        actor_optimizer: Optimizer for the actor parameters.
        critic_optimizer: Optimizer for the critic parameters.
        trainer_cfg: Agent-training configuration.
        imagination_env: Environment backed by the world model.
        track_metrics: Whether to aggregate and return training metrics.

    Returns:
        Mean training metrics, or an empty dictionary when tracking is disabled.
    """
    agent.train()
    imagination_env.world_model.eval()

    metric_tracker = None
    num_steps = 0

    for _ in range(trainer_cfg.steps_per_epoch):
        with torch.autocast(
            device_type=imagination_env.device.type,
            dtype=torch.bfloat16,
            enabled=(trainer_cfg.precision == 'bf16-mixed'),
        ):
            rollout = agent.imagine(imagination_env)
            actor_loss, critic_loss, metrics = agent.loss(rollout, trainer_cfg)

        actor_optimizer.zero_grad()
        actor_loss.backward()

        clip_val = trainer_cfg.gradient_clip_val
        if clip_val is not None and clip_val > 0:
            actor_parameters = (
                list(agent.model.actor_adapter.parameters())
                + list(agent.model.actor_linear.parameters())
            )
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(actor_parameters, clip_val)
            metrics["actor_grad_norm"] = actor_grad_norm.detach()
        actor_optimizer.step()

        critic_optimizer.zero_grad()
        critic_loss.backward()
        if clip_val is not None and clip_val > 0:
            critic_parameters = (
                list(agent.model.critic_adapter.parameters())
                + list(agent.model.critic_linear.parameters())
            )
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(critic_parameters, clip_val)
            metrics["critic_grad_norm"] = critic_grad_norm.detach()
        critic_optimizer.step()
        agent.update_critic_target(trainer_cfg.target_decay)

        if track_metrics:
            detached_metrics = {
                name: value.detach().float()
                for name, value in metrics.items()
            }

            if metric_tracker is None:
                metric_tracker = {
                    name: torch.zeros_like(value)
                    for name, value in detached_metrics.items()
                }

            for name, value in detached_metrics.items():
                metric_tracker[name].add_(value)

        num_steps += 1

    if not track_metrics:
        return {}

    return {
        name: float((value / num_steps).cpu())
        for name, value in metric_tracker.items()
    }

def eval_agent(
        episodes,
        parallel_envs,
        per_episode_limit,
        agent,
        world_model,
        env_cfg,
        device,
        seed,
        precision,
        temperature,
        epsilon,
        noop_max,
        history_size,
):
    """Evaluate an agent across parallel Atari environments.

    Args:
        episodes: Number of evaluation episodes.
        parallel_envs: Maximum number of parallel environments.
        per_episode_limit: Maximum number of steps per episode.
        agent: Agent to evaluate.
        world_model: World model used to encode observations.
        env_cfg: Hydra configuration for the evaluation environment.
        device: Device used for model inference.
        seed: Random seed for environments and action sampling.
        precision: Mixed-precision mode used for model inference.
        temperature: Temperature applied to policy logits.
        epsilon: Probability of replacing a policy action with a random action.
        noop_max: Maximum number of no-op actions during environment reset.
        history_size: Number of prior latent/action pairs used for context.

    Returns:
        Aggregate reward and episode-length statistics.
    """
    world_model.eval()
    agent.eval()
    device_type = torch.device(device).type

    reward_history = np.zeros(episodes, dtype=np.float64)
    length_history = np.zeros(episodes, dtype=np.int64)

    rng = np.random.default_rng(seed)
    num_envs = min(episodes, parallel_envs)
    env_fns = [
        partial(hydra.utils.instantiate, env_cfg, noop_max=noop_max)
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
            torch.manual_seed(seed)
            obs, _ = eval_env.reset(
                seed=[int(seed + episode_idx) for episode_idx in episode_ids]
            )

            while np.any(episode_ids >= 0):
                obs_tensor = torch.from_numpy(obs).unsqueeze(1).to(device)
                obs_tensor = normalize_obs(obs_tensor)

                with torch.no_grad(), torch.autocast(
                    device_type=device_type,
                    dtype=torch.bfloat16,
                    enabled=(precision == 'bf16-mixed'),
                ):
                    emb = world_model.encode(obs_tensor).squeeze(1)
                    context = torch.zeros_like(emb)
                    for env_idx in range(num_envs):
                        if (
                            episode_ids[env_idx] < 0
                            or len(embedding_histories[env_idx]) < history_size
                        ):
                            continue
                        history_emb = torch.stack(
                            embedding_histories[env_idx],
                            dim=0,
                        ).unsqueeze(0)
                        history_actions = torch.as_tensor(
                            action_histories[env_idx],
                            dtype=torch.long,
                            device=device,
                        ).unsqueeze(0)
                        history_act_emb = world_model.encode_action(history_actions)
                        context[env_idx] = world_model.compute_context(
                            history_emb,
                            history_act_emb,
                        )[0, -1]
                    action_logits, _, _ = agent.model.predict_act_value(emb, context)
                    actions = torch.distributions.Categorical(
                        logits=action_logits.float() / temperature,
                    ).sample().cpu().numpy()

                random_actions = rng.random(num_envs) < epsilon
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
                    | (episode_lengths >= per_episode_limit)
                )

                for env_idx in np.flatnonzero(active & ~completed):
                    embedding_histories[env_idx].append(emb[env_idx].detach().clone())
                    action_histories[env_idx].append(int(actions[env_idx]))
                    embedding_histories[env_idx] = embedding_histories[env_idx][
                        -history_size:
                    ]
                    action_histories[env_idx] = action_histories[env_idx][
                        -history_size:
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
                        reset_seeds[env_idx] = seed + next_episode_idx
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
        "mean_reward": np.mean(reward_history),
        "reward_std": np.std(reward_history),
        "reward_min": np.min(reward_history),
        "reward_max": np.max(reward_history),
        "mean_length": np.mean(length_history),
        "length_std": np.std(length_history),
        "length_min": np.min(length_history),
        "length_max": np.max(length_history),
    }
    
    return result

@hydra.main(version_base=None, config_path='./config', config_name='config')
def run(cfg):
    """Run the configured data collection and training pipeline.

    Args:
        cfg: Hydra configuration for the full experiment.
    """
    # Seeding
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")

    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Atari Env
    atari_env = hydra.utils.instantiate(cfg.env.train)
    num_actions = atari_env.num_actions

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

    # W&B
    wandb_run = try_wandb_init(cfg)

    # World Model
    world_model = hydra.utils.instantiate(cfg.model)
    world_model.to(cfg.device)

    # Replay Writer
    replay_writer = hydra.utils.instantiate(cfg.replay)

    # Dataset
    dataset = hydra.utils.instantiate(cfg.dataset, replay=replay_writer)

    # Imagination Env
    imagination_env = ImaginationEnv(
        world_model=world_model,
        dataset=dataset,
        **cfg.imagination
    )

    # Agent
    agent = hydra.utils.instantiate(cfg.agent)

    #########################
    ##      Training       ##
    #########################

    # Initial Observation
    obs, _ = atari_env.reset(seed=cfg.seed)
    context_observations = []
    context_actions = []

    # Optimizer
    wm_optimizer = build_optimizer(
        (
            parameter
            for parameter in world_model.parameters()
            if parameter.requires_grad
        ),
        cfg.trainer.optimizer,
    )
    actor_parameters = (
        list(agent.model.actor_adapter.parameters())
        + list(agent.model.actor_linear.parameters())
    )
    critic_parameters = (
        list(agent.model.critic_adapter.parameters())
        + list(agent.model.critic_linear.parameters())
    )
    agent_actor_optimizer = build_optimizer(
        actor_parameters,
        cfg.agent_trainer.actor_optimizer,
    )
    agent_critic_optimizer = build_optimizer(
        critic_parameters,
        cfg.agent_trainer.critic_optimizer,
    )

    # Tracking values
    total_collected_interactions = 0
    collection_per_epoch = cfg.collection_schedule.collection_per_epoch

    # Creating directories for checkpointing
    wm_ckp_dir = Path(cfg.checkpointing.wm_path)
    wm_ckp_dir.mkdir(parents=True, exist_ok=True)

    agent_ckp_dir = Path(cfg.checkpointing.agent_path)
    agent_ckp_dir.mkdir(parents=True, exist_ok=True)

    # Warm-up
    warmup_interactions = cfg.collection_schedule.warmup_interactions
    obs, context_observations, context_actions = collect_real_interactions(
        num_interactions=warmup_interactions,
        is_random=True,
        obs=obs,
        context_observations=context_observations,
        context_actions=context_actions,
        history_size=cfg.history_size,
        agent=agent,
        world_model=world_model,
        env=atari_env,
        writer=replay_writer,
        device=cfg.device,
        precision=cfg.trainer.precision,
    )
    total_collected_interactions += warmup_interactions

    print("warm-up collection complete. size: ", replay_writer.size)

    replay_writer.flush()
    wm_losses = train_world_model(
        world_model=world_model,
        dataset=dataset,
        num_steps=cfg.wm_schedule.warmup_steps,
        trainer_cfg=cfg.trainer,
        loss_weights=cfg.loss_weights,
        history_size=cfg.history_size,
        optimizer=wm_optimizer,
        device=cfg.device,
    )

    log_wandb(
        wandb_run,
        {
            'replay/collection_size': replay_writer.size,
            **{
                f"world_model/{key}": value
                for key, value in wm_losses.items()
            },
        },
        0,
    )

    print("world model warm-up complete. losses:")
    print(wm_losses)

    num_training_epochs = (
        cfg.collection_schedule.collection_limit - total_collected_interactions
    ) // collection_per_epoch

    # Training Loop
    for epoch_idx in range(num_training_epochs):
        
        epoch_num = epoch_idx+1
        should_log = epoch_num % 100 == 0
        if should_log:
            print("running epoch: ", epoch_num)

        # Collection
        total_collected_interactions += collection_per_epoch
        obs, context_observations, context_actions = collect_real_interactions(
            num_interactions=collection_per_epoch,
            is_random=False,
            obs=obs,
            context_observations=context_observations,
            context_actions=context_actions,
            history_size=cfg.history_size,
            agent=agent,
            world_model=world_model,
            env=atari_env,
            writer=replay_writer,
            device=cfg.device,
            precision=cfg.trainer.precision,
        )

        if should_log:
            log_wandb(
                wandb_run,
                {'replay/collection_size': replay_writer.size},
                epoch_num
            )
            print("collection complete. size: ", replay_writer.size)
        
        # Training World Model
        refresh_dataset = (
            total_collected_interactions % cfg.wm_schedule.refresh_dataset_every == 0
        )
        if refresh_dataset:
            replay_writer.flush()

        wm_losses = train_world_model(
            world_model=world_model,
            dataset=dataset,
            num_steps=cfg.wm_schedule.steps_per_epoch,
            trainer_cfg=cfg.trainer,
            loss_weights=cfg.loss_weights,
            history_size=cfg.history_size,
            optimizer=wm_optimizer,
            device=cfg.device,
            refresh_dataset=refresh_dataset,
            track_metrics=should_log,
        )

        if should_log:
            log_wandb(
                wandb_run,
                {
                    f"world_model/{key}": value
                    for key, value in wm_losses.items()
                },
                epoch_num
            )
            print("world model training complete. losses:")
            print(wm_losses)

        # Checkpointing World Model
        if((epoch_num) % cfg.checkpointing.wm_per_epoch == 0):
            replay_writer.flush()
            file_name = f"epoch_{epoch_num}.pt"
            wm_ckp_path = wm_ckp_dir / file_name
            torch.save(world_model.state_dict(), wm_ckp_path)
        
        # Training Agent
        agent_losses = train_agent(
            agent=agent,
            actor_optimizer=agent_actor_optimizer,
            critic_optimizer=agent_critic_optimizer,
            trainer_cfg=cfg.agent_trainer,
            imagination_env=imagination_env,
            track_metrics=should_log,
        )

        if should_log:
            log_wandb(
                wandb_run,
                {
                    f"agent/{key}": value
                    for key, value in agent_losses.items()
                },
                epoch_num
            )
            print("agent training done. losses: ")
            print(agent_losses)

        # Checkpointing Agent
        if((epoch_num) % cfg.checkpointing.agent_per_epoch == 0):
            replay_writer.flush()
            file_name = f"epoch_{epoch_num}.pt"
            agent_ckp_path = agent_ckp_dir / file_name
            torch.save(agent.state_dict(), agent_ckp_path)

        # Sanity Eval Checks
        if((epoch_idx + 1) % cfg.sanity_eval.every_x_epoch == 0):
            sanity_eval = eval_agent(
                episodes=cfg.sanity_eval.episodes,
                parallel_envs=cfg.sanity_eval.parallel_envs,
                per_episode_limit=cfg.sanity_eval.per_episode_limit,
                agent=agent,
                world_model=world_model,
                env_cfg=cfg.env.eval,
                device=cfg.device,
                seed=cfg.seed,
                precision=cfg.trainer.precision,
                temperature=cfg.sanity_eval.get("temperature", 0.5),
                epsilon=cfg.sanity_eval.get("epsilon", 0.0),
                noop_max=cfg.sanity_eval.get("noop_max", 1),
                history_size=cfg.history_size,
            )
            log_wandb(
                wandb_run,
                {
                    f"sanity_eval/{key}": value
                    for key, value in sanity_eval.items()
                },
                epoch_num
            )
            print("sanity eval complete. results:")
            print(sanity_eval)

    # Checkpointing Final World Model
    replay_writer.flush()
    file_name = f"final.pt"
    wm_ckp_path = wm_ckp_dir / file_name
    torch.save(world_model.state_dict(), wm_ckp_path)

    # Checkpointing Final Agent
    file_name = f"final.pt"
    agent_ckp_path = agent_ckp_dir / file_name
    torch.save(agent.state_dict(), agent_ckp_path)

    atari_env.close()
    replay_writer.close()
    dataset.close()
    if wandb_run is not None:
        wandb_run.finish()
    
if __name__ == "__main__":
    run()
