from pathlib import Path
import hydra
from omegaconf import OmegaConf

import random
import numpy as np
import torch

import stable_pretraining
from lewm.imagination import ImaginationEnv
from utils import build_optimizer, try_wandb_init, log_wandb

@torch.no_grad()
def collect_real_interactions(
        num_interactions,
        is_random,
        obs,
        agent,
        obs_history,
        world_model,
        env,
        writer,
        device
):
    """
    collect given number of real interactions
    """
    agent.eval()
    world_model.eval()

    if not is_random:
        agent.reset(1)
        if obs_history:
            context = torch.from_numpy(np.stack(obs_history)).unsqueeze(0).to(device)
            context_emb = world_model.encode(context)
            agent.burn_in(context_emb)

    for _ in range(num_interactions):
        if is_random:
            action = random.randint(0, env.num_actions - 1)
        else:
            obs_tensor = torch.from_numpy(obs).unsqueeze(0).unsqueeze(0).to(device)
            emb = world_model.encode(obs_tensor)
            emb = emb.squeeze(1)
            action = agent.act(
                emb,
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

        obs_history.append(obs)
        obs_history = obs_history[-agent.burn_in_len:]
        obs = next_obs
        
        if terminated or truncated:
            obs, _ = env.reset()
            obs_history = []
            if not is_random:
                agent.reset(1)

    writer.flush()
    if not is_random:
        agent.clear()
    
    return obs, obs_history

def train_world_model(
        world_model,
        dataset,
        dataloader,
        num_steps,
        trainer_cfg,
        loss_weights,
        history_size,
        optimizer,
        device,
        refresh_dataset=True,
):
    """
    """
    dataset.num_batches = num_steps
    if refresh_dataset:
        dataset.refresh()
    else:
        dataset.resample()

    world_model.train()

    global_loss_tracker = None
    num_total_batches = 0

    for batch in dataloader:
        observations = batch['obs'].to(device, non_blocking=True).float()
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

        detached_losses = {
            name: float(value.detach().clone().cpu())
            for name, value in losses.items()
        }

        if global_loss_tracker is None:
            global_loss_tracker = {name: 0.0 for name in detached_losses}
        
        for name, value in detached_losses.items():
            global_loss_tracker[name] += value
        
        num_total_batches += 1
    
    return {
        name: value / num_total_batches
        for name, value in global_loss_tracker.items()
    }

def train_agent(
        agent,
        optimizer,
        trainer_cfg,
        imagination_env
):
    """
    """
    agent.train()
    imagination_env.world_model.eval()

    metric_tracker = None
    num_steps = 0

    for _ in range(trainer_cfg.steps_per_epoch):
        rollout = agent.imagine(imagination_env)
        loss, metrics = agent.loss(rollout, trainer_cfg)

        optimizer.zero_grad()
        loss.backward()

        clip_val = trainer_cfg.gradient_clip_val
        if clip_val is not None and clip_val > 0:
            torch.nn.utils.clip_grad_norm_(agent.parameters(), clip_val)
        
        optimizer.step()
        agent.update_critic_target(trainer_cfg.target_decay)
        agent.clear()

        detached_metrics = {
            name: float(value.detach().cpu())
            for name, value in metrics.items()
        }

        if metric_tracker is None:
            metric_tracker = {
                name: 0.0 for name in detached_metrics
            }

        for name, value in detached_metrics.items():
            metric_tracker[name] += value

        num_steps += 1

    return {
        name: value / num_steps
        for name, value in metric_tracker.items()
    }

def eval_agent(
        episodes,
        per_episode_limit,
        agent,
        world_model,
        env_cfg,
        device,
        seed,
):
    """
    """
    world_model.eval()
    agent.eval()

    reward_history = []
    length_history = []

    eval_env = hydra.utils.instantiate(env_cfg)

    with torch.random.fork_rng():
        torch.manual_seed(seed)

        for episode_idx in range(episodes):
            _ = agent.reset(1)
            obs, _ = eval_env.reset(seed=seed + episode_idx)

            done = False
            total_return  = 0.0
            length = 0

            while not done:
                obs = torch.from_numpy(obs).unsqueeze(0).unsqueeze(0).to(device)

                with torch.no_grad():
                    emb = world_model.encode(obs)
                    emb = emb.squeeze(1)
                    action = agent.act(
                        emb,
                        deterministic=False,
                    )

                obs, reward, terminated, truncated, _ = eval_env.step(int(action))

                done = terminated or truncated

                total_return += reward
                length += 1

                if length >= per_episode_limit:
                    done = True

            reward_history.append(total_return)
            length_history.append(length)

    agent.clear()
    eval_env.close()
    result = {
        "mean_reward": np.mean(reward_history),
        "mean_length": np.mean(length_history)
    }
    
    return result

@hydra.main(version_base=None, config_path='./config', config_name='config')
def run(cfg):
    # Seeding
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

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
    dataset = hydra.utils.instantiate(cfg.dataset)
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        drop_last=True,
        **cfg.loader,
    )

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

    # Agent Setup
    obs_history = []

    # Optimizer
    wm_optimizer = build_optimizer(
        world_model.parameters(),
        cfg.trainer.optimizer,
    )
    agent_optimizer = build_optimizer(
        (parameter for parameter in agent.parameters() if parameter.requires_grad),
        cfg.agent_trainer.optimizer,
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
    obs, obs_history = collect_real_interactions(
        num_interactions=warmup_interactions,
        is_random=True,
        obs=obs,
        agent=agent,
        obs_history=obs_history,
        world_model=world_model,
        env=atari_env,
        writer=replay_writer,
        device=cfg.device,
    )
    total_collected_interactions += warmup_interactions

    print("warm-up collection complete. size: ", replay_writer.size)

    wm_losses = train_world_model(
        world_model=world_model,
        dataset=dataset,
        dataloader=dataloader,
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
        obs, obs_history = collect_real_interactions(
            num_interactions=collection_per_epoch,
            is_random=False,
            obs=obs,
            agent=agent,
            obs_history=obs_history,
            world_model=world_model,
            env=atari_env,
            writer=replay_writer,
            device=cfg.device,
        )

        if should_log:
            log_wandb(
                wandb_run,
                {'replay/collection_size': replay_writer.size},
                epoch_num
            )
            print("collection complete. size: ", replay_writer.size)
        
        # Training World Model
        wm_losses = train_world_model(
            world_model=world_model,
            dataset=dataset,
            dataloader=dataloader,
            num_steps=cfg.wm_schedule.steps_per_epoch,
            trainer_cfg=cfg.trainer,
            loss_weights=cfg.loss_weights,
            history_size=cfg.history_size,
            optimizer=wm_optimizer,
            device=cfg.device,
            refresh_dataset=(
                total_collected_interactions % cfg.wm_schedule.refresh_dataset_every == 0
            ),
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
            file_name = f"epoch_{epoch_num}.pt"
            wm_ckp_path = wm_ckp_dir / file_name
            torch.save(world_model.state_dict(), wm_ckp_path)
        
        # Training Agent
        agent_losses = train_agent(
            agent=agent,
            optimizer=agent_optimizer,
            trainer_cfg=cfg.agent_trainer,
            imagination_env=imagination_env,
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
            file_name = f"epoch_{epoch_num}.pt"
            agent_ckp_path = agent_ckp_dir / file_name
            torch.save(agent.state_dict(), agent_ckp_path)

        # Sanity Eval Checks
        if((epoch_idx + 1) % cfg.sanity_eval.every_x_epoch == 0):
            sanity_eval = eval_agent(
                episodes=cfg.sanity_eval.episodes,
                per_episode_limit=cfg.sanity_eval.per_episode_limit,
                agent=agent,
                world_model=world_model,
                env_cfg=cfg.env.eval,
                device=cfg.device,
                seed=cfg.seed,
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
