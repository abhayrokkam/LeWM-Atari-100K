"""Evaluate world-model fidelity on sequences sampled from saved replay data.

Metric meanings:
- Latent MSE is the mean squared error between predicted and encoded latents;
  lower is better.
- Latent cosine similarity measures directional agreement between predicted and
  encoded latents; 1.0 is perfect agreement and higher is better.
- Reward-event precision, recall, and F1 treat a non-zero replay reward as an
  event. A decoded prediction is an event when its magnitude is at least 0.25.
- Reward sign accuracy is measured only on true reward events. A prediction is
  correct when its magnitude is at least 0.25 and its sign matches the replay
  reward.
- Encoded-latent reward metrics give the reward head encoded current/next
  frames, as during training. Predicted-latent reward metrics use the
  autoregressive latents available during imagination.
- Termination-event precision, recall, and F1 compare the predicted termination
  class with replay episode-ending transitions.

All metrics are reported at the first, middle, and last rollout horizons in
that order, making degradation across imagination depth easy to inspect.
"""

import json
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import stable_pretraining
from atari.preprocess import normalize_obs

GAMES = [
    "pong", "boxing", "gopher",
]

NUM_SEQUENCES = 10_000
REWARD_THRESHOLD = 0.25
OUTPUT_PATH = "eval/fidelity.json"

METRIC_MEANINGS = {
    "latent_mse": (
        "Mean squared error between predicted and encoded latents; lower is better."
    ),
    "latent_cosine_similarity": (
        "Mean directional similarity between predicted and encoded latents; "
        "1.0 is perfect and higher is better."
    ),
    "reward_event": (
        "A true event is a non-zero replay reward. A predicted event has absolute "
        "decoded reward of at least 0.25."
    ),
    "precision": "Fraction of predicted events that are true events.",
    "recall": "Fraction of true events that were predicted.",
    "f1": "Harmonic mean of precision and recall.",
    "reward_sign_accuracy": (
        "Among true reward events, the fraction whose decoded prediction has "
        "magnitude at least 0.25 and the correct sign."
    ),
    "encoded_latent_rewards": (
        "Reward-head metrics using encoded current and next frames, matching training."
    ),
    "predicted_latent_rewards": (
        "Reward-head metrics using autoregressively predicted frames, matching imagination."
    ),
    "termination_event": (
        "A replay episode-ending transition compared with the model's predicted "
        "termination class."
    ),
}

def _horizon_values(values, horizons):
    """Map selected horizon numbers to scalar metric values."""
    return {
        f"horizon {horizon}": float(values[horizon - 1])
        for horizon in horizons
    }

def _binary_metrics(predictions, targets, horizons):
    """Compute binary precision, recall, and F1 at selected horizons."""
    result = {
        "precision": {},
        "recall": {},
        "f1": {},
    }

    for horizon in horizons:
        predicted = predictions[:, horizon - 1].bool()
        target = targets[:, horizon - 1].bool()
        true_positives = int((predicted & target).sum())
        false_positives = int((predicted & ~target).sum())
        false_negatives = int((~predicted & target).sum())

        precision = (
            true_positives / (true_positives + false_positives)
            if true_positives + false_positives > 0 else 0.0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if true_positives + false_negatives > 0 else 0.0
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )

        key = f"horizon {horizon}"
        result["precision"][key] = precision
        result["recall"][key] = recall
        result["f1"][key] = f1

    return result

def _reward_metrics(predictions, targets, horizons):
    """Compute reward-event metrics and thresholded sign accuracy."""
    predicted_events = predictions.abs() >= REWARD_THRESHOLD
    target_events = targets != 0
    result = _binary_metrics(predicted_events, target_events, horizons)
    result["sign_accuracy"] = {}

    for horizon in horizons:
        predicted = predictions[:, horizon - 1]
        target = targets[:, horizon - 1]
        target_event = target != 0
        sign_correct = (
            (predicted.abs() >= REWARD_THRESHOLD)
            & (predicted.sign() == target.sign())
        )
        accuracy = (
            float(sign_correct[target_event].float().mean())
            if torch.any(target_event) else 0.0
        )
        result["sign_accuracy"][f"horizon {horizon}"] = accuracy

    return result

@torch.inference_mode()
def _evaluate_batch(
        world_model,
        batch,
        history_size,
        rollout_steps,
        device,
):
    """Return per-sequence fidelity values for one processing batch."""
    observations = normalize_obs(batch["obs"].to(device, non_blocking=True))
    actions = batch["action"].to(device, non_blocking=True).long()
    rewards = batch["reward"].to(device, non_blocking=True).float()
    dones = batch["done"].to(device, non_blocking=True).bool()

    encoded = world_model.encode(observations)
    action_embeddings = world_model.encode_action(actions)
    embedding_history = encoded[:, :history_size]
    action_history = action_embeddings[:, :history_size - 1]

    predicted_latents = []
    predicted_reward_logits = []
    predicted_done_logits = []

    for step in range(rollout_steps):
        current_action = action_embeddings[
            :, history_size - 1 + step:history_size + step
        ]
        action_history = torch.cat((action_history, current_action), dim=1)
        next_latent, reward_logits, done_logits = world_model.transition(
            embedding_history,
            action_history,
        )

        predicted_latents.append(next_latent)
        predicted_reward_logits.append(reward_logits)
        predicted_done_logits.append(done_logits)

        embedding_history = torch.cat(
            (embedding_history, next_latent),
            dim=1,
        )[:, -history_size:]
        action_history = action_history[:, -history_size + 1:]

    predicted_latents = torch.cat(predicted_latents, dim=1).float()
    predicted_rewards = world_model.decode_reward(
        torch.cat(predicted_reward_logits, dim=1)
    ).float()
    predicted_dones = torch.cat(predicted_done_logits, dim=1).argmax(dim=-1)

    target_latents = encoded[
        :, history_size:history_size + rollout_steps
    ].float()
    target_rewards = rewards[
        :, history_size - 1:history_size - 1 + rollout_steps
    ]
    target_dones = dones[
        :, history_size - 1:history_size - 1 + rollout_steps
    ]

    encoded_reward_logits = world_model.predict_reward(
        encoded[:, history_size - 1:history_size - 1 + rollout_steps],
        action_embeddings[:, history_size - 1:history_size - 1 + rollout_steps],
        encoded[:, history_size:history_size + rollout_steps],
    )
    encoded_rewards = world_model.decode_reward(encoded_reward_logits).float()

    return {
        "latent_mse": (
            predicted_latents - target_latents
        ).pow(2).mean(dim=-1).cpu(),
        "latent_cosine": F.cosine_similarity(
            predicted_latents,
            target_latents,
            dim=-1,
        ).cpu(),
        "predicted_rewards": predicted_rewards.cpu(),
        "encoded_rewards": encoded_rewards.cpu(),
        "target_rewards": target_rewards.cpu(),
        "predicted_dones": predicted_dones.cpu(),
        "target_dones": target_dones.cpu(),
    }


def _finalize_batches(batch_results, horizons):
    """Aggregate processing batches into the JSON metric structure."""
    values = {
        key: torch.cat([result[key] for result in batch_results], dim=0)
        for key in batch_results[0]
    }
    predicted_reward_metrics = _reward_metrics(
        values["predicted_rewards"],
        values["target_rewards"],
        horizons,
    )
    encoded_reward_metrics = _reward_metrics(
        values["encoded_rewards"],
        values["target_rewards"],
        horizons,
    )
    encoded_reward_metrics.pop("sign_accuracy")

    return {
        "latent_prediction": {
            "mse": _horizon_values(values["latent_mse"].mean(dim=0), horizons),
            "cosine_similarity": _horizon_values(
                values["latent_cosine"].mean(dim=0),
                horizons,
            ),
        },
        "reward_prediction": {
            "using_predicted_latents": predicted_reward_metrics,
            "using_encoded_latents": encoded_reward_metrics,
        },
        "termination_prediction": _binary_metrics(
            values["predicted_dones"],
            values["target_dones"],
            horizons,
        ),
    }


def _evaluate_game(cfg, game, horizons):
    """Load one game's replay/checkpoint and evaluate sampled sequences."""
    OmegaConf.update(cfg, "game", game, merge=False)

    atari_env = hydra.utils.instantiate(
        cfg.env.eval,
        noop_max=cfg.sanity_eval.get("noop_max", 1),
    )
    num_actions = atari_env.num_actions
    atari_env.close()
    OmegaConf.update(
        cfg,
        "model.action_encoder.num_actions",
        int(num_actions),
        merge=False,
    )

    world_model = hydra.utils.instantiate(cfg.model)
    checkpoint_path = Path(cfg.checkpointing.wm_path) / "final.pt"
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    world_model.load_state_dict(state_dict)
    world_model.to(cfg.device).eval()

    replay = hydra.utils.instantiate(cfg.replay, device="cpu", mode="r")
    try:
        batch_size = int(cfg.loader.batch_size)
        dataset = hydra.utils.instantiate(cfg.dataset, replay=replay)
        context_size = int(cfg.history_size + cfg.agent.rollout_steps)
        batch_results = []

        for start in range(0, NUM_SEQUENCES, batch_size):
            count = min(batch_size, NUM_SEQUENCES - start)
            batch = dataset.sample_context(count, context_size)
            with torch.autocast(
                device_type=torch.device(cfg.device).type,
                dtype=torch.bfloat16,
                enabled=(cfg.trainer.precision == "bf16-mixed"),
            ):
                batch_results.append(
                    _evaluate_batch(
                        world_model,
                        batch,
                        int(cfg.history_size),
                        int(cfg.agent.rollout_steps),
                        torch.device(cfg.device),
                    )
                )

        result = _finalize_batches(batch_results, horizons)
    finally:
        replay.close()

    result["sampled_sequences"] = NUM_SEQUENCES
    del world_model
    return result

@hydra.main(version_base=None, config_path="./config", config_name="config")
def run(cfg):
    """Evaluate every game in ``GAMES`` and write a single readable JSON file."""
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")

    rollout_steps = int(cfg.agent.rollout_steps)
    horizons = (1, rollout_steps // 2, rollout_steps)
    horizon_order = " -> ".join(str(horizon) for horizon in horizons)
    results = {
        "settings": {
            "games": list(GAMES),
            "num_sequences_per_game": NUM_SEQUENCES,
            "processing_batch_size": int(cfg.loader.batch_size),
            "history_size": int(cfg.history_size),
            "rollout_steps": rollout_steps,
            "horizon_order": horizon_order,
            "reward_threshold": REWARD_THRESHOLD,
        },
        "metric_meanings": METRIC_MEANINGS,
        "games": {},
    }

    for game in GAMES:
        print(f"Evaluating world-model fidelity for {game}...")
        results["games"][game] = _evaluate_game(cfg, game, horizons)

    output_path = Path(hydra.utils.to_absolute_path(OUTPUT_PATH))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Saved fidelity metrics to {output_path}")

if __name__ == "__main__":
    run()
