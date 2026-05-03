"""
Serve MolmoBot-Pi0-DROID using OpenPI's infrastructure.
Drop-in replacement for pi0.5 — same websocket protocol, same obs/action format.

Usage (from openpi/ directory):
    uv run /path/to/MolmoBot/serve_molmobot_pi0.py \
        --checkpoint-dir /path/to/MolmoBot-Pi0-DROID \
        --port 8000
"""
import argparse
import logging
import os
import pathlib
import pickle
import socket
import sys
import time

# Add the stub module for unpickling train_config.pkl
STUB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "molmobot_pi0_stub")
sys.path.insert(0, STUB_DIR)

import numpy as np
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config
from openpi.serving import websocket_policy_server


def warmup_policy(policy, n_warmup=3):
    """Run dummy inferences to trigger torch.compile warmup."""
    logging.info(f"Warming up model ({n_warmup} inferences)...")
    dummy_obs = {
        "observation/exterior_image_1_left": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "observation/wrist_image_left": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "observation/joint_position": np.zeros(7, dtype=np.float32),
        "observation/gripper_position": np.zeros(1, dtype=np.float32),
        "prompt": "pick up the object",
    }
    for i in range(n_warmup):
        t0 = time.time()
        policy.infer(dummy_obs)
        logging.info(f"  Warmup {i+1}/{n_warmup}: {time.time()-t0:.1f}s")
    logging.info("Warmup complete!")


def main():
    parser = argparse.ArgumentParser(description="Serve MolmoBot-Pi0-DROID via OpenPI protocol")
    parser.add_argument("--checkpoint-dir", type=str, required=True,
                        help="Path to MolmoBot-Pi0-DROID checkpoint directory")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default=None,
                        help="PyTorch device (e.g. cuda:0). Auto-detected if not set.")
    parser.add_argument("--no-warmup", action="store_true",
                        help="Skip warmup inference (faster start, slower first real inference)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, force=True)

    checkpoint_dir = pathlib.Path(args.checkpoint_dir)
    config_file = checkpoint_dir / "assets" / "train_config.pkl"

    if not config_file.exists():
        raise FileNotFoundError(
            f"No train_config.pkl found at {config_file}. "
            f"Make sure --checkpoint-dir points to the MolmoBot-Pi0-DROID checkpoint."
        )

    with open(config_file, "rb") as f:
        train_config = pickle.load(f)

    assert isinstance(train_config, _config.TrainConfig), \
        f"Expected TrainConfig, got {type(train_config)}"

    logging.info(f"Config: {train_config.name}")
    logging.info(f"Model: Pi0, action_dim={train_config.model.action_dim}, "
                 f"action_horizon={train_config.model.action_horizon}")
    logging.info(f"Checkpoint: {checkpoint_dir}")

    policy = _policy_config.create_trained_policy(
        train_config, str(checkpoint_dir), pytorch_device=args.device
    )
    logging.info("Model loaded successfully")

    # Warmup: trigger torch.compile before accepting connections
    if not args.no_warmup:
        warmup_policy(policy)

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info(f"Serving on {hostname} ({local_ip}), port {args.port}")

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
