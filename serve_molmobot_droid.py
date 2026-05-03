"""
Serve MolmoBot-DROID (full Molmo2-based model) via OpenPI-compatible websocket protocol.
"""
import argparse
import asyncio
import functools
import http
import logging
import os
import sys
import time
import traceback

import numpy as np
import msgpack

MOLMOBOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MolmoBot")
sys.path.insert(0, MOLMOBOT_DIR)

import websockets
import websockets.asyncio.server as _server

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


# ─── Codec: Compatible with openpi + vlm-orchestrator wire format ───

def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"],
            dtype=np.dtype(obj[b"dtype"]),
            shape=tuple(obj[b"shape"]),
        )
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)
Packer = functools.partial(msgpack.Packer, default=_pack_array)


# ─── Policy adapter ───

class MolmoBotOpenPIAdapter:
    """Wraps SynthManipMolmoInferenceWrapper to speak OpenPI protocol."""

    def __init__(self, checkpoint_dir: str, device: str = "cuda"):
        from olmo.models.molmobot.inference_wrapper import SynthManipMolmoInferenceWrapper

        logger.info(f"Loading MolmoBot-DROID from {checkpoint_dir}")
        self.agent = SynthManipMolmoInferenceWrapper(
            checkpoint_path=checkpoint_dir,
            device=device,
            use_bfloat16=True,
        )
        logger.info(f"Model loaded: action_dim={self.agent.action_dim}, "
                    f"action_horizon={self.agent.action_horizon}, "
                    f"n_obs_steps={self.agent.n_obs_steps}")

    def infer(self, obs: dict) -> dict:
        """Accept OpenPI-format observation, return OpenPI-format actions."""
        # Extract images (keys might be str or bytes depending on msgpack settings)
        exo_img = self._get_obs(obs, "observation/exterior_image_1_left")
        wrist_img = self._get_obs(obs, "observation/wrist_image_left")

        # Build state
        joint_pos = self._get_obs(obs, "observation/joint_position").astype(np.float32).flatten()
        gripper_pos = self._get_obs(obs, "observation/gripper_position").astype(np.float32).flatten()
        state = np.concatenate([joint_pos, gripper_pos])

        # Get instruction
        prompt = self._get_obs(obs, "prompt", default="")
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")

        logger.debug(f"infer: img={exo_img.shape}, state={state.shape}, prompt='{prompt[:50]}'")

        t0 = time.time()
        actions = self.agent.get_action_chunk(
            images=[exo_img, wrist_img],
            task_description=prompt,
            state=state,
        )
        logger.info(f"Inference: {time.time()-t0:.2f}s, actions={actions.shape}")

        return {"actions": actions.astype(np.float32)}

    @staticmethod
    def _get_obs(obs, key, default=None):
        """Get observation by key, trying both str and bytes variants."""
        if key in obs:
            return obs[key]
        bkey = key.encode() if isinstance(key, str) else key
        if bkey in obs:
            return obs[bkey]
        skey = key.decode() if isinstance(key, bytes) else key
        if skey in obs:
            return obs[skey]
        if default is not None:
            return default
        raise KeyError(f"Key '{key}' not found in obs. Available: {list(obs.keys())[:5]}")


# ─── WebSocket server ───

class WebsocketServer:
    def __init__(self, policy: MolmoBotOpenPIAdapter, port: int = 8000):
        self._policy = policy
        self._port = port
        self._metadata = {
            "model_name": "MolmoBot-DROID",
            "action_dim": int(policy.agent.action_dim),
            "action_horizon": int(policy.agent.action_horizon),
        }

    def serve_forever(self):
        asyncio.run(self._run())

    async def _run(self):
        async with _server.serve(
            self._handler,
            "0.0.0.0",
            self._port,
            compression=None,
            max_size=None,
            process_request=self._health_check,
            ping_interval=60,
            ping_timeout=120,
        ) as server:
            logger.info(f"MolmoBot-DROID server listening on port {self._port}")
            await server.serve_forever()

    async def _handler(self, websocket):
        logger.info(f"Connection from {websocket.remote_address}")
        packer = Packer()

        # Send metadata on connect (OpenPI protocol)
        await websocket.send(packer.pack(self._metadata))

        while True:
            try:
                raw = await websocket.recv()
                obs = unpackb(raw)

                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, self._policy.infer, obs)

                await websocket.send(packer.pack(result))

            except websockets.ConnectionClosed:
                logger.info("Connection closed")
                break
            except Exception as e:
                logger.exception("Error in inference")
                try:
                    await websocket.send(packer.pack({"error": str(e)}))
                except:
                    pass
                break

    @staticmethod
    def _health_check(connection, request):
        if request.path == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        return None


def warmup(policy: MolmoBotOpenPIAdapter, n=3):
    """Run warmup inferences."""
    logger.info(f"Warming up ({n} inferences)...")
    dummy_obs = {
        "observation/exterior_image_1_left": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "observation/wrist_image_left": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "observation/joint_position": np.zeros(7, dtype=np.float32),
        "observation/gripper_position": np.zeros(1, dtype=np.float32),
        "prompt": "pick up the object",
    }
    for i in range(n):
        t0 = time.time()
        result = policy.infer(dummy_obs)
        logger.info(f"  Warmup {i+1}/{n}: {time.time()-t0:.1f}s, actions={result['actions'].shape}")
    logger.info("Warmup complete!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    policy = MolmoBotOpenPIAdapter(args.checkpoint_dir, device=args.device)

    if not args.no_warmup:
        warmup(policy)

    server = WebsocketServer(policy, port=args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
