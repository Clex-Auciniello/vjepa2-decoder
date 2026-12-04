#!/usr/bin/env python3
"""Extract genuine E1 WM predictions from preprocessed exploration PKLs.

Run on a GPU in the vla_jepa_ddp environment. The input windows AND their
per-window prompts are read from each PKL's window_prompts. The model forward
matches the E1 LeRobot training recipe: one Qwen encoding of the initial
front+gripper views, V-JEPA2 context and teacher, and one WM predictor call.
No latent quality thresholds; only format/shape/cache-consistency checks.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tqdm.auto import tqdm

FRONT = "observation.images.exterior_1_left"
WRIST = "observation.images.exterior_2_left"
EPISODE_PATTERN = re.compile(r"E\d{5,}$")


def choose_checkpoint(root: Path) -> Path:
    """Explicit A/B is respected; an E1 root selects the highest sequence."""
    if (root / "model.safetensors").is_file():
        return root
    candidates = []
    for name in ("checkpoint_A", "checkpoint_B"):
        path = root / name
        meta = path / "checkpoint_meta.json"
        if path.joinpath("model.safetensors").is_file() and meta.is_file():
            candidates.append((int(json.loads(meta.read_text())["sequence"]), path))
    if not candidates:
        raise FileNotFoundError(f"No E1 model.safetensors checkpoint in {root}")
    return max(candidates, key=lambda item: item[0])[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-root", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--episodes", default="", help="Comma-separated IDs, e.g. E00001,E00220,E00440")
    p.add_argument("--max-episodes", type=int, default=3, help="Default 3; 0 means ALL")
    p.add_argument("--max-windows", type=int, default=0, help="Per episode; 0 means all stored windows")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.max_episodes < 0 or a.max_windows < 0 or a.batch_size < 1:
        p.error("max-episodes/max-windows >= 0, batch-size >= 1")
    return a


def episode_names(root: Path, specified: str, max_episodes: int) -> list[Path]:
    if specified.strip():
        names = []
        for item in specified.split(","):
            item = item.strip()
            if not item:
                continue
            if item.isdecimal():
                item = f"E{int(item):05d}"
            if not EPISODE_PATTERN.fullmatch(item):
                raise ValueError(f"Invalid exploration ID: {item}")
            names.append(root / f"{item}.pkl")
        files = list(dict.fromkeys(names))
    else:
        files = sorted(
            (p for p in root.glob("E*.pkl") if EPISODE_PATTERN.fullmatch(p.stem)),
            key=lambda p: int(p.stem[1:]),
        )
        if max_episodes:
            files = files[:max_episodes]
    if not files:
        raise FileNotFoundError(f"No exploration PKLs in {root}")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def read_episode(path: Path) -> dict:
    # Original exploration Trajectory class is required by pickle, as in E1 training.
    importlib.import_module("savers")
    importlib.import_module("multi_task_il.datasets.savers")
    with path.open("rb") as fh:
        data = pickle.load(fh)
    if not isinstance(data, dict) or "traj" not in data or "window_prompts" not in data:
        raise ValueError(f"Not a preprocessed E1 PKL (traj/window_prompts missing): {path}")
    return data


def stored_windows(data: dict, max_windows: int) -> list[tuple[int, str]]:
    length = len(data["traj"])
    windows = []
    used = set()
    for item in data["window_prompts"]:
        start, prompt = item["start"], item["prompt"]
        if not isinstance(start, int) or not 0 <= start <= length - 8:
            raise ValueError(f"Invalid stored E1 window start {start!r}, frames={length}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Missing window prompt at start={start}")
        if start in used:
            raise ValueError(f"Duplicate E1 window start: {start}")
        used.add(start)
        windows.append((start, prompt))
    if not windows:
        raise ValueError("No valid precomputed E1 windows")
    if max_windows:
        windows = windows[:max_windows]
    return windows


def read_frames(traj) -> tuple[np.ndarray, np.ndarray]:
    front, wrist = [], []
    for t in range(len(traj)):
        obs = traj.get(t, decompress=False)["obs"]
        views = [np.asarray(obs["camera_front_image"]), np.asarray(obs["camera_gripper_image"])]
        for label, img in zip(("front", "gripper"), views):
            if img.shape != (224, 224, 3) or img.dtype != np.uint8:
                raise ValueError(f"{label} frame {t}: expected already-processed RGB uint8 [224,224,3], got {img.shape}/{img.dtype}")
        front.append(views[0]); wrist.append(views[1])
    return np.stack(front), np.stack(wrist)


def make_video_batch(frames: np.ndarray, starts: list[int], device: torch.device):
    raw = np.stack([frames[s:s+8] for s in starts], axis=0).copy()
    return torch.from_numpy(raw).permute(0, 1, 4, 2, 3).contiguous().to(device).float().div_(255.0)


@torch.inference_mode()
def get_e1_predictions(policy, front: torch.Tensor, wrist: torch.Tensor, prompts: list[str]):
    model = policy.model
    prepared = policy._prepare_model_inputs({FRONT: front, WRIST: wrist, "task": prompts}, training=True)
    # EXACTLY one Qwen forward per 8-frame window; receives front0+gripper0 and that window's prompt.
    _, action_tokens = model._encode_qwen(prepared["images"], prepared["instructions"], need_action_tokens=True)
    videos = prepared["videos"]
    b, views, frames, _, _, _ = videos.shape
    if views != 2 or frames != 8:
        raise RuntimeError(f"Expected [B,2,8,C,H,W], got {tuple(videos.shape)}")
    pixels = model.video_processor(
        videos=list(videos.reshape(b * views, *videos.shape[2:])),
        return_tensors="pt", device=model.video_encoder.device, do_rescale=False,
    )["pixel_values_videos"]
    tubelet = int(model.video_encoder.config.tubelet_size)
    positions = frames // tubelet
    # The FULL embedding contains targets. It must not leak into causal context.
    full_embeds = model.video_encoder.get_vision_features(pixel_values_videos=pixels)
    teacher = model._merge_views(full_embeds, b, views)
    tokens_per_tubelet = teacher.shape[1] // positions
    causal = bool(model.config.causal_world_model_context)
    if causal:
        context = model._merge_views(
            model._causal_video_embeddings(pixels, tubelet, positions - 1), b, views,
        )
    else:
        # This is the older LeRobot semantics, included solely to reproduce E1
        # as saved in the checkpoint (never silently impose E4's causal fix).
        context = teacher[:, :tokens_per_tubelet * (positions - 1), :]
    required = (positions - 1) * policy.config.num_action_tokens_per_timestep
    if action_tokens.shape[1] < required:
        action_tokens = torch.cat([
            action_tokens,
            action_tokens[:, -1:].repeat(1, required - action_tokens.shape[1], 1),
        ], dim=1)
    prediction = model.video_predictor(context.float(), action_tokens[:, :required].float())
    expected = teacher[:, tokens_per_tubelet:, :]
    if prediction.shape != expected.shape:
        raise RuntimeError(f"WM/teacher shape mismatch: {tuple(prediction.shape)} vs {tuple(expected.shape)}")
    front_dim = int(model.video_encoder.config.hidden_size)
    if positions != 4 or tokens_per_tubelet != 256 or front_dim != 1024 or views != 2:
        raise RuntimeError("This decoder expects 4 temporal states, 256 spatial tokens, front+gripper, hidden=1024")
    return (
        prediction[..., :front_dim].reshape(b, 3, 256, 1024),
        context[..., :front_dim].reshape(b, 3, 256, 1024),
        teacher[..., :front_dim].reshape(b, 4, 256, 1024),
        causal,
    )


def atomic_json(path: Path, content: dict):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_pt(path: Path, payload: dict):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU needed for E1 extraction")
    device = torch.device("cuda:0")
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
    from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAPolicy
    import inspect

    checkpoint = choose_checkpoint(args.checkpoint_root.resolve())
    config = PreTrainedConfig.from_pretrained(str(checkpoint))
    if not isinstance(config, VLAJEPAConfig) or not config.enable_world_model:
        raise RuntimeError(f"Not an enabled VLA-JEPA World Model checkpoint: {checkpoint}")
    # Preserve E1's actual saved causal flag; never force it to E4's value.
    config.device = str(device)
    policy = VLAJEPAPolicy.from_pretrained(str(checkpoint), config=config, strict=False)
    policy.to(device).eval().requires_grad_(False)
    print(f"[E1] Loaded {checkpoint}")
    print(f"[E1] LeRobot: {inspect.getfile(VLAJEPAPolicy)}")
    print(f"[E1] causal_world_model_context={bool(policy.model.config.causal_world_model_context)}")
    if not bool(policy.model.config.causal_world_model_context):
        print("[E1][WARNING] Checkpoint uses non-causal full-video context. This reproduces the checkpoint but may leak future visual information.", flush=True)

    paths = episode_names(args.dataset_root.resolve(), args.episodes, args.max_episodes)
    print(f"[E1] Selected {len(paths)} exploration episodes: {[p.stem for p in paths]}", flush=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(paths, start=1):
        data = read_episode(path)
        windows = stored_windows(data, args.max_windows)
        starts = [w[0] for w in windows]
        prompts = [w[1] for w in windows]
        front, wrist = read_frames(data["traj"])
        out = args.output_root / path.stem
        out.mkdir(parents=True, exist_ok=True)
        manifest = out / "manifest.json"
        signature = {
            "format_version": 1,
            "checkpoint": str(checkpoint), "episode": str(path.resolve()),
            "episode_size_bytes": path.stat().st_size, "episode_mtime_ns": path.stat().st_mtime_ns,
            "episode_id": path.stem, "num_frames": len(front),
            "starts": starts, "window_prompts": prompts,
            "source": "E1_exploration_preprocessed",
            "encoder_source": str(policy.config.jepa_encoder_name),
            "world_model_causal": bool(policy.model.config.causal_world_model_context),
            "camera_order": [FRONT, WRIST],
            "tubelet_size": 2, "temporal_positions": 4,
        }
        if manifest.is_file() and not args.overwrite:
            existing = json.loads(manifest.read_text())
            different = [key for key, value in signature.items() if existing.get(key) != value]
            if different:
                raise RuntimeError(f"Existing extraction cache has different source/config ({different}): {out}. Use a new RUN_NAME or --overwrite")
        atomic_json(manifest, {**signature, "complete": False})
        rgb_dir = out / "front_rgb"
        rgb_dir.mkdir(exist_ok=True)
        for t, image in enumerate(front):
            filename = rgb_dir / f"{t:06d}.png"
            if args.overwrite or not filename.is_file():
                Image.fromarray(image, mode="RGB").save(filename)
        for index0 in tqdm(range(0, len(windows), args.batch_size), desc=f"E1 {index}/{len(paths)} {path.stem}"):
            selection = windows[index0:index0+args.batch_size]
            pending = [(start, prompt) for start, prompt in selection
                       if args.overwrite or not (out / f"window_{start:06d}.pt").is_file()]
            if not pending:
                continue
            group = [start for start, _ in pending]
            front_batch = make_video_batch(front, group, device)
            wrist_batch = make_video_batch(wrist, group, device)
            pred, ctx, teacher, causal = get_e1_predictions(policy, front_batch, wrist_batch,
                                                               [prompt for _, prompt in pending])
            for j, (start, prompt) in enumerate(pending):
                dest = out / f"window_{start:06d}.pt"
                atomic_pt(dest, {
                    "format_version": 1, "window_start": start, "prompt": prompt,
                    "prediction": pred[j].detach().to(device="cpu", dtype=torch.float16).contiguous(),
                    "context_causal": ctx[j].detach().to(device="cpu", dtype=torch.float16).contiguous(),
                    "teacher_full": teacher[j].detach().to(device="cpu", dtype=torch.float16).contiguous(),
                })
        complete = all((out / f"window_{start:06d}.pt").is_file() for start in starts)
        atomic_json(manifest, {**signature, "complete": complete})
        print(f"[OK] {path.stem}: frames={len(front)}, windows={len(windows)}, complete={complete}", flush=True)


if __name__ == "__main__":
    main()
