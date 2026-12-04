#!/usr/bin/env python3
"""Extract causal E4 WM latents for one trusted VLA-JEPA rollout PKL.

Run in vla_jepa_ddp with the same patched LeRobot used by the original E4
extractor. Default input: saved RGB model observations (cropped_image and
cropped_gripper_image). Output format is identical to E4 qualitative renderer.
Never unpickle untrusted files.
"""
from __future__ import annotations

import argparse
import io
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
DEFAULT_PROMPT = "pick the green box and place it into the third bin."
VIEW_KEYS = {
    "model-input": ("cropped_image", "cropped_gripper_image"),
    "preprocessed": ("camera_front_image", "camera_gripper_image"),
}

def choose_checkpoint(root: Path) -> Path:
    if (root / "model.safetensors").is_file():
        return root
    candidates = []
    for name in ("checkpoint_A", "checkpoint_B"):
        path = root / name
        meta_file = path / "checkpoint_meta.json"
        if not (path / "model.safetensors").is_file() or not meta_file.is_file():
            continue
        meta = json.loads(meta_file.read_text())
        candidates.append((int(meta["sequence"]), path))
    if not candidates:
        raise FileNotFoundError(f"Nessun checkpoint valido in {root}")
    return max(candidates, key=lambda entry: entry[0])[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-root", required=True, type=Path)
    p.add_argument("--episode", required=True, type=Path, help="Single trusted rollout PKL")
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="Exact instruction; default is for the green/third-bin rollout")
    p.add_argument("--image-source", choices=VIEW_KEYS, default="model-input")
    p.add_argument("--swap-decoded-channels", action="store_true", help="Only if compressed RGB images were encoded with swapped channels")
    p.add_argument("--window-stride", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-windows", type=int, default=0, help="0 = all windows")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.window_stride < 1 or args.batch_size < 1 or args.max_windows < 0:
        p.error("stride and batch-size must be positive; max-windows nonnegative")
    if not args.prompt.strip():
        p.error("prompt cannot be empty")
    return args


def load_episode(path: Path):
    # Same archived pickle module paths as original extractor.
    importlib.import_module("savers")
    importlib.import_module("multi_task_il.datasets.savers")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    return payload["traj"] if isinstance(payload, dict) and "traj" in payload else payload


def get_observation(traj, index: int) -> dict:
    if hasattr(traj, "get") and not isinstance(traj, dict):
        try:
            step = traj.get(index, decompress=False)
        except TypeError:
            step = traj.get(index)
    else:
        step = traj[index]
    if isinstance(step, dict):
        obs = step.get("obs", step.get("observation"))
    elif isinstance(step, (tuple, list)) and step:
        obs = step[0]
    else:
        raise TypeError(f"Unsupported trajectory step {index}: {type(step)}")
    if not isinstance(obs, dict):
        raise TypeError(f"Expected observation dict at step {index}")
    return obs


def as_rgb(value, label: str, swap_decoded: bool = False) -> np.ndarray:
    # Saved model-input ndarray images are RGB (AIControllerNode reads PNG via PIL).
    # If stored compressed, decode to RGB explicitly. No resize/crop or silent BGR assumption.
    encoded = None
    if isinstance(value, (bytes, bytearray, memoryview)):
        encoded = bytes(value)
    else:
        arr = np.asarray(value)
        if arr.dtype == np.uint8 and (arr.ndim == 1 or (arr.ndim == 2 and 1 in arr.shape)):
            encoded = arr.tobytes()
    if encoded is not None:
        with Image.open(io.BytesIO(encoded)) as im:
            arr = np.asarray(im.convert("RGB")).copy()
        if swap_decoded:
            arr = arr[..., ::-1]
    if arr.shape != (224, 224, 3) or arr.dtype != np.uint8:
        raise ValueError(f"{label}: expected RGB uint8 224x224x3, got {arr.shape}/{arr.dtype}")
    return np.ascontiguousarray(arr)


def full_rgb(traj, source: str, swap_decoded: bool = False) -> tuple[np.ndarray, np.ndarray]:
    keys = VIEW_KEYS[source]
    n = int(traj.T) if hasattr(traj, "T") else len(traj)
    if n < 8:
        raise ValueError(f"At least 8 observations required; got {n}")
    front, wrist = [], []
    for i in range(n):
        obs = get_observation(traj, i)
        views = []
        for key in keys:
            if key not in obs or obs[key] is None:
                raise KeyError(f"Frame {i}: missing {key}; available keys={list(obs)}. No fallback to raw images.")
            views.append(as_rgb(obs[key], f"{key} frame {i}", swap_decoded))
        front.append(views[0])
        wrist.append(views[1])
    return np.stack(front), np.stack(wrist)


def rgb_to_batch(frames: np.ndarray, starts: list[int], device: torch.device) -> torch.Tensor:
    sub = np.stack([frames[s:s + 8] for s in starts], axis=0).copy()
    # [B,8,H,W,C] uint8 RGB -> [B,8,C,H,W] float in [0,1]
    return torch.from_numpy(sub).permute(0, 1, 4, 2, 3).contiguous().to(device).float().div_(255.0)


@torch.inference_mode()
def wm_latents(policy, front_batch: torch.Tensor, wrist_batch: torch.Tensor, prompts: list[str]):
    model = policy.model
    batch = {FRONT: front_batch, WRIST: wrist_batch, "task": prompts}
    prepared = policy._prepare_model_inputs(batch, training=True)
    # Qwen consumes the FIRST observation per view, same as E4 training.
    _, action_tokens = model._encode_qwen(prepared["images"], prepared["instructions"],
                                           need_action_tokens=True)
    videos = prepared["videos"]  # [B,2,8,3,224,224]
    b, v, total_frames, _, _, _ = videos.shape
    if v != 2 or total_frames != 8:
        raise RuntimeError(f"Wrong video shape: {videos.shape}")
    video_pixels = model.video_processor(
        videos=list(videos.reshape(b * v, *videos.shape[2:])),
        return_tensors="pt", device=model.video_encoder.device, do_rescale=False,
    )["pixel_values_videos"]
    tubelet = int(model.video_encoder.config.tubelet_size)
    num_positions = total_frames // tubelet
    if tubelet != 2 or num_positions != 4:
        raise RuntimeError(f"Atteso tubelet=2 e 4 stati, trovati {tubelet}, {num_positions}")

    # Teacher targets ARE allowed to see the full 8-frame clip: supervision only.
    teacher = model.video_encoder.get_vision_features(pixel_values_videos=video_pixels)
    teacher = model._merge_views(teacher, b, v)

    # Critical leakage fix: each context position sees only its own prefix.
    context = model._causal_video_embeddings(video_pixels, tubelet, num_positions - 1)
    context = model._merge_views(context, b, v)
    step_tokens = teacher.shape[1] // num_positions
    if step_tokens != 256 or teacher.shape[2] != 2048 or context.shape != (b, 3 * 256, 2048):
        raise RuntimeError(f"Incompatible geometry: teacher={teacher.shape} context={context.shape}")
    needed_action_tokens = 3 * policy.config.num_action_tokens_per_timestep
    if action_tokens.shape[1] < needed_action_tokens:
        action_tokens = torch.cat([action_tokens, action_tokens[:, -1:].repeat(
            1, needed_action_tokens - action_tokens.shape[1], 1)], dim=1)

    prediction = model.video_predictor(
        context.float(), action_tokens[:, :needed_action_tokens].float()
    )
    target = teacher[:, 256:, :]
    if prediction.shape != target.shape:
        raise RuntimeError(f"Prediction {prediction.shape} != target {target.shape}")

    # For two views, _merge_views concatenates front then gripper along feature axis.
    # We record only front to feed the single-view Meta decoder.
    front_dim = int(model.video_encoder.config.hidden_size)
    if front_dim != 1024:
        raise RuntimeError(f"Encoder hidden dim={front_dim}; decoder expects 1024")
    return (
        prediction[..., :front_dim].reshape(b, 3, 256, front_dim),
        context[..., :front_dim].reshape(b, 3, 256, front_dim),
        teacher[..., :front_dim].reshape(b, 4, 256, front_dim),
    )


def save_pt_atomic(payload: dict, destination: Path):
    tmp = destination.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, destination)


def main():
    args = parse_args()
    path = args.episode.resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".pkl":
        raise ValueError(f"Expected a PKL file: {path}")
    if not re.fullmatch(r"task_\d+", path.parent.name):
        raise ValueError("PKL must be under task_XX/ (required by the existing renderer's discovery pattern)")
    traj = load_episode(path)
    front, wrist = full_rgb(traj, args.image_source, args.swap_decoded_channels)
    n = len(front)
    starts = list(range(0, n - 7, args.window_stride))
    if starts[-1] != n - 8:
        starts.append(n - 8)
    if args.max_windows:
        starts = starts[:args.max_windows]
    out = args.output_root / path.parent.name / path.stem
    frames_dir, wrist_frames_dir = out / "front_rgb", out / "gripper_rgb"
    manifest = out / "manifest.json"
    ckpt_dir = choose_checkpoint(args.checkpoint_root.resolve())
    signature = {"checkpoint": str(ckpt_dir), "episode": str(path),
                 "episode_size_bytes": path.stat().st_size, "episode_mtime_ns": path.stat().st_mtime_ns,
                 "window_stride": args.window_stride, "starts": starts,
                 "num_frames": n, "prompt": args.prompt, "image_source": args.image_source,
                 "swap_decoded_channels": args.swap_decoded_channels}
    print(f"[INPUT] {path} | {n} observations | {len(starts)} windows | {args.image_source} | prompt={args.prompt!r}", flush=True)
    if out.exists() and not args.overwrite:
        if manifest.is_file():
            prior = json.loads(manifest.read_text())
            complete = all(prior.get(k) == v for k, v in signature.items()) and all(
                (out / f"window_{t:06d}.pt").is_file() for t in starts) and all(
                (d / f"{t:06d}.png").is_file() for d in (frames_dir, wrist_frames_dir) for t in range(n))
            if complete:
                print(f"[SKIP ALREADY COMPLETE] {out}", flush=True)
                return
        raise FileExistsError(f"Existing output incomplete or incompatible: {out}; use --overwrite or a fresh run name")
    if not torch.cuda.is_available():
        raise RuntimeError("Richiesta GPU CUDA")
    device = torch.device("cuda:0")
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
    from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAPolicy
    import inspect

    config = PreTrainedConfig.from_pretrained(str(ckpt_dir))
    if not isinstance(config, VLAJEPAConfig):
        raise TypeError("Il checkpoint non è VLA-JEPA")
    if not config.causal_world_model_context or not config.enable_world_model:
        raise RuntimeError("CHECKPOINT NON CAUSALE: interrompo per impedire leakage")
    if config.num_video_frames != 8 or config.num_world_model_views != 2:
        raise RuntimeError("Checkpoint incompatibile: richiesti 8 frame e 2 viste")
    if list(config.image_features.keys()) != [FRONT, WRIST]:
        raise RuntimeError(f"Ordine viste inatteso: {list(config.image_features.keys())}")
    config.device = "cuda:0"
    policy = VLAJEPAPolicy.from_pretrained(str(ckpt_dir), config=config, strict=False)
    policy.to(device).eval().requires_grad_(False)
    if not policy.model.config.causal_world_model_context:
        raise RuntimeError("Il flag causale si è perso durante il caricamento")
    if not hasattr(policy.model, "_causal_video_embeddings"):
        raise RuntimeError("La versione LeRobot caricata non implementa il fix dei prefissi causali")
    model_source = inspect.getfile(VLAJEPAPolicy)
    print(f"[E4] checkpoint={ckpt_dir}\n[E4] LeRobot implementation={model_source}", flush=True)
    print(f"[E4] causal_world_model_context=True; view order=[front, gripper]", flush=True)

    frames_dir.mkdir(parents=True, exist_ok=True)
    wrist_frames_dir.mkdir(parents=True, exist_ok=True)
    # Mark old manifest invalid until all windows have been exported again.
    manifest.unlink(missing_ok=True)
    for t, (f, w) in enumerate(zip(front, wrist)):
        Image.fromarray(f, mode="RGB").save(frames_dir / f"{t:06d}.png")
        Image.fromarray(w, mode="RGB").save(wrist_frames_dir / f"{t:06d}.png")
    for offset in tqdm(range(0, len(starts), args.batch_size), desc=f"E4 {path.stem}", dynamic_ncols=False):
        group = starts[offset:offset + args.batch_size]
        pred, context, teacher = wm_latents(policy, rgb_to_batch(front, group, device),
                                            rgb_to_batch(wrist, group, device), [args.prompt] * len(group))
        for j, start in enumerate(group):
            save_pt_atomic({
                "version": 1, "window_start": start,
                "prediction": pred[j].to(dtype=torch.float16, device="cpu").contiguous(),
                "context_causal": context[j].to(dtype=torch.float16, device="cpu").contiguous(),
                "teacher_full": teacher[j].to(dtype=torch.float16, device="cpu").contiguous(),
            }, out / f"window_{start:06d}.pt")
    signature.update({"version": 1, "camera_order": [FRONT, WRIST],
                      "encoder_source": str(policy.config.jepa_encoder_name),
                      "world_model_causal": True,
                      "extracted_latents": ["prediction", "context_causal", "teacher_full"],
                      "tubelet_size": 2, "temporal_positions": 4})
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(signature, indent=2, ensure_ascii=False))
    os.replace(tmp, manifest)
    print(f"[OK] {path} frames={n} windows={len(starts)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
