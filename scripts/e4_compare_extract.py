#!/usr/bin/env python3
"""E4 VLA-JEPA causal WM extraction for Stage3 decoder comparison.

Run inside vla_jepa_ddp (LeRobot with causal_world_model_context fix).
Copies *no* future states into predictor inputs; follows the original E4 training
forward (_prepare_model_inputs, _encode_qwen, _causal_video_embeddings,
_merge_views, video_predictor), except that it exports the tensors.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tqdm.auto import tqdm

FRONT = "observation.images.exterior_1_left"
WRIST = "observation.images.exterior_2_left"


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
    p.add_argument("--checkpoint-root", required=True, type=Path,
                   help="E4/ (automaticamente A/B) oppure E4/checkpoint_A")
    p.add_argument("--dataset-root", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--tasks", default="all", help="Esempio: 1,6,9 oppure all")
    p.add_argument("--episode", type=Path, default=None, help="Singolo PKL (facoltativo)")
    p.add_argument("--episodes-per-task", type=int, default=3,
                   help="Numero massimo di PKL per ciascun task, in ordine di nome (default: 3)")
    p.add_argument("--max-episodes", type=int, default=0, help="Limite globale aggiuntivo; 0 = nessun limite")
    p.add_argument("--max-windows", type=int, default=0, help="0 = nessun limite PER episodio")
    p.add_argument("--window-stride", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if (args.window_stride < 1 or args.batch_size < 1 or args.max_episodes < 0
            or args.max_windows < 0 or args.episodes_per_task < 1):
        p.error("stride, batch-size, episodes-per-task positivi; max-episodes e max-windows non negativi")
    return args


def load_episode(path: Path) -> dict:
    # Required by the archived Python pickle module paths used in E4 training.
    importlib.import_module("savers")
    importlib.import_module("multi_task_il.datasets.savers")
    with path.open("rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, dict) or "traj" not in data or "language_instruction" not in data:
        raise ValueError(f"PKL non conforme al formato E4: {path}")
    return data


def find_episodes(args: argparse.Namespace) -> list[Path]:
    """Seleziona al massimo 3 PKL PER TASK, non 3 complessivi.

    La scelta e' riproducibile: nomi dei PKL ordinati alfabeticamente.
    """
    if args.episode is not None:
        if not args.episode.is_file():
            raise FileNotFoundError(args.episode)
        return [args.episode.resolve()]

    root = args.dataset_root.resolve()
    if args.tasks.lower() == "all":
        task_dirs = sorted(p for p in root.glob("task_*") if p.is_dir())
    else:
        ids = sorted(set(int(x.strip()) for x in args.tasks.split(",") if x.strip()))
        task_dirs = [root / f"task_{n:02d}" for n in ids]

    paths: list[Path] = []
    for task_dir in task_dirs:
        task_paths = sorted(task_dir.glob("*.pkl"))[:args.episodes_per_task]
        print(f"[SELECT] {task_dir.name}: {len(task_paths)} traiettorie -> "
              + ", ".join(p.name for p in task_paths), flush=True)
        paths.extend(task_paths)

    if args.max_episodes:
        paths = paths[:args.max_episodes]
    if not paths:
        raise RuntimeError(f"Nessun PKL selezionato in {root} (tasks={args.tasks})")
    return paths


def full_rgb(traj) -> tuple[np.ndarray, np.ndarray]:
    # Exactly as E4's OfflineWindowDataset: stored RGB uint8, NO BGR conversion.
    front, wrist = [], []
    for i in range(len(traj)):
        obs = traj.get(i, decompress=False)["obs"]
        views = (np.asarray(obs["camera_front_image"]),
                 np.asarray(obs["camera_gripper_image"]))
        for name, arr in zip(("front", "wrist"), views):
            if arr.shape != (224, 224, 3) or arr.dtype != np.uint8:
                raise ValueError(f"{name} frame {i}: atteso RGB uint8 224x224, trovato {arr.shape}/{arr.dtype}")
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
    if not torch.cuda.is_available():
        raise RuntimeError("Richiesta GPU CUDA")
    device = torch.device("cuda:0")
    ckpt_dir = choose_checkpoint(args.checkpoint_root.resolve())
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

    episode_paths = find_episodes(args)
    errors = []
    for idx, path in enumerate(episode_paths, 1):
        try:
            data = load_episode(path)
            front, wrist = full_rgb(data["traj"])
            n = len(front)
            if n < 8:
                print(f"[SKIP] {path}, {n} frame (< 8)", flush=True)
                continue
            starts = list(range(0, n - 7, args.window_stride))
            # Also cover the end of trajectory, including even-frame lengths.
            if starts[-1] != n - 8:
                starts.append(n - 8)
            starts = sorted(set(starts))
            if args.max_windows:
                starts = starts[:args.max_windows]
            # Preserve path under task_xx/episode_stem without assuming traj000 spelling.
            out = args.output_root / path.parent.name / path.stem
            out.mkdir(parents=True, exist_ok=True)
            frames_dir = out / "front_rgb"
            frames_dir.mkdir(exist_ok=True)
            manifest = out / "manifest.json"
            signature = {"checkpoint": str(ckpt_dir), "episode": str(path.resolve()),
                         "window_stride": args.window_stride, "starts": starts,
                         "num_frames": n, "prompt": data["language_instruction"]}
            if manifest.is_file() and not args.overwrite:
                prior = json.loads(manifest.read_text())
                if all(prior.get(k) == v for k, v in signature.items()):
                    if all((out / f"window_{s:06d}.pt").is_file() for s in starts):
                        print(f"[SKIP ALREADY COMPLETE] {path}", flush=True)
                        continue
                    print(f"[RESUME PARTIAL] {path}: computing missing windows", flush=True)
                else:
                    raise FileExistsError(
                        f"This output belongs to another config/dataset: {out}. "
                        "Set a new RUN_NAME or use --overwrite."
                    )
            for t, img in enumerate(front):
                name = frames_dir / f"{t:06d}.png"
                if args.overwrite or not name.is_file():
                    Image.fromarray(img, mode="RGB").save(name)
            prompt = data["language_instruction"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Istruzione task assente: {path}")
            for offset in tqdm(range(0, len(starts), args.batch_size),
                               desc=f"E4 {idx}/{len(episode_paths)} {path.stem}", dynamic_ncols=False):
                group = starts[offset:offset + args.batch_size]
                if all((out / f"window_{s:06d}.pt").exists() for s in group) and not args.overwrite:
                    continue
                front_batch = rgb_to_batch(front, group, device)
                wrist_batch = rgb_to_batch(wrist, group, device)
                pred, context, teacher = wm_latents(policy, front_batch, wrist_batch, [prompt] * len(group))
                for j, start in enumerate(group):
                    file = out / f"window_{start:06d}.pt"
                    if file.exists() and not args.overwrite:
                        continue
                    save_pt_atomic({
                        "version": 1, "window_start": start,
                        "prediction": pred[j].to(dtype=torch.float16, device="cpu").contiguous(),
                        "context_causal": context[j].to(dtype=torch.float16, device="cpu").contiguous(),
                        "teacher_full": teacher[j].to(dtype=torch.float16, device="cpu").contiguous(),
                    }, file)
            signature.update({"version": 1, "camera_order": [FRONT, WRIST],
                              "encoder_source": str(policy.config.jepa_encoder_name),
                              "world_model_causal": True,
                              "extracted_latents": ["prediction", "context_causal", "teacher_full"],
                              "tubelet_size": 2, "temporal_positions": 4})
            manifest.write_text(json.dumps(signature, indent=2, ensure_ascii=False))
            print(f"[OK] {path} frames={n} windows={len(starts)} -> {out}", flush=True)
        except Exception as exc:
            print(f"[ERROR] {path}: {type(exc).__name__}: {exc}", flush=True)
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
            raise
    print(f"[E4] Terminated. Failures={len(errors)}", flush=True)


if __name__ == "__main__":
    main()
