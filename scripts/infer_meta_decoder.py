#!/usr/bin/env python3
"""Qualitative oracle reconstruction with the frozen V-JEPA2 encoder + trained Meta decoder.

Reads one *held-out validation* episode from the train-time data_split.json.
For every 8-frame RGB clip, matches the target tubelets at positions [1,3,5,7].
The program selects enough overlapping 8-frame clips to reconstruct all frames
except source frame 0 when the episode length permits (>=9 frames).

Important: this is D(encoder(real_video)), NOT inference on a world-model prediction.
Uses EXACT preprocessing / Meta head constructors from train_meta_decoder.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoModel, AutoVideoProcessor

# Both are imported from the *training script* to avoid diverging preprocessing.
from train_meta_decoder import features_and_targets, make_meta_head

FRAME_EXTENSIONS = {".png", ".jpg", ".jpeg"}
FRAME_OFFSETS = (1, 3, 5, 7)  # second frame of each V-JEPA2 temporal tubelet


def arguments():
    parser = argparse.ArgumentParser(description="Reconstruct one real UR5e RGB video using best.pt")
    parser.add_argument(
        "--run-dir", type=Path, required=True,
        help="Training run directory containing best.pt and data_split.json",
    )
    parser.add_argument(
        "--encoder", type=Path, required=True,
        help="Frozen Hugging Face V-JEPA2 encoder directory",
    )
    parser.add_argument(
        "--output-root", type=Path, required=True,
        help="Workspace/outputs (a separate folder is created for the episode)",
    )
    parser.add_argument(
        "--episode-index", type=int, default=0,
        help="0-based index in the sorted list of validation episodes (default: 0)",
    )
    parser.add_argument(
        "--episode", type=Path, default=None,
        help="Optional explicit episode directory, if you want a different trajectory",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="MP4 playback speed (not necessarily capture FPS)")
    parser.add_argument("--sheet-frames", type=int, default=8, help="Max contact-sheet comparison frames")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episode_index < 0 or args.fps <= 0 or args.sheet_frames < 1:
        parser.error("episode-index must be >=0; fps and sheet-frames must be positive")
    return args


def episode_from_validation(split_path: Path, index: int) -> Path:
    if not split_path.is_file():
        raise FileNotFoundError(f"Split di training non trovato: {split_path}")
    data = json.loads(split_path.read_text(encoding="utf-8"))
    episodes = sorted(Path(name) for name in data["val"])
    if not episodes:
        raise RuntimeError(f"Lo split {split_path} non contiene episodi di validation")
    if index >= len(episodes):
        raise IndexError(f"--episode-index={index} fuori intervallo [0, {len(episodes)-1}]")
    return episodes[index]


def choose_windows(nframes: int) -> list[int]:
    """Greedy cover of all possible target frame IDs using 8 consecutive frames.

    Frame 0 cannot be a target (targets 1,3,5,7 relative to clip start).
    For N>=9, all 1..N-1 can be covered by 8-frame windows; for N=8,
    only frame IDs 1,3,5,7 are possible.
    """
    if nframes < 8:
        raise ValueError(f"Servono almeno 8 frame, disponibili {nframes}")
    candidate_windows = list(range(nframes - 7))
    uncovered = set(range(1, nframes))
    selection = []
    while uncovered and candidate_windows:
        ranked = [
            (len(uncovered.intersection(start + offset for offset in FRAME_OFFSETS)), -start, start)
            for start in candidate_windows
        ]
        score, _, best_start = max(ranked)
        if score == 0:
            break  # For a single 8-frame clip, even-offset target IDs are unreachable.
        selection.append(best_start)
        uncovered.difference_update(best_start + offset for offset in FRAME_OFFSETS)
        candidate_windows.remove(best_start)
    return sorted(selection)


def load_video_window(paths: list[Path], start: int) -> torch.Tensor:
    # Precisely the initial per-frame transform used by the training RGBClips dataset.
    images = []
    for path in paths[start:start + 8]:
        with Image.open(path) as frame:
            rgb = frame.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            images.append(np.asarray(rgb, dtype=np.uint8).copy())
    return torch.from_numpy(np.stack(images, axis=0)).unsqueeze(0)  # [1,8,224,224,3]


def targets_to_rgb_uint8(target: torch.Tensor) -> np.ndarray:
    # `target` is [-1,1] and is identical to the training reconstruction target.
    return (
        ((target.detach().float().cpu() + 1.0) / 2.0)
        .clamp(0, 1)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 1, 3, 4, 2)
        .numpy()
    )  # [B,4,256,256,3]


def make_panel(frame_index: int, source: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    h, w, _ = source.shape
    if predicted.shape != source.shape or source.dtype != np.uint8 or predicted.dtype != np.uint8:
        raise RuntimeError(f"Shape/dtype RGB inattesi: GT={source.shape}/{source.dtype}, pred={predicted.shape}/{predicted.dtype}")
    bar = np.full((44, 2 * w, 3), 24, dtype=np.uint8)
    cv2.putText(bar, f"GROUND TRUTH | frame {frame_index}", (9, 29),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, "META DECODER", (w + 10, 29),
                cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 1, cv2.LINE_AA)
    # RGB image throughout; cv2 encoding converts it to BGR only at the write boundary.
    return np.concatenate([bar, np.concatenate([source, predicted], axis=1)], axis=0)


def save_mp4(path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        raise RuntimeError("Impossibile generare un video senza frame")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Codec mp4v non disponibile: errore nell'apertura di {path}")
    try:
        for img in frames:
            if img.shape != frames[0].shape or img.dtype != np.uint8:
                raise ValueError("Frame video con risoluzione o dtype incoerente")
            writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Video non creato: {path}")


def contact_sheet(panels: list[np.ndarray], max_frames: int, output: Path):
    # Evenly-spaced subset with 2 columns, suitable for a single PNG overview.
    selection = np.linspace(0, len(panels)-1, num=min(max_frames, len(panels)), dtype=int)
    selection = sorted(set(selection.tolist()))
    selected = [panels[i] for i in selection]
    height, width = selected[0].shape[:2]
    ncols = 2 if len(selected) > 1 else 1
    nrows = math.ceil(len(selected) / ncols)
    image = np.full((height * nrows, width * ncols, 3), 240, dtype=np.uint8)
    for j, panel in enumerate(selected):
        row, col = divmod(j, ncols)
        image[row*height:(row+1)*height, col*width:(col+1)*width] = panel
    Image.fromarray(image, mode="RGB").save(output)


def main():
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("Serve una GPU: lanciare il job SLURM su gpuq")
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    checkpoint_path = args.run_dir / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "decoder" not in ckpt or "head_cfg" not in ckpt:
        raise KeyError("best.pt non contiene 'decoder' e/o 'head_cfg'")
    if ckpt.get("frame_indices") != list(FRAME_OFFSETS) or ckpt.get("tubelet_size") != 2:
        raise RuntimeError("Checkpoint non compatibile con i tubelet/frame target del training")

    episode = args.episode.resolve() if args.episode is not None else episode_from_validation(
        args.run_dir / "data_split.json", args.episode_index
    )
    if not episode.is_dir():
        raise FileNotFoundError(f"Cartella episodio non trovata: {episode}")
    frame_paths = sorted(path for path in episode.iterdir() if path.suffix.lower() in FRAME_EXTENSIONS)
    if len(frame_paths) < 8:
        raise RuntimeError(f"L'episodio {episode} contiene meno di 8 immagini")
    starts = choose_windows(len(frame_paths))
    result_dir = args.output_root / f"{episode.parent.name}_{episode.name}"
    frames_dir = result_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    print(f"Encoder HF: {args.encoder}", flush=True)
    print(f"Meta best.pt: {checkpoint_path}, epoch={ckpt.get('epoch')}, best_val={ckpt.get('best_val')}", flush=True)
    print(f"Selected episode: {episode}", flush=True)
    print(f"Episode frames={len(frame_paths)} | input clips={len(starts)} | window starts={starts}", flush=True)
    print(f"Outputs: {result_dir}", flush=True)

    # No training, no optimizer, no WM: decoder reconstruction from *real* latents only.
    encoder = AutoModel.from_pretrained(str(args.encoder), local_files_only=True).to(device).eval()
    encoder.requires_grad_(False)
    processor = AutoVideoProcessor.from_pretrained(str(args.encoder), local_files_only=True)
    config = encoder.config
    if (config.hidden_size, config.tubelet_size, config.patch_size) != (1024, 2, 16):
        raise RuntimeError("Encoder HF diverso da V-JEPA2 ViT-L/16 tubelet 2")
    saved_encoder = ckpt.get("encoder")
    if saved_encoder and Path(saved_encoder).resolve() != args.encoder.resolve():
        raise RuntimeError(f"Encoder checkpoint {saved_encoder!r} diverso da {str(args.encoder)!r}")

    head, head_cfg = make_meta_head(device)
    if head_cfg != ckpt["head_cfg"]:
        raise RuntimeError("Head config attuale diversa da quella del checkpoint: non procedo")
    head.unwrapped.load_state_dict(ckpt["decoder"], strict=True)
    head.unwrapped.eval()
    head.combined_loss.eval()

    # One result per absolute frame index. Some frames appear in multiple windows:
    # keep the first prediction in the selected (chronological) set of windows.
    reconstructed: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    with torch.inference_mode():
        for start in tqdm(starts, desc="Reconstruction", file=sys.stdout, dynamic_ncols=False):
            raw = load_video_window(frame_paths, start)
            features, targets = features_and_targets(raw, processor, encoder, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                rgb_hat = head.decode(features)
            expected_shape = (1, 4, 1, 256, 256, 3)
            if tuple(rgb_hat.shape) != expected_shape:
                raise RuntimeError(f"Meta head.decode returned {tuple(rgb_hat.shape)}; expected {expected_shape}")
            if rgb_hat.dtype != torch.uint8:
                raise RuntimeError(f"Meta decoder dtype {rgb_hat.dtype}; expected uint8")
            ref = targets_to_rgb_uint8(targets)[0]  # [4,256,256,3]
            pred = rgb_hat[0, :, 0].cpu().numpy()  # [4,256,256,3]
            for t, offset in enumerate(FRAME_OFFSETS):
                frame_index = start + offset
                if frame_index not in reconstructed:
                    reconstructed[frame_index] = (ref[t], pred[t], start)

    records = []
    comparisons, groundtruth, predictions = [], [], []
    for frame_idx, (ref, pred, start) in sorted(reconstructed.items()):
        panel = make_panel(frame_idx, ref, pred)
        Image.fromarray(panel, mode="RGB").save(frames_dir / f"frame_{frame_idx:06d}.png")
        comparisons.append(panel)
        groundtruth.append(ref)
        predictions.append(pred)
        mse = float(np.mean((ref.astype(np.float32) / 255.0 - pred.astype(np.float32) / 255.0) ** 2))
        psnr = float("inf") if mse == 0.0 else float(-10 * math.log10(mse))
        records.append(dict(frame_index=frame_idx, window_start=start, mse_rgb01=mse, psnr_db=psnr))
    missing = sorted(set(range(1, len(frame_paths))) - reconstructed.keys())
    save_mp4(result_dir / "comparison.mp4", comparisons, args.fps)
    save_mp4(result_dir / "ground_truth.mp4", groundtruth, args.fps)
    save_mp4(result_dir / "reconstruction.mp4", predictions, args.fps)
    contact_sheet(comparisons, args.sheet_frames, result_dir / "contact_sheet.png")
    with (result_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["frame_index", "window_start", "mse_rgb01", "psnr_db"])
        writer.writeheader()
        writer.writerows(records)
    info = {
        "episode": str(episode),
        "checkpoint": str(checkpoint_path),
        "best_checkpoint_epoch_zero_based": ckpt.get("epoch"),
        "validation_loss_at_checkpoint": ckpt.get("best_val"),
        "encoder": str(args.encoder),
        "processed_resolution": [256, 256],
        "n_episode_frames": len(frame_paths),
        "n_decoded_frames": len(reconstructed),
        "frame_indices_reconstructed": sorted(reconstructed),
        "frame_indices_not_decoded": [0] + missing,
        "source_windows": starts,
        "fps_playback": args.fps,
        "note": "Oracle decoder test: D(E(real RGB)). World Model is not used. Ground truth is the processed V-JEPA2 RGB target (256x256).",
        "mean_mse_rgb01": float(np.mean([row["mse_rgb01"] for row in records])),
    }
    (result_dir / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"DONE: {result_dir}", flush=True)
    print(f"Frames ricostruiti: {len(reconstructed)}/{len(frame_paths)} (frame 0 escluso), mancanti dopo frame 0: {missing}", flush=True)
    print(f"Mean RGB [0,1] MSE: {info['mean_mse_rgb01']:.6f}", flush=True)
    print("Video: comparison.mp4, ground_truth.mp4, reconstruction.mp4", flush=True)
    print("Altri: contact_sheet.png, frames/, metrics.csv, summary.json", flush=True)


if __name__ == "__main__":
    main()
