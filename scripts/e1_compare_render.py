#!/usr/bin/env python3
"""E1 exploration qualitative comparison: GT front, V-JEPA2 oracle, E1 WM.

Consumes latent caches produced by e1_compare_extract.py.
Uses the E1 scratch decoder frozen V-JEPA2 preprocessing:
RGB float32 [0,1], 8 frames, do_rescale=False. Outputs one lossless PNG
for EACH window and horizon, and optionally MP4s. No embedding MAE gate.

E1 predicts states S1, S2, S3, not S0. Consequently the first panel's
present-state WM tile is honestly marked 'N/A', not filled with S1 or a
V-JEPA encoder reconstruction mislabelled as WM.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoVideoProcessor
from app.plan_common.models.wm_heads import WorldModelViTImageHead


CSV_COLUMNS = (
    "episode", "window_start", "horizon", "present_frame_1", "present_frame_2",
    "future_frame_1", "future_frame_2", "e1_pred_l1_vs_e1_teacher",
    "oracle_future_mse", "wm_future_mse", "wm_present_mse",
    "e1_teacher_vs_decoder_encoder_mae",
)


def cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latents-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--decoder-checkpoint", type=Path, required=True)
    p.add_argument("--encoder", type=str, required=True)
    p.add_argument("--episodes", default="", help="E00001,E00220,E00440; empty=sorted first N")
    p.add_argument("--max-episodes", type=int, default=3, help="Default 3; 0=all")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--no-videos", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--save-wm-only", action="store_true", help="Also save E1 WM decoded future frames as separate unfiltered PNG")
    a = p.parse_args()
    if a.max_episodes < 0 or a.fps <= 0:
        p.error("max-episodes >= 0 and fps > 0")
    return a


def load_models(checkpoint_path: Path, encoder_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # Use exactly the architecture serialized by the E1 scratch training run.
    head = WorldModelViTImageHead(
        head_config=ckpt["head_cfg"],
        inverse_transform=lambda x: (x.float() + 1.0) / 2.0,
        device=device,
    )
    head.unwrapped.load_state_dict(ckpt["decoder"], strict=True)
    head.unwrapped.eval()
    head.combined_loss.eval()
    encoder = AutoModel.from_pretrained(encoder_path, local_files_only=True).to(device).eval()
    encoder.requires_grad_(False)
    processor = AutoVideoProcessor.from_pretrained(encoder_path, local_files_only=True)
    print(f"[DECODER] {checkpoint_path} (next_epoch={ckpt.get('next_epoch', 'n/a')}, global_step={ckpt.get('global_step', 'n/a')})", flush=True)
    print(f"[V-JEPA] {encoder_path}; input float [0,1], do_rescale=False", flush=True)
    return head, encoder, processor


def load_front_clip(episode: Path, start: int) -> np.ndarray:
    rgb = []
    for j in range(start, start + 8):
        with Image.open(episode / "front_rgb" / f"{j:06d}.png") as image:
            rgb.append(np.asarray(image.convert("RGB"), dtype=np.uint8).copy())
    return np.stack(rgb)  # [8,224,224,3] RGB uint8


@torch.inference_mode()
def encode_oracle(front8: np.ndarray, encoder, processor, device: torch.device) -> torch.Tensor:
    # Matches the Stage 3 training features_and_targets call exactly.
    frames = torch.from_numpy(front8.copy()).permute(0, 3, 1, 2).contiguous()
    videos = frames.to(device).float().div_(255.0)  # [8,3,224,224] float32 [0,1]
    px = processor(
        videos=list(videos.unsqueeze(0)), return_tensors="pt",
        device=encoder.device, do_rescale=False,
    )["pixel_values_videos"]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        latent = encoder.get_vision_features(pixel_values_videos=px)
    return latent.reshape(4, 256, 1024).float()  # [4,256,1024]


@torch.inference_mode()
def decode_four(head, latents4: torch.Tensor) -> list[np.ndarray]:
    # API confirmed by previous working e4_render_decoder_qualitative.py.
    x = latents4.reshape(1, 4, 16, 16, 1024).unsqueeze(2)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = head.decode(x)
    # Meta: uint8 [1,4,1,256,256,3]
    return [np.asarray(out[0, j, 0].cpu(), dtype=np.uint8).copy() for j in range(4)]


@torch.inference_mode()
def decode_wm_states(head, pred: torch.Tensor, context: torch.Tensor):
    """Decode each future state without feeding later predictions into earlier ones.

    For target Sj, only [causal S0, predicted S1..Sj, repeat Sj] is fed to the
    decoder. In particular pred S2/S3 are never provided when decoding S1.
    Returns dict {1: RGB, 2: RGB, 3: RGB}. S0 has no prediction by E4.
    """
    recon = {}
    for j in (1, 2, 3):
        last = pred[j - 1:j]
        temporal = torch.cat([context[:1], pred[:j], last.repeat(3 - j, 1, 1)], dim=0)
        recon[j] = decode_four(head, temporal)[j]
    return recon


def gt_rgb(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(rgb, mode="RGB").resize((256, 256), Image.Resampling.BILINEAR))


def tile(img: np.ndarray | None, label: str, empty_label: str | None = None) -> np.ndarray:
    canvas = np.full((295, 256, 3), 28, dtype=np.uint8)
    cv2.putText(canvas, label[:35], (7, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (245, 245, 245), 1, cv2.LINE_AA)
    if img is not None:
        canvas[39:295] = img
    else:
        cv2.putText(canvas, empty_label or "N/A", (14, 164),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def make_panel(front8: np.ndarray, start: int, h: int, oracle: list[np.ndarray], wm: dict[int, np.ndarray]):
    now = h - 1
    future = h
    row_now = np.concatenate([
        tile(gt_rgb(front8[2 * now]), f"GT present f{start + 2 * now}"),
        tile(gt_rgb(front8[2 * now + 1]), f"GT present f{start + 2 * now + 1}"),
        tile(oracle[now], f"D(V-JEPA2) present S{now}"),
        tile(wm.get(now), f"D(E1 WM) present S{now}",
             "N/A: S0 not predicted"),
    ], axis=1)
    row_future = np.concatenate([
        tile(gt_rgb(front8[2 * future]), f"GT future f{start + 2 * future}"),
        tile(gt_rgb(front8[2 * future + 1]), f"GT future f{start + 2 * future + 1}"),
        tile(oracle[future], f"D(V-JEPA2) future S{future}"),
        tile(wm[future], f"D(E1 WM) future S{future}"),
    ], axis=1)
    return np.concatenate([row_now, row_future], axis=0)


def rgb_mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean() / 255.0**2)


class Mp4:
    def __init__(self, output: Path, fps: float):
        self.output = output
        self.fps = fps
        self.writer = None

    def append(self, rgb: np.ndarray) -> None:
        if self.writer is None:
            h, w = rgb.shape[:2]
            self.writer = cv2.VideoWriter(str(self.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, (w, h))
            if not self.writer.isOpened():
                raise RuntimeError(f"Cannot create MP4: {self.output}")
        self.writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


def csv_write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def render_episode(episode: Path, root: Path, head, encoder, processor, device, args):
    manifest = json.loads((episode / "manifest.json").read_text())
    starts = manifest["starts"]
    if not manifest.get("complete", False):
        raise RuntimeError(f"Extraction for {episode.name} is incomplete. Resume phase 1 first.")
    output = root / episode.name
    done = output / "summary.json"
    checkpoint_stat = args.decoder_checkpoint.stat()
    checkpoint_signature = {
        "path": str(args.decoder_checkpoint.resolve()),
        "size": checkpoint_stat.st_size,
        "mtime_ns": checkpoint_stat.st_mtime_ns,
    }
    if done.exists() and not args.overwrite:
        record = json.loads(done.read_text())
        expected_count = len(starts)
        if (record.get("num_windows") == expected_count
            and record.get("decoder_signature") == checkpoint_signature
            and record.get("encoder") == str(args.encoder)
            and record.get("world_model_checkpoint") == manifest["checkpoint"]
            and all(len(list((output / f"panels_h{h}").glob("*.png"))) >= expected_count
                    for h in (1, 2, 3))
            and (not args.save_wm_only or all(len(list((output / f"wm_future_h{h}").glob("*.png"))) >= expected_count for h in (1, 2, 3)))
            and (args.no_videos or all((output / f"comparison_h{h}.mp4").is_file()
                                        for h in (1, 2, 3)))):
            print(f"[SKIP COMPLETED] {episode.name}", flush=True)
            return None
    output.mkdir(parents=True, exist_ok=True)
    for h in (1, 2, 3):
        (output / f"panels_h{h}").mkdir(exist_ok=True)
        if args.save_wm_only:
            (output / f"wm_future_h{h}").mkdir(exist_ok=True)
    video = {h: Mp4(output / f"comparison_h{h}.mp4", args.fps) for h in (1, 2, 3)} if not args.no_videos else {}
    rows = []
    try:
        for start in tqdm(starts, desc=f"Render {episode.name}", dynamic_ncols=False):
            payload = torch.load(episode / f"window_{start:06d}.pt", map_location="cpu", weights_only=True)
            predicted = payload["prediction"].float().to(device)       # [3,256,1024]
            context = payload["context_causal"].float().to(device)    # [3,256,1024]
            teacher_e1 = payload["teacher_full"].float().to(device)   # [4,256,1024]
            rgb = load_front_clip(episode, start)
            encoded = encode_oracle(rgb, encoder, processor, device)
            oracle_rgb = decode_four(head, encoded)
            wm_rgb = decode_wm_states(head, predicted, context)
            enc_mae = float((teacher_e1 - encoded).abs().mean().item())  # diagnostic ONLY
            for h in (1, 2, 3):
                now, future = h - 1, h
                panel = make_panel(rgb, start, h, oracle_rgb, wm_rgb)
                name = f"w{start:06d}_present{start + 2 * now + 1:06d}_future{start + 2 * future + 1:06d}.png"
                Image.fromarray(panel, mode="RGB").save(output / f"panels_h{h}" / name)
                if args.save_wm_only:
                    Image.fromarray(wm_rgb[future], mode="RGB").save(
                        output / f"wm_future_h{h}" / name)
                if video:
                    video[h].append(panel)
                rows.append({
                    "episode": episode.name,
                    "window_start": start, "horizon": h,
                    "present_frame_1": start + 2 * now, "present_frame_2": start + 2 * now + 1,
                    "future_frame_1": start + 2 * future, "future_frame_2": start + 2 * future + 1,
                    "e1_pred_l1_vs_e1_teacher": float((predicted[future - 1] - teacher_e1[future]).abs().mean().item()),
                    "oracle_future_mse": rgb_mse(oracle_rgb[future], gt_rgb(rgb[2 * future + 1])),
                    "wm_future_mse": rgb_mse(wm_rgb[future], gt_rgb(rgb[2 * future + 1])),
                    "wm_present_mse": (rgb_mse(wm_rgb[now], gt_rgb(rgb[2 * now + 1]))
                                       if now > 0 else ""),
                    "e1_teacher_vs_decoder_encoder_mae": enc_mae,
                })
    finally:
        for writer in video.values():
            writer.close()
    csv_write(output / "metrics.csv", rows)
    (output / "summary.json").write_text(json.dumps({
        "episode": manifest["episode"], "num_windows": len(starts),
        "world_model_causal": manifest.get("world_model_causal"),
        "decoder_checkpoint": str(args.decoder_checkpoint),
        "decoder_signature": checkpoint_signature,
        "encoder": str(args.encoder), "world_model_checkpoint": manifest["checkpoint"],
        "num_png_panels": len(rows), "horizons": [1, 2, 3], "rows": 2,
        "note": "D(V-JEPA2) uses full 8-frame teacher encoder. WM context follows the E1 checkpoint causal flag. "
                "No WM prediction exists for S0 (marked N/A). Later states are teacher-forced, "
                "not a fully autoregressive WM rollout. No latent-distance threshold or visual filter.",
    }, indent=2, ensure_ascii=False))
    print(f"[OK] {episode.name}: {len(starts)} windows; {len(rows)} PNGs", flush=True)
    return rows


def main() -> None:
    args = cli()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    import re
    pattern = re.compile(r"E\d{5,}$")
    device = torch.device("cuda:0")
    head, encoder, processor = load_models(args.decoder_checkpoint, args.encoder, device)
    candidates = sorted(
        (p.parent for p in args.latents_root.glob("E*/manifest.json")
         if pattern.fullmatch(p.parent.name)),
        key=lambda p: int(p.name[1:]),
    )
    if args.episodes.strip():
        chosen = []
        for item in args.episodes.split(","):
            item = item.strip()
            if not item:
                continue
            if item.isdecimal():
                item = f"E{int(item):05d}"
            if not pattern.fullmatch(item):
                raise ValueError(f"Invalid E1 episode ID: {item}")
            ep = args.latents_root / item
            if not (ep / "manifest.json").is_file():
                raise FileNotFoundError(ep / "manifest.json")
            if ep not in chosen:
                chosen.append(ep)
        episodes = chosen
    else:
        episodes = candidates[:args.max_episodes] if args.max_episodes else candidates
    if not episodes:
        raise RuntimeError(f"No E1 latent episodes in {args.latents_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    print(f"[RENDER] E1 episodes: {[p.name for p in episodes]}; PNG always; MP4={not args.no_videos}", flush=True)
    all_rows = []
    for episode in episodes:
        res = render_episode(episode, args.output_root, head, encoder, processor, device, args)
        if res is not None:
            all_rows.extend(res)
        else:
            csv_path = args.output_root / episode.name / "metrics.csv"
            if csv_path.is_file():
                with csv_path.open(newline="", encoding="utf-8") as stream:
                    all_rows.extend(csv.DictReader(stream))
    csv_write(args.output_root / "all_metrics.csv", all_rows)
    (args.output_root / "all_summary.json").write_text(json.dumps({
        "episodes": len(episodes), "comparisons": len(all_rows),
        "decoder_checkpoint": str(args.decoder_checkpoint), "encoder": str(args.encoder),
        "latent_root": str(args.latents_root),
    }, indent=2, ensure_ascii=False))
    print(f"[DONE] {len(episodes)} E1 episodes, {len(all_rows)} PNG panels", flush=True)


if __name__ == "__main__":
    main()
