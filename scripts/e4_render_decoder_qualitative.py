#!/usr/bin/env python3
"""Qualitative E4 World Model reconstruction from ALREADY EXTRACTED latents.

This renderer NEVER blocks on an embedding-distance threshold. It uses the
original decoder-training V-JEPA2 preprocessing for oracle reference images,
and decodes the E4 WM latents directly, even if visual results are poor.

No VLA-JEPA model inference or latent extraction is performed by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoVideoProcessor

from train_meta_decoder import features_and_targets, make_meta_head


FIELDS = (
    "task", "episode", "prompt", "window_start", "horizon", "present_frame", "future_frame",
    "latent_l1_pred_future", "latent_l1_persistence_future", "latent_gain_l1",
    "rgb_mse_wm_future", "rgb_mse_wm_present", "rgb_mse_oracle_future",
    "rgb_mse_persistence_future", "wm_future_advantage", "teacher_hf_lerobot_mae",
    "teacher_hf_lerobot_cosine",
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latents-root", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--decoder-checkpoint", required=True, type=Path, help="Stage2/best.pt")
    p.add_argument("--encoder", required=True, type=Path, help="HF ViT-L directory used in decoder training")
    p.add_argument("--fps", type=float, default=10)
    p.add_argument("--postfilter", choices=("none", "median", "bilateral"), default="bilateral")
    p.add_argument("--sheet-frames", type=int, default=10)
    p.add_argument("--save-wm-pngs", action="store_true", help="Also save raw and filtered WM images")
    p.add_argument("--save-panel-pngs", dest="save_panel_pngs", action="store_true",
                   help="Save every 8-tile comparison as lossless PNG (enabled by default)")
    p.add_argument("--no-panel-pngs", dest="save_panel_pngs", action="store_false",
                   help="Disable per-transition PNGs (not recommended)")
    p.set_defaults(save_panel_pngs=True)
    p.add_argument("--encoder-preprocess", choices=("decoder", "e4"), default="decoder",
                   help="Oracle image preprocessing; decoder matches Meta decoder training (default). No MAE gate.")
    p.add_argument("--force-render", action="store_true", help="Recreate complete output episodes")
    args = p.parse_args()
    if args.fps <= 0 or args.sheet_frames < 1:
        p.error("fps and sheet-frames must be positive")
    return args


@torch.no_grad()
def e4_style_features_and_targets(raw, processor, encoder, device):
    """Match the E4 LeRobot video-processor path, reusing the SAME encoder weights.

    raw is [1,8,H,W,C] uint8; E4 uses float32 [0,1], channel-first,
    do_rescale=False, and fast video preprocessing on GPU.
    """
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (8, 224, 224, 3):
        raise RuntimeError(f"Unexpected input RGB shape {raw.shape}")
    x = raw.permute(0,1,4,2,3).contiguous().to(device).float().div_(255.0)
    px = processor(videos=list(x), return_tensors="pt", device=device,
                   do_rescale=False)["pixel_values_videos"]
    if tuple(px.shape) != (len(raw), 8, 3, 256, 256):
        raise RuntimeError(f"Unexpected E4 video pixels {px.shape}")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        z = encoder.get_vision_features(pixel_values_videos=px)
    feats = z.reshape(len(raw),4,16,16,1024).unsqueeze(2).float()
    mean = torch.as_tensor(processor.image_mean, device=device, dtype=px.dtype).view(1,1,3,1,1)
    std = torch.as_tensor(processor.image_std, device=device, dtype=px.dtype).view(1,1,3,1,1)
    rgb = (px * std + mean).clamp(0,1)
    return feats, (2.0 * rgb[:, 1::2] - 1.0).contiguous()


def choose_encoder_features(raw, processor, encoder, device, teacher_e4, requested):
    """Prepare decoder's own oracle reference. Return MAE for reporting ONLY.

    Intentionally no distance-based thresholds or compatibility vetoes:
    visual reconstruction is the primary diagnostic here.
    """
    if requested == "decoder":
        feat, tgt = features_and_targets(raw, processor, encoder, device)
    elif requested == "e4":
        feat, tgt = e4_style_features_and_targets(raw, processor, encoder, device)
    else:
        raise ValueError(f"Unknown preprocessing mode: {requested}")
    encoded = feat[0, :, 0].reshape(4, 256, 1024)
    mae = float((teacher_e4 - encoded).abs().mean().item())
    return requested, mae, feat, tgt, cosine(teacher_e4, encoded)


def read_clip(episode_dir: Path, start: int):
    images = []
    for frame in range(start, start + 8):
        with Image.open(episode_dir / "front_rgb" / f"{frame:06d}.png") as f:
            img = f.convert("RGB")
            if img.size != (224, 224):
                raise RuntimeError(f"Exported RGB size invalid: {img.size}")
            images.append(np.asarray(img).copy())
    return torch.from_numpy(np.stack(images)).unsqueeze(0)  # [1,8,224,224,3]


def load_rgb(dir_path: Path, t: int):
    with Image.open(dir_path / f"{t:06d}.png") as im:
        rgb = im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        return np.array(rgb, dtype=np.uint8)


def rgb_targets(target):
    return (
        ((target.detach().float().cpu() + 1.0) / 2.0).clamp(0, 1)
        .mul(255).round().to(torch.uint8).permute(0, 1, 3, 4, 2).numpy()
    )


def image_filter(img: np.ndarray, name: str):
    if name == "none":
        return img
    if name == "median":
        return cv2.medianBlur(img, 3)
    return cv2.bilateralFilter(img, d=5, sigmaColor=25, sigmaSpace=3)


def tile(img: np.ndarray, title: str):
    if img.shape != (256, 256, 3) or img.dtype != np.uint8:
        raise ValueError(f"Wrong tile RGB shape={img.shape} dtype={img.dtype}")
    top = np.full((37, 256, 3), 26, dtype=np.uint8)
    cv2.putText(top, title[:33], (7, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (239, 239, 239), 1, cv2.LINE_AA)
    return np.concatenate((top, img), axis=0)


def panel(episode_dir, start, horizon, current_oracle, future_oracle, wm_show):
    cur = start + 2 * horizon
    next_ = cur + 2
    inputs = [load_rgb(episode_dir / "front_rgb", cur),
              load_rgb(episode_dir / "front_rgb", cur + 1),
              load_rgb(episode_dir / "gripper_rgb", cur + 1)]
    futures = [load_rgb(episode_dir / "front_rgb", next_),
               load_rgb(episode_dir / "front_rgb", next_ + 1)]
    row1 = np.concatenate([
        tile(inputs[0], f"PRESENT front {cur}"),
        tile(inputs[1], f"PRESENT front {cur+1}"),
        tile(inputs[2], f"PRESENT gripper {cur+1}"),
        tile(current_oracle, f"D(V-JEPA2 full) {cur+1}")
    ], axis=1)
    row2 = np.concatenate([
        tile(futures[0], f"GT future {next_}"),
        tile(futures[1], f"GT future {next_+1}"),
        tile(future_oracle, f"D(V-JEPA2 full) {next_+1}"),
        tile(wm_show, f"D(E4 WM) future {next_+1}")
    ], axis=1)
    return np.concatenate([row1, row2], axis=0)


class VideoOut:
    def __init__(self, path: Path, fps: float):
        self.path, self.fps = path, fps
        self.writer = None
        self.count = 0

    def add(self, img: np.ndarray):
        height, width = img.shape[:2]
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, (width, height))
            if not self.writer.isOpened():
                raise RuntimeError(f"Cannot open MP4 for output: {self.path}")
        self.writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        self.count += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.count == 0 or not self.path.is_file() or self.path.stat().st_size == 0:
            raise RuntimeError(f"Empty video: {self.path}")


def mse(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = a.astype(np.float32)/255, b.astype(np.float32)/255
    return float(np.mean((aa - bb)**2))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    aa, bb = a.reshape(-1).float(), b.reshape(-1).float()
    return float(torch.nn.functional.cosine_similarity(aa[None], bb[None]).item())


def pct_summary(records):
    keys = [k for k in FIELDS if k not in ("task", "episode", "prompt", "window_start", "horizon", "present_frame", "future_frame")]
    return {"num_predictions": len(records), **{
        f"mean_{key}": float(np.mean([float(r[key]) for r in records])) for key in keys
    }}


def render_episode(episode_dir, out, head, encoder, processor, args, device):
    manifest = json.loads((episode_dir / "manifest.json").read_text())
    starts = manifest["starts"]
    if not manifest.get("world_model_causal", False):
        raise RuntimeError(f"Refusing non-causal input: {episode_dir}")
    out.mkdir(parents=True, exist_ok=True)
    video_out = {h: VideoOut(out / f"comparison_h{h}.mp4", args.fps) for h in (1,2,3)}
    # Keep only the selected contact-sheet panels in RAM (not every 1024px panel).
    sheet_start_indices = set(np.linspace(0, len(starts) - 1,
                              min(args.sheet_frames, len(starts)), dtype=int).tolist())
    sheets = {h: [] for h in (1,2,3)}
    rows = []
    min_mae, max_mae, checked = math.inf, 0., 0
    selected_preprocess = args.encoder_preprocess
    for window_idx, start in enumerate(tqdm(starts, desc=f"Decode {episode_dir.parent.name}/{episode_dir.name}", dynamic_ncols=False)):
        payload = torch.load(episode_dir / f"window_{start:06d}.pt", map_location="cpu", weights_only=True)
        if payload.get("version") != 1 or payload.get("window_start") != start:
            raise RuntimeError(f"Invalid latent payload at start={start}")
        predicted = payload["prediction"].float().to(device)  # [3,256,1024]
        ctx = payload["context_causal"].float().to(device)
        teacher_e4 = payload["teacher_full"].float().to(device)
        if tuple(predicted.shape) != (3,256,1024) or tuple(ctx.shape) != (3,256,1024) or tuple(teacher_e4.shape) != (4,256,1024):
            raise RuntimeError(f"Invalid E4 geometry: {[x.shape for x in (predicted,ctx,teacher_e4)]}")
        raw = read_clip(episode_dir, start)
        with torch.inference_mode():
            mode, teacher_diff, hf_features, targets, teacher_cos = choose_encoder_features(
                raw, processor, encoder, device, teacher_e4,
                args.encoder_preprocess,
            )
            if checked == 0:
                print(f"[ENCODER] mode={mode}; teacher MAE={teacher_diff:.6f} (diagnostic only, no blocking); "
                      f"encoder local={args.encoder}", flush=True)
            min_mae = min(min_mae, teacher_diff)
            max_mae = max(max_mae, teacher_diff)
            checked += 1
            # The decoder has bidirectional temporal attention. Critically, do
            # NOT decode [ctx0,pred1,pred2,pred3] for ALL horizons: pred2 and
            # pred3 were computed using later ground-truth contexts (teacher
            # forcing) and would leak information into h1's decoded image.
            # Keep four slots as in decoder training, padding each horizon only
            # with its OWN most recent prediction.
            wm_frames = []
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for horizon in (1, 2, 3):
                    last = predicted[horizon - 1:horizon]
                    temporal = torch.cat([
                        ctx[:1], predicted[:horizon],
                        last.repeat(3 - horizon, 1, 1),
                    ], dim=0)
                    decoded_input = temporal.reshape(1,4,16,16,1024).unsqueeze(2)
                    decoded = head.decode(decoded_input)
                    if tuple(decoded.shape) != (1,4,1,256,256,3):
                        raise RuntimeError(f"WM decoded shape {decoded.shape}")
                    wm_frames.append(decoded[0, horizon, 0].cpu().numpy())
                oracle_all = head.decode(hf_features)
            if tuple(oracle_all.shape) != (1,4,1,256,256,3):
                raise RuntimeError(f"Oracle decoded shape {oracle_all.shape}")
            oracle_frames = oracle_all[0,:,0].cpu().numpy()
            true_frames = rgb_targets(targets)[0]
        for j in range(3):
            # pred[j] -> state j+1; the decoded front frame is index 2*(j+1)+1.
            h = j+1
            frame_now = start + 2*j + 1
            frame_future = start + 2*(j+1) + 1
            pred_img = wm_frames[j]
            view_img = image_filter(pred_img, args.postfilter)
            current_ref = true_frames[j]
            future_ref = true_frames[j+1]
            latent_wm_error = float((predicted[j] - teacher_e4[j+1]).abs().mean().item())
            latent_naive_error = float((ctx[j] - teacher_e4[j+1]).abs().mean().item())
            present_score = mse(pred_img, current_ref)
            future_score = mse(pred_img, future_ref)
            row = {
                "task": episode_dir.parent.name,
                "episode": episode_dir.name,
                "prompt": manifest["prompt"],
                "window_start": start, "horizon": h,
                "present_frame": frame_now, "future_frame": frame_future,
                "latent_l1_pred_future": latent_wm_error,
                "latent_l1_persistence_future": latent_naive_error,
                "latent_gain_l1": latent_naive_error - latent_wm_error,
                "rgb_mse_wm_future": future_score,
                "rgb_mse_wm_present": present_score,
                "rgb_mse_oracle_future": mse(oracle_frames[j+1], future_ref),
                "rgb_mse_persistence_future": mse(current_ref, future_ref),
                "wm_future_advantage": present_score - future_score,
                "teacher_hf_lerobot_mae": teacher_diff,
                "teacher_hf_lerobot_cosine": teacher_cos,
            }
            rows.append(row)
            compare = panel(episode_dir, start, j, oracle_frames[j],
                            oracle_frames[j+1], view_img)
            video_out[h].add(compare)
            if args.save_panel_pngs:
                panels_dir = out / f"panels_h{h}"
                panels_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(compare).save(
                    panels_dir / f"w{start:06d}_present{frame_now:06d}_future{frame_future:06d}.png")
            if window_idx in sheet_start_indices:
                sheets[h].append((start, compare))
            if args.save_wm_pngs:
                target_path = out / f"wm_raw_h{h}"
                target_path.mkdir(exist_ok=True)
                Image.fromarray(pred_img, mode="RGB").save(target_path / f"w{start:06d}_frame{frame_future:06d}.png")
                if args.postfilter != "none":
                    flt_path = out / f"wm_filtered_h{h}"
                    flt_path.mkdir(exist_ok=True)
                    Image.fromarray(view_img, mode="RGB").save(flt_path / f"w{start:06d}_frame{frame_future:06d}.png")

    for h in (1,2,3):
        video_out[h].close()
        vals = sheets[h]
        if vals:
            sel = np.linspace(0, len(vals)-1, min(args.sheet_frames, len(vals)), dtype=int)
            chosen = [vals[i][1] for i in sorted(set(sel.tolist()))]
            # 1024 x (2*293) panels: vertical overview with chronological samples.
            Image.fromarray(np.concatenate(chosen, axis=0), mode="RGB").save(out / f"contact_sheet_h{h}.png")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "episode": manifest["episode"], "checkpoint": manifest["checkpoint"],
        "decoder_checkpoint": str(args.decoder_checkpoint), "encoder": str(args.encoder),
        "window_stride": manifest["window_stride"], "postfilter_visualization_only": args.postfilter,
        "encoder_preprocess_selected": selected_preprocess,
        "encoder_mae_is_diagnostic_only": True,
        "encoder_mae_threshold": None,
        "future_leakage_fix": "causal_world_model_context; GT full video only in teacher targets",
        "teacher_embedding_mae_min": min_mae, "teacher_embedding_mae_max": max_mae,
        "compared_windows": checked, "by_horizon": {
            str(h): pct_summary([r for r in rows if r["horizon"] == h]) for h in (1,2,3)
        },
        "interpretation": "Raw E4 latent reconstructions are shown regardless of encoder-space discrepancy; "
                          "embedding MAE is descriptive and not a filter. "
                          "One-step shift, teacher-forced causal contexts; NOT an autoregressive generated rollout. "
                          "D(V-JEPA2) oracle uses 8-frame full-pass (noncausal teacher) and is a reference only. "
                          "For each horizon h, decoder's 4 temporal slots are [causal S0, predicted S1..Sh, repeat(Sh)], "
                          "so later teacher-forced predictions cannot leak backwards through the decoder.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[OK] {episode_dir}: windows={checked}, teacher MAE range [{min_mae:.5f}, {max_mae:.5f}]", flush=True)
    return rows


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Requires CUDA GPU")
    device = torch.device("cuda:0")
    if not args.decoder_checkpoint.is_file():
        raise FileNotFoundError(args.decoder_checkpoint)
    ckpt = torch.load(args.decoder_checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("tubelet_size") != 2 or ckpt.get("frame_indices") != [1,3,5,7]:
        raise RuntimeError("Decoder checkpoint temporal structure incompatible")
    encoder = AutoModel.from_pretrained(str(args.encoder), local_files_only=True).to(device).eval()
    encoder.requires_grad_(False)
    processor = AutoVideoProcessor.from_pretrained(str(args.encoder), local_files_only=True)
    if (encoder.config.hidden_size, encoder.config.tubelet_size, encoder.config.patch_size) != (1024,2,16):
        raise RuntimeError("Incorrect decoder encoder geometry")
    head, head_cfg = make_meta_head(device)
    if head_cfg != ckpt.get("head_cfg"):
        raise RuntimeError("Decoder configuration mismatch")
    head.unwrapped.load_state_dict(ckpt["decoder"], strict=True)
    head.unwrapped.eval()
    head.combined_loss.eval()

    episodes = sorted(p.parent for p in args.latents_root.glob("task_*/*/manifest.json"))
    if not episodes:
        raise RuntimeError(f"No extracted trajectories in {args.latents_root}")
    all_rows = []
    args.output_root.mkdir(parents=True, exist_ok=True)
    for episode in episodes:
        out = args.output_root / episode.parent.name / episode.name
        summary_path, metrics_path = out / "summary.json", out / "metrics.csv"
        mf = json.loads((episode / "manifest.json").read_text())
        n_windows = len(mf["starts"])
        valid_outputs = all((out / f"comparison_h{h}.mp4").is_file()
                            and (out / f"comparison_h{h}.mp4").stat().st_size > 0
                            for h in (1,2,3))
        valid_panel_pngs = (not args.save_panel_pngs or
                            all((out / f"panels_h{h}").is_dir() and
                                len(list((out / f"panels_h{h}").glob("*.png"))) == n_windows
                                for h in (1,2,3)))
        valid_wm_pngs = (not args.save_wm_pngs or
                         all((out / f"wm_raw_h{h}").is_dir() and
                             len(list((out / f"wm_raw_h{h}").glob("*.png"))) == n_windows
                             for h in (1,2,3)))
        if (not args.force_render and valid_outputs and valid_panel_pngs and valid_wm_pngs
                and summary_path.is_file() and metrics_path.is_file()):
            old = json.loads(summary_path.read_text())
            if (old.get("compared_windows") == n_windows
                    and old.get("checkpoint") == mf["checkpoint"]
                    and old.get("decoder_checkpoint") == str(args.decoder_checkpoint)
                    and old.get("encoder") == str(args.encoder)
                    and old.get("postfilter_visualization_only") == args.postfilter
                    and old.get("encoder_preprocess_selected") == args.encoder_preprocess):
                with metrics_path.open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                if len(rows) == n_windows * 3:
                    for row in rows:
                        row["horizon"] = int(row["horizon"])
                    all_rows.extend(rows)
                    print(f"[SKIP COMPLETE] {episode} ({len(rows)} rows)", flush=True)
                    continue
        rows = render_episode(episode, out, head, encoder, processor, args, device)
        all_rows.extend(rows)
    with (args.output_root / "all_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {"episode_count": len(episodes), "all": pct_summary(all_rows),
               "by_horizon": {str(h): pct_summary([r for r in all_rows if r["horizon"] == h]) for h in (1,2,3)},
               "decoder_checkpoint": str(args.decoder_checkpoint), "postfilter": args.postfilter}
    (args.output_root / "all_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[DONE] {len(episodes)} episodes, {len(all_rows)} predictions -> {args.output_root}")


if __name__ == "__main__":
    main()
