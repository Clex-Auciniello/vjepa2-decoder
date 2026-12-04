#!/usr/bin/env python3
"""Train Meta WorldModelViTImageHead on V-JEPA2 oracle features only.

Supports original E4 task_XX/*.pkl and E1 exploration_preprocessed/E*.pkl.
The E1 dataset already contains front/gripper RGB 224x224 and authoritative
window_prompts starts from the E1 online batch builder. No Qwen/WM predictions.
The V-JEPA2 encoder is frozen; Meta decoder may be initialized from a previous
checkpoint or trained from scratch with --scratch. No validation/early stopping.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import itertools
import json
import math
import os
import pickle
import random
import re
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import BatchSampler, DataLoader, Dataset, DistributedSampler
from tqdm.auto import tqdm
from transformers import AutoModel, AutoVideoProcessor
from app.plan_common.models.wm_heads import WorldModelViTImageHead

E4_TRAIN_TASKS = (1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14)
WINDOW_SIZE, RESIZE_TO = 8, (224, 224)
CSV_FIELDS = ["epoch", "first_batch", "last_batch", "steps", "train_loss",
              "train_mse", "train_lpips", "lr", "global_step",
              "elapsed_s", "gpu_peak_gib", "reason"]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--dataset-kind", choices=("e4", "exploration"), default="e4")
    p.add_argument("--task-ids", default=",".join(map(str, E4_TRAIN_TASKS)),
                   help="Used only with --dataset-kind e4")
    p.add_argument("--encoder", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init-checkpoint", type=Path, default=None)
    p.add_argument("--scratch", action="store_true",
                   help="Randomly initialize Meta decoder (V-JEPA2 remains pretrained and frozen)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4, help="Per GPU")
    p.add_argument("--workers", type=int, default=4, help="Per GPU")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-5, help="Costante, nessuno scheduler")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every-steps", type=int, default=100)
    p.add_argument("--log-every-steps", type=int, default=20)
    p.add_argument("--max-runtime-seconds", type=float, default=24600,
                   help="Durata controllata del solo processo Python (6h50, margine SLURM)")
    p.add_argument("--smoke-test", action="store_true", help="Un solo step, checkpoint isolato")
    args=p.parse_args()
    if sum([bool(args.resume), bool(args.scratch), args.init_checkpoint is not None]) != 1:
        p.error("Scegli ESATTAMENTE una modalita: --scratch, --init-checkpoint PATH o --resume")
    vals=tuple(range(16)) if args.task_ids.lower()=="all" else tuple(
        int(s.strip()) for s in args.task_ids.split(",") if s.strip())
    if not vals or len(set(vals)) != len(vals) or any(x not in range(16) for x in vals):
        p.error("--task-ids non valido")
    args.task_ids=vals
    if (args.epochs<1 or args.batch_size<1 or args.workers<0 or args.stride<1 or
        args.lr<=0 or args.weight_decay<0 or args.save_every_steps<1 or
        args.log_every_steps<1 or args.max_runtime_seconds<=0):
        p.error("Parametri numerici non validi")
    return args


def open_robot_pkl(path: Path) -> dict:
    # Trajectory appears in PKL under both historical module names.
    importlib.import_module("savers")
    importlib.import_module("multi_task_il.datasets.savers")
    with path.open("rb") as fh:
        return pickle.load(fh)


def scan_catalog(root: Path, task_ids: tuple[int, ...]) -> list[tuple[str,int]]:
    catalog=[]
    for task_id in task_ids:
        folder=root / f"task_{task_id:02d}"
        paths=sorted(folder.glob("*.pkl"))
        if not paths:
            raise FileNotFoundError(f"Nessun PKL in {folder}")
        for path in paths:
            payload=open_robot_pkl(path)
            if int(payload.get("task_id", -1)) != task_id:
                raise ValueError(f"task_id inatteso in {path}")
            n=len(payload["traj"])
            if n>=WINDOW_SIZE:
                catalog.append((str(path.resolve()), n))
    if not catalog:
        raise RuntimeError("Il dataset non contiene finestre valide")
    return catalog


def scan_exploration_catalog(root: Path) -> list[tuple[str, int, list[int]]]:
    """Use the exact starts saved by E1 preprocessing, not a new sliding window.

    E1/E2 already computed them with the online batch builder; this also
    preserves the original handling of the final window (align_last_window).
    """
    paths = sorted(
        (p for p in root.glob("E*.pkl") if re.fullmatch(r"E\d{5,}", p.stem)),
        key=lambda p: int(p.stem[1:]),
    )
    if not paths:
        raise FileNotFoundError(f"No E*.pkl exploration episodes under {root}")
    catalog = []
    n_windows = 0
    for path in paths:
        payload = open_robot_pkl(path)
        if not isinstance(payload, dict) or "traj" not in payload:
            raise ValueError(f"Exploration PKL lacks 'traj': {path}")
        traj = payload["traj"]
        n = len(traj)
        windows = payload.get("window_prompts")
        if not isinstance(windows, list):
            raise ValueError(f"Exploration PKL lacks 'window_prompts': {path}")
        starts = [int(record["start"]) for record in windows]
        if len(starts) != len(set(starts)) or any(s < 0 or s + WINDOW_SIZE > n for s in starts):
            raise ValueError(f"Invalid window starts in {path}: {starts[:10]}")
        if starts:
            catalog.append((str(path.resolve()), n, starts))
            n_windows += len(starts)
    if not catalog:
        raise RuntimeError(f"No valid exploration windows under {root}")
    print(f"[E1 DATASET] PKL={len(catalog)} windows={n_windows} "
          f"(starts read from window_prompts, including final-window policy)", flush=True)
    return catalog


class PKLClips(Dataset):
    """Una finestra è indicizzata da (PKL,start); nessun file PNG intermedio."""
    def __init__(self, catalog: list[tuple], stride: int):
        self.windows = []
        for entry in catalog:
            path, n = entry[:2]
            starts = entry[2] if len(entry) == 3 else range(0, n-WINDOW_SIZE+1, stride)
            self.windows.extend((path, start) for start in starts)
        if not self.windows:
            raise ValueError("Nessuna finestra di 8 frame")

    @staticmethod
    @lru_cache(maxsize=2)
    def _traj(path: str):
        return open_robot_pkl(Path(path))["traj"]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        path,start=self.windows[index]
        traj=self._traj(path)
        frames=[]
        for t in range(start,start+WINDOW_SIZE):
            image=np.asarray(traj.get(t,decompress=False)["obs"]["camera_front_image"])
            if image.ndim!=3 or image.shape[-1]!=3 or image.dtype!=np.uint8:
                raise ValueError(f"RGB uint8 HWC atteso: {path} frame {t}, {image.shape} {image.dtype}")
            if image.shape[:2] != RESIZE_TO:
                image=np.asarray(Image.fromarray(image,"RGB").resize(
                    RESIZE_TO, Image.Resampling.BILINEAR),dtype=np.uint8)
            frames.append(image)
        # Exact E1/E4 data format: RGB float32 [8,3,224,224] in [0,1].
        return torch.from_numpy(np.stack(frames)).permute(0,3,1,2).contiguous().float().div_(255.0)


class SkipBatchSampler:
    """Avoid decoding the already-processed batches when resuming mid-epoch."""
    def __init__(self, batch_sampler, skip: int):
        if skip<0 or skip>len(batch_sampler):
            raise ValueError(f"Batch di resume errato: {skip}/{len(batch_sampler)}")
        self.batch_sampler=batch_sampler
        self.skip=skip

    def __iter__(self):
        return itertools.islice(iter(self.batch_sampler),self.skip,None)

    def __len__(self):
        return len(self.batch_sampler)-self.skip


@torch.no_grad()
def features_and_targets(raw, processor, encoder, device):
    # Dataset in training: E4-style float32 [B,8,3,224,224] RGB [0,1].
    # Compatibilita' con vecchi renderer: raw uint8 [B,8,224,224,3]
    # viene convertito allo stesso formato prima del processor.
    if raw.ndim != 5:
        raise ValueError(f"Finestre malformate: {tuple(raw.shape)}")
    if raw.dtype == torch.uint8 and raw.shape[1:] == (8, 224, 224, 3):
        raw = raw.permute(0,1,4,2,3).contiguous().float().div_(255.0)
    elif raw.dtype != torch.float32 or raw.shape[1:] != (8, 3, 224, 224):
        raise ValueError(f"Input atteso RGB uint8 [B,8,224,224,3] oppure "
                         f"float32 [B,8,3,224,224], ricevuto {tuple(raw.shape)}, {raw.dtype}")
    videos = raw.to(device, non_blocking=True)
    # SAME E4 pipeline as VLAJEPAModel._world_model_loss:
    # videos=list(flat), do_rescale=False, device=encoder.device.
    processed = processor(
        videos=list(videos), return_tensors="pt",
        device=encoder.device, do_rescale=False,
    )
    if "pixel_values_videos" not in processed:
        raise KeyError(f"HF processor: chiavi inattese {list(processed)}")
    pixel = processed["pixel_values_videos"].to(device, non_blocking=True)
    batch = len(videos)
    if tuple(pixel.shape) != (batch, 8, 3, 256, 256):
        raise RuntimeError(f"Pixel shape {tuple(pixel.shape)}, expected B,8,3,256,256")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        z = encoder.get_vision_features(pixel_values_videos=pixel)
    if tuple(z.shape) != (batch, 1024, 1024):
        raise RuntimeError(f"Encoder feature shape {tuple(z.shape)} (expected B,1024,1024)")
    features = z.reshape(batch, 4, 16, 16, 1024).unsqueeze(2).float()
    # Decoder targets are RGB values AFTER the *same* processor (output 256x256),
    # denormalized from mean/std and mapped to [-1,+1] for Meta's preprocess_rgb.
    mean = torch.as_tensor(processor.image_mean, device=device, dtype=pixel.dtype).view(1, 1, 3, 1, 1)
    std = torch.as_tensor(processor.image_std, device=device, dtype=pixel.dtype).view(1, 1, 3, 1, 1)
    rgb = (pixel * std + mean).clamp(0, 1)
    target = (2.0 * rgb[:, 1::2] - 1.0).contiguous()  # [B,4,3,256,256]
    return features, target


def make_meta_head(device):
    # The decoder and the entire image loss are Meta's original implementations.
    head_config = dict(
        patch_size=8, in_chans=3, img_size=[256, 256], embed_dim=1024,
        decoder_embed_dim=1024, depth=12, num_heads=16, mlp_ratio=4.0,
        num_views=1, use_activation_checkpointing=False,
        use_lpips=True, pixelloss_weight=10, perceptual_weight=1,
    )
    head = WorldModelViTImageHead(
        head_config=head_config,
        inverse_transform=lambda x: (x.float() + 1.0) / 2.0,
        device=device,
    )
    if not hasattr(head, "combined_loss"):
        raise RuntimeError("Questa revisione Meta non espone combined_loss: verificare il repository")
    head.combined_loss.requires_grad_(False)
    head.combined_loss.eval()
    logvar = head.combined_loss.logvar.detach().float().item()
    if not math.isclose(logvar, 0.0, rel_tol=0.0, abs_tol=1e-8):
        raise RuntimeError(f"Logvar Meta non nullo ({logvar}): verificare loss attesa")
    return head, head_config


class MetaLossMonitor:
    """Legge la diagnostica dalla loss *originale* di Meta mediante forward hook.

    LPIPSWithDiscriminator.forward restituisce (loss, logs), con chiavi
    train/rec_loss, train/perception_loss, train/logvar, train/total_loss
    (il prefisso `train` puo' variare). `WorldModelViTImageHead.compute_loss`
    utilizza la loss scalare, ma non propaga il dizionario diagnostico.

    Nessuna seconda inferenza LPIPS e nessuna ricostruzione dell'algoritmo Meta.
    """

    REQUIRED = {"rec_loss", "perception_loss", "logvar", "total_loss"}

    def __init__(self, head):
        self.metrics = None
        self.handle = head.combined_loss.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if not isinstance(output, (tuple, list)) or len(output) != 2 or not isinstance(output[1], dict):
            raise RuntimeError("Firma della loss Meta inattesa: richiesto (loss, dict_logs)")
        _, logs = output
        flattened = {str(key).rsplit("/", 1)[-1]: value for key, value in logs.items()}
        missing = self.REQUIRED - flattened.keys()
        if missing:
            raise RuntimeError(
                f"Metriche Meta mancanti: {sorted(missing)}; ricevute: {sorted(logs)}"
            )

        def detached_scalar(name):
            value = flattened[name]
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            return value.detach().float().mean()

        # `rec_loss` e' una MSE, NON una L1. `perception_loss` e' LPIPS-VGG.
        self.metrics = {
            "mse": detached_scalar("rec_loss"),
            "lpips": detached_scalar("perception_loss"),
            "logvar": detached_scalar("logvar"),
            "meta_total": detached_scalar("total_loss"),
        }

    def close(self):
        self.handle.remove()


def compute_meta_loss(raw, processor, encoder, head, device, monitor, global_step, training):
    z, target = features_and_targets(raw, processor, encoder, device)
    patches = head.preprocess_rgb(target)
    monitor.metrics = None
    with torch.set_grad_enabled(training):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            results = head.compute_loss(z, patches, global_step=global_step)
            loss = results["loss"]
    if monitor.metrics is None:
        raise RuntimeError("Meta combined_loss forward hook non eseguito")
    if not torch.isfinite(loss).all():
        raise RuntimeError("Loss decoder non finita")
    log_total = monitor.metrics["meta_total"]
    # With frozen logvar initialized at 0, Meta's combined objective is 10*MSE + LPIPS.
    weighted = 10.0 * monitor.metrics["mse"] + monitor.metrics["lpips"]
    if not torch.allclose(log_total, weighted, rtol=5e-3, atol=5e-3):
        raise RuntimeError(
            f"Diagnostica Meta inattesa: total={log_total.item():.5f}, "
            f"10*MSE+LPIPS={weighted.item():.5f}. Verificare lpips_loss.py."
        )
    if not torch.allclose(loss.detach().float().mean(), log_total, rtol=1e-3, atol=1e-4):
        raise RuntimeError(
            f"Loss restituita da image head ({loss.item():.6f}) diversa dal "
            f"total_loss di Meta ({log_total.item():.6f})"
        )
    return loss, monitor.metrics


def local_rng_state(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)}


def restore_rng_state(state,device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"],device)


def atomic_save(path: Path, data: dict):
    temp=path.with_suffix(path.suffix+".tmp")
    torch.save(data,temp)
    os.replace(temp,path)


def optimizer_params(args):
    return dict(lr=float(args.lr), weight_decay=float(args.weight_decay))


def main():
    args=arguments()
    world_size=int(os.getenv("WORLD_SIZE","1"))
    rank=int(os.getenv("RANK","0"))
    local_rank=int(os.getenv("LOCAL_RANK","0"))
    is_dist=world_size>1
    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA necessaria")
    if is_dist:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    device=torch.device("cuda",local_rank if is_dist else 0)
    started=time.monotonic()
    random.seed(args.seed+rank)
    np.random.seed(args.seed+rank)
    torch.manual_seed(args.seed+rank)
    torch.cuda.manual_seed(args.seed+rank)

    args.output.mkdir(parents=True,exist_ok=True)
    if rank==0:
        if args.dataset_kind == "exploration":
            catalog = scan_exploration_catalog(args.data_root)
            metadata = {"data_root":str(args.data_root.resolve()),
                        "dataset_kind":"exploration", "saved_window_starts":True,
                        "episode_ids":[Path(entry[0]).stem for entry in catalog],
                        "window_count":sum(len(entry[2]) for entry in catalog),
                        "batch_size":args.batch_size, "world_size":world_size,
                        "encoder":str(args.encoder), "lr":args.lr,
                        "weight_decay":args.weight_decay, "seed":args.seed}
            print(f"[E1] Loaded {len(catalog)} preprocessed exploration PKLs", flush=True)
        else:
            catalog=scan_catalog(args.data_root,args.task_ids)
            # Preserve the E4 resume metadata format unchanged.
            metadata={"data_root":str(args.data_root.resolve()),
                      "task_ids":list(args.task_ids),"stride":args.stride,
                      "batch_size":args.batch_size,"world_size":world_size,
                      "encoder":str(args.encoder),"lr":args.lr,
                      "weight_decay":args.weight_decay,"seed":args.seed}
            print(f"[E4] PKL={len(catalog)}; 8-frame windows, stride={args.stride}",flush=True)
    else:
        catalog=None
        metadata=None
    if is_dist:
        bundle=[catalog,metadata]
        dist.broadcast_object_list(bundle,src=0)
        catalog,metadata=bundle
    dataset=PKLClips(catalog,args.stride)
    sampler=DistributedSampler(dataset,num_replicas=world_size,rank=rank,
                                shuffle=True,seed=args.seed,drop_last=False)
    num_batches=math.ceil(len(sampler)/args.batch_size)
    if rank==0:
        print(f"[Stage3] Dataset windows={len(dataset)}; steps/epoch per GPU={num_batches}; "
              f"batch/GPU={args.batch_size}; GPUs={world_size}; NO VAL; NO EARLY STOP; "
              f"constant lr={args.lr}; time budget={args.max_runtime_seconds/3600:.2f}h",flush=True)

    # Frozen V-JEPA2 teacher, local pretrained weights; NEVER load a WM checkpoint.
    encoder=AutoModel.from_pretrained(args.encoder,local_files_only=True).to(device).eval()
    processor=AutoVideoProcessor.from_pretrained(args.encoder,local_files_only=True)
    encoder.requires_grad_(False)
    if (encoder.config.hidden_size,encoder.config.tubelet_size,encoder.config.patch_size)!=(1024,2,16):
        raise RuntimeError("Encoder diverso da V-JEPA2 ViT-L, tubelet=2, patch=16")
    head,head_cfg=make_meta_head(device)
    plain=head.unwrapped
    optimizer=torch.optim.AdamW(plain.parameters(),lr=args.lr,weight_decay=args.weight_decay,
                                 betas=(0.9,0.999),eps=1e-8)
    ckpt_path=args.output/"latest.pt"
    metrics_path=args.output/"loss.csv"
    start_epoch,start_batch,global_step=0,0,0

    if args.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Resume senza {ckpt_path}")
        ckpt=torch.load(ckpt_path,map_location="cpu",weights_only=False)
        if (ckpt["head_cfg"]!=head_cfg or ckpt["encoder"]!=str(args.encoder)
            or ckpt["run_metadata"]!=metadata):
            raise RuntimeError("Resume incompatibile con dataset, modello, batch o iperparametri")
        plain.load_state_dict(ckpt["decoder"],strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch,start_batch=int(ckpt["next_epoch"]),int(ckpt["next_batch"])
        global_step=int(ckpt["global_step"])
        states=ckpt.get("rng_states")
        if states and len(states)==world_size:
            restore_rng_state(states[rank],device)
        if rank==0:
            print(f"[Stage3] RESUME epoch={start_epoch+1}, next_batch={start_batch}, step={global_step}",flush=True)
    else:
        # DDP fix: ONLY rank 0 checks whether this run already exists.
        # Previously every rank checked, so rank 0 could write loss.csv
        # while another rank was still checking, causing a spurious
        # FileExistsError during a fresh multi-GPU launch.
        output_exists = torch.tensor(
            [int(ckpt_path.exists() or metrics_path.exists()) if rank == 0 else 0],
            device=device,
            dtype=torch.int32,
        )
        if is_dist:
            dist.broadcast(output_exists, src=0)
        if output_exists.item():
            raise FileExistsError(
                f"Output {args.output} contiene un run esistente. "
                "Usa RESUME=1 o una nuova directory"
            )
        if args.init_checkpoint is not None:
            checkpoint=torch.load(args.init_checkpoint.expanduser().resolve(),map_location="cpu",weights_only=False)
            if checkpoint.get("head_cfg")!=head_cfg or checkpoint.get("encoder")!=str(args.encoder):
                raise RuntimeError("Init checkpoint: encoder o head config differente")
            plain.load_state_dict(checkpoint["decoder"],strict=True)
            del checkpoint
            print(f"[DECODER] Initialized from pretrained Meta decoder: {args.init_checkpoint}", flush=True)
        else:
            # --scratch: keep the freshly initialized WorldModelViTImageHead weights.
            # This does NOT reinitialize the frozen pretrained V-JEPA2 encoder.
            print("[DECODER] SCRATCH: randomly initialized Meta image head", flush=True)
        if rank==0:
            (args.output/"run_config.json").write_text(json.dumps({
                **metadata,"max_epochs":args.epochs,"max_runtime_seconds":args.max_runtime_seconds,
                "init_checkpoint":str(args.init_checkpoint) if args.init_checkpoint else None,
                "scratch_decoder":bool(args.scratch),"train_only":True,
                "decoder_target_frames":[1,3,5,7],"no_scheduler":True,
            },indent=2)+"\n")
            with metrics_path.open("w",newline="") as f:
                csv.writer(f).writerow(CSV_FIELDS)
            print(f"[TRAIN] init={'scratch' if args.scratch else str(args.init_checkpoint)}",flush=True)
    if is_dist:
        dist.barrier()
        ddp=DDP(plain,device_ids=[local_rank],output_device=local_rank,
                broadcast_buffers=False)
        head.model=ddp
    monitor=MetaLossMonitor(head)

    def save(next_epoch:int,next_batch:int):
        rng=local_rng_state(device)
        if is_dist:
            states=[None]*world_size
            dist.all_gather_object(states,rng)
        else:
            states=[rng]
        if rank==0:
            atomic_save(ckpt_path,{
                "format_version":1,"decoder":plain.state_dict(),
                "optimizer":optimizer.state_dict(),"head_cfg":head_cfg,
                "encoder":str(args.encoder),"run_metadata":metadata,
                "next_epoch":next_epoch,"next_batch":next_batch,
                "global_step":global_step,"rng_states":states,
                "frame_indices":[1,3,5,7],"tubelet_size":2,
            })
            print(f"[Stage3] CHECKPOINT epoch={next_epoch+1} batch={next_batch} "
                  f"global_step={global_step} -> {ckpt_path}",flush=True)
        if is_dist:
            dist.barrier()

    try:
        for epoch in range(start_epoch,args.epochs):
            sampler.set_epoch(epoch)
            offset=start_batch if epoch==start_epoch else 0
            batch_sampler=SkipBatchSampler(BatchSampler(sampler,args.batch_size,drop_last=False),offset)
            # New loader per epoch gives deterministic sample ordering on restart;
            # dataset and samples have no random augmentation.
            g=torch.Generator().manual_seed(args.seed+epoch+rank*100000)
            loader=DataLoader(dataset,batch_sampler=batch_sampler,num_workers=args.workers,
                              pin_memory=True,persistent_workers=False,generator=g)
            plain.train()
            encoder.eval()
            head.combined_loss.eval()
            torch.cuda.reset_peak_memory_stats(device)
            sums=torch.zeros(4,dtype=torch.float64,device=device)
            log_clock=time.monotonic()
            progressed=0
            stop_reason=None
            itr=tqdm(loader,disable=rank!=0,file=sys.stdout,ascii=True,mininterval=10,
                     desc=f"Epoch {epoch+1}/{args.epochs} ({offset}/{num_batches})")
            for batch_index,raw in enumerate(itr,start=offset):
                optimizer.zero_grad(set_to_none=True)
                loss,metrics=compute_meta_loss(raw,processor,encoder,head,device,monitor,global_step,True)
                loss.backward()
                grad_norm=torch.nn.utils.clip_grad_norm_(plain.parameters(),1.0,error_if_nonfinite=True)
                optimizer.step()
                global_step+=1
                progressed+=1
                size=len(raw)
                sums[0]+=loss.detach().float()*size
                sums[1]+=metrics["mse"].float()*size
                sums[2]+=metrics["lpips"].float()*size
                sums[3]+=size
                next_epoch=epoch+(batch_index+1==num_batches)
                next_batch=0 if next_epoch>epoch else batch_index+1

                if rank==0 and global_step % args.log_every_steps==0:
                    itr.set_postfix(loss=f"{loss.item():.4f}",mse=f"{metrics['mse'].item():.4f}",
                                    lpips=f"{metrics['lpips'].item():.4f}",refresh=False)
                if global_step % args.save_every_steps==0:
                    save(next_epoch,next_batch)

                # Coordinated time check; a 10-minute margin remains to 7h SLURM limit.
                should_stop=torch.tensor([int(time.monotonic()-started>=args.max_runtime_seconds
                                              or args.smoke_test)],device=device,dtype=torch.int32)
                if is_dist:
                    dist.all_reduce(should_stop,op=dist.ReduceOp.MAX)
                if should_stop.item():
                    stop_reason="smoke" if args.smoke_test else "time_budget"
                    break
            else:
                next_epoch,next_batch=epoch+1,0

            if is_dist:
                dist.all_reduce(sums,op=dist.ReduceOp.SUM)
            total=max(float(sums[3].item()),1.0)
            averages=(float(sums[0].item()/total),float(sums[1].item()/total),
                      float(sums[2].item()/total))
            if rank==0:
                record=dict(epoch=epoch+1,first_batch=offset,last_batch=next_batch if next_epoch==epoch else num_batches,
                            steps=progressed,train_loss=averages[0],train_mse=averages[1],
                            train_lpips=averages[2],lr=args.lr,global_step=global_step,
                            elapsed_s=round(time.monotonic()-log_clock,2),
                            gpu_peak_gib=round(torch.cuda.max_memory_allocated(device)/2**30,2),
                            reason=stop_reason or "epoch_completed")
                with metrics_path.open("a",newline="") as fh:
                    csv.DictWriter(fh,fieldnames=CSV_FIELDS).writerow(record)
                print(f"[Stage3] epoch {epoch+1}/{args.epochs}, steps={progressed}, "
                      f"loss={averages[0]:.5f}, mse={averages[1]:.5f}, lpips={averages[2]:.5f}, "
                      f"reason={record['reason']}",flush=True)
            # Always save after an epoch or a controlled stop.
            save(next_epoch,next_batch)
            if stop_reason is not None:
                if rank==0:
                    print(f"[Stage3] FINE CONTROLLATA: {stop_reason}; riprendi con RESUME=1",flush=True)
                break
            if next_epoch>=args.epochs:
                if rank==0:
                    print(f"[TRAIN] Raggiunte {args.epochs} epoche massime.",flush=True)
                break
            start_batch=0
    finally:
        monitor.close()
        if is_dist and dist.is_initialized():
            dist.destroy_process_group()


if __name__=="__main__":
    main()
