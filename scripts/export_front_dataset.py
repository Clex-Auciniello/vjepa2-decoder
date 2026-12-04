import os
import pickle
import argparse
from pathlib import Path

import cv2
import numpy as np
from multi_task_il.datasets.savers import Trajectory


def decode_front_image(obs):
    if "camera_front_image" not in obs:
        raise KeyError("Chiave 'camera_front_image' non trovata in obs")

    arr = obs["camera_front_image"]

    # Caso atteso nel tuo dataset: buffer compresso 1D
    if isinstance(arr, np.ndarray) and arr.ndim == 1:
        arr = np.asarray(arr, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("cv2.imdecode ha restituito None")
        return img

    # Caso alternativo: immagine già HxWx3
    if isinstance(arr, np.ndarray) and arr.ndim == 3:
        return arr

    raise TypeError(f"Formato immagine non supportato: type={type(arr)}, shape={getattr(arr, 'shape', None)}")


def load_traj(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    traj = data["traj"] if isinstance(data, dict) else data
    return traj


def export_one_traj(pkl_path, out_dir):
    traj = load_traj(pkl_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    for t in range(traj.T):
        step = traj.get(t, decompress=False)
        obs = step["obs"]
        img_bgr = decode_front_image(obs)

        out_path = out_dir / f"{t:06d}.png"
        ok = cv2.imwrite(str(out_path), img_bgr)
        if not ok:
            raise RuntimeError(f"Impossibile salvare {out_path}")

    return traj.T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True,
                        help="Root del dataset con task_00, task_01, ...")
    parser.add_argument("--destination", type=str, required=True,
                        help="Cartella di output per i frame PNG")
    parser.add_argument("--max-files", type=int, default=None,
                        help="Numero massimo di PKL da esportare (per test)")
    args = parser.parse_args()

    src_root = Path(args.source)
    dst_root = Path(args.destination)
    dst_root.mkdir(parents=True, exist_ok=True)

    pkl_files = sorted(src_root.glob("task_*/*.pkl"))

    if args.max_files is not None:
        pkl_files = pkl_files[:args.max_files]

    print(f"Trovati {len(pkl_files)} file PKL da esportare")

    exported = 0
    total_frames = 0

    for pkl_path in pkl_files:
        task_name = pkl_path.parent.name
        traj_name = pkl_path.stem

        out_dir = dst_root / task_name / traj_name
        try:
            n = export_one_traj(pkl_path, out_dir)
            total_frames += n
            exported += 1
            print(f"[OK] {pkl_path} -> {out_dir} ({n} frame)")
        except Exception as e:
            print(f"[ERR] {pkl_path}: {e}")

    print()
    print(f"Traiettorie esportate: {exported}")
    print(f"Frame totali esportati: {total_frames}")
    print(f"Output root: {dst_root}")


if __name__ == "__main__":
    main()
