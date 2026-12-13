#!/usr/bin/env python3
"""
Convergence de la boucle de point fixe, avec et sans marge sur le hash.

Point 8 du rapport d'encadrement : la binarisation par le signe d'une
projection fait basculer les bits dont la projection |p| est proche de zero,
ce qui empeche la boucle de point fixe de converger. On a mesure qu'ecarter
ces bits (|p| < marge) divise la derive du hash par pres de quatre ; reste a
savoir si la boucle converge alors.

Pour chaque image, la boucle est deroulee sur --k-max iterations (3 dans la
chaine evaluee) et on releve, a chaque tour k, la distance entre le hash dont
Omega_k est derive et le hash de l'image marquee qui en resulte :

  - critere EXACT (celui de la chaine) : tous les bits du hash ;
  - critere AVEC MARGE : seuls les bits fiables, |p| >= marge dans les deux
    hash compares.

Une image a converge au tour k si la distance y est nulle. Sortie : par
critere, la fraction d'images convergees a chaque tour, le tour moyen de
convergence, et la distance residuelle. Rien n'est change dans la chaine :
c'est une mesure.

Usage :
    PYTHONPATH=deps:. python3 scripts/ciphermark/mesure_point_fixe_marge.py \
        --corpus corpus-coco-5000 --n-images 500 --k-max 10 --marge 0.03 \
        --out runs/point8/point_fixe_marge.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from distseal.ciphermark.phash import PerceptualHash, _try_load_dinov2, _DCTFallback  # noqa: E402
from distseal.ciphermark.registry import TraceRegistry  # noqa: E402
from distseal.ciphermark.wam_ciphermark import (  # noqa: E402
    CipherMarkConfig, CipherMarkKeys, CipherMarkWam)
from distseal.utils.cfg import setup_model_from_checkpoint, get_config_from_checkpoint  # noqa: E402
from scripts.ciphermark.eval_recovery_robustness import (  # noqa: E402
    DEVICE, HASH_BITS, charge_lot, liste_fichiers, replay_scaling)


def log(m):
    print(f"[point-fixe] {time.strftime('%H:%M:%S')} {m}", flush=True)


@torch.no_grad()
def hash_et_projections(phash, imgs):
    """Bits du hash ET projections signees p = f . H^T dont ils sont le signe."""
    feat = phash.features(imgs)
    p = (feat @ phash.lsh.H.T).float().cpu().numpy()
    bits = (p > 0).astype(np.uint8)
    return bits, p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/ciphermark_64bits_checkpoint.pth")
    ap.add_argument("--corpus", default="corpus-coco-5000")
    ap.add_argument("--n-images", type=int, default=500)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--k-max", type=int, default=10)
    ap.add_argument("--marge", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/point8/point_fixe_marge.json")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() - 1))

    wam = setup_model_from_checkpoint(args.checkpoint)
    cfg = get_config_from_checkpoint(args.checkpoint)
    replay_scaling(wam, cfg, args.checkpoint)
    wam = wam.to(DEVICE).eval()
    nbits, img_size = int(cfg.args.nbits), int(cfg.args.img_size)
    dino = _try_load_dinov2()
    if dino is None:
        raise SystemExit("DINOv2 indisponible : la mesure n'aurait pas de sens sur le repli DCT")
    phash = PerceptualHash(n_bits=HASH_BITS, backbone=dino).to(DEVICE).eval()
    files, _ = liste_fichiers(args.corpus, args.n_images, args.seed)
    log(f"{len(files)} images, k_max={args.k_max}, marge={args.marge}")

    cm = CipherMarkWam(wam=wam, phash=phash, keys=CipherMarkKeys.random(),
                       cfg=CipherMarkConfig(n_bits=nbits, max_fixed_point_iters=args.k_max),
                       registry=TraceRegistry())

    K = args.k_max
    d_exact = np.zeros((len(files), K), dtype=np.int32)   # distance au tour k
    d_marge = np.zeros((len(files), K), dtype=np.int32)
    n_fiables = np.zeros((len(files), K), dtype=np.int32)
    t0 = time.time()
    for b0 in range(0, len(files), args.batch):
        lot = files[b0:b0 + args.batch]
        imgs = charge_lot(lot, img_size)
        ids = cm._allocate_ids(len(lot))
        h_bits, h_p = hash_et_projections(phash, imgs)        # image non marquee
        for k in range(K):
            h_bytes = [np.packbits(b, bitorder="big").tobytes() for b in h_bits]
            omega = cm._omega_bits_for(h_bytes, ids).to(imgs.device)
            imgs_w = cm.wam.embed(imgs, msgs=omega, **cm._batch_kwargs())["imgs_w"]
            n_bits, n_p = hash_et_projections(phash, imgs_w)
            diff = n_bits != h_bits
            fiable = (np.abs(n_p) >= args.marge) & (np.abs(h_p) >= args.marge)
            d_exact[b0:b0 + len(lot), k] = diff.sum(axis=1)
            d_marge[b0:b0 + len(lot), k] = (diff & fiable).sum(axis=1)
            n_fiables[b0:b0 + len(lot), k] = fiable.sum(axis=1)
            h_bits, h_p = n_bits, n_p                           # tour suivant
        fait = b0 + len(lot)
        if (b0 // args.batch) % 5 == 0 or fait == len(files):
            ec = time.time() - t0
            log(f"{fait}/{len(files)}  reste ~{ec / fait * (len(files) - fait) / 60:.0f} min")

    def bilan(d):
        conv = d == 0
        premier = np.where(conv.any(axis=1), conv.argmax(axis=1) + 1, 0)   # 0 = jamais
        return {
            "fraction_convergee_au_tour_k": [float(conv[:, :k + 1].any(axis=1).mean()) for k in range(K)],
            "fraction_convergee_en_3_tours": float(conv[:, :3].any(axis=1).mean()),
            "tour_moyen_si_converge": float(premier[premier > 0].mean()) if (premier > 0).any() else None,
            "distance_mediane_par_tour": [float(np.median(d[:, k])) for k in range(K)],
            "distance_moyenne_par_tour": [float(d[:, k].mean()) for k in range(K)],
        }

    res = {"n_images": len(files), "k_max": K, "marge": args.marge, "hash_bits": HASH_BITS,
           "critere_exact": bilan(d_exact), "critere_avec_marge": bilan(d_marge),
           "bits_fiables_moyens_par_tour": [float(n_fiables[:, k].mean()) for k in range(K)]}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    log(json.dumps({k: res[k] for k in ("critere_exact", "critere_avec_marge")}, indent=1))
    log(f"ecrit dans {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
