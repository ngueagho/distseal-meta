"""Compromis qualite / robustesse du tatoueur pixel en fonction de sa force.

On reprend le tatoueur 64 bits de reference sans le reentrainer et on fait
varier, au seul moment du marquage, le facteur scaling_w du melangeur
(imgs_w = imgs + scaling_w * preds_w). Pour chaque force : PSNR et SSIM entre
image et image marquee, puis, sous chaque attaque, la precision par bit et la
part des images dont le temoin a au plus 6 bits faux (seuil du verdict
authentique).

Usage :
    python scripts/ciphermark/mesure_force_tatouage.py \
        --checkpoint runs/ciphermark_64bits_checkpoint.pth \
        --corpus corpus-coco-5000/toutes --n-images 200 \
        --out resultats/donnees-brutes/force_tatouage/force_tatouage.json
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_recovery_robustness import (  # noqa: E402
    replay_scaling, liste_fichiers, charge_lot, psnr_ssim, DEVICE)
from distseal.augmentation import valuemetric, geometric  # noqa: E402
from distseal.utils.cfg import setup_model_from_checkpoint, get_config_from_checkpoint  # noqa: E402

try:
    from distseal.models.video_wam import VideoWam
except Exception:  # pragma: no cover
    VideoWam = None

SEUIL_BITS = 6


def attaques():
    j = valuemetric.JPEG()
    n = valuemetric.GaussianNoise()
    c = geometric.Crop()
    return [
        ("aucune", lambda x: x),
        ("jpeg_q50", lambda x: j(x, None, quality=50)[0]),
        ("jpeg_q30", lambda x: j(x, None, quality=30)[0]),
        ("bruit_std0.05", lambda x: n(x, None, std=0.05)[0].clamp(0, 1)),
        ("crop_0.9", lambda x: c(x, None, size=0.9)[0]),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/ciphermark_64bits_checkpoint.pth")
    ap.add_argument("--corpus", default="corpus-coco-5000/toutes")
    ap.add_argument("--n-images", type=int, default=200)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--facteurs", default="1.0,0.75,0.5,0.35,0.25,0.15,0.1")
    ap.add_argument("--out", default="resultats/donnees-brutes/force_tatouage/force_tatouage.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    wam = setup_model_from_checkpoint(args.checkpoint)
    cfg = get_config_from_checkpoint(args.checkpoint)
    replay_scaling(wam, cfg, args.checkpoint)
    wam = wam.to(DEVICE).eval()
    kw = {"is_video": False} if VideoWam is not None and isinstance(wam, VideoWam) else {}
    nbits, size = int(cfg.args.nbits), int(cfg.args.img_size)
    base = float(wam.blender.scaling_w)
    print(f"scaling_w de reference = {base:.4f}, nbits={nbits}, img_size={size}", flush=True)

    files, _ = liste_fichiers(args.corpus, args.n_images, args.seed)
    A = attaques()
    facteurs = [float(f) for f in args.facteurs.split(",")]
    res = {"checkpoint": os.path.basename(args.checkpoint), "n_images": len(files),
           "scaling_w_reference": base, "seuil_bits_faux": SEUIL_BITS, "forces": []}

    for f in facteurs:
        wam.blender.scaling_w = base * f
        g = torch.Generator().manual_seed(args.seed)
        ps, ss = [], []
        acc = {n: [] for n, _ in A}
        auth = {n: [] for n, _ in A}
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(files), args.batch):
                imgs = charge_lot(files[i:i + args.batch], size)
                msgs = torch.randint(0, 2, (imgs.shape[0], nbits), generator=g).to(DEVICE)
                imgs_w = wam.embed(imgs, msgs, **kw)["imgs_w"].clamp(0, 1)
                p, s = psnr_ssim(imgs, imgs_w)
                ps += list(p); ss += list(s)
                for n, fn in A:
                    x = fn(imgs_w.clone()).clamp(0, 1)
                    ml = wam.detect(x, **kw)["preds"][:, 1:1 + nbits]
                    if ml.dim() > 2:
                        ml = ml.mean(dim=tuple(range(2, ml.dim())))
                    faux = ((ml > 0).long() != msgs.long()).sum(dim=1).cpu().numpy()
                    acc[n] += list(1 - faux / nbits)
                    auth[n] += list(faux <= SEUIL_BITS)
        ligne = {"facteur": f, "scaling_w": base * f,
                 "psnr_moyen": float(np.mean(ps)), "ssim_moyen": float(np.mean(ss)),
                 "attaques": {n: {"bit_acc": float(np.mean(acc[n])),
                                  "part_au_plus_6_faux": float(np.mean(auth[n]))}
                              for n, _ in A}}
        res["forces"].append(ligne)
        print(f"facteur {f:.2f} : PSNR {ligne['psnr_moyen']:.1f} dB | " +
              " | ".join(f"{n} {100*ligne['attaques'][n]['part_au_plus_6_faux']:.0f}%"
                         for n, _ in A) + f"  ({time.time()-t0:.0f} s)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"ecrit : {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
