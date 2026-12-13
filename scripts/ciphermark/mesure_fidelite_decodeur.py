#!/usr/bin/env python3
"""
V3, tache 2 : fidelite du decodeur conditionne face au decodeur d'ORIGINE.

Pour N latents generes par le U-ViT (memes graines pour chaque checkpoint), on
decode trois fois : decodeur d'origine (x_o), decodeur affine sans Omega (x_n),
decodeur affine avec Omega (x_w). On rapporte, pour x_w :
  - PSNR, SSIM, LPIPS face a x_o (fidelite au decodeur d'origine, la cible N3)
  - PSNR face a x_n (la mesure de la figure 3.2 de la version 2)
  - FID relatif x_o contre x_w
  - bit_acc d'Omega relu par l'extracteur

Usage :
  PYTHONPATH=deps:. python3 scripts/ciphermark/mesure_fidelite_decodeur.py \
      --conditionneur CKPT --watermarker base_64bits.pth --n-images 1000 --out f.json
"""
import argparse
import json
import time

import numpy as np
import torch

from scripts.ciphermark.eval_complements_distseal import (
    DEVICE, charge_diffusion, charge_extracteur, ecrit, genere_latent, lit_bits, vers01)


def log(m):
    print(f"[fidelite] {time.strftime('%H:%M:%S')} {m}", flush=True)


def psnr(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-12)
    return 10 * torch.log10(1.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditionneur", required=True)
    ap.add_argument("--watermarker", required=True)
    ap.add_argument("--n-images", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import lpips
    from pytorch_msssim import ssim
    from torchmetrics.image.fid import FrechetInceptionDistance

    wam, kw, nbits, img_size = charge_extracteur(args.watermarker)
    mod, ae, ae_origine, cond = charge_diffusion(args.conditionneur, nbits, garder_origine=True)
    diff, echelle = mod.diffusion_model, mod.scaling_factor
    perc = lpips.LPIPS(net="alex").to(DEVICE).eval()
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(DEVICE)

    g = torch.Generator(device=DEVICE).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    acc = {"psnr_vs_origine": [], "ssim_vs_origine": [], "lpips_vs_origine": [],
           "psnr_vs_sans_omega": []}
    err, n, t0 = 0, 0, time.time()
    while n < args.n_images:
        B = min(args.batch, args.n_images - n)
        etiq = torch.as_tensor(rng.integers(0, 1000, B), device=DEVICE)
        nulle = torch.full((B,), 1000, device=DEVICE)
        omega = torch.as_tensor(rng.integers(0, 2, (B, nbits)), device=DEVICE)
        latent = genere_latent(diff, etiq, nulle, g, echelle)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            x_o = vers01(ae_origine.decode(latent))
            x_n = vers01(ae.decode(latent))
            with cond.omega(omega):
                x_w = vers01(ae.decode(latent))
        x_o, x_n, x_w = x_o.float(), x_n.float(), x_w.float()
        with torch.no_grad():
            acc["psnr_vs_origine"] += psnr(x_w, x_o).tolist()
            acc["psnr_vs_sans_omega"] += psnr(x_w, x_n).tolist()
            acc["ssim_vs_origine"] += ssim(x_w, x_o, data_range=1.0, size_average=False).tolist()
            acc["lpips_vs_origine"] += perc(x_w * 2 - 1, x_o * 2 - 1).flatten().tolist()
        fid.update(x_o, real=True)
        fid.update(x_w, real=False)
        err += int((lit_bits(wam, kw, x_w, nbits, img_size) != omega.to(torch.uint8)).sum())
        n += B
        if (n // B) % 25 == 0 or n == args.n_images:
            log(f"{n}/{args.n_images}  reste ~{(time.time() - t0) / n * (args.n_images - n) / 60:.0f} min")
    res = {"conditionneur": args.conditionneur, "n_images": args.n_images,
           "fid_relatif_origine_vs_tatoue": float(fid.compute()),
           "bit_acc": 1 - err / (args.n_images * nbits)}
    for k, v in acc.items():
        v = np.asarray(v)
        res[k] = {"moyenne": float(v.mean()), "mediane": float(np.median(v)),
                  "min": float(v.min()), "max": float(v.max())}
    ecrit(args.out, res)
    log(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
