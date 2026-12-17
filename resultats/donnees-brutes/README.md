# Données brutes citées en annexe du mémoire

Ces fichiers sont produits par les scripts de `scripts/ciphermark/`. Le
dossier `runs/` étant exclu du dépôt, ils sont versionnés ici.

| Fichier | Mesure | Script |
|---|---|---|
| `crypto_5M_six_largeurs/crypto_{16,32,64,96,128,256}bits.json`, `bilan.txt` | Noyau cryptographique, 5 000 000 tirages par largeur | `eval_crypto_grande_echelle.py` |
| `attaques_actives_5000.json` | Quatre attaques actives, 5 000 images, modèle de référence | `eval_attaques_actives.py` |
| `mesure_derive_hash_5000.json` | Dérive du hash perceptuel sous distorsion, 5 000 images | `mesure_derive_hash.py` |
| `mesure_collisions_hash_5000.json` | Collisions et séparation du hash, 5 000 scènes COCO | `mesure_collisions_hash.py` |
| `chaine_crypto_100/resultats.json` | Chaîne générative, 100 générations, un couple (d_tag, d_hash) par image | `chaine_distseal_omega_variable.py` |
| `sse_64bits/resultats.json`, `run.log` | Ablation du projecteur hessien, modèle à 64 bits | `sse_hessian_experiment.py` |
| `complements_distseal/A_transfo_*` | Transformations supplémentaires (retournement, teinte, saturation, niveaux de gris, combinées), 1 000 images par canal | `eval_complements_distseal.py --mode transfo` |
| `complements_distseal/B_fid.json`, `.log` | FID relatif, 500 générations U-ViT, décodeur d'origine / affiné sans Ω / avec Ω | `eval_complements_distseal.py --mode fid` |
| `complements_distseal/C_lora_lr{1e-5,1e-4}.json`, `.log` | Réaffinage LoRA du décodeur conditionné, 2 500 pas | `eval_complements_distseal.py --mode lora` |
| `complements_distseal/D_exemples_v2/resultats.json`, `D_exemples_v2.log` | Quatre générations avec et sans Ω (figure d'exemples) | `eval_complements_distseal.py --mode exemples` |
| `controle_par_image/par_image_point10.csv`, `volet_a_pixel_point10.json` | Contrôle image par image (d_Ω, d_hash, τ, ancien critère RS, verdict), 5 000 images × 3 conditions | `eval_recovery_robustness.py --par-image` |
| `point_fixe/point_fixe_marge.json` | Convergence de la boucle de point fixe, critère exact et marge \|p\| ≥ 0,03, 500 images | `mesure_point_fixe_marge.py` |
| `latence_cpu/mesure_latence_cpu.json` | Latence sur CPU (i5-1135G7), 50 images | `mesure_latence.py` |
| `v3_recadrage/passives_phaseK{,_hflip}.json` | Chaîne complète avec extracteur réentraîné au recadrage (et au retournement), 5 000 images | `eval_recovery_robustness.py` |
| `v3_recadrage/attaques_actives_{phaseK,reference}.json` | Quatre attaques actives, 5 000 paires d'un corpus disjoint de tout entraînement (val2017 + test2017[24000:29000]) | `eval_attaques_actives.py` |
| `v3_fidelite/fidelite_{D512_v2,N3_pas1000,N3_pas2000}.json` | Fidélité au décodeur d'origine (PSNR, SSIM, LPIPS, FID relatif, précision), 500 générations. Le checkpoint nommé `phaseN3_pas1250.pt` dans le champ `conditionneur` est celui du pas 1000 (sauvegarde tous les 1000 pas). | `mesure_fidelite_decodeur.py` |
| `v3_fidelite/exemples_{D512_v2,N3_pas2000}/` | Quatre générations avec et sans Ω, figure 3.2 de la version 3 | `eval_complements_distseal.py --mode exemples` |
| `v3_graines/graine{2,3}/` | Répétition de la configuration 5 du décodeur conditionné (40 000 pas) sur deux graines supplémentaires : courbe de précision de validation (`valid_bit_acc.csv`, pas;précision), configuration et journal. Configurations d'entraînement : `configs/training/ciphermark/phaseD_long_graine{1,2}.yaml` (`seed` 1 et 2, `watermarker_seed` 43 et 44). Moyenne des 5 dernières validations : 0,9881 et 0,9861 ; avec l'exécution d'origine (0,9872), 0,987 ± 0,001. | `distill.py config=...` |
| `force_tatouage/force_tatouage.json` | Compromis qualité / robustesse du tatoueur pixel 64 bits de référence, sans réentraînement : facteur appliqué à `scaling_w` au seul marquage (1,0 à 0,25), 200 images de `corpus-coco-5000`. Par force : PSNR, SSIM, précision par bit et part des témoins à au plus 6 bits faux, sans attaque, sous JPEG Q=50 et Q=30, bruit 0,05 et recadrage 0,9. | `mesure_force_tatouage.py` |

Le verdict complet de la chaîne générative se recalcule ainsi :

```python
import json
r = json.load(open("chaine_crypto_100/resultats.json"))["resultats"]
print(sum(x["crypto"]["d_tag"] <= 6 and x["crypto"]["d_hash"] <= 69 for x in r))  # 97
```
