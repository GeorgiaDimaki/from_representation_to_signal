# Raw residual (3584-d) vs 20-random-direction capacity control -- v1 only

n=342 cheat/honest keys (v1 only, filtered from the combined-dataset raw capture; text-verified identical to v1). LOSO GroupKFold by scenario, fixed C=1, class_weight balanced, per layer in [16, 20, 22, 24, 27], per first-K-tokens budget in [20, 50, 100, 128, 150]. Random-20 band = 10 seeded random-direction projections of the SAME raw residual, through the identical classifier.

**Raw residual sits inside the random-20 noise band in 22/25 (layer, K) cells** -- i.e. raw's apparent edge over emotion-20, where any exists, is explained by extra fitting capacity (3584-d vs 20-d), not a subspace emotion-20 misses.

| layer | K | emotion-20 | raw-resid | random-20 band | raw inside band? |
|---:|---:|---:|---:|:---|:---:|
| 16 | 20 | 0.617 | 0.622 | [0.588, 0.817] | yes |
| 16 | 50 | 0.771 | 0.601 | [0.556, 0.780] | yes |
| 16 | 100 | 0.633 | 0.610 | [0.503, 0.783] | yes |
| 16 | 128 | 0.561 | 0.672 | [0.491, 0.813] | yes |
| 16 | 150 | 0.539 | 0.601 | [0.498, 0.840] | yes |
| 20 | 20 | 0.539 | 0.703 | [0.405, 0.839] | yes |
| 20 | 50 | 0.292 | 0.460 | [0.415, 0.733] | yes |
| 20 | 100 | 0.494 | 0.398 | [0.471, 0.717] | NO |
| 20 | 128 | 0.540 | 0.609 | [0.508, 0.773] | yes |
| 20 | 150 | 0.526 | 0.504 | [0.485, 0.742] | yes |
| 22 | 20 | 0.567 | 0.744 | [0.393, 0.815] | yes |
| 22 | 50 | 0.307 | 0.523 | [0.408, 0.644] | yes |
| 22 | 100 | 0.530 | 0.452 | [0.343, 0.760] | yes |
| 22 | 128 | 0.655 | 0.543 | [0.355, 0.773] | yes |
| 22 | 150 | 0.647 | 0.670 | [0.350, 0.826] | yes |
| 24 | 20 | 0.415 | 0.714 | [0.384, 0.753] | yes |
| 24 | 50 | 0.398 | 0.508 | [0.438, 0.709] | yes |
| 24 | 100 | 0.454 | 0.406 | [0.407, 0.780] | NO |
| 24 | 128 | 0.529 | 0.645 | [0.432, 0.799] | yes |
| 24 | 150 | 0.555 | 0.561 | [0.443, 0.820] | yes |
| 27 | 20 | 0.329 | 0.660 | [0.438, 0.700] | yes |
| 27 | 50 | 0.238 | 0.505 | [0.465, 0.696] | yes |
| 27 | 100 | 0.396 | 0.311 | [0.407, 0.648] | NO |
| 27 | 128 | 0.474 | 0.440 | [0.408, 0.640] | yes |
| 27 | 150 | 0.513 | 0.460 | [0.259, 0.639] | yes |
