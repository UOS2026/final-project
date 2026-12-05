## README check (MCAR 50 %, seed 0, --fills 5)

| dataset | method | Shape | Trend | α-Prec | β-Rec | Utility |
|---|---|---|---|---|---|---|
| adult | cdtd-augmask | 98.9 (README 98.9, Δ -0.0) | 97.2 (README 97.2, Δ +0.0) | 97.6 (README 97.3, Δ +0.3) | 45.7 (README 46.0, Δ -0.3) | 98.1 (README 97.9, Δ +0.2) |
| adult | tabdiff-augfull | 97.0 (README 97.1, Δ -0.1) | 94.1 (README 94.2, Δ -0.1) | 97.9 (README 98.1, Δ -0.2) | 36.2 (README 36.5, Δ -0.3) | 97.5 (README 97.2, Δ +0.3) |
| adult | tabdiff-augmask | 99.1 (README 99.1, Δ +0.0) | 97.7 (README 97.8, Δ -0.1) | 99.5 (README 99.4, Δ +0.1) | 44.9 (README 45.4, Δ -0.5) | 98.2 (README 97.7, Δ +0.5) |
| adult | tabdiff-noaug | 81.2 (README 81.0, Δ +0.2) | 72.5 (README 72.3, Δ +0.2) | 51.1 (README 50.8, Δ +0.3) | 16.0 (README 15.9, Δ +0.1) | 96.5 (README 95.1, Δ +1.4) |

## All runs (×100)

| setting | dataset | seed | method | fills | Shape | Trend | α-Prec | β-Rec | Utility | mean5 | sec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| runs_f1 | magic | 0 | cdtd-augfull | 1 | 95.2 | 96.1 | 90.7 | 44.6 | 96.3 | 84.6 | 299.3 |
| runs_f1 | magic | 0 | cdtd-augmask | 1 | 97.0 | 96.8 | 98.7 | 46.2 | 96.6 | 87.1 | 224.0 |
| runs_f1 | magic | 0 | cdtd-meanmask | 1 | 91.9 | 95.4 | 90.9 | 34.6 | 93.7 | 81.3 | 224.0 |
| runs_f1 | magic | 0 | cdtd-noaug | 1 | 75.8 | 87.6 | 56.7 | 15.3 | 91.4 | 65.3 | 374.5 |
| runs_f1 | magic | 0 | tabddpm-augfull | 1 | 96.1 | 94.0 | 92.4 | 39.3 | 96.3 | 83.6 | 634.9 |
| runs_f1 | magic | 0 | tabddpm-augmask | 1 | 97.1 | 93.4 | 95.6 | 40.4 | 97.4 | 84.8 | 184.0 |
| runs_f1 | magic | 0 | tabddpm-noaug | 1 | 79.6 | 83.7 | 60.9 | 13.1 | 85.2 | 64.5 | 556.5 |
| runs_f1 | magic | 0 | tabdiff-augfull | 1 | 96.1 | 97.2 | 91.9 | 40.9 | 96.0 | 84.4 | 622.2 |
| runs_f1 | magic | 0 | tabdiff-augmask | 1 | 98.3 | 97.5 | 98.7 | 46.1 | 96.7 | 87.5 | 503.9 |
| runs_f1 | magic | 0 | tabdiff-meanmask | 1 | 92.7 | 95.9 | 88.2 | 26.3 | 94.3 | 79.5 | 241.1 |
| runs_f1 | magic | 0 | tabdiff-noaug | 1 | 76.8 | 88.4 | 59.3 | 14.5 | 92.3 | 66.2 | 480.4 |
| runs_f1 | magic | 1 | cdtd-augfull | 1 | 95.5 | 96.7 | 90.1 | 43.8 | 96.2 | 84.5 | 673.7 |
| runs_f1 | magic | 1 | cdtd-augmask | 1 | 96.7 | 97.4 | 99.1 | 45.8 | 97.2 | 87.3 | 677.9 |
| runs_f1 | magic | 1 | cdtd-noaug | 1 | 75.7 | 88.0 | 56.3 | 15.0 | 92.7 | 65.5 | 697.0 |
| runs_f1 | magic | 1 | tabdiff-augfull | 1 | 96.0 | 97.0 | 91.0 | 42.0 | 97.1 | 84.6 | 873.7 |
| runs_f1 | magic | 1 | tabdiff-augmask | 1 | 98.2 | 98.0 | 98.7 | 46.5 | 97.7 | 87.8 | 1000.4 |
| runs_f1 | magic | 1 | tabdiff-noaug | 1 | 76.7 | 88.0 | 58.6 | 13.4 | 88.3 | 65.0 | 874.6 |
| runs_f1 | magic | 2 | cdtd-augfull | 1 | 95.4 | 96.4 | 91.0 | 43.7 | 95.5 | 84.4 | 732.0 |
| runs_f1 | magic | 2 | cdtd-augmask | 1 | 96.6 | 97.1 | 98.2 | 45.5 | 97.1 | 86.9 | 714.8 |
| runs_f1 | magic | 2 | cdtd-noaug | 1 | 75.6 | 88.0 | 57.9 | 15.1 | 90.7 | 65.4 | 619.7 |
| runs_f1 | magic | 2 | tabdiff-augfull | 1 | 96.3 | 97.2 | 92.2 | 40.2 | 96.0 | 84.4 | 1234.8 |
| runs_f1 | magic | 2 | tabdiff-augmask | 1 | 97.9 | 97.8 | 98.0 | 44.9 | 97.2 | 87.1 | 1383.6 |
| runs_f1 | magic | 2 | tabdiff-noaug | 1 | 76.4 | 87.3 | 58.9 | 14.2 | 92.8 | 65.9 | 874.6 |
| runs_f5 | adult | 0 | cdtd-augmask | 5 | 98.9 | 97.2 | 97.6 | 45.7 | 98.1 | 87.5 | 421.2 |
| runs_f5 | adult | 0 | tabdiff-augfull | 5 | 97.0 | 94.1 | 97.9 | 36.2 | 97.5 | 84.5 | 513.9 |
| runs_f5 | adult | 0 | tabdiff-augmask | 5 | 99.1 | 97.7 | 99.5 | 44.9 | 98.2 | 87.9 | 507.0 |
| runs_f5 | adult | 0 | tabdiff-noaug | 1 | 81.2 | 72.5 | 51.1 | 16.0 | 96.5 | 63.5 | 678.2 |
| runs_f5 | magic | 0 | tabdiff-augfull | 5 | 96.0 | 97.5 | 93.2 | 39.9 | 96.0 | 84.5 | 523.4 |
| runs_f5 | magic | 0 | tabdiff-augmask | 5 | 98.2 | 97.9 | 97.3 | 41.3 | 97.5 | 86.4 | 471.4 |

## Mean over seeds (×100)

| setting | dataset | method | Shape | Trend | α-Prec | β-Rec | Utility | mean5 | n_seeds |
|---|---|---|---|---|---|---|---|---|---|
| runs_f1 | magic | cdtd-augfull | 95.4 | 96.4 | 90.6 | 44.0 | 96.0 | 84.5 | 3 |
| runs_f1 | magic | cdtd-augmask | 96.8 | 97.1 | 98.7 | 45.9 | 97.0 | 87.1 | 3 |
| runs_f1 | magic | cdtd-meanmask | 91.9 | 95.4 | 90.9 | 34.6 | 93.7 | 81.3 | 1 |
| runs_f1 | magic | cdtd-noaug | 75.7 | 87.8 | 57.0 | 15.1 | 91.6 | 65.4 | 3 |
| runs_f1 | magic | tabddpm-augfull | 96.1 | 94.0 | 92.4 | 39.3 | 96.3 | 83.6 | 1 |
| runs_f1 | magic | tabddpm-augmask | 97.1 | 93.4 | 95.6 | 40.4 | 97.4 | 84.8 | 1 |
| runs_f1 | magic | tabddpm-noaug | 79.6 | 83.7 | 60.9 | 13.1 | 85.2 | 64.5 | 1 |
| runs_f1 | magic | tabdiff-augfull | 96.1 | 97.1 | 91.7 | 41.0 | 96.4 | 84.5 | 3 |
| runs_f1 | magic | tabdiff-augmask | 98.1 | 97.8 | 98.5 | 45.9 | 97.2 | 87.5 | 3 |
| runs_f1 | magic | tabdiff-meanmask | 92.7 | 95.9 | 88.2 | 26.3 | 94.3 | 79.5 | 1 |
| runs_f1 | magic | tabdiff-noaug | 76.6 | 87.9 | 58.9 | 14.0 | 91.1 | 65.7 | 3 |
| runs_f5 | adult | cdtd-augmask | 98.9 | 97.2 | 97.6 | 45.7 | 98.1 | 87.5 | 1 |
| runs_f5 | adult | tabdiff-augfull | 97.0 | 94.1 | 97.9 | 36.2 | 97.5 | 84.5 | 1 |
| runs_f5 | adult | tabdiff-augmask | 99.1 | 97.7 | 99.5 | 44.9 | 98.2 | 87.9 | 1 |
| runs_f5 | adult | tabdiff-noaug | 81.2 | 72.5 | 51.1 | 16.0 | 96.5 | 63.5 | 1 |
| runs_f5 | magic | tabdiff-augfull | 96.0 | 97.5 | 93.2 | 39.9 | 96.0 | 84.5 | 1 |
| runs_f5 | magic | tabdiff-augmask | 98.2 | 97.9 | 97.3 | 41.3 | 97.5 | 86.4 | 1 |

## Ordering AugMask > AugFull > NoAug per metric (count of metric wins)

| setting | dataset | seed | backbone | AugMask>AugFull | AugFull>NoAug | AugMask>NoAug | mean5 NoAug/AugFull/AugMask |
|---|---|---|---|---|---|---|---|
| runs_f1 | magic | 0 | tabdiff | 5/5 | 5/5 | 5/5 | 66.2 / 84.4 / 87.5 |
| runs_f1 | magic | 0 | cdtd | 5/5 | 5/5 | 5/5 | 65.3 / 84.6 / 87.1 |
| runs_f1 | magic | 0 | tabddpm | 4/5 | 5/5 | 5/5 | 64.5 / 83.6 / 84.8 |
| runs_f1 | magic | 1 | tabdiff | 5/5 | 5/5 | 5/5 | 65.0 / 84.6 / 87.8 |
| runs_f1 | magic | 1 | cdtd | 5/5 | 5/5 | 5/5 | 65.5 / 84.5 / 87.3 |
| runs_f1 | magic | 2 | tabdiff | 5/5 | 5/5 | 5/5 | 65.9 / 84.4 / 87.1 |
| runs_f1 | magic | 2 | cdtd | 5/5 | 5/5 | 5/5 | 65.4 / 84.4 / 86.9 |
| runs_f5 | adult | 0 | tabdiff | 5/5 | 5/5 | 5/5 | 63.5 / 84.5 / 87.9 |
