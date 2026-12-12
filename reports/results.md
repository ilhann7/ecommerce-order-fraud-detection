# Sonuçlar

Günlük k = 10. `precision_at_k` günlük top-k'deki fraud oranının gün ortalaması; `ceiling` aynı metriğin ulaşılabilir tavanı (`min(1, F_d/k)` ortalaması). `recall_*` senaryonun siparişlerinden günlük top-k'ye girenlerin oranı; `alarm_*` meşru aykırı siparişlerden top-k'ye girenlerin oranı (düşük iyi).

## Faz 1 — test1 (2018-05-01 – 2018-06-14): S1, S3, S4

### Genel

| model | precision_at_k | ceiling | device_precision_at_k | pr_auc |
|---|---:|---:|---:|---:|
| rule | 0.467 | 0.553 | 0.420 | 0.699 |
| iforest | 0.478 | 0.553 | 0.376 | 0.768 |
| lgbm | 0.553 | 0.553 | 0.447 | 1.000 |
| ensemble | 0.540 | 0.553 | 0.433 | 0.877 |

### Senaryo bazında recall@k

| model | price_anomaly | account_takeover | bulk_resale |
|---|---:|---:|---:|
| rule | 0.932 | 0.991 | 0.460 |
| iforest | 0.390 | 0.940 | 0.954 |
| lgbm | 1.000 | 0.983 | 0.874 |
| ensemble | 0.932 | 0.914 | 0.943 |

### Meşru aykırı yanlış alarm oranı

| model | hn_bulk | hn_device_change | hn_gift | hn_traveler |
|---|---:|---:|---:|---:|
| rule | 1.000 | 0.000 | 0.233 | 0.324 |
| iforest | 1.000 | 0.192 | 0.744 | 0.730 |
| lgbm | 0.250 | 0.115 | 0.279 | 0.243 |
| ensemble | 1.000 | 0.115 | 0.442 | 0.514 |

## Faz 2 — test2 (2018-06-15 – 2018-08-31): S1, S3, S4, S2 ve görülmemiş S5

### Genel

| model | precision_at_k | ceiling | device_precision_at_k | pr_auc |
|---|---:|---:|---:|---:|
| rule | 0.588 | 0.727 | 0.497 | 0.580 |
| iforest | 0.610 | 0.727 | 0.464 | 0.786 |
| lgbm | 0.667 | 0.727 | 0.526 | 0.887 |
| ensemble | 0.683 | 0.727 | 0.526 | 0.900 |

### Senaryo bazında recall@k

| model | price_anomaly | coupon_abuse | account_takeover | bulk_resale | card_testing |
|---|---:|---:|---:|---:|---:|
| rule | 0.841 | 0.831 | 0.994 | 0.564 | 0.000 |
| iforest | 0.451 | 0.518 | 0.828 | 0.915 | 0.727 |
| lgbm | 0.956 | 0.964 | 0.948 | 0.830 | 0.060 |
| ensemble | 0.788 | 0.771 | 0.730 | 0.894 | 0.700 |

### Meşru aykırı yanlış alarm oranı

| model | hn_bulk | hn_device_change | hn_gift | hn_traveler |
|---|---:|---:|---:|---:|
| rule | 1.000 | 0.034 | 0.240 | 0.315 |
| iforest | 0.859 | 0.155 | 0.440 | 0.685 |
| lgbm | 0.094 | 0.052 | 0.160 | 0.167 |
| ensemble | 0.766 | 0.034 | 0.220 | 0.389 |
