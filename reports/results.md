# Sonuçlar

Günlük k = 10. `precision_at_k` günlük top-k'deki fraud oranının gün ortalaması; `ceiling` aynı metriğin ulaşılabilir tavanı (`min(1, F_d/k)` ortalaması). `recall_*` senaryonun siparişlerinden günlük top-k'ye girenlerin oranı; `alarm_*` meşru aykırı siparişlerden top-k'ye girenlerin oranı (düşük iyi).

## Faz 1 — test1 (2018-05-01 – 2018-06-14): S1, S3, S4

### Genel

| model | precision_at_k | ceiling | device_precision_at_k | pr_auc |
|---|---:|---:|---:|---:|
| rule | 0.304 | 0.498 | 0.280 | 0.400 |
| iforest | 0.402 | 0.498 | 0.320 | 0.628 |
| lgbm | 0.498 | 0.498 | 0.409 | 0.998 |
| ensemble | 0.482 | 0.498 | 0.407 | 0.802 |

### Senaryo bazında recall@k

| model | price_anomaly | account_takeover | bulk_resale | camouflaged | plain |
|---|---:|---:|---:|---:|---:|
| rule | 0.784 | 0.600 | 0.397 | 0.392 | 0.762 |
| iforest | 0.405 | 1.000 | 0.968 | 0.794 | 0.800 |
| lgbm | 1.000 | 1.000 | 0.952 | 1.000 | 0.977 |
| ensemble | 0.946 | 0.956 | 0.968 | 0.938 | 0.969 |

### Meşru aykırı yanlış alarm oranı

| model | hn_bulk | hn_device_change | hn_gift | hn_traveler |
|---|---:|---:|---:|---:|
| rule | 1.000 | 0.057 | 0.205 | 0.269 |
| iforest | 0.977 | 0.429 | 0.538 | 0.808 |
| lgbm | 0.205 | 0.086 | 0.205 | 0.231 |
| ensemble | 0.977 | 0.143 | 0.308 | 0.462 |

## Faz 2 — test2 (2018-06-15 – 2018-08-31): S1, S3, S4, S2 ve görülmemiş S5

### Genel

| model | precision_at_k | ceiling | device_precision_at_k | pr_auc |
|---|---:|---:|---:|---:|
| rule | 0.417 | 0.668 | 0.345 | 0.449 |
| iforest | 0.542 | 0.668 | 0.404 | 0.724 |
| lgbm | 0.592 | 0.668 | 0.481 | 0.874 |
| ensemble | 0.628 | 0.668 | 0.491 | 0.856 |

### Senaryo bazında recall@k

| model | price_anomaly | coupon_abuse | account_takeover | bulk_resale | card_testing | camouflaged | plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| rule | 0.715 | 0.937 | 0.609 | 0.593 | 0.000 | 0.399 | 0.872 |
| iforest | 0.277 | 0.825 | 0.897 | 0.956 | 0.816 | 0.677 | 0.773 |
| lgbm | 0.977 | 1.000 | 0.983 | 0.876 | 0.023 | 0.955 | 0.961 |
| ensemble | 0.823 | 0.952 | 0.868 | 0.920 | 0.782 | 0.803 | 0.933 |

### Meşru aykırı yanlış alarm oranı

| model | hn_bulk | hn_device_change | hn_gift | hn_traveler |
|---|---:|---:|---:|---:|
| rule | 1.000 | 0.032 | 0.214 | 0.305 |
| iforest | 0.969 | 0.206 | 0.607 | 0.593 |
| lgbm | 0.200 | 0.095 | 0.250 | 0.136 |
| ensemble | 0.938 | 0.095 | 0.375 | 0.322 |
