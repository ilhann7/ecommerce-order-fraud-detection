# Sonuçlar

Günlük k = 10. `precision_at_k` günlük top-k'deki fraud oranının gün ortalaması; `ceiling` aynı metriğin ulaşılabilir tavanı (`min(1, F_d/k)` ortalaması). `recall_*` senaryonun siparişlerinden günlük top-k'ye girenlerin oranı; `alarm_*` meşru aykırı siparişlerden top-k'ye girenlerin oranı (düşük iyi).

## Faz 1 — test1 (2018-05-01 – 2018-06-14): S1, S3, S4

### Genel

| model | precision_at_k | ceiling | device_precision_at_k | pr_auc |
|---|---:|---:|---:|---:|
| rule | 0.336 | 0.513 | 0.291 | 0.486 |
| iforest | 0.387 | 0.513 | 0.271 | 0.694 |
| lgbm | 0.507 | 0.513 | 0.380 | 0.956 |

### Senaryo bazında recall@k

| model | price_anomaly | account_takeover | bulk_resale |
|---|---:|---:|---:|
| rule | 0.467 | 1.000 | 0.409 |
| iforest | 0.150 | 0.941 | 0.914 |
| lgbm | 0.983 | 1.000 | 0.903 |

### Meşru aykırı yanlış alarm oranı

| model | hn_bulk | hn_device_change | hn_gift | hn_traveler |
|---|---:|---:|---:|---:|
| rule | 1.000 | 0.000 | 0.182 | 0.372 |
| iforest | 0.921 | 0.118 | 0.515 | 0.721 |
| lgbm | 0.000 | 0.000 | 0.000 | 0.093 |

## Faz 2 — test2 (2018-06-15 – 2018-08-31): S1, S3, S4, S2 ve görülmemiş S5

### Genel

| model | precision_at_k | ceiling | device_precision_at_k | pr_auc |
|---|---:|---:|---:|---:|
| rule | 0.478 | 0.746 | 0.386 | 0.510 |
| iforest | 0.595 | 0.746 | 0.408 | 0.750 |
| lgbm | 0.656 | 0.746 | 0.509 | 0.793 |

### Senaryo bazında recall@k

| model | price_anomaly | coupon_abuse | account_takeover | bulk_resale | card_testing |
|---|---:|---:|---:|---:|---:|
| rule | 0.159 | 0.786 | 0.990 | 0.512 | 0.000 |
| iforest | 0.044 | 0.641 | 0.843 | 0.935 | 0.728 |
| lgbm | 0.850 | 0.954 | 0.990 | 0.829 | 0.000 |

### Meşru aykırı yanlış alarm oranı

| model | hn_bulk | hn_device_change | hn_gift | hn_traveler |
|---|---:|---:|---:|---:|
| rule | 1.000 | 0.021 | 0.213 | 0.283 |
| iforest | 0.855 | 0.062 | 0.468 | 0.567 |
| lgbm | 0.000 | 0.000 | 0.043 | 0.017 |
