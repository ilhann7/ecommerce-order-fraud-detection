# Sağlamlık testi

Modeller değiştirilmeden yalnızca test dönemindeki dolandırıcılık siparişleri yeniden üretilir. **Kontrol**: aynı kurallar ve zamanla artan kamuflaj payı, yeni rastgele çekiliş. **Kamuflajlı**: test dönemindeki tüm dolandırıcılık (kart testi hariç) normal siparişlere benzeyen varyantlarla üretilir (fiyat referansın %15–45'i; ele geçirilmiş hesapta gündüz, >100 km, 1.5–3× tutar; toplu alımda 8–14 adet, %75–90 fiyat; kupon istismarında 10 güne kadar hesap yaşı ve iki cihaz). Günlük k = 10. `P@k/tavan`, ulaşılabilir en yüksek değere göre oran (1.0 = kusursuz).

## Faz 1 — test1 (2018-05-01 – 2018-06-14): S1, S3, S4

### Özet

| model | P@k/tavan (kontrol) | PR-AUC (kontrol) | P@k/tavan (kamuflajlı) | PR-AUC (kamuflajlı) |
|---|---:|---:|---:|---:|
| rule | 0.640 | 0.438 | 0.434 | 0.238 |
| iforest | 0.770 | 0.568 | 0.755 | 0.501 |
| lgbm | 0.995 | 0.999 | 1.000 | 0.995 |
| ensemble | 0.959 | 0.770 | 0.972 | 0.684 |

### Kamuflajlı sette senaryo bazında recall@k

| model | price_anomaly | account_takeover | bulk_resale |
|---|---:|---:|---:|
| rule | 0.554 | 0.138 | 0.684 |
| iforest | 0.270 | 0.989 | 0.947 |
| lgbm | 0.986 | 1.000 | 0.912 |
| ensemble | 0.892 | 0.977 | 0.965 |

## Faz 2 — test2 (2018-06-15 – 2018-08-31): S1, S3, S4, S2 ve görülmemiş S5

### Özet

| model | P@k/tavan (kontrol) | PR-AUC (kontrol) | P@k/tavan (kamuflajlı) | PR-AUC (kamuflajlı) |
|---|---:|---:|---:|---:|
| rule | 0.571 | 0.360 | 0.479 | 0.234 |
| iforest | 0.824 | 0.746 | 0.787 | 0.671 |
| lgbm | 0.828 | 0.778 | 0.859 | 0.796 |
| ensemble | 0.941 | 0.844 | 0.924 | 0.782 |

### Kamuflajlı sette senaryo bazında recall@k

| model | price_anomaly | coupon_abuse | account_takeover | bulk_resale | card_testing |
|---|---:|---:|---:|---:|---:|
| rule | 0.543 | 0.870 | 0.244 | 0.542 | 0.021 |
| iforest | 0.343 | 0.330 | 0.926 | 0.892 | 0.831 |
| lgbm | 0.990 | 0.904 | 0.993 | 0.952 | 0.042 |
| ensemble | 0.771 | 0.574 | 0.911 | 0.855 | 0.831 |
