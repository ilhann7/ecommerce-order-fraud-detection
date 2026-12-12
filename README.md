# E-ticaret Sipariş Dolandırıcılığı Tespiti

Olist siparişlerinin üzerine kurallarla dolandırıcılık ve meşru aykırı (hard negative) siparişler ekleyen,
kural motoru / Isolation Forest / LightGBM'i zamana göre karşılaştıran ve Kafka üzerinden canlı skorlama
yapan bir veri bilimi projesi.

## Problem

Elde gerçek dolandırıcılık etiketi yok. Normal davranışın kaynağı gerçek Olist siparişleri; dolandırıcılık
ve meşru aykırı siparişler bilinen kurallarla **yeni sipariş olarak** eklenir ve etiketlenir. Amaç üç
yöntemi dürüst bir zaman bölmesiyle karşılaştırmak, eğitimde hiç görülmemiş bir senaryonun (kart testi)
testin ikinci fazında nasıl yakalandığını ve meşru aykırı siparişlerde ne kadar yanlış alarm üretildiğini
ölçmektir.

## Veri kaynağı ve sınırlamalar

- [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle). Kullanılan
  tablolar: orders, order_items, order_payments, customers, products, geolocation. CSV'ler `data/raw/` altına konur
  ve git'e girmez.
- **Tekrar eden müşteri azlığı:** 94.440 hesabın yalnızca %3'ü birden fazla sipariş veriyor; normal siparişlerin
  %6'sı tekrar eden müşterilerden. Müşteri geçmişine dayalı özellikler çoğu siparişte boştur.
- **Sentetik alanlar:** hesap açılış tarihi, cihaz ve kart kimlikleri tohumlu olarak uydurulur; gerçek davranış değildir.
- **Para birimi BRL**, dönüşüm yapılmaz.
- **Soğuk başlangıç ürünleri:** test dönemindeki kalemlerin yaklaşık yarısı eğitimde hiç görülmemiş ürünlerdir.
  Bunların referans fiyatı, ürünün ilk görüldüğü siparişteki fiyattır (geçmişten gelir, geleceğe bakmaz). İlk sürümde
  kategori medyanı kullanılıyordu; ucuz ürünler kategori medyanının çok altında kaldığı için kural motoru her gün
  ~9 normal siparişte yanlış alarm veriyor ve fiyat anomalilerinin yalnızca %47'sini yakalıyordu. Kategori medyanı
  artık yalnızca hiç görülmemiş ürünler için kullanılır.

## Senaryolar

| Ad | Tür | Üretim | Aktif |
|---|---|---|---|
| `price_anomaly` (S1) | fraud | Normal sipariş kopyası, bir kalem referansın %2–15'i | her zaman |
| `coupon_abuse` (S2) | fraud | Cihaz+posta kodu kümesi, 14 gün boyunca günde 1–3 yeni hesap, voucher ödeme | eğitimde aralıklı, test Faz 2 |
| `account_takeover` (S3) | fraud | Yaşlı hesap, yeni cihaz, >300 km teslimat, saat 01–05, yeni kategori, 4–6× tutar | her zaman |
| `bulk_resale` (S4) | fraud | Tek üründen 15–40 adet, referansın %60–70'i, tek ya da 1 saatte 3–4 parça | eğitimde aralıklı, testte her zaman |
| `card_testing` (S5) | fraud, **görülmemiş** | Yerleşik hesap, 10 dk içinde 3–10 ucuz sipariş, her birinde yeni kart | yalnızca test Faz 2 |
| `hn_traveler` | meşru | Kendi cihazı, >400 km teslimat (bir kısmı gece) | her gün |
| `hn_gift` | meşru | Kendi cihazı, ev dışı posta koduna kuponsuz alım | her gün |
| `hn_bulk` | meşru | ≥2 geçmiş siparişli hesap, referansın %70'inden 10–15 adet | her gün |
| `hn_device_change` | meşru | Yeni cihaz, bilinen kategori ve tutar aralığı | her gün |

Dönemler: eğitim 2017-01-01 – 2018-02-21, doğrulama 2018-03-01 – 04-23, test Faz 1 2018-05-01 – 06-14,
test Faz 2 2018-06-15 – 08-31 (aralarda 7 günlük etiket gecikmesi boşlukları). Ayrıntılar
`config/simulation.yaml` içinde.

## Nasıl çalıştırılır

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
```

```powershell
python -m fraud_orders.build_dataset --raw data/raw --config config/simulation.yaml --out data/processed/orders.parquet
python -m fraud_orders.features --orders data/processed/orders.parquet --out data/processed/features.parquet
python -m fraud_orders.train --features data/processed/features.parquet --out models/
python -m fraud_orders.evaluate --features data/processed/features.parquet --models models/ --out reports/results.md
```

Canlı demo (Docker gerekir; her komut ayrı terminalde):

```powershell
docker compose up -d
python -m fraud_orders.stream.run_scorer --bootstrap localhost:9092 --models models/ --orders data/processed/orders.parquet
python -m fraud_orders.stream.producer --orders data/processed/orders.parquet --bootstrap localhost:9092 --topic orders --start 2018-05-01 --end 2018-08-31 --seconds-per-day 10
streamlit run dashboard/app.py
```

Skorlayıcı her başlatıldığında `orders` konusunu baştan okur ve durumunu `--warmup-end` (varsayılan 2018-05-01,
producer'ın `--start` değeriyle aynı olmalı) öncesi siparişlerle ısıtır. Zaman sırası geriye giden siparişler
(ör. producer'ı ikinci kez çalıştırmak) geleceğe bakmayı önlemek için atlanır. Demoyu temiz baştan çalıştırmak için
önce `docker compose down` ile konuları silin.

Özellikler tek bir kod yolundan (`FeatureState`) gelir: çevrimdışı tablo ve canlı skorlayıcı aynı sınıfı
kullanır; testler canlı skorların çevrimdışı skorlarla birebir aynı olduğunu doğrular.

## Sonuçlar

Günlük k = 10. `Tavan`, günde k'dan az fraud olduğu için ulaşılabilecek en yüksek P@10'dur. Tüm tablolar
`reports/results.md` içinde.

| Faz | Model | P@10 | Tavan | Cihaz P@10 | PR-AUC |
|---|---|---:|---:|---:|---:|
| 1 | Kural | 0.467 | 0.553 | 0.420 | 0.699 |
| 1 | Isolation Forest | 0.478 | 0.553 | 0.376 | 0.768 |
| 1 | LightGBM | 0.553 | 0.553 | 0.447 | 1.000 |
| 1 | Birleşik | 0.540 | 0.553 | 0.433 | 0.877 |
| 2 | Kural | 0.588 | 0.727 | 0.497 | 0.580 |
| 2 | Isolation Forest | 0.610 | 0.727 | 0.464 | 0.786 |
| 2 | LightGBM | 0.667 | 0.727 | 0.526 | 0.887 |
| 2 | Birleşik | 0.683 | 0.727 | 0.526 | 0.900 |

**Birleşik model:** LightGBM ve Isolation Forest skorları eğitim dönemindeki dağılımlarına göre yüzdeliğe çevrilir,
ikisinden yüksek olanı alınır. Bilinen senaryoları LightGBM, hiç görülmemiş olanları Isolation Forest yakalasın diye
eklendi.

Faz 2'de görülmemiş `card_testing` recall'ı: kural 0.000, Isolation Forest 0.727, LightGBM 0.060, birleşik 0.700.

### Bulgular

LightGBM eğitimde gördüğü senaryolarda tavana ulaşıyor (Faz 1 P@10 0.553 / tavan 0.553). Bu, "LightGBM S2–S4'te öne
çıkar" hipotezini destekliyor; yalnızca `bulk_resale`'de Isolation Forest daha iyi. "S5'i Isolation Forest
LightGBM'den daha iyi yakalar" hipotezi açıkça doğrulandı: eğitimde birden fazla kartı kısa sürede kullanan bir sipariş
olmadığı için LightGBM kart testinin yalnızca %6'sını yakalıyor, etiketsiz Isolation Forest %73'ünü. Birleşik model bu
iki gücü toplayarak Faz 2'de en yüksek P@10'u (0.683) veriyor; bedeli Faz 1'de küçük bir düşüş (0.553 → 0.540) ve meşru
aykırı siparişlerde daha çok yanlış alarm (ör. `hn_traveler` %17 → %39). Doğrulama döneminde kart testi olmadığı için
doğrulamaya bakılarak seçim yapılsa düz LightGBM seçilirdi; birleşik modelin değeri, bilinmeyen saldırıya karşı ne
kadar yanlış alarm göze alındığına bağlı bir iş kararıdır. "Kural S1'i yakalar" hipotezi, referans fiyat düzeltmesinden
sonra doğrulandı (Faz 1 recall 0.93); kuralın meşru toplu alımların tamamını alarm olarak işaretlemesi ise kural
motorunun yanlış alarm maliyetini gösteriyor. Not: günde k'dan az fraud olduğundan top-10'daki boş yerler her zaman
fraud olmayan siparişlerle dolar; meşru aykırı alarm oranları kısmen bu boş yerlerden kaynaklanır.
