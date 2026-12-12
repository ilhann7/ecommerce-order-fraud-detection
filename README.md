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
  Bunların referans fiyatı tasarım gereği kategori medyanıdır; bu, aşağıdaki kural motoru bulgusunun nedenidir.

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

Günlük k = 10. Tüm tablolar `reports/results.md` içinde.

| Faz | Model | P@10 | Tavan | Cihaz P@10 | PR-AUC |
|---|---|---:|---:|---:|---:|
| 1 | Kural | 0.336 | 0.513 | 0.291 | 0.486 |
| 1 | Isolation Forest | 0.387 | 0.513 | 0.271 | 0.694 |
| 1 | LightGBM | 0.507 | 0.513 | 0.380 | 0.956 |
| 2 | Kural | 0.478 | 0.746 | 0.386 | 0.510 |
| 2 | Isolation Forest | 0.595 | 0.746 | 0.408 | 0.750 |
| 2 | LightGBM | 0.656 | 0.746 | 0.509 | 0.793 |

Faz 2'de görülmemiş `card_testing` recall'ı: kural 0.000, Isolation Forest 0.728, LightGBM 0.000.

### Bulgular

LightGBM, eğitimde gördüğü senaryolarda tavana çok yakın çalışıyor (Faz 1 P@10 0.507 / tavan 0.513) ve
meşru aykırı siparişlerde neredeyse hiç yanlış alarm üretmiyor. Bu, "LightGBM S2–S4'te öne çıkar"
hipotezini destekliyor; yalnızca `bulk_resale`'de Isolation Forest biraz daha iyi. "S5'i Isolation Forest
LightGBM'den daha iyi yakalar" hipotezi açıkça doğrulandı: eğitimde birden fazla kartı kısa sürede kullanan
hiçbir sipariş olmadığı için LightGBM kart testini hiç yakalamıyor, etiketsiz Isolation Forest ise %73'ünü
top-10'a taşıyor; bu da Faz 2'de LightGBM ile tavan arasındaki farkın büyük kısmını açıklıyor. "Kural S1'i
yakalar" hipotezi ise doğrulanmadı (Faz 1 recall 0.47): eğitimde görülmemiş ürünlerin referansı kategori
medyanı olduğundan ucuz ürünler `min_price_ratio < 0.3` kuralını her gün ~9 normal siparişte tetikliyor,
eşitlikte tutara bakıldığı için de küçük tutarlı fiyat anomalileri günlük top-10'un dışında kalıyor. Kuralın
`hn_bulk` siparişlerinin tamamını alarm olarak işaretlemesi ise beklendiği gibi kural motorunun yanlış alarm
maliyetini gösteriyor.
