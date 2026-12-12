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

**Kamuflaj:** S1–S4'ün siparişlerinin bir kısmı normal siparişlere benzeyen bir varyantla üretilir ve bu pay zamanla
artar (2017-01'de %5, 2018-08'de %50; `config/simulation.yaml` → `camouflage`). Kamuflajlı varyantlar: fiyat
referansın %15–45'i; ele geçirilmiş hesapta gündüz, >100 km teslimat, 1.5–3× tutar; toplu alımda 8–14 adet ve %75–90
fiyat; kupon istismarında 10 güne kadar hesap yaşı ve iki cihaz. Dolandırıcıların zamanla uyum sağlamasını taklit eder:
test, eğitimden daha zordur.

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
python -m fraud_orders.robustness --raw data/raw --config config/simulation.yaml --models models/ --out reports/robustness.md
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
| 1 | Kural | 0.304 | 0.498 | 0.280 | 0.400 |
| 1 | Isolation Forest | 0.402 | 0.498 | 0.320 | 0.628 |
| 1 | LightGBM | 0.498 | 0.498 | 0.409 | 0.998 |
| 1 | Birleşik | 0.482 | 0.498 | 0.407 | 0.802 |
| 2 | Kural | 0.417 | 0.668 | 0.345 | 0.449 |
| 2 | Isolation Forest | 0.542 | 0.668 | 0.404 | 0.724 |
| 2 | LightGBM | 0.592 | 0.668 | 0.481 | 0.874 |
| 2 | Birleşik | 0.628 | 0.668 | 0.491 | 0.856 |

**Birleşik model:** LightGBM ve Isolation Forest skorları eğitim dönemindeki dağılımlarına göre yüzdeliğe çevrilir,
ikisinden yüksek olanı alınır. Bilinen senaryoları LightGBM, hiç görülmemiş olanları Isolation Forest yakalasın diye
eklendi.

Faz 2 recall'ları (kamuflajlı / kamuflajsız S1–S4 siparişleri; görülmemiş kart testi):

| Model | Kamuflajlı | Kamuflajsız | Kart testi |
|---|---:|---:|---:|
| Kural | 0.399 | 0.872 | 0.000 |
| Isolation Forest | 0.677 | 0.773 | 0.816 |
| LightGBM | 0.955 | 0.961 | 0.023 |
| Birleşik | 0.803 | 0.933 | 0.782 |

### Sağlamlık testi

`reports/robustness.md`: modeller değiştirilmeden test dönemindeki dolandırıcılık yeniden üretilir. **Kontrol**
aynı kurallarla yeni çekiliştir; **kamuflajlı** sette test dönemindeki tüm S1–S4 siparişleri kamuflajlıdır.
Değerler `P@10 / tavan` (1.0 = kusursuz) ve PR-AUC:

| Faz | Model | Kontrol P@10/tavan | Kamuflajlı P@10/tavan | Kontrol PR-AUC | Kamuflajlı PR-AUC |
|---|---|---:|---:|---:|---:|
| 1 | Kural | 0.640 | 0.434 | 0.438 | 0.238 |
| 1 | Isolation Forest | 0.770 | 0.755 | 0.568 | 0.501 |
| 1 | LightGBM | 0.995 | 1.000 | 0.999 | 0.995 |
| 1 | Birleşik | 0.959 | 0.972 | 0.770 | 0.684 |
| 2 | Kural | 0.571 | 0.479 | 0.360 | 0.234 |
| 2 | Isolation Forest | 0.824 | 0.787 | 0.746 | 0.671 |
| 2 | LightGBM | 0.828 | 0.859 | 0.778 | 0.796 |
| 2 | Birleşik | 0.941 | 0.924 | 0.844 | 0.782 |

### Bulgular

**Kural motoru kırılgandır.** Eşikleri senaryo tanımlarından türetildiği için dolandırıcı biraz değişince çöker:
kamuflajlı siparişlerin yalnızca %40'ını yakalar (kamuflajsızların %87'si), ele geçirilmiş hesapta tümüyle kamuflajlı
sette recall 0.14'e düşer, PR-AUC yarıya iner. **LightGBM eğitimde gördüğü her şeyi öğrenir:** kamuflajlı varyantlar
eğitimde de (daha az) bulunduğu için, test tümüyle kamuflajlı olsa bile performansı düşmez. Ön deneyde kamuflaj eğitimde
hiç yokken, kaydırılmış senaryolarda LightGBM PR-AUC'si 1.000'den 0.870'e inmişti; yani dayanıklılığın bir kısmı
eğitimde benzer örnek görmüş olmaktan gelir. **Hiç görülmemiş saldırıyı LightGBM yakalayamaz** (kart testi %2);
etiketsiz Isolation Forest %82'sini yakalar. **Birleşik model** ikisini toplayarak Faz 2'de en yüksek P@10'u (0.628 /
tavan 0.668) verir; bedeli meşru aykırı siparişlerde daha çok yanlış alarmdır (ör. `hn_traveler` %14 → %32).

**Sınırlama:** mutlak sayılar hâlâ yüksektir, çünkü kamuflajlı dolandırıcılık da üreticinin bıraktığı işaretleri (yeni
cihaz, yeni kategori, referansın altında fiyat) taşır; gerçek dünyada bu kadar net ayrışma beklenmemelidir. Güvenilir
olan, yöntemlerin birbirine göre davranışıdır: kuralın kırılganlığı, LightGBM'in görülmemiş saldırıdaki körlüğü ve
birleşik modelin bu ikisi arasındaki dengesi. Günde k'dan az fraud olduğundan top-10'daki boş yerler her zaman fraud
olmayan siparişlerle dolar; meşru aykırı alarm oranları kısmen bu boş yerlerden kaynaklanır.
