# E-ticaret Sipariş Dolandırıcılığı Tespiti

Bir e-ticaret sitesine gelen siparişlerden hangilerinin dolandırıcılık olabileceğini tahmin etmeye çalışan bir proje.
Üç farklı yöntemi yan yana koyup karşılaştırdım: elle yazılmış kurallar, Isolation Forest ve LightGBM. Bir de
siparişlerin Kafka üzerinden canlı aktığı, her siparişe anında skor verilen küçük bir demo kurdum.

## Neden böyle bir proje?

Dolandırıcılık projelerinin çoğu kredi kartı işlemleri üzerine. Ben sipariş tarafına bakmak istedim: sepet, ürün
fiyatı, kupon, cihaz, teslimat adresi gibi şeyler. Sorun şu ki elimde etiketli gerçek dolandırıcılık verisi yoktu. O
yüzden gerçek siparişlerin üstüne, kendi yazdığım kurallarla sahte dolandırıcılık siparişleri ekledim. Hangisinin
sahte olduğunu bildiğim için de modelleri ölçebildim.

## Veri

- Normal siparişler gerçek: Kaggle'daki [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
  veri seti (Brezilya, 2016–2018, yaklaşık 100 bin sipariş). Kullandığım tablolar: orders, order_items,
  order_payments, customers, products, geolocation. CSV'leri `data/raw/` klasörüne koymanız yeterli, repoda yoklar.
- Olist'te cihaz, kart ve hesap açılış tarihi bilgisi yok. Bunları sabit bir tohumla rastgele ama tutarlı şekilde
  ben ürettim (hesapların %90'ı tek cihaz, kartla ödeyenlere 1–2 kart gibi).
- Fiyatlar Brezilya reali (BRL), çevirmedim.

## Eklediğim dolandırıcılık türleri

| Tür | Ne oluyor |
|---|---|
| Fiyat anomalisi | Bir ürün normal fiyatının çok altında satın alınıyor (fiyat hatası istismarı gibi) |
| Kupon istismarı | Aynı cihaz ve adresten art arda yeni hesaplar açılıp ilk siparişte kupon kullanılıyor |
| Ele geçirilmiş hesap | Eski bir hesaba yeni bir cihazdan girilip uzak bir adrese, hesabın hiç almadığı türden pahalı bir şey sipariş ediliyor |
| Toplu yeniden satış | Tek bir üründen indirimli fiyatla çok sayıda alınıyor, bazen birkaç siparişe bölünerek |
| Kart testi | Birkaç dakika içinde her seferinde farklı bir kartla ucuz siparişler veriliyor |

Kart testi bilerek sadece testin ikinci yarısında var. Modeller eğitimde bunu hiç görmüyor; amaç "daha önce hiç
görülmemiş bir saldırıyı kim yakalar?" sorusuna bakmak.

Bunların yanında dolandırıcılık olmayan ama tuhaf görünen siparişler de ekledim: tatildeyken uzak bir adrese sipariş
veren biri, hediye gönderen biri, toplu alım yapan sadık bir müşteri, telefonunu değiştiren biri. Modeller bunlara
boşuna alarm veriyor mu, ona da bakıyorum.

Bir de dolandırıcıların zamanla daha dikkatli davrandığını varsaydım. Dolandırıcılık siparişlerinin bir kısmı normal
siparişlere benzetiliyor: gündüz sipariş, daha yakın adres, daha makul fiyat ve adet. Bu oran 2017 başında %5,
2018 sonunda %50. Yani test dönemi, eğitim döneminden daha zor.

## Nasıl test ettim?

Veriyi zamana göre böldüm: 2017 başından 2018 Şubat'a kadar eğitim, 2018 Mart–Nisan doğrulama, 2018 Mayıs–Ağustos
test. Test de ikiye ayrılıyor: Faz 1 (Mayıs–Haziran ortası) ve kart testinin de devreye girdiği Faz 2 (Haziran
ortası–Ağustos).

Ana ölçüm şu: her gün model en şüpheli bulduğu 10 siparişi seçiyor, ben de bunların kaçının gerçekten dolandırıcılık
olduğuna bakıyorum (P@10). Bir dolandırıcılık ekibinin günde ancak sınırlı sayıda siparişi elle kontrol edebileceğini
düşünerek böyle seçtim.

## Sonuçlar

| Faz | Model | P@10 | Ulaşılabilecek en yüksek | PR-AUC |
|---|---|---:|---:|---:|
| 1 | Kurallar | 0.30 | 0.50 | 0.40 |
| 1 | Isolation Forest | 0.40 | 0.50 | 0.63 |
| 1 | LightGBM | 0.50 | 0.50 | 1.00 |
| 1 | Birleşik | 0.48 | 0.50 | 0.80 |
| 2 | Kurallar | 0.42 | 0.67 | 0.45 |
| 2 | Isolation Forest | 0.54 | 0.67 | 0.72 |
| 2 | LightGBM | 0.59 | 0.67 | 0.87 |
| 2 | Birleşik | 0.63 | 0.67 | 0.86 |

"Birleşik" dediğim, LightGBM ile Isolation Forest'ın skorlarını birleştiren model: ikisinden hangisi siparişi daha
şüpheli buluyorsa onu alıyor. Detaylı tablolar `reports/results.md` içinde.

### Sayılar neden bu kadar düşük görünüyor?

Kısaca: modeller kötü olduğu için değil, veri setinin kısıtlarından dolayı. P@10'un 0.5 civarında kalmasının sebepleri:

- **Günde çok az dolandırıcılık var.** Olist'te günde 200 civarı sipariş var, benim eklediğim dolandırıcılık ise günde
  ortalama 5–7 tane. Listede 10 yer olsa da en fazla 5'i dolandırıcılık olabiliyor. Yani Faz 1'de mükemmel bir model
  bile en fazla 0.50 alabilir. LightGBM'in 0.50'si aslında tavan.
- **Müşterilerin neredeyse hepsi tek sipariş vermiş.** Olist'te hesapların sadece %3'ü birden fazla sipariş vermiş.
  "Bu müşteri normalde ne alır, ne kadar harcar, hangi cihazı kullanır" gibi en işe yarar bilgiler çoğu siparişte
  boş kalıyor.
- **Cihaz ve kart bilgisi gerçek değil.** Gerçek bir sitede cihaz parmak izi, IP adresi, ödeme geçmişi gibi çok daha
  zengin bilgiler olur. Burada bunları ben uydurdum, o yüzden sınırlılar.
- **Gerçek dolandırıcılık etiketi yok.** Dolandırıcılık örneklerini kurallarla ürettim. Bu hem örnek sayısını az
  tutuyor hem de gerçek dolandırıcıların yaratıcılığını yansıtmıyor.
- **Test dönemindeki ürünlerin yarısı yeni.** Olist'te az satan çok fazla ürün var; test dönemindeki ürünlerin
  yaklaşık yarısı eğitimde hiç görülmemiş. Bu da "bu fiyat normal mi?" karşılaştırmasını zorlaştırıyor.

Bunun bir de öbür yüzü var: LightGBM'in PR-AUC'sinin 1.00'e yakın çıkması da veri setinden kaynaklanıyor.
Dolandırıcılığı kurallarla ürettiğim için model bu kuralların izini öğrenebiliyor. Gerçek hayatta bu kadar temiz bir
ayrım beklemem. O yüzden sayıların kendisinden çok, yöntemlerin birbirine göre nasıl davrandığına bakmak daha doğru.

### Ne öğrendim?

- **Kurallar kırılgan.** Dolandırıcı biraz davranış değiştirince (gece yerine gündüz sipariş, biraz daha yakın adres)
  kurallar körleşiyor. Normal siparişlere benzetilmiş dolandırıcılığın sadece %40'ını yakaladılar.
- **LightGBM gördüğünü iyi öğreniyor ama görmediğini yakalayamıyor.** Eğitimde olan senaryolarda neredeyse kusursuz,
  ama hiç görmediği kart testini sadece %2 oranında yakaladı.
- **Isolation Forest etiket kullanmadığı için yeni saldırıyı fark edebiliyor** (kart testinin %82'si). Ama
  dolandırıcılık olmayan tuhaf siparişlere de çok alarm veriyor.
- **İkisini birleştirmek iyi bir orta yol.** Faz 2'de en iyi sonucu birleşik model verdi. Bedeli, tatildeki müşteri
  ya da toplu alım yapan müşteri gibi masum ama tuhaf siparişlere daha fazla alarm vermesi.

### Sağlamlık testi

Modellerin sadece benim kurallarımı ezberleyip ezberlemediğini görmek için ayrı bir test yaptım: modellere dokunmadan
test dönemindeki dolandırıcılığın tamamını normal siparişlere benzetilmiş haliyle yeniden ürettim.

| Faz | Model | Normal test | Tamamen benzetilmiş test |
|---|---|---:|---:|
| 1 | Kurallar | 0.64 | 0.43 |
| 1 | LightGBM | 1.00 | 1.00 |
| 2 | Kurallar | 0.57 | 0.48 |
| 2 | LightGBM | 0.83 | 0.86 |

Değerler, P@10'un ulaşılabilecek en yüksek değere oranı (1.00 = kusursuz). Kurallar belirgin şekilde düşüyor, LightGBM
düşmüyor. Ama dürüst olmak gerekirse LightGBM eğitimde de bu tür benzetilmiş örnekleri az da olsa gördüğü için ayakta
kalıyor. Eğitimde hiç benzetilmiş örnek yokken denediğimde LightGBM'in PR-AUC'si 1.00'den 0.87'ye inmişti. Tüm
tablolar `reports/robustness.md` içinde.

## Çalıştırma

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
```

Olist CSV'leri `data/raw/` altındayken:

```powershell
python -m fraud_orders.build_dataset --raw data/raw --config config/simulation.yaml --out data/processed/orders.parquet
python -m fraud_orders.features --orders data/processed/orders.parquet --out data/processed/features.parquet
python -m fraud_orders.train --features data/processed/features.parquet --out models/
python -m fraud_orders.evaluate --features data/processed/features.parquet --models models/ --out reports/results.md
python -m fraud_orders.robustness --raw data/raw --config config/simulation.yaml --models models/ --out reports/robustness.md
```

Canlı demo için Docker gerekiyor. Her komutu ayrı bir terminalde çalıştırın:

```powershell
docker compose up -d
python -m fraud_orders.stream.run_scorer --bootstrap localhost:9092 --models models/ --orders data/processed/orders.parquet
python -m fraud_orders.stream.producer --orders data/processed/orders.parquet --bootstrap localhost:9092 --topic orders --start 2018-05-01 --end 2018-08-31 --seconds-per-day 10
streamlit run dashboard/app.py
```

Producer test dönemini hızlandırılmış şekilde (1 gün = 10 saniye) Kafka'ya gönderiyor, skorlayıcı her siparişe dört
modelin skorunu veriyor, Streamlit paneli de bunları canlı gösteriyor. Demoyu baştan çalıştırmak isterseniz önce
`docker compose down` ile Kafka'yı temizleyin; skorlayıcı zaman sırası geriye giden siparişleri atlıyor.

Eğitimde ve canlı skorlamada özellikler aynı koddan hesaplanıyor, testler de canlı skorların çevrimdışı skorlarla
birebir aynı çıktığını kontrol ediyor.

## Proje yapısı

```
config/simulation.yaml   dönemler, senaryo oranları, tohum
src/fraud_orders/        veri üretimi, özellikler, modeller, değerlendirme, canlı akış
dashboard/app.py         Streamlit paneli
reports/                 sonuç tabloları
tests/                   testler
```
