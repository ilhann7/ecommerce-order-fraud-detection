# E-ticaret Sipariş Dolandırıcılığı Tespiti

Bu projede bir e-ticaret sitesine gelen siparişlerden hangilerinin dolandırıcılık olabileceği tahmin edilmeye
çalışılmıştır. Üç farklı yöntem yan yana konup karşılaştırılmıştır: elle yazılmış kurallar, Isolation Forest ve
LightGBM. Sonuçlar grafiklerle birlikte `notebooks/analiz.ipynb` notebook'unda incelenebilir. Ayrıca siparişlerin
Kafka üzerinden canlı aktığı, her siparişe anında skor verilen küçük bir demo kurulmuştur.

## Neden böyle bir proje?

Dolandırıcılık projelerinin çoğu kredi kartı işlemleri üzerine yapılmaktadır. Bu projede ise sipariş tarafına
odaklanılmıştır: sepet, ürün fiyatı, kupon, cihaz, teslimat adresi gibi bilgiler. Ancak etiketli gerçek dolandırıcılık
verisine erişilememiştir. Bu nedenle gerçek siparişlerin üzerine, kurallarla üretilen sahte dolandırıcılık siparişleri
eklenmiştir. Hangi siparişin sahte olduğu bilindiği için modeller ölçülebilmiştir.

## Veri

- Normal siparişler gerçektir: Kaggle'daki [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
  veri seti kullanılmıştır (Brezilya, 2016–2018, yaklaşık 100 bin sipariş). Kullanılan tablolar: orders, order_items,
  order_payments, customers, products, geolocation. CSV dosyalarının `data/raw/` klasörüne konması yeterlidir;
  dosyalar repoda bulunmamaktadır.
- Olist'te cihaz, kart ve hesap açılış tarihi bilgisi yoktur. Bu alanlar sabit bir tohumla rastgele ama tutarlı
  şekilde üretilmiştir (hesapların %90'ı tek cihazlı, kartla ödeyenlere 1–2 kart gibi).
- Fiyatlar Brezilya reali (BRL) cinsindendir, dönüştürülmemiştir.

## Eklenen dolandırıcılık türleri

| Tür | Ne oluyor |
|---|---|
| Fiyat anomalisi | Bir ürün normal fiyatının çok altında satın alınır (fiyat hatası istismarı gibi) |
| Kupon istismarı | Aynı cihaz ve adresten art arda yeni hesaplar açılıp ilk siparişte kupon kullanılır |
| Ele geçirilmiş hesap | Eski bir hesaba yeni bir cihazdan girilip uzak bir adrese, hesabın hiç almadığı türden pahalı bir ürün sipariş edilir |
| Toplu yeniden satış | Tek bir üründen indirimli fiyatla çok sayıda alınır, bazen birkaç siparişe bölünerek |
| Kart testi | Birkaç dakika içinde her seferinde farklı bir kartla ucuz siparişler verilir |

Kart testi bilerek yalnızca testin ikinci yarısına konmuştur. Modeller eğitimde bu türü hiç görmez; böylece "daha önce
hiç görülmemiş bir saldırıyı hangi model yakalar?" sorusuna bakılmıştır.

Bunların yanında dolandırıcılık olmayan ama tuhaf görünen siparişler de eklenmiştir: tatildeyken uzak bir adrese
sipariş veren, hediye gönderen, toplu alım yapan sadık bir müşteri ve telefonunu değiştiren biri. Modellerin bu
siparişlere boşuna alarm verip vermediği de ölçülmüştür.

Ayrıca dolandırıcıların zamanla daha dikkatli davrandığı varsayılmıştır. Dolandırıcılık siparişlerinin bir kısmı
normal siparişlere benzetilmiştir: gündüz sipariş, daha yakın adres, daha makul fiyat ve adet. Bu oran 2017 başında
%5, 2018 sonunda %50'dir. Yani test dönemi, eğitim döneminden daha zordur.

## Nasıl test edildi?

Veri zamana göre bölünmüştür: 2017 başından 2018 Şubat'a kadar eğitim, 2018 Mart–Nisan doğrulama, 2018 Mayıs–Ağustos
test. Test de ikiye ayrılmıştır: Faz 1 (Mayıs–Haziran ortası) ve kart testinin de devreye girdiği Faz 2 (Haziran
ortası–Ağustos).

Ana ölçüt şudur: her gün modelin en şüpheli bulduğu 10 sipariş seçilir ve bunların kaçının gerçekten dolandırıcılık
olduğuna bakılır (P@10). Bir dolandırıcılık ekibinin günde ancak sınırlı sayıda siparişi elle kontrol edebileceği
düşünülerek bu ölçüt seçilmiştir.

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

"Birleşik" model, LightGBM ile Isolation Forest'ın skorlarını birleştirir: ikisinden hangisi siparişi daha şüpheli
buluyorsa o skor alınır. Ayrıntılı tablolar `reports/results.md` dosyasındadır.

### Sayılar neden bu kadar düşük görünüyor?

Kısaca: bunun sebebi modellerin kötü olması değil, veri setinin kısıtlarıdır. P@10'un 0.5 civarında kalmasının
sebepleri şunlardır:

- **Günde çok az dolandırıcılık vardır.** Olist'te günde 200 civarı sipariş bulunur, eklenen dolandırıcılık ise günde
  ortalama 5–7 tanedir. Listede 10 yer olsa da en fazla 5'i dolandırıcılık olabilir. Yani Faz 1'de kusursuz bir model
  bile en fazla 0.50 alabilir; LightGBM'in 0.50'si aslında tavandır.
- **Müşterilerin neredeyse hepsi tek sipariş vermiştir.** Olist'te hesapların yalnızca %3'ü birden fazla sipariş
  vermiştir. "Bu müşteri normalde ne alır, ne kadar harcar, hangi cihazı kullanır" gibi en işe yarar bilgiler çoğu
  siparişte boş kalır.
- **Cihaz ve kart bilgisi gerçek değildir.** Gerçek bir sitede cihaz parmak izi, IP adresi, ödeme geçmişi gibi çok
  daha zengin bilgiler bulunur. Bu projede bu alanlar üretilmiştir, bu yüzden sınırlıdır.
- **Gerçek dolandırıcılık etiketi yoktur.** Dolandırıcılık örnekleri kurallarla üretilmiştir. Bu hem örnek sayısını
  az tutar hem de gerçek dolandırıcıların yaratıcılığını yansıtmaz.
- **Test dönemindeki ürünlerin yarısı yenidir.** Olist'te az satan çok sayıda ürün vardır; test dönemindeki ürünlerin
  yaklaşık yarısı eğitimde hiç görülmemiştir. Bu durum "bu fiyat normal mi?" karşılaştırmasını zorlaştırır.

Bunun bir de öbür yüzü vardır: LightGBM'in PR-AUC değerinin 1.00'e yakın çıkması da veri setinden kaynaklanır.
Dolandırıcılık kurallarla üretildiği için model bu kuralların izini öğrenebilir. Gerçek hayatta bu kadar temiz bir
ayrım beklenmemelidir. Bu nedenle sayıların kendisinden çok, yöntemlerin birbirine göre nasıl davrandığına bakmak daha
doğrudur.

### Bulgular

- **Kurallar kırılgandır.** Dolandırıcı davranışını biraz değiştirdiğinde (gece yerine gündüz sipariş, biraz daha
  yakın adres) kurallar körleşir. Normal siparişlere benzetilmiş dolandırıcılığın yalnızca %40'ı yakalanmıştır.
- **LightGBM gördüğünü iyi öğrenir ama görmediğini yakalayamaz.** Eğitimde bulunan senaryolarda neredeyse kusursuzdur,
  ancak hiç görmediği kart testini yalnızca %2 oranında yakalamıştır.
- **Isolation Forest etiket kullanmadığı için yeni saldırıyı fark edebilir** (kart testinin %82'si). Ancak
  dolandırıcılık olmayan tuhaf siparişlere de çok alarm verir.
- **İki modelin birleştirilmesi iyi bir orta yoldur.** Faz 2'de en iyi sonucu birleşik model vermiştir. Bedeli,
  tatildeki müşteri ya da toplu alım yapan müşteri gibi masum ama tuhaf siparişlere daha fazla alarm vermesidir.

### Sağlamlık testi

Modellerin yalnızca üretim kurallarını ezberleyip ezberlemediğini görmek için ayrı bir test yapılmıştır: modellere
dokunulmadan, test dönemindeki dolandırıcılığın tamamı normal siparişlere benzetilmiş haliyle yeniden üretilmiştir.

| Faz | Model | Normal test | Tamamen benzetilmiş test |
|---|---|---:|---:|
| 1 | Kurallar | 0.64 | 0.43 |
| 1 | LightGBM | 1.00 | 1.00 |
| 2 | Kurallar | 0.57 | 0.48 |
| 2 | LightGBM | 0.83 | 0.86 |

Değerler, P@10'un ulaşılabilecek en yüksek değere oranıdır (1.00 = kusursuz). Kuralların başarısı belirgin şekilde
düşerken LightGBM'inki düşmemektedir. Ancak LightGBM'in ayakta kalmasının bir sebebi, eğitimde de bu tür benzetilmiş
örnekleri az da olsa görmüş olmasıdır. Eğitimde hiç benzetilmiş örnek bulunmayan bir denemede LightGBM'in PR-AUC değeri
1.00'den 0.87'ye inmiştir. Tüm tablolar `reports/robustness.md` dosyasındadır.

## Çalıştırma

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev,notebook]"
.venv\Scripts\python -m pytest -q
```

Olist CSV dosyaları `data/raw/` altındayken:

```powershell
python -m fraud_orders.build_dataset --raw data/raw --config config/simulation.yaml --out data/processed/orders.parquet
python -m fraud_orders.features --orders data/processed/orders.parquet --out data/processed/features.parquet
python -m fraud_orders.train --features data/processed/features.parquet --out models/
python -m fraud_orders.evaluate --features data/processed/features.parquet --models models/ --out reports/results.md
python -m fraud_orders.robustness --raw data/raw --config config/simulation.yaml --models models/ --out reports/robustness.md
```

Sonuçlar, grafikler, canlı skorlamanın çevrimdışı skorlarla karşılaştırılması ve sağlamlık testi notebook'ta toplanmıştır:

```powershell
.venv\Scripts\jupyter lab notebooks/analiz.ipynb
```

Notebook repoda çalıştırılmış haliyle bulunduğu için GitHub üzerinde de çıktılarıyla birlikte görüntülenebilir.

Canlı demo için Docker gereklidir. Her komut ayrı bir terminalde çalıştırılmalıdır:

```powershell
docker compose up -d
python -m fraud_orders.stream.run_scorer --bootstrap localhost:9092 --models models/ --orders data/processed/orders.parquet
python -m fraud_orders.stream.producer --orders data/processed/orders.parquet --bootstrap localhost:9092 --topic orders --start 2018-05-01 --end 2018-08-31 --seconds-per-day 10
```

Producer test dönemini hızlandırılmış şekilde (1 gün = 10 saniye) Kafka'ya gönderir, skorlayıcı her siparişe dört
modelin skorunu `scores` konusuna yazar. Bu skorlar notebook'un son bölümünde okunup model bazında özetlenir. Demo baştan çalıştırılmak istenirse önce
`docker compose down` ile Kafka temizlenmelidir; skorlayıcı zaman sırası geriye giden siparişleri atlar.

Eğitimde ve canlı skorlamada özellikler aynı koddan hesaplanır; testler, canlı skorların çevrimdışı skorlarla birebir
aynı çıktığını doğrular.

## Proje yapısı

```
config/simulation.yaml   dönemler, senaryo oranları, tohum
src/fraud_orders/        veri üretimi, özellikler, modeller, değerlendirme, canlı akış
notebooks/analiz.ipynb   sonuçların grafiklerle incelendiği notebook
reports/                 sonuç tabloları
tests/                   testler
```
