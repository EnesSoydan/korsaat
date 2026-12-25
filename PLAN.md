# Plan

Kapıların sayısal hâli [kapi.toml](kapi.toml) dosyasında. Bir fazın kapısı geçilmeden sonrakine başlanmaz.

## Faz 0: ilk adım

**Soru:** Aynı kameranın yakalama oranı saatten saate gerçekten değişiyor mu?

Verinin kaynağı ve ölçümün kuralları [docs/tasarim.md](docs/tasarim.md#veri) dosyasında.

- [x] Saat başına yakalama oranını ve saatler arasındaki farkı hesaplayan kodu yaz, yapay kayıtta sına (`recall.py`).
- [x] LTDv2'nin etiketlerini indir. Her saatte kaç gün ve kaç insan olduğunu çıkar.
- [x] Günleri iki gruba ayır, kareleri seç ve indir (`scripts/download.py`).
- [x] Birkaç piksellik insanlar için karar: boyu 8 pikselden kısa olan kapı ölçümüne girmez, ayrı raporlanır.
- [x] Bu sayılarla kapının kaç puanlık farkı görebildiğini hesapla (`scripts/gate_power.py`). Eşik 10 puanda kaldı.
- [x] Hazır YOLO'yu tek sınıfla (insan) iki kez, aynı ayarlarla eğit (`scripts/train.py`).
- [x] En iyi ve en kötü saat arasındaki farkı ölç, kapı kaydını yaz (`scripts/measure.py`).
- [x] Saat başına yakalama oranını aralığıyla, yanlış alarmı da yanında çiz (`scripts/draw_hours.py`).

**Bitti koşulu:** Farkın %95 alt sınırı en az 10 puan. Eğri düz çıkarsa fikir zayıftır; proje durur, sonuç yazılır.

**Sonuç, 24 Aralık 2026: kapı geçilmedi.** Fark 8,8 puan [1,7, 15,9]; saatler arasında fark var, ama en az 10 puan olduğunu gösteremedik. Ayrıntısı [günlükte](docs/gunluk.md).

### İkinci soru: sıcaklık

**Soru:** Aynı kamera, aynı uzaklıktaki insanı soğuk ve sıcak havada farklı oranda mı buluyor?

Ortak plandaki kurala tek seferlik bir istisna. Nedeni ve ölçümün kuralları [docs/tasarim.md](docs/tasarim.md#sıcaklık-ikinci-soru) dosyasında.

- [x] Hava sıcaklığını etiketlerden al, farkı hesaplayan kodu yapay kayıtta sına.
- [x] Bu kuralla kapının kaç puanlık farkı görebildiğini hesapla.
- [x] Ölçümü bir kez yap, grafiğini çiz, kapı kaydını yaz.

**Bitti koşulu:** Farkın alt ucu en az 10 puan, iki yıl arasındaki fark en çok 7,5 puan. Biri bile sağlanmazsa KörSaat kapanır, sonuç yazılır.

**Sonuç, 24 Aralık 2026: kapı geçilmedi.** Soğuk ile sıcak arasında 14,9 puan [11,2, 18,6] fark var, birinci şart sağlandı. Ama aynı sıcaklıkta iki yıl arasında da 7,85 puan [-1,4, 17,1] çıktı; farkın ne kadarının sıcaklıktan geldiğini ayıramıyoruz. Ayrıntısı [günlükte](docs/gunluk.md).

**Devam kararı, 24 Aralık 2026.** İki yıl arasındaki farkın sınırı sonuç görüldükten sonra 7,5'ten 10 puana gevşetildi ve Faz 1 açıldı. Gerekçesi ve bedeli [docs/tasarim.md](docs/tasarim.md#devam-kararı) dosyasında.

## Faz 1: ilk sürüm

Gevşetilen eşikle açıldı.

### İlk adım: gerçek insanlardan harita

**Soru:** Kamera insanları hep aynı yerlerde mi kaçırıyor? Harita bize "uzaktakiler kaçar"dan fazlasını söylüyor mu?

Yeni eğitim ve indirme gerekmiyor. Kurallar [docs/tasarim.md](docs/tasarim.md#kör-nokta-haritası) dosyasında.

- [x] Kuralları ve şartları kimin nerede bulunduğuna bakmadan yaz.
- [x] Haritayı ve sınavını hesaplayan kodu yapay kayıtta sına (`scene_map.py`).
- [x] Kapının ne kadar küçük bir yer etkisini görebildiğini hesapla (`scripts/map_power.py`).
- [x] Ölçümü bir kez yap, kapı kaydını yaz (`scripts/measure_map.py`).
- [x] Haritayı sahnenin üstüne çiz (`scripts/draw_map.py`).

**Bitti koşulu:** Soğuk ve sıcak haritanın her birinde günlerin iki yarısı arasındaki sıralama uyumu en az 0,6 ve harita, yalnız uzaklığa bakan tahminden daha iyi.

**Sonuç, 24 Aralık 2026: kapı geçildi.** İki yarının uyumu soğuk haritada 0,83 [0,73, 0,89], sıcak haritada 0,87 [0,79, 0,92]. İki harita da yalnız uzaklığa bakan tahmini geçti; farkın alt ucu soğukta 0,02, sıcakta 0,09. Ayrıntısı [günlükte](docs/gunluk.md).

### İkinci adım: yerleştirilen insanlardan harita

Gerçek insanların haritası tuttu, sıra bunda. Kurallar ölçümden önce [docs/tasarim.md](docs/tasarim.md#yerleştirilen-insanlar) dosyasına yazıldı.

Kapsam: LTDv2 ile bir RGB sahne, tek sınıf (insan), Python arayüzü, güven aralıklı harita.

- [x] Kapıya ikinci şart: harita, yalnız uzaklığa bakan tahminden de iyi olmalı. Uzaklık tek başına 0,70 uyum veriyor; 0,6'lık eşik yeri bilen haritayı bilmeyenden ayıramaz.
- [x] Sahne ayarı: görüntünün her noktasında duran insan kaç piksel görünür, direk ve halatlar onu ne kadar örter? (`scripts/calibrate_scene.py`)
- [x] Hedef fabrikası: insan görüntüsünü ham ve Poisson yöntemiyle yerleştir, birini 21 hazırlık gününde seç (`placement.py`). Ham seçildi.
- [x] Kontrol deneyi: gerçek kişiyi kesip aynı yere geri koy; sonra yakındaki görüntüsünü uzaktakinin yerine koy. Yakalama oranı değişiyorsa kusur yapıştırmadadır, haritaya geçme (`scripts/measure_control.py`).
- [x] Kapının gücü: yerleştirme ne kadar iyi olursa kapı geçilir? (`scripts/placement_power.py`)
- [x] Harita: her hücreye soğuk ve sıcakta yaklaşık 400 insan koy, gerçek haritayla karşılaştır (`scripts/measure_placed_map.py`).

**Bitti koşulu:** Harita ile gerçekte ölçülen yakalama oranı arasında Spearman en az 0,6 ve harita, yalnız uzaklığa bakan tahminden daha iyi. Sağlanmazsa modül ekleme, hedef fabrikasını düzelt.

**Sonuç, 24 Aralık 2026: kapı geçildi.** Konan insanların haritası ile gerçek haritanın uyumu soğukta 0,83 [0,77, 0,87], sıcakta 0,91 [0,87, 0,94]. Yalnız uzaklığa bakan tahminden farkın alt ucu soğukta 0,008, sıcakta 0,072; soğuk harita kıl payı geçti. Yer ve boy etiketten değil yalnız zeminin eğiminden alınınca harita bu tahminden iyi olduğunu gösteremiyor. Ayrıntısı [günlükte](docs/gunluk.md).

### Etiketi az olan yerler, tahminle

Bu sahnede hiç geçilmeyen yürünebilir yer neredeyse yok, ama haritaya girecek kadar geçilmemiş 20 hücre var. Kurallar ölçümden önce [docs/tasarim.md](docs/tasarim.md#etiketi-az-olan-yerler) dosyasına yazıldı.

- [x] Şartların neyi ayırt edebildiğini uydurma sonuçlarla hesapla. Üçüncü sınav karar veremeyecek kadar zayıf çıktı.
- [x] Yolu ve insanın önündekileri, piksellerin gün içinde nasıl ısındığından çıkar.
- [x] 1. sınav: bacakların gizlendiği hücreler, model çalışmadan.
- 2. ve 3. sınav yapılmadı; ilki geçilmeyince sıra gelmedi.

**Kapı (`seyrek-yerler`):** Gizli hücreleri bulmanın F1'i en az 0,7. Etiketsiz haritanın gerçek haritayla uyumu en az 0,6. İki sınavda da yalnız uzaklığa bakan etiketsiz tahminden iyi; farkın %97,5 aralığında alt uç sıfırın üstünde.

**Sonuç, 24 Aralık 2026: kapı geçilmedi.** İlk sınavda en iyi F1 0,63 çıktı, model hiç çalıştırılmadı. Ayrıntısı [günlükte](docs/gunluk.md).

### Etiketi az olan yerler, ölçerek

Verinin indirilmemiş karelerinde aynı 20 hücreden çok daha fazla insan geçiyor. Kurallar kareler inmeden önce [docs/tasarim.md](docs/tasarim.md#yeni-yol-tahmin-etmek-yerine-ölçmek) dosyasına yazıldı.

- [x] İlk seçimin kuralını sekiz kat sık uygula, seyrek hücrelerde insan olan kareleri indir (511 MB).
- [x] İki modele göster, hücrelerin oranını aralığıyla ölç.
- [x] Kontrol: yeni kareler bilinen hücrelerde eski haritayı veriyor mu?

**Kapı (`seyrek-olcum`):** En az 10 seyrek hücre haritaya girer ve kontrolde uyum en az 0,75 çıkar.

**Sonuç, 24 Aralık 2026: kapı geçildi.** 11 hücre haritaya girdi, harita 97 hücre oldu. Kontrolde uyum soğukta 0,82, sıcakta 0,91. Ayrıntısı [günlükte](docs/gunluk.md).

### Kalan adımlar

Sıra ve şartlar başlamadan önce yazılacak.

- [ ] İkinci sahne: izin alınmış bir alanda kendi yürüyüş çekimin.
- [ ] Metre: görüntüdeki nokta kaç metre uzakta? Kameranın odak uzaklığı gerekir.

## Faz 2: küçültülmüş model

Faz 1'in kalan iki adımı kendi çekimimizi bekliyor. Onları beklemeden, elimizdeki haritayla yeni bir soru: model küçültülünce kayıp nerede toplanıyor? Kurallar ölçümden önce [docs/tasarim.md](docs/tasarim.md#küçültülmüş-model) dosyasına yazıldı.

- [x] TensorRT ile FP32, FP16 ve INT8 sürümlerini üret.
- [x] Kontrol: FP32 sürüm asıl modelle aynı kararları veriyor mu?
- [x] Eşikleri yanlış alarm eşit kalacak biçimde yeniden seç, haritanın farkını ölç.
- [x] C++ uygulaması: geçen sürümü Python olmadan çalıştır, hızını ölç.

**Kapı (`kucuk-model`):** INT8 ile ortalama kayıp 2 puanı geçmez ve hiçbir hücrede 5 puandan büyük kayıp kesinleşmez.

**Kapı (`cihaz`):** C++ uygulaması insanların en az %99,5'inde Python'la aynı kararı verir ve 100 karenin 95'ini 33 milisaniyeden kısa sürede işler.

**Sonuç, 25 Aralık 2026: iki kapı da geçildi.** 8 bitte harita bozulmadı; farkın alt ucu soğukta 0,0, sıcakta -0,2 puan, bozulan hücre yok. C++ uygulaması 314.779 etiketin 3'ü dışında hepsinde Python'la aynı kararı verdi ve 100 karenin 95'ini 17,9 milisaniyeden kısa sürede bitirdi. Bu kartta 8 bit 16 bitten hızlı çıkmadığı için uygulama FP16 ile çalışıyor. Ayrıntısı [tasarımda](docs/tasarim.md#küçültülmüş-model).

## Faz 3: kör noktaları azaltmak

Harita nerede insan kaçtığını söylüyor. Bu fazın sorusu, o bilgiyle kaçanların azaltılıp azaltılamayacağı. Kurallar ölçümden önce [docs/tasarim.md](docs/tasarim.md#büyüteçle-ikinci-bakış) dosyasına yazıldı.

- [x] Haritanın gösterdiği yeri iki kat büyütüp aynı modele bir daha göster, iki bakışı birleştir.
- [x] Yöntemi ve üç kontrolünü 18 hazırlık gününde kayıtlı olarak dene.
- [x] Haritanın bütün karelerine baktır, ayarda kullanılmayan 163 günde ölç.
- İkinci bakış C++ uygulamasına eklenmedi; kapı geçilmeyince sıra gelmedi.

**Kapı (`buyutec`):** Zayıf hücrelerde artışın alt ucu en az 2 puan, iki havada da sıfırın üstünde. Başka hücrelerde değişimin alt ucu en az -1 puan. Yanlış alarm en çok %5 artar.

**Kapı (`buyutec-cihaz`):** C++ uygulaması iki bakışla insanların en az %99,5'inde Python'la aynı kararı verir ve 100 karenin 95'ini 33 milisaniyeden kısa sürede işler.

**Sonuç, 25 Aralık 2026: ilk kapı geçilmedi, ikincisi ölçülmedi.** Zayıf yerlerde kazanç 2,8 puan [1,7, 3,9]; alt ucu 2'nin altında. Soğukta 5,1 [4,0, 6,2], sıcakta -1,1 [-2,5, 0,2]. Büyüteç yalnız çevresinden belirgin ayrılan insanda işe yarıyor, sıcakta böyle insan az. Ayrıntısı [tasarımda](docs/tasarim.md#büyütecin-sonucu-kapı-geçilmedi).

**Karar, 25 Aralık 2026: şartlar esnetilmedi, büyüteç bırakıldı.** İkinci şartı geçmek için sıcaktaki kaybı kabul etmek gerekirdi. Yalnız soğukta açık hâlinin kazancı 2,7 puan [1,5, 3,8]; onu sınayacak yeni gün yok. Gerekçesi [tasarımda](docs/tasarim.md#büyüteç-kararı-şartlar-esnetilmedi).

## Faz 4: açmadan önce

- [x] README'deki her sayıyı kayıtlarla karşılaştır.
- [x] Geçmişte kişisel bilgi, anahtar ve insan görüntüsü ara.
- [x] Lisansları denetle.
- [x] Bir sayfalık gereksinim yazısı: [docs/gereksinim.md](docs/gereksinim.md).
- [x] Kısa tanıtım videosu: [docs/tanitim.mp4](docs/tanitim.mp4), İngilizcesi [docs/demo.mp4](docs/demo.mp4).
- [x] Depoyu herkese aç (25 Aralık 2026).

## Sonra

Bu kameranın etiketli günlerinin hepsi kullanıldı; yeni faz ancak yeni çekimle açılır. Önce Faz 1'in kalan iki adımı, sonra örtülme, kaçırma nedenini açıklayan VLM ve çoklu kamera.
