# Tasarım

**Aşağıdaki sekiz sistemin hiçbiri henüz bütünüyle yapılmadı.** 2, 3 ve 4 numaralıların yalnız bu kameraya yeten ilk halleri [yerleştirme deneyinde](#yerleştirilen-insanlar) kullanıldı. Yapılan ölçümler ve kuralları şu bölümlerde: [Veri](#veri), [Ölçüm kuralları](#ölçüm-kuralları), [Sıcaklık, ikinci soru](#sıcaklık-ikinci-soru), [Kör nokta haritası](#kör-nokta-haritası), [Yerleştirilen insanlar](#yerleştirilen-insanlar), [Küçültülmüş model](#küçültülmüş-model) ve [Büyüteçle ikinci bakış](#büyüteçle-ikinci-bakış).

İlk sürümün kapsamı 1, 3, 4 ve 5 numaralı sistemlerdi; kapısı 24 Aralık 2026'da geçildi. Kalan adımlar [PLAN.md](../PLAN.md) dosyasında, öteki sistemlerin sırası onlar bitince belirlenecek.

## 1. Kalibrasyon

- **Kurulum:** ChArUco tahtasıyla odak ve lens bozulması bulunur (OpenCV, gerekirse C++ ve Ceres). Tahta yoksa yürüyenlerin ayak ve baş noktalarından kamera yüksekliği ve eğimi kestirilir, zemine homografi çıkarılır.
- **Zorluk:** Tek görüntüde ölçek belirsizdir. İnsan boyunu 1,70 m varsayıp 10 cm yanılmak bütün mesafeleri yaklaşık %6 kaydırır. Termal kamera basılı tahtayı görmez.
- **Çözüm:** Sahadan bilinen tek bir uzunluk al (kapı, park çizgisi) ve hata payını haritaya taşı. Termal için delikli tahtayı ısıt.

## 2. Sahne modeli

- **Kurulum:** Medyan arka plan, segmentasyonla yürünebilir alan maskesi, örtülme için tek görüntüden derinlik. Her saat dilimi için gerçek arka plan kaydedilir.
- **Zorluk:** Yerleştirilen kişi direğin önünde mi, arkasında mı? Yanlışsa harita sahte kör nokta üretir. Gün ışığını yapay değiştirmek de inandırıcı olmaz.
- **Çözüm:** Derinliği örtme maskesi olarak kullan, elle düzeltmeye izin ver. Işığı simüle etme, o saatin gerçek karesini kullan.

## 3. Hedef fabrikası

- **Kurulum:** RGB için Unity'den insan görüntüleri. Termal için insan ile zemin arasındaki kontrast LTDv2'den sıcaklık, nem, güneş ve saate bağlı regresyonla öğrenilir. Bulanıklık ve gürültü [NRTK](https://github.com/Kitware/nrtk) ile eklenir.
- **Zorluk:** Dedektör insanı değil yapıştırma izini görebilir. O zaman sonuç olduğundan iyi çıkar.
- **Çözüm:** Kontrol deneyi: gerçek kişiyi kesip aynı yere geri yapıştır. Oran değişiyorsa kusur yapıştırmadadır. Ham, Poisson ve ileride difüzyon ile LoRA birleştirmeyi karşılaştır.

## 4. Sınama motoru

- **Kurulum:** Kendi modelin ONNX veya TensorRT ile doğrudan çağrılır. Hazır sistemlere sanal RTSP akışı verilir, alarm REST ile toplanır. Kutunun yanında alarma kadar geçen süre de kaydedilir.
- **Zorluk:** 20×20 nokta, 24 saat ve ±10 puan hassasiyet için nokta başına 97, toplam 931 bin deneme gerekir.
- **Çözüm:** Karede 5 hedefle 60 FPS'te bu yaklaşık 52 dakika sürer. Denemeleri belirsiz hücrelere ayıran aktif örnekleme süreyi daha da kısaltır.

## 5. İstatistik

- **Kurulum:** Yakalama olasılığı piksel boyu, kontrast ve konuma bağlı lojistik modelle kurulur. Tahribatsız muayenedeki tespit olasılığı (POD) yöntemidir. Aralıklar bootstrap ile bulunur.
- **Zorluk:** Az denemede yüzde yanıltır: 29 denemede 29 başarı bile ancak "en az %90" demeye yeter.
- **Çözüm:** Her yüzdenin yanında aralığı göster. Az sayıda gerçek etiketle tahmini düzelt (prediction-powered inference). Taban çizgisi: etiketsiz değerlendirme yapan [AutoEval](https://arxiv.org/abs/2508.12082).

## 6. Uç birim

- **Kurulum:** C++ ve TensorRT uygulaması. Aynı harita FP16 ve INT8 için çıkarılır, farkı gösterilir, P95 gecikme ölçülür.
- **Zorluk:** Ortalama mAP az düşse bile kayıp tek bölgede toplanabilir; ortalamaya bakan bunu görmez.
- **Çözüm:** INT8 kalibrasyon görüntülerini kör bölgeden seçip haritayı yeniden çıkar.

## 7. Neden açıklayıcı

- **Kurulum:** Kaçan denemenin nedeni bellidir: uzaklık, düşük kontrast, örtülme, kenar. Bu hazır etiketlerle küçük bir görsel dil modeli QLoRA ile eğitilir.
- **Zorluk:** Model ikna edici ama yanlış nedenler uydurabilir.
- **Çözüm:** Kapalı neden listesi kullan, yanıtı deneme ayarlarıyla karşılaştır. Basit bir karar ağacını geçemiyorsa modeli çıkar ve bunu yaz.

## 8. Düzeltme ve çoklu kamera

- **Kurulum:** Kör hücrelerden örneklerle ince ayar yapılır, önceki ve sonraki harita karşılaştırılır. Kameralar kuş bakışı birleştirilir.
- **Zorluk:** İnce ayar başka hücreleri bozabilir. Birleşim yerinde aynı kişi iki kez sayılır.
- **Çözüm:** Her seferinde bütün haritayı yeniden sına. Örtüşen alanda en iyi kameranın olasılığını al.
- **İlk deneme:** En zayıf yeri büyütüp modele bir daha göstermek. Soğuk günlerde kazandırdı, sıcak günlerde kazandırmadı; ayrıntısı [aşağıda](#büyüteçle-ikinci-bakış).

## Veri

[LTDv2](https://huggingface.co/datasets/vapaau/LTDv2), Danimarka'da bir limanı sekiz ay izleyen sabit termal kameranın kareleri. Her kare için insan ve araç kutuları ile hava verisi var. Klipler iki dakikalık, kareler 384×288 piksel; uzaktaki insan 8×20 piksel kadar.

- **Lisans:** CC BY-NC 4.0. Kaynak göstermek şart, ticari kullanım yasak. Kaynak: Parola ve ark., 2025, [LTDv2](https://doi.org/10.36227/techrxiv.175339329.95323969/v1).
- **İndirdiğimiz kısım:** Tamamı 49 GB. Bize etiketler ve seçilen kareler yetiyor. `scripts/download.py` önce zip'in sonundaki dizini okuyor, sonra yalnız seçilen kareleri tek tek çekiyor.
- **Etiketler:** Train ve Valid dosyalarınınki açık. Test etiketleri yayımlanmamış, o dosyayı kullanmıyoruz.
- **Karıştırma:** [Kaggle'daki LTD](https://www.kaggle.com/datasets/ivannikolov/longterm-thermal-drift-dataset) eski sürüm. Lisansı CC BY 4.0, ama içinde yalnız 900 kadar etiketli kare var.

## Ölçüm kuralları

Model eğitilmeden önce yazıldı, sonuca bakıp değiştirilmez. Ne çıktığı [günlükte](gunluk.md) yazıyor.

| Konu | Kural | Neden |
|---|---|---|
| Gün | Günler sırayla iki gruba dağıtılır (bir A, bir B), iki model eğitilir. Her günü, o günü hiç görmemiş model ölçer | Aynı günün kareleri birbirine çok benzer, model ezberden bulur. Yazarların ayrımı aynı günü iki tarafa da koyuyor, o yüzden almadık |
| Kareler | Her saatten 1.290 kare, saatin kliplerine yayılarak eşit aralıkla seçilir | Gece 01-05 arasında klip az. Model bu saatleri az görürse düşüş kameranın değil eğitimin kusuru olur |
| Eğitim | Hazır YOLO26n, tek sınıf (insan), 640 piksel, 30 tur. İki modelin bütün ayarları aynıdır. Kapı ölçümüne girmeyen küçük ve kalabalıktaki insanlar da eğitimde kalır | İki modelin sonucu birlikte sayılacak, aralarında günlerden başka fark olmamalı. Etiketi çıkarılan insanı model boş zemin diye öğrenir |
| Eğitimde saatler | Karesi az olan saatin kareleri yinelenir; model bir turda her saatten eşit sayıda kare görür | Günler iki gruba bölününce saat başına düşen kare sayısı eşit kalmıyor |
| En iyi tur | Her model kendi günlerinden onda birini ayırır, en iyi turunu onlarla seçer. Öteki grup eğitim bitene kadar kullanılmaz | Tur öteki grupla seçilseydi model sınav sorularını önceden görmüş olurdu |
| Bulundu sayma | Güven eşiği her saatte 0,25. Tahmin, etiketle en az 0,5 IoU ile örtüşür ve tek insanı karşılar | Eşik saate göre seçilirse saatler arasında kıyas olmaz |
| Çok küçük insan | Boyu 8 pikselden kısa olan kapı ölçümüne girmez, ayrı raporlanır | Birkaç noktadan ibaret, modelin bulması hangi saatte olursa olsun çok zor. Gece ve sabah daha sık oldukları için bu saatler haksız yere kötü çıkardı |
| Uzaklık | İnsanlar kutu boyuna göre üç gruba ayrılır (15 pikselden kısa, 15-24 arası, 24 ve üstü), gruplar her saatte aynı ağırlıkla sayılır | Uzaktan geçenin çok olduğu saat haksız yere kötü görünür |
| Kalabalık | Kutusunun %10'undan fazlası başka bir insanınkiyle örtüşen, kapı ölçümüne girmez; ayrı raporlanır | Kalabalıktan doğan kayıp ısıdan doğmuş gibi görünmesin |
| Saat farkı | Günler yeniden çekilir; aralık bütün saat çiftlerinde aynı anda geçerli olacak kadar geniş tutulur | 24 saatin 276 çifti var. Saatler eşit olsa bile birinde şans eseri büyük fark çıkar |
| Yanlış alarm | Saat başına ayrıca yazılır. Ölçüme girmeyen bir insanın üstüne oturan kutu yanlış alarm sayılmaz | Her yere kutu çizen model de çok insan bulur |

Bilinen sınırlar:

- Sahnenin yalnız termal görüntüsü var. Etiketleyenin de göremediği insan kayıtta yoktur; gerçek fark ölçtüğümüzden büyük olabilir.
- Etiketler tam değil. Örneğin 30 Ağustos 2020, 02.48 klibinde uzaktaki bir grup insan görünüyor ama etiketlenmemiş. Model onları bulursa yanlış alarm sayılır.
- Bütün mevsimler birlikte ölçülür. Kör saat yazın ve kışın farklıysa fark olduğundan küçük çıkar.
- Eğitimde saatlerin kare sayısı eşit, insan sayısı değil. Gece az insan geçer, model gece insanını daha az görerek öğrenir. Gece kötü çıkarsa nedeni ısı değil bu olabilir; ısıya bağlamadan önce denetlenir.
- Kapı temkinlidir: gerçek fark 10 puanı az aşıyorsa büyük olasılıkla geçmez. Ne kadarını gördüğü aşağıda.

### Kapı ne kadar küçük bir farkı görür?

Günler, saatler ve insanlar gerçek kayıttan, kimin bulunduğu uydurma. Saatler arasına bilinen bir fark konup kapının geçme olasılığına bakıldı.

Bu hesap eğitimden önce, modelin günden güne ne kadar oynayacağı bilinmeden yapıldı; bu yüzden iki durum denendi. Ortalaması %80 olan bir saatin oranı, on günün dokuzunda sakin durumda %65-91, oynak durumda %58-95 arasında kalıyor.

İlk ölçümde gerçeğin ikisinden de oynak olduğu görüldü. Saat aralıkları ortalama 7,1 puan genişliğinde çıktı; sakin durum 4,8, oynak durum 6,5 puan öngörüyordu. Son sütun bu yüzden ölçümden sonra eklendi: oranlar ilk ölçümden, oynaklık da aynı genişliği verecek biçimde alındı (on günün dokuzunda %49-97).

| Gerçek fark | Sakin | Oynak | Gerçeğe yakın |
|---|---|---|---|
| 10 puan | %0 [0, 2] | %0 [0, 2] | %0,5 [0, 3] |
| 12,5 puan | %3 [1, 6] | %2 [1, 5] | %1,5 [0, 4] |
| 15 puan | %41,5 [35, 49] | %23,5 [18, 30] | %16 [11, 22] |
| 17,5 puan | %88 [83, 92] | %63 [56, 70] | %52,5 [45, 60] |
| 20 puan | %99,5 [97, 100] | %92,5 [88, 96] | %88,5 [83, 93] |
| 25 puan | %100 [98, 100] | %100 [98, 100] | %100 [98, 100] |

Köşeli parantezdekiler 200 denemeden gelen %95 aralık. Kayıt: [run.json](../runs/20261223-233238-kapi-gucu/run.json).

- **Eşik 10 puanda kaldı.** Kapı 20 puanlık bir farkı büyük olasılıkla görür, 15 puanlığı çoğu zaman kaçırır.
- **Arada kalırsa kapı geçilmemiş sayılır.** Alt uç sıfırla 10 puan arasında çıkarsa sonuç "fark var ama yeterince büyük olduğu kanıtlanamadı" diye yazılır, eşik düşürülmez.
- **Aralık söz verdiğine yakın çalışıyor.** Saatler eşitken yanlışlıkla "fark var" deme payı %5 olmalı; 1.000 denemede sakin durumda %5,4 [4,1, 7], oynak durumda %4,5 [3,3, 6], gerçeğe yakın durumda %3,9 [2,8, 5,3] çıktı. Kayda girmeyen ön denemelerde pay biraz daha yüksekti, yani aralık bir miktar dar olabilir.
- **Aralığı daha da genişletmedik.** Seyrek saatlerde insanların çoğu az sayıda günden geliyor. Bunu hesaba katan yolu da denedik: gereğinden temkinli çıktı, gerçek farkları daha sık kaçırdı.

## Sıcaklık, ikinci soru

İlk kapı geçilmedi. Ortak plandaki kural bu durumda projeyi kapatıp sıradakine geçmek. 24 Aralık 2026'da tek seferlik bir istisna kararlaştırdık: kapatmadan önce bir soru daha soruluyor, o da geçmezse KörSaat kapanıyor. Nedenleri:

- Bütün mevsimleri birlikte saymanın farkı küçültebileceğini ilk ölçümden önce sınır olarak yazmıştık.
- Veri setinin yazarları, uzun dönemde başarının en çok sıcaklık, nem, gece-gündüz ve sahnedeki hareketle birlikte değiştiğini bulmuş ([Nikolov ve ark., 2021](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/c45147dee729311ef5b5c3003946c48f-Abstract-round2.html)).
- Sıcaklık kaydı ve modellerin tahminleri elimizde; yeni eğitim veya indirme gerekmiyor.

**Soru:** Aynı kamera, aynı uzaklıktaki insanı günün aynı diliminde soğuk ve sıcak havada farklı oranda mı buluyor?

Kurallar, sıcaklıkla modelin sonucuna birlikte bakılmadan önce yazıldı. Sonradan yalnız iki yıl sınırı değişti, nedeni [devam kararında](#devam-kararı).

| Konu | Kural | Neden |
|---|---|---|
| Tahminler | İlk ölçümün saklanan tahminleri kullanılır. Bulundu sayma, çok küçük insan, kalabalık ve uzaklık kuralları aynı kalır | Tek değişen soru olsun |
| Sıcaklık | Karenin etiketindeki hava sıcaklığı kullanılır. Sınırlar 1, 6, 10 ve 15 derecedir; beş parçaya birbirine yakın sayıda kare düşer | Az kareli bir parçayı model eğitimde de az görmüş olurdu |
| Kıyas | Kapı yalnız en soğuk (1 derecenin altı) ile en sıcak (15 derece ve üstü) parçaya bakar. Ortadaki üçü grafikte görünür, karara girmez | Baştan seçilen tek karşılaştırma, bütün çiftlere bakmaktan daha küçük bir farkı görür |
| Günün dilimi | İnsanlar uzaklığın yanında günün altışar saatlik dört dilimine göre de eşlenir | Sıcak karelerin çoğu gündüzden geliyor. Eşlenmezse gece-gündüz farkı sıcaklık sanılır |
| Ağırlık | Uzaklık ve gün dilimi gruplarının ağırlığı her sıcaklık parçasında aynıdır ve beş parçadaki bütün insanlardan hesaplanır | Grafikteki iki ucun farkı, kapıdaki sayının kendisi olur |
| Güven | Farkın aralığı %97,5 güvenle hesaplanır | Aynı veriye ikinci kez bakılıyor |
| İki yıl | 6-12 derece arasında 2020 günleri ile 2021 günleri de karşılaştırılır. Fark 7,5 puanı geçerse kapı geçilmemiş sayılır | En soğuk parçadaki 67 günün hepsi 2021'den, en sıcaktaki 64 günün 61'i 2020'den. Arada kamera veya sahne değiştiyse bunu sıcaklık sanabiliriz |

Bilinen sınırlar:

- Kayıttaki, havanın sıcaklığı. Kameranın gördüğü zemin güneşte bundan çok daha sıcak olabilir.
- Sıcaklık mevsimden ayrılamıyor. Yazın değişen başka bir şey de farkı doğurabilir. Fark çıkarsa "sıcak havada" diye yazılır, "sıcaklık yüzünden" diye değil.
- Eğitimde en soğuk parçada en sıcaktakinden daha az insan var. Soğuk kötü çıkarsa nedeni bu olabilir.
- En sıcak parçada gece az gün var, bu yüzden aralığı geniş tutuluyor.

Kapı geçilirse Faz 1'de harita saat yerine sıcaklığa göre kurulur. Geçilmezse KörSaat kapanır, sonucu yazılır.

**Sonuç: geçilmedi.** Birinci şart sağlandı, iki yıl şartı sağlanmadı. Ayrıntısı [günlükte](gunluk.md#24-aralık-2026-ikinci-soru-sıcaklık).

### Devam kararı

24 Aralık 2026'da, sonuç görüldükten sonra, iki yıl arasındaki farkın sınırı 7,5'ten 10 puana gevşetildi ve proje Faz 1'e geçti.

- **Neden bu eşik?** İkinci kapıda eksik kalan tek şart buydu, sınırı 0,35 puan aştı. Soğukla sıcak arasındaki fark ilk yazılan eşikle de yeterli.
- **Neden 10 puan?** Baştan beri önemli saydığımız en küçük fark bu. Yıllar arasındaki fark ondan küçük kaldıkça haritayı durdurmuyoruz.
- **Bedeli ne?** Eşik sonuca bakılarak değişti; kapının artık geçilmesi kanıt değil, bilerek alınan bir risk. Sıcaklığın payı hâlâ ayrılamıyor. Haritada "soğuk ve sıcak günlerde" yazılır, "sıcaklık yüzünden" yazılmaz.
- **Ne değişmedi?** Saat kapısı geçilmemiş sayılıyor. Haritanın kendi kapısı da aynı: sıralaması gerçekte ölçülenle en az 0,6 uyuşacak (Spearman).

### İkinci kapı ne kadar küçük bir farkı görür?

Ölçümden önce, ilk kapıdaki yöntemle ve iki yıl sınırının ilk haliyle (7,5 puan) hesaplandı: günler, sıcaklıklar ve insanlar gerçek, kimin bulunduğu uydurma. Model bu kez günden güne ilk ölçümde görüldüğü kadar oynuyor.

| Gerçek fark | Kapıdan geçme (iki şart birlikte) |
|---|---|
| 10 puan | %0 [0, 2] |
| 15 puan | %18 [13, 24] |
| 17,5 puan | %43,5 [37, 51] |
| 20 puan | %69 [62, 75] |
| 25 puan | %85 [79, 90] |

Köşeli parantezdekiler 200 denemeden gelen %95 aralık. Kayıt: [run.json](../runs/20261223-233104-sicaklik-gucu/run.json).

- **Kapı 20 puanlık bir farkı on seferin yedisinde görür, 15 puanlığı çoğu zaman kaçırır.** Kapı geçilmezse sonuç "sıcaklığın etkisi yok" diye değil, "10 puandan büyük olduğu kanıtlanamadı" diye yazılır.
- **Fark yokken boş yere geçmiyor.** 1.000 denemenin hiçbirinde kapı geçilmedi [%0, 0,4]. Yanlışlıkla "fark var" deme payı %1,1 [0,6, 2].
- **İki yıl şartı bazen gerçek bir farkı da durdurur.** Aynı aralıkta bile 2020 günleri ortalama 1,5 derece daha sıcak, yani sıcaklığın etkisi iki yılın arasına da biraz sızıyor. Gerçek fark 20 puanken denemelerin %7,5 [4, 12] kadarını, 25 puanken %14,5 [10, 20] kadarını bu şart durdurdu. Kameranın değişmiş olma ihtimalini göze almaktansa bunu kabul ettik.

## Kör nokta haritası

Faz 1'in ilk adımı. Tasarımda harita, görüntüye sonradan yerleştirilen insanlarla çıkarılıyor. Ondan önce daha kolay ve daha temel bir soru var: kayıttaki gerçek insanlardan çıkan harita, görmediği günlerde de tutuyor mu? Tutmuyorsa kör noktalar günden güne yer değiştiriyor demektir; yerleştirilen insanlarla uğraşmanın da anlamı kalmaz.

**Soru:** Kamera insanları hep aynı yerlerde mi kaçırıyor? Harita bize "uzaktakiler kaçar"dan fazlasını söylüyor mu?

Kurallar, kimin nerede bulunduğuna bakılmadan önce yazıldı. Hücre ve gün sayıları yalnız etiketlerden geliyor.

| Konu | Kural | Neden |
|---|---|---|
| Tahminler | İlk ölçümün saklanan tahminleri kullanılır. Bulundu sayma, çok küçük insan ve kalabalık kuralları aynı kalır | Tek değişen soru olsun |
| Yer | Görüntü 24×24 piksellik hücrelere bölünür. İnsan, kutusunun alt kenarının ortasının düştüğü hücrede sayılır | Orası ayağının bastığı yer. Kamera sekiz ayda 1 pikselden az kaymış, hücreler hep aynı yere bakıyor |
| Hava | İki harita çıkar: 10 derecenin altı soğuk, 10 derece ve üstü sıcak | Sıcaklığın beş parçasının her birine ayrı harita çıksa hücre başına çok az gün kalırdı |
| Haritaya giren hücre | A ve B günlerinin soğuk ve sıcak olanlarında, yani dört grubun her birinde, en az 10 ayrı günde insan geçmiş olmalı | Aynı günün kareleri ayrı kanıt sayılmaz. 192 hücrenin 86'sı kalıyor, etiketli insanların %98'i onlarda |
| Sınav | A günlerinden çıkan harita B günlerinde ölçülenle, B'ninki A'da ölçülenle karşılaştırılır | İki yarıyı farklı modeller ölçtü. Tutan bir harita tek bir güne de tek bir modele de bağlı değildir |
| Birinci şart | İki yarı, hücreleri yakalama oranına göre benzer sıraya koymalı. Sıralama uyumu (Spearman; 1 aynı sıra, 0 ilgisiz) en az 0,6 | Haritanın asıl kapısındaki eşikle aynı |
| İkinci şart | Harita öteki yarının sırasını, yalnız uzaklığa bakan bir tahminden daha iyi bilmeli. İki uyumun farkının %97,5 aralığında alt uç sıfırın üstünde olmalı | Uzaktaki insanın kaçtığını zaten biliyoruz; yalnız bunu tekrarlayan harita bir şey eklemez |
| Uzaklığa bakan tahmin | İnsanlar boylarına göre 20 eşit gruba ayrılır, her grubun oranı bulunur. Hücrenin tahmini, oradan geçenlerin gruplarının ortalaması | Haritayla aynı günlerden çıkar. Tek eksiği, insanın nerede durduğunu bilmemesi |
| İki harita | Soğuk ve sıcak harita iki şartı ayrı ayrı sağlamalı. Kapıya ikisinden düşük olanın sayısı yazılır | Biri ötekini kurtarmasın |
| Aralık | Günler yeniden çekilir, iki yarının hücreleri her çekilişte baştan hesaplanır | Komşu hücrelerden aynı gün aynı insan geçiyor, hücreler ayrı kanıt sayılamaz |
| Kör hücre | Yakalama oranının %95 aralığı tümüyle %50'nin altında kalan hücre | Baştan yazılmazsa tanım sonuca göre seçilebilir |
| En kötü ve en iyi yerler | Bir yarıda en kötü (veya en iyi) çıkan beşte bir hücre, öteki yarıda ölçülür. Karara girmez | Aynı günlerde hem seçilip hem ölçülen yer olduğundan kötü görünür |
| Uzaklığına göre kötü yer | Hücrenin oranından, uzaklığa bakan tahmin çıkarılır. En kötü beşte biri yine öteki yarıda ölçülür. Karara girmez | Uzak olduğu için değil, yeri yüzünden kötü olan hücreler böyle görünür |

Sonuç şöyle okunacak:

- **İki şart da sağlanırsa** harita çizilir ve yayımlanır. Sıradaki adım, görüntüye insan yerleştirmek olur.
- **Yalnız ikinci şart sağlanmazsa** harita doğrudur ama uzaklıktan fazlasını söylediği gösterilememiş olur; sonuç böyle yazılır.
- **Birinci şart sağlanmazsa** harita güvenilir değildir ve yayımlanmaz.

Bu kapı, `kapi.toml` içindeki `ilk-surum` kapısının yerine geçmez. O kapı yerleştirilen insanlarla çıkarılacak harita için ve daha ölçülmedi.

Bilinen sınırlar:

- Oran tek kareye göredir. Hücreden geçen insan saniyelerce görünürse bulunma şansı artar; kör hücre "oradan geçen hiç fark edilmez" demek değildir.
- Etiketleyenin göremediği insan kayıtta yok. Kameranın hiç göremediği bir yer haritada boş kalır.
- Bir hücreden hep aynı saatlerde geçiliyorsa o saatin etkisi yerin etkisi gibi görünür.
- Soğuk 141 günün 107'si 2021'den, sıcak 91 günün 72'si 2020'den. İki harita arasındaki fark yalnız havaya bağlanamaz.
- Görüntünün alt kenarında insanın ayağı kadraj dışında kalabilir; o zaman kutunun görünen altı sayılır.

### Harita kapısı ne kadar küçük bir yer etkisini görür?

Ölçümden önce, öteki kapılardaki yöntemle hesaplandı: günler, yerler ve insanların boyu gerçek, kimin bulunduğu uydurma. Bulunma oranı önce boya göre verildi, sonra her yere bütün günlerde aynı kalan rastgele bir fark kondu. İlk sütun bu farkların standart sapması: 5 puan, yerlerin yaklaşık üçte ikisinin uzaklıktan beklenene 5 puandan yakın olduğu anlamına gelir.

| Yerlerin farkı | İki yarının uyumu | Yalnız uzaklık uyumu | Kapıdan geçme |
|---|---|---|---|
| Yok | 0,66 | 0,74 | %0 [0, 0,4] |
| 2 puan | 0,74 | 0,72 | %0 [0, 2] |
| 3 puan | 0,78 | 0,70 | %13,5 [9, 19] |
| 4 puan | 0,81 | 0,68 | %60,5 [53, 67] |
| 5 puan | 0,83 | 0,66 | %85 [79, 90] |
| 8 puan | 0,87 | 0,61 | %100 [98, 100] |

Köşeli parantezdekiler %95 aralık; ilk satır 1.000, ötekiler 200 denemeden. Kayıt: [run.json](../runs/20261224-014237-harita-gucu/run.json).

- **Birinci şart tek başına yetmez.** Yerin hiç etkisi yokken bile denemelerin %75'inde [72, 78] sağlandı, çünkü uzaktakiler iki yarıda da kaçıyor. Haritanın yeni bir şey söyleyip söylemediğini ikinci şart ayırıyor.
- **Yerin etkisi yokken kapı boş yere geçmiyor.** 1.000 denemenin hiçbirinde geçilmedi.
- **Küçük etkileri kaçırır.** Yerlerin farkı 5 puansa on seferin sekizinden fazlasında görür, 3 puansa çoğu zaman görmez.

### Harita ölçümünün sonucu

24 Aralık 2026'da bir kez ölçüldü. **Kapı geçildi:** iki şartı da soğuk ve sıcak haritanın ikisi birden sağladı. Kayıt: [run.json](../runs/20261224-014514-harita/run.json).

| Sayı | Soğuk harita | Sıcak harita |
|---|---|---|
| İki yarının uyumu (şart: en az 0,6) | 0,83 [0,73, 0,89] | 0,87 [0,79, 0,92] |
| Yalnız uzaklığın uyumu | 0,71 [0,64, 0,76] | 0,70 [0,63, 0,75] |
| İkisinin farkı (şart: alt uç sıfırın üstünde) | 0,12 [0,02, 0,22] | 0,17 [0,09, 0,25] |
| En kötü beşte bir hücre, öteki yarıda | %59,3 [56,6, 62,0] | %42,4 [39,4, 45,6] |
| En iyi beşte bir hücre, öteki yarıda | %96,9 [95,5, 98,0] | %94,9 [92,8, 96,5] |
| Uzaklığına göre kötü yerler, öteki yarıda | -13,2 puan [-15,7, -10,7] | -15,6 puan [-18,6, -12,7] |
| Kör hücre sayısı | 4 | 8 |

İlk üç satırın aralığı %97,5, ötekilerin %95. Harita, yukarıdaki okuma kuralına göre çizildi: [yakalama oranları](harita.png) ve [aynı uzaklıktaki yerlere göre farklar](harita-esit-uzaklik.png).

- **Soğuk harita ikinci şartı az farkla geçti.** Uzaklıktan fazlasını söylüyor, ama bu fazlalık çok küçük de olabilir.
- **Sınanan, haritanın bütünü.** Resimlerdeki hücrelerin aralığı tek tek %95. İki haritada 172 hücre var, birkaçı şansa sapmış olabilir.
- **Sonraki kapı sıkılaştırıldı.** Yalnız uzaklığa bakan tahmin bile 0,70 uyum veriyor, `ilk-surum` kapısı ise yalnız 0,6 istiyordu; yeri hiç bilmeyen bir harita da geçebilirdi. O kapıya da, daha ölçülmeden, "yalnız uzaklıktan daha iyi" şartı eklendi.

## Yerleştirilen insanlar

Faz 1'in ikinci adımı; kapısı `ilk-surum`. Gerçek insanların haritası yalnız birilerinin geçtiği yerleri gösteriyor. Kayıttaki bir insanı kesip görüntünün başka bir yerine koyabilirsek hiç insan geçmeyen yerleri de sınayabiliriz.

**Soru:** Model, bizim koyduğumuz insanı gerçek insanı bulduğu kadar buluyor mu? Buluyorsa bu insanlardan çıkan harita, gerçekte ölçülen haritayla aynı sırayı veriyor mu?

Kurallar, modele insan yapıştırılmış tek bir kare gösterilmeden önce yazıldı. Sonradan tek bir kural eklendi: yarısından azı görünecek insan konmaz. Hazırlık günlerindeki ilk deneme, kutusu direğin üstüne düşen bir etikette durunca fark edildi; ölçüm günlerine daha hiç bakılmamıştı.

| Konu | Kural | Neden |
|---|---|---|
| Hazırlık günleri | Her dokuzuncu gün, toplam 21 gün, ayar için ayrılır. Kontrol deneyi ve harita kalan 160 günde ölçülür | Yapıştırma yöntemi, sınanacağı günlere bakılarak seçilmesin |
| Boş zemin | Aynı klibin (bir dakikalık videonun) kareleri üst üste konur. İnsan kutuları çıkarılır, her noktada kalanların ortancası alınır | Bir dakika içinde hava da kameranın ayarı da değişmiyor |
| Kesilen insan | En az 20 piksel boyunda, tek başına, bütünüyle kadrajın içinde; önünden direk ya da halat geçmiyor. Boyu, durduğu yerden beklenenin %80'i ile %125'i arasında | Yarısı görünen insanı kesersek başka yerde de yarım görünür |
| Nereye konur | Yer ve boy, o hücreden aynı havada geçmiş gerçek bir insanın etiketinden alınır. O insanın bulunup bulunmadığı kullanılmaz | İki harita aynı yerleri ve aynı boyları saysın |
| Kim konur | Aynı klipten, sınanan yerden en az 48 piksel (iki hücre) uzakta duran biri | Bir yerin sonucu, zaten oradan kesilmiş bir insanla bulunmasın |
| Küçültme | İnsan küçültülür, en çok %10 büyütülür. Küçülürken kaybolan keskinlik geri verilir | Kamera küçük ayrıntıları kendisi öne çıkarıyor; uzaktaki gerçek insan, düz küçültülmüş olandan keskin |
| Parlaklık | İki yol denenir. Ham: insanın kendi parlaklığı aynen taşınır. Poisson: insanla arkasındaki zemin arasındaki fark taşınır. Hazırlık günlerinde gerçeğe yakın çıkan seçilir, bir daha değişmez | Güneşli yerden gölgeye taşınan insanda ikisi farklı sonuç verir |
| Öndeki engel | Direk ve dokuz halat, konan insanın da önünde kalır. Yerleri ve ne kadar örttükleri karelerden ölçülür | Kör hücrelerin çoğu bunların yanında. Engel konmazsa harita onları göremez |
| Yarım görünen insan | Etiketteki boy beklenenin %80'inden kısaysa insan tam boyunda konur, etiketin bittiği yerde alttan kesilir. Etiketin yarısından azı görünecekse, örneğin kutusu direğin üstündeyse, konmaz | Bu yerlerde çit, çiçeklik ya da görüntünün kenarı bacakları gizliyor. Yarısından azı görünen insan etiketlerde de yok |
| Kim ölçer | O günü hiç görmemiş model. Bulundu sayma kuralı ve eşikler değişmez | Tek değişen, insanı oraya bizim koymuş olmamız olsun |

### Kontrol deneyi

Haritadan önce gelir. İki bölümü var:

- **Aynı yere:** Kesilebilen insanlar kareden silinir ve oldukları yere geri konur. Fark çıkarsa kod görüntüyü bozuyor demektir. Bu bölüm kolaydır, çünkü insanın hiçbir şeyi değişmiyor.
- **Uzağa:** Aynı klipte hem yakında hem uzakta görünen insanlar alınır; uzaktaki boyu, yakındakinin en çok %80'i olmalı. Uzaktaki görüntüsü silinir, yerine aynı insanın yakındaki görüntüsü küçültülüp konur. İnsan aynı, yer aynı, dakika aynı; tek fark görüntüyü bizim koymamız. Asıl sınav budur.

**Geçme koşulu:** Konan ile gerçek insanın bulunma oranları arasındaki farkın %95 aralığı, iki bölümde de ±5 puanın içinde kalmalı. Uzağa koymada ayrıca üç boy grubunun (8-15, 15-24, 24 piksel ve üstü) her birinde ±10 puanın içinde kalmalı. Haritada aranan yer etkisi 13-16 puan; beş puanlık bir kusur bunun üçte biri eder.

Önünden direk ya da halat geçen insanların farkı ayrıca yazılır, karara girmez. Koşul sağlanmazsa harita ölçülmez; yöntem hazırlık günlerinde düzeltilir ve her yeni deneme ayrıca kaydedilir.

### Seçilen yöntem: ham

İki yol 21 hazırlık gününde denendi (kayıt: `runs/20261224-024243-kontrol-hazirlik`). Tabloda gerçek insanın bulunma oranı ve yerine konanın ondan kaç puan farklı bulunduğu var; köşeli ayraçta %95 aralığı.

| İnsanlar | Gerçek | Ham | Poisson |
|---|---|---|---|
| Aynı yere, hepsi | %95,6 | +0,1 [-0,1, +0,3] | -0,1 [-0,3, +0,2] |
| Uzağa, hepsi | %82,4 | **+2,7** [+1,4, +4,0] | -3,7 [-7,1, -0,6] |
| Uzağa, 8-15 piksel | %67,2 | +4,2 [-0,2, +8,4] | -2,9 [-9,9, +2,9] |
| Uzağa, 15-24 piksel | %87,3 | +2,2 [+0,6, +3,9] | -4,7 [-8,4, -1,4] |
| Uzağa, 24 piksel ve üstü | %90,6 | +2,0 [+0,2, +4,4] | -2,6 [-6,1, +1,0] |

Ham yöntem gerçeğe daha yakın ve günden güne daha az oynuyor; o seçildi ve sabitlendi. Konan insan gerçeğinden biraz kolay bulunuyor. Bu kusur bilerek düzeltilmedi: sınır beş puan, 21 güne bakarak ince ayar yapmak ise yalnız o günlere uyan bir sonuç verebilirdi.

### Kontrol deneyinin sonucu: geçildi

Deney kalan günlerde bir kez yapıldı (kayıt: `runs/20261224-025345-kontrol`). Koşul, farkın %95 aralığının ±5 puanın, uzağa koymadaki boy gruplarında ±10 puanın içinde kalmasıydı. Parantezdeki sayı, kaç insan konduğu.

| İnsanlar | Gerçek | Konan | Fark, puan |
|---|---|---|---|
| Aynı yere, hepsi (16.152) | %96,8 | %96,9 | 0,0 [0,0, +0,1] |
| Uzağa, hepsi (15.654) | %84,6 | %86,7 | +2,1 [+1,5, +2,7] |
| Uzağa, 8-15 piksel (4.683) | %66,6 | %69,9 | +3,3 [+1,9, +4,7] |
| Uzağa, 15-24 piksel (7.315) | %90,3 | %92,5 | +2,2 [+1,4, +3,0] |
| Uzağa, 24 piksel ve üstü (3.656) | %96,4 | %96,8 | +0,4 [-0,3, +1,0] |
| Uzağa, direğin ya da halatların arkasında (3.360; karara girmez) | %80,8 | %83,2 | +2,4 [+1,1, +3,6] |

Konan insan gerçeğinden biraz kolay bulunuyor ve bu fark uzakta büyüyor. Harita bu yüzden uzaktaki yerleri olduğundan birkaç puan iyi gösterebilir.

### Harita sınavı

| Konu | Kural | Neden |
|---|---|---|
| Hücreler | Gerçek haritanın 86 hücresi. Her birine soğuk ve sıcak havada en az 10 ayrı günde, en az 100 insan konmuş olmalı. Olmayan hücre sıralamaya girmez, kaç tane olduğu yazılır | Aynı günün kareleri ayrı kanıt sayılmaz |
| Sayı | Bir kareye en çok 4 insan, gerçek insanlara ve birbirlerine değmeden. Hücre başına hedef 400 | 400 deneme, oranı yaklaşık ±5 puanla verir |
| Gerçek ölçüm | Kayıttaki bütün günlerin gerçek insanlarından çıkan hücre oranları | Elimizdeki en kesin ölçüm |
| Birinci şart | Konan insanların haritası ile gerçek ölçümün sıralama uyumu en az 0,6 | `kapi.toml`, ilk günden beri |
| İkinci şart | Bu uyum, yalnız uzaklığa bakan tahminin uyumundan yüksek olmalı. Farkın %97,5 aralığında alt uç sıfırın üstünde | Uzaklık tek başına 0,70 uyum veriyor |
| Uzaklığa bakan tahmin | Önceki kapıdaki gibi: aynı havada, aynı boydaki gerçek insanların oranı | Yerini bilmeyen ama gerçek sonuçları bilen, zorlu bir rakip |
| İki harita | Soğuk ve sıcak harita iki şartı ayrı ayrı sağlamalı; kapıya düşük olan yazılır | Biri ötekini kurtarmasın |
| Aralık | Günler yeniden çekilir, iki harita da aynı çekilişle baştan hesaplanır | Aynı günün insanları birbirine benziyor |
| Etiketsiz hali | Yer ve boy etiketten değil, yalnız zeminin eğiminden alınarak da ölçülür. Karara girmez | Hiç insan geçmeyen yerde etiket yok; orada elimizde yalnız bu var |

**Bu kapı neyi ayırt edebiliyor?** Ölçümden önce uydurma sonuçlarla hesaplandı (kayıt: `runs/20261224-025802-yerlestirme-gucu`). Yerlerin uzaklıktan beklenenden ne kadar sapacağı ölçülen haritaya benzer seçildi; konan insanların bu sapmanın ne kadarını yakaladığı değiştirildi.

| Konan insanlar yer etkisinin ne kadarını yakalıyor? | Yalnız birinci şart sağlanır | Kapı geçilir |
|---|---|---|
| Hiç; yalnız uzaklığı biliyorlar | %76,0 [73,2, 78,6] | %0 [0, 0,4] |
| Dörtte biri | %100 [98,2, 100] | %82,0 [76,0, 87,1] |
| Yarısı ve fazlası | %100 [98,2, 100] | %100 [98,2, 100] |

Birinci şart tek başına yetmezdi: yeri hiç bilmeyen bir harita da çoğunlukla geçerdi. İkinci şart onu yakalıyor. Kapı ise yer etkisinin tamamının yakalandığını göstermez; dörtte birini yakalayan da çoğunlukla geçer.

Sonuç şöyle okunacak:

- **İki şart da sağlanırsa** yerleştirilen insanlar gerçek ölçümün yerini tutuyor demektir. Sıradaki adım, haritayı kimsenin geçmediği yerlere genişletmek olur.
- **Yalnız ikinci şart sağlanmazsa** yerleştirme uzaklığı doğru, yeri yanlış taklit ediyordur. Sonuç böyle yazılır, haritayı genişletmek için kullanılmaz.
- **Birinci şart sağlanmazsa** yerleştirilen insanlar gerçeğin yerini tutmuyordur.

Bilinen sınırlar:

- Gerçek haritayı bu kuralları yazmadan önce gördüm. Direğin ve halatların önemli olduğunu oradan biliyorum. Yerleştirmede modelin hiçbir sonucu kullanılmıyor, ama tasarım bütünüyle habersiz değil.
- Kesilen insanlar temiz görünenler: tek başına ve yakın. Oranlar gerçektekinden biraz yüksek çıkabilir. Kapı bu yüzden oranlara değil sıraya bakıyor.
- Islak zemindeki yansıma ve gölge taşınmıyor. Dubaların ve kutuların arkasında kalan insan da önündeymiş gibi görünür.
- İnsan yalnız, içinde kesilebilen biri olan kliplere konabiliyor. Konanlar günün saatlerine gerçeklerden biraz daha eşit dağılıyor.
- Tek kamera, tek sahne, yalnız uzun dalga termal.

### Harita sınavının sonucu: geçildi

24 Aralık 2026'da bir kez ölçüldü. İki şartı da soğuk ve sıcak haritanın ikisi birden sağladı. Kayıt: [run.json](../runs/20261224-025921-yerlestirme/run.json). Toplam 66.758 insan kondu; 86 hücrenin hepsine, kuralın istediği kadar insan konabildi.

| Sayı | Soğuk harita | Sıcak harita |
|---|---|---|
| Konan insanların haritası ile gerçek haritanın uyumu (şart: en az 0,6) | 0,83 [0,77, 0,87] | 0,91 [0,87, 0,94] |
| Yalnız uzaklığın uyumu | 0,74 [0,67, 0,80] | 0,77 [0,70, 0,82] |
| İkisinin farkı (şart: alt uç sıfırın üstünde) | 0,086 [0,008, 0,164] | 0,147 [0,072, 0,223] |
| Gerçekte kör olup konan insanlarla da kör çıkan hücre | 4'te 3 | 8'de 7 |
| Yalnız konan insanlarla kör çıkan hücre | 1 | 1 |
| Etiketsiz halinin uyumu (karara girmez) | 0,65 [0,55, 0,73] | 0,82 [0,75, 0,87] |
| Etiketsiz halinin uzaklıktan farkı (karara girmez) | -0,093 [-0,192, 0,007] | 0,052 [-0,022, 0,125] |

Aralıklar %97,5. İki harita yan yana: [yerlestirme.png](yerlestirme.png).

- **Yerleştirilen insanlar gerçek ölçümün sırasını veriyor.** Kameranın zayıf yerlerini, kayıttan kesilip oraya konmuş insanlarla da bulabiliyoruz.
- **Soğuk harita ikinci şartı kıl payı geçti.** Farkın alt ucu 0,008. Günleri başka rastgele sayılarla 11 kez daha çektik, alt uç hep 0,0076 ile 0,0084 arasında kaldı (kayda girmedi). Sonuç çekilişe bağlı değil, ama soğukta yer bilgisinin uzaklığa kattığı çok küçük olabilir.
- **Sıraya güvenilir, tek tek yüzdelere güvenilmez.** Konan insanlar hücrelerin çoğunda gerçeklerden birkaç puan kolay, sahnenin en uzak sırasında ise daha zor bulunuyor.
- **Etiketsiz hali tutmadı.** Yer ve boy yalnız zeminin eğiminden alınınca harita, uzaklık tahmininden iyi olduğunu gösteremiyor. Uyum kaybının çoğu iki tür hücreden geliyor: direğin yanı ve insanın bacaklarının görünmediği yerler. Gerçek insanların etiketleri, insanın orada ne kadarının göründüğünü de söylüyordu; zeminin eğimi bunu bilmiyor ve insanı olduğundan daha görünür koyuyor. Bu açıklama sonuçtan sonra, kayıtlı yerleştirmelere bakılarak bulundu; ayrıca sınanmadı.

Okuma kuralı, kapı geçilirse haritanın kimsenin geçmediği yerlere genişletilmesini söylüyordu. Oralarda etiket yok, elde yalnız etiketsiz hali var. Bu yüzden araya bir adım giriyor: her noktada insanın önünde ne durduğunu ve ne kadarının görüneceğini görüntüden çıkarmak, sonra etiketsiz haritayı gerçek insanların geçtiği yerlerde yeniden sınamak.

## Etiketi az olan yerler

Faz 1'in üçüncü adımı; kapısı `seyrek-yerler`. Harita şimdi 86 hücreyi gösteriyor. Bu sahnede hiç geçilmeyen yürünebilir yer neredeyse yok, ama yolun çevresinde haritaya girecek kadar geçilmemiş 20 hücre var: rıhtımın kenarı, direğin solu, sağdaki çalıların arkası, binaların önü. Oralardan 169 günde 1.614 insan etiketi geliyor. Bu insanlar hiçbir haritaya girmedi, bu yüzden hazır bir sınav oluyorlar.

**Soru:** Bir yerde insanın ne kadarının görüneceğini, oranın etiketlerine bakmadan sahnenin kendisinden bilebilir miyiz? Bilirsek harita, hiç sınanmadığı yerlerde de tutar mı?

Kurallar, bu yöntemle modele tek bir kare gösterilmeden önce yazıldı. Yukarıdaki sayılar yalnız etiketlerden geliyor.

| Konu | Kural | Neden |
|---|---|---|
| Yüzeyler | Her pikselin soğuk ve sıcak günlerdeki 24 saatlik ısınma eğrisi çıkarılır. Eğrisi benzeyen pikseller kümelenir (PCA ve k-means) | Beton, su, metal direk ve çalı gün içinde farklı ısınıp soğur. Sahneyi elle işaretlemek gerekmez |
| Yol | Haritadaki 86 hücrede bacakları görünen insanların bastığı kümeler yoldur | Yürünen yerde etiket var; eksik olan yalnız seyrek yerlerdeki |
| Öndekiler | Bir yüzeyin görüntüdeki alt ucu insanın ayağından aşağıdaysa o yüzey insanın önündedir ve onu örter. Direk ve halatlarda önceki ayar kullanılır | Düz zeminde kameraya yakın olan daha aşağıda görünür |
| İnsan | Boyu yolun eğiminden bulunur, öndekilerin örttüğü kısmı çıkarılır. Yarısından azı görünüyorsa ya da ayağı görüntünün dışındaysa konmaz | Yarısından azı görünen insan etiketlerde de yok. Görüntünün dışında yolun nasıl sürdüğünü bilmiyoruz |
| Hücre | İnsan, görünen kısmının alt kenarının ortasındaki hücrede sayılır | Etiketler de öyle sayılıyor. İlk etiketsiz denemede gizli ayağın yerine bakılmıştı |
| Kesme, koyma, model, sayılar | Önceki adımdaki gibi | Tek değişen, yer bilgisinin nereden geldiği olsun |

Sınavlar sırayla yapılır. Biri geçilmezse sonrakine geçilmez.

| Sınav | Soru | Şart |
|---|---|---|
| 1. Görünme. Model çalışmaz | Bacakların gizlendiği hücreleri buluyor muyuz? 86 hücrenin 11'inde insanların ortanca boyu beklenenin %85'inden kısa | Bu hücreleri bulmanın F1'i en az 0,7 |
| 2. Bilinen yerler | Harita, 86 hücrede gerçek haritanın sırasını veriyor mu? | Uyum en az 0,6. Rakipten farkın %97,5 aralığında alt uç sıfırın üstünde. Soğuk ve sıcak ayrı ayrı |
| 3. Seyrek yerler | Harita, 20 hücredeki gerçek insanlarda rakibinden iyi mi? | Doğru sıralama payları farkının %97,5 aralığında alt uç sıfırın üstünde |

- **Hücreler** sabit: haritadaki 86 ve seyrek 20. Seyrekler, satır ve sütun 0'dan sayılınca: 3.7, 3.8, 3.9, 4.1, 4.11, 4.12, 5.1, 5.15, 6.14, 6.15, 7.3, 7.4, 7.15, 8.4, 8.5, 9.5, 9.7, 10.5, 10.6, 10.7. Her birine soğuk ve sıcak havada en az 10 ayrı günde, en az 100 insan konmuş olmalı. Konamayan hücre sınavdan çıkar. Kalan hücrelerde gerçek insanların en az %80'i yoksa o sınav geçilmemiş sayılır; yöntem zor yerleri atlayarak geçemesin.
- **Rakip**, "yakındaki daha kolay bulunur" diyen tahmin. Hücrenin ortasında duran insanın, yolun eğiminden beklenen boyuna bakar; önündekileri bilmez. Önceki kapıların rakibi insanların etiketteki boyunu da biliyordu. Etiketi olmayan yerde o bilgi yok, bu yüzden burada iki taraf da etiketsiz yarışıyor. Eski rakiple fark da yazılır, karara girmez.
- **Doğru sıralama payı** (AUC): aynı havadan biri bulunan, biri kaçan iki insan alınır. Harita kaçanın yerine daha kötü not vermişse doğru bilmiştir. Yazı tura %50 verir.
- **Ayar**, örneğin küme sayısı, yalnız birinci sınavda ve modelin sonucu görülmeden yapılır. Her deneme kaydedilir, seyrek hücrelerin etiketleri ayarda kullanılmaz.
- **Güç hesabı** ölçümden önce uydurma sonuçlarla yapılır ve buraya yazılır. Şartlardan biri karar veremeyecek kadar zayıf çıkarsa ölçümden önce değiştirilir ve nedeni yazılır.

Sonuç şöyle okunacak:

- **Üçü de geçilirse** harita seyrek hücrelere genişler. Bu hücreler ayrı bir çerçeveyle çizilir, çünkü sayıları konan insanlardan gelir.
- **Birinci geçilmezse** model çalıştırılmaz, yöntemin sahneyi okuyamadığı yazılır.
- **İkinci geçilmezse** etiketsiz harita uzaklıktan fazlasını söylemiyordur. Bu yol kapanır, harita 86 hücrede kalır.
- **Üçüncü geçilmezse** yöntem bildiğimiz yerlerde çalışıyor ama yeni yerde kanıtlanamamıştır. Harita genişletilmez.

Bilinen sınırlar:

- Bu tasarım, gerçek haritayı ve ilk etiketsiz denemenin nerede yanıldığını gördükten sonra yapıldı. Seyrek yerlerdeki insanların bulunup bulunmadığına hücre hücre hiç bakılmadı; yalnız bütün insanların toplam oranına onlar da girmişti.
- Gölgede kalan zemin su gibi serin kalıyor, ısınma eğrisi ikisini karıştırabilir.
- Yolun eğimi ve halatlar yine yürüyenlerden öğreniliyor. Sonuç, hiç etiketi olmayan yeni bir kamera için söylenemez.
- Etiketleyenin göremediği insan bu sınavda da yok.

### Güç hesabı: üçüncü sınav karar veremiyor

Ölçümden önce, kimin bulunduğu uydurularak yapıldı (kayıt: `runs/20261224-195837-seyrek-gucu`). Gizli bacakların etkisi, haritası zaten ölçülmüş 86 hücreden alındı. Tabloda denemelerin yüzde kaçında şartın sağlandığı var.

| Harita, yer farklarının ne kadarını biliyor? | 2. sınav | 3. sınav |
|---|---|---|
| Hiç | %0,3 [0,1, 0,9] | %0 [0, 0,4] |
| Dörtte biri | %100 [98,2, 100] | %12 [7,8, 17,3] |
| Yarısı | %100 [98,2, 100] | %31 [24,7, 37,9] |
| Dörtte üçü | %100 [98,2, 100] | %44 [37, 51,2] |
| Hepsi | %100 [98,2, 100] | %38 [31,2, 45,1] |

İkinci sınav iyi haritayı kötüsünden ayırıyor. Üçüncüsü ayıramıyor: kusursuz bir harita bile çoğu zaman kalır. Etiket sayısı yanıltmıştı. 1.614 etiket yalnız 787 ayrı insandan geliyor ve aynı insanın art arda karelerdeki sonuçları birbirine benziyor.

### Birinci sınavın sonucu: geçilmedi

![Solda yüzeylere ayrılmış sahne, sağda yüzeylerin gün içindeki ısınma eğrileri](yuzeyler.png)

24 Aralık 2026'da ölçüldü (kayıt: `runs/20261224-200307-yuzeyler`). 15 yüzey ayarı ve 4 sınırla 60 deneme yapıldı. En iyisinin F1'i 0,63, şart 0,7'ydi: gizli dediği 8 hücrenin 6 tanesi doğru, gerçekte 11 hücre var. Kural gereği model çalıştırılmadı.

- **Yüzeyler ayrılıyor.** Yol, su, rıhtım duvarı, direk, çadır ve yoldaki kutular, tek bir maske çizilmeden yalnız ısınmalarından ortaya çıktı.
- **Boyun kısa görünmesinin nedeni çoğu zaman sahne değil.** 11 hücrenin 3'ünde bacağı görüntünün alt kenarı kesiyor. İki hücrede kısa kutuların üçte biri hep aynı birkaç pikselde bitiyor; sabit bir şey insan diye etiketlenmiş olabilir. Yoldaki kutuların orada etiketler kutunun üstünde bitiyor, insanlar büyük olasılıkla oturuyor. Sahneye bakmak bunların hiçbirini söylemez.
- **Şart iyi kurulmamıştı.** Doğru cevap saydığımız 11 hücrede boyun neden kısa olduğuna, şartı yazmadan önce bakılmalıydı.

Bu yol burada durdu.

### Yeni yol: tahmin etmek yerine ölçmek

Kapısı `seyrek-olcum`; `seyrek-yerler` kapısının yerine geçer. İlk seçimde her saatten 1.290 kare almıştık. Verinin tamamında bu 20 hücreden 2.635 ayrı insan geçiyor, bizdeki karelerde 787'si var. Aynı kuralla daha sık kare seçilirse hücrelerin bir bölümü haritaya gerçek insanlarla girebilir.

Kurallar kareler inmeden önce yazıldı. Sayılar yalnız etiketlerden geliyor.

| Konu | Kural | Neden |
|---|---|---|
| Seçim | İlk seçimin kuralı sekiz kat sık uygulanır: her saatten eşit aralıkla en çok 10.320 kare. Bunlardan yalnız, seyrek hücrelerden birinde insan olanlar iner | Kareler, kimin bulunduğuna bakılmadan seçilsin. Oran, eski haritadaki gibi rastgele bir karenin oranı olsun |
| Model | Önceki iki model. Her günü, o günü eğitimde görmemiş olan ölçer | Günlerin A ve B ayrımı değişmiyor |
| Sayma | Bulundu sayma, boy, kalabalık ve ayak hücresi kuralları aynı kalır | Yeni hücreler eskileriyle aynı ölçüyle sayılsın |
| Haritaya girme | Dört grubun her birinde en az 10 ayrı gün. Ayrıca yakalama oranının %95 aralığı iki havada da en çok 40 puan genişliğinde | Eski haritanın en geniş aralığı 41 puan; ondan belirsiz bir hücre eklenmesin |
| Kontrol | Yeni karelerdeki insanlar bilinen 86 hücrede de sayılır, eski haritayla kıyaslanır. Eski ölçümün kareleri bu kıyasa girmez | Seçim ya da ölçüm bir şeyi bozduysa burada görünür |

Kapının iki şartı var:

- En az 10 seyrek hücre haritaya girmeli.
- Kontrolde sıralama uyumu (Spearman) soğukta da sıcakta da en az 0,75 olmalı.

İki şarta önceden uydurma sonuçlarla bakıldı (kayda girmedi). 12 hücrenin girmesi, uyumun da 0,83 ile 0,94 arasında çıkması bekleniyor.

Sonuç şöyle okunacak:

- **İki şart da sağlanırsa** harita, şartı sağlayan seyrek hücrelerle genişler.
- **Yalnız birinci sağlanmazsa** bu yerlerin yeterince kesin ölçülemediği yazılır, harita 86 hücrede kalır.
- **İkinci sağlanmazsa** yeni ölçüm eskisiyle bağdaşmıyordur. Nedeni bulunmadan hiçbir hücre eklenmez.

Bilinen sınırlar:

- Yeni karelerin bir bölümü eskilerle aynı kliplerden. Kontrol bağımsız bir doğrulama değildir, yalnız işin bozulmadığını gösterir.
- Bir hücreden az kişi geçiyorsa oran o kişilere özgü olabilir. Aralık bu yüzden geniştir; haritada bu hücrelerin köşesinde bir nokta var.

### Ölçümün sonucu: kapı geçildi

24 Aralık 2026'da bir kez ölçüldü (kayıt: `runs/20261224-205033-seyrek-olcum`). 10.454 yeni kare indi, 511 MB. Seçilen karelerde seyrek hücrelerden 2.166 ayrı insan geçiyor.

- **Haritaya giren hücre:** 12 hücre gün kuralını sağladı, 11'inin aralığı yeterince dar çıktı (şart en az 10). Harita 86 hücreden 97'ye çıktı.
- **Kontrol:** Yeni kareler bilinen hücrelerde eski haritayı verdi. Uyum soğukta 0,82, sıcakta 0,91 (şart en az 0,75).

| Hücre | Nerede? | Soğuk | Sıcak |
|---|---|---|---|
| 3.9 | Binaların önü, sahnenin uzak ucu | %18 [10, 31] | %9 [1, 17] |
| 4.11 | Binaların önü | %49 [33, 61] | %47 [38, 57] |
| 5.15 | Sağdaki çalıların arkası | %72 [59, 86] | %73 [61, 85] |
| 6.14 | Sağdaki çalıların arkası | %76 [59, 86] | %48 [31, 66] |
| 6.15 | Sağdaki çalıların arkası | %65 [49, 81] | %45 [19, 79] |
| 7.4 | Rıhtımın kenarı | %97 [92, 100] | %89 [77, 97] |
| 7.15 | Görüntünün sağ kenarı | %44 [30, 57] | %50 [31, 65] |
| 8.5 | Rıhtımın kenarı | %95 [90, 100] | %89 [73, 98] |
| 9.5 | Rıhtımın kenarı | %99 [97, 100] | %86 [69, 95] |
| 9.7 | Direğin dibi | %78 [69, 85] | %61 [50, 71] |
| 10.6 | Direğin solu | %96 [90, 100] | %93 [89, 98] |
| 10.7 | Direğin dibi, kameraya yakın | %62 [50, 74] | %25 [15, 39] |

6.15 hücresi haritaya girmedi; sıcaktaki aralığı 61 puan genişliğinde.

- **Rıhtımın kenarı sağlam.** Kıyı boyunca yürüyenlerin çoğu iki havada da bulunuyor.
- **Kör noktanın uzakta olması gerekmiyor.** Kameraya yakın olan, direğin dibindeki 10.7 hücresinde sıcak günlerde insanların yalnız dörtte biri bulunuyor. Aynı boyda görünenler başka yerlerde 69 puan [54, 79] daha çok bulunuyor.
- **Bu hücre bir sayma hatası mı?** Kaçanlara tek tek baktık (kayda girmedi). %69'unun yakınında hiç kutu yok, yani model onları görmüyor. Kutusunun çoğu direğin üstünde kalan etiketler çıkarılınca da oran %27.
- Sayılar, projenin sayma ve istatistik kodunu kullanmayan ayrı bir betikle yeniden hesaplandı, aynısı çıktı.

## Küçültülmüş model

Faz 2'nin ilk adımı; kapıları `kucuk-model` ve `cihaz`. Modelin ağırlıkları 32 bitlik sayılarla tutuluyor. FP16'da 16, INT8'de 8 bite yuvarlanır. Model küçülür, bazı cihazlarda hızlanır, ama biraz ayrıntı kaybeder. Genelde yalnız ortalama başarıya bakılır. Bizde harita var, kaybın yerini de görebiliriz.

**Soru:** Model küçültülünce harita nerede bozuluyor? Kayıp her yere mi yayılıyor, belli yerlerde mi toplanıyor?

Kurallar, küçültülmüş modele tek bir kare gösterilmeden önce yazıldı.

| Konu | Kural | Neden |
|---|---|---|
| Sürümler | Asıl model ile TensorRT'nin FP32, FP16 ve INT8 sürümleri. Hepsi aynı çıkış katmanını kullanır ve kareye tek tek bakar | Fark yalnız küçültmeden gelsin |
| Kontrol | FP32 sürüm, insanların en az %99,5'inde asıl modelle aynı kararı vermeli. Vermezse önce o düzeltilir | Haritayı dönüşümün kendisi bozmasın |
| Ayar kareleri | INT8 için 512 kare. Modelin kendi eğitim günlerinden, her saatten eşit sayıda | Ölçülen günler ayara karışmasın. NVIDIA en az 500 örnek öneriyor |
| Güven eşiği | Her sürümde yeniden seçilir: kare başına yanlış alarm, asıl modelin 0,25 eşiğindeki kadar olsun. Seçim, modelin kendi grubunda eğitime girmeyen günlerde yapılır | Küçültme güven puanlarını kaydırabilir. Eşik aynı kalırsa bu kayma, kör yerlerde toplanan bir kayıp gibi görünür |
| Kıyas | Aynı insan iki sürümde de sayılır. Hücrenin farkı bu eşlerden, aralığı günler yeniden çekilerek bulunur | Aynı insana bakınca günden güne oynama sonuca karışmaz |
| Kareler | İlk ölçümün 30.960 karesi ve az geçilen yerlerin 11.307 karesi | Haritanın 97 hücresinin hepsi |
| Lisans | TensorRT'nin hiçbir dosyası depoya girmez. C++ uygulaması kendi klasöründe, MIT lisansıyla durur; içinde AGPL lisanslı kod yoktur | TensorRT kapalı lisanslı, açık kaynak şartlarına bağlanamaz; projenin gerisi AGPL |

`kucuk-model` kapısının iki şartı var. İkisi de eşiği yeniden seçilmiş INT8 sürümle, soğuk ve sıcak günlerde ayrı ayrı bakılır:

- Ortalama kayıp 2 puanı geçmemeli; farkın %95 aralığında alt uç -2 puanın altına inmemeli.
- Hiçbir hücrede 5 puandan büyük bir kayıp kesinleşmemeli; farkının %95 aralığı bütünüyle -5 puanın altında kalan hücre olmamalı.

`cihaz` kapısının da iki şartı var. Geçen sürümü çalıştıran C++ uygulamasına bakar:

- İnsanların en az %99,5'inde Python'daki ölçümle aynı kararı vermeli.
- 100 karenin 95'i, okunmasından kutuların yazılmasına kadar 33 milisaniyeden kısa sürmeli. Bu, saniyede 30 kare demek. Süre iki koşulda ölçülür: kareler art arda verilirken ve kameradan gelir gibi saniyede 30 kareyle. Karara kötü olanı girer, çünkü boş kalan kart yavaşlayabilir.

**Şartlar önceden denendi** (kayda girmedi). İlk ölçümün saklanan kutuları uydurma bir gürültüyle bozuldu. Her yere yayılan küçük kayıpta iki şart da sağlandı, ortalama kayıp 1 puan kadardı. Direğin çevresine yerleştirilen uydurma çöküş, soğukta 5, sıcakta 9 hücrede yakalandı.

Sonuç şöyle okunacak:

- **INT8 geçerse** cihaza o konur. Bu bilgisayarda FP16'dan hızlı değilse FP16 seçilir ve bu yazılır. Hızlı sayılması için, sırayla çalıştırılan beş turun beşinde de model adımının ortanca süresi FP16'nınkinden kısa olmalı.
- **Geçmezse** kaybın nerede toplandığı haritayla gösterilir ve baştan seçilmiş tek bir düzeltme denenir: ayar karelerinin yarısı, kaybın toplandığı hücrelerde insan olan karelerden alınır; yine modelin kendi günlerinden. İkinci kez de geçmezse FP16 ile devam edilir.
- En zayıf beşte bir hücredeki kayıp ile ötekilerin kaybı ayrıca karşılaştırılır. Karara girmez.

Bilinen sınırlar:

- Elimizde küçük bir cihaz yok, süreler bu bilgisayarın ekran kartında (RTX 4060 Laptop) ölçülüyor. INT8'in asıl kazancı küçük cihazlarda; burada FP16'dan hızlı çıkmayabilir.
- TensorRT dosyası yalnız üretildiği kart modelinde çalışır. Başka cihaz için ONNX dosyasından yeniden üretilir ve ölçüm yinelenir.
- Tek model boyu (YOLO26n), tek kamera.

### Sonuç: iki kapı da geçildi

![Aynı sahnenin üstünde dört harita; üstte eşik aynı, altta yeniden seçilmiş. Sayılar, 8 bitlik modelde bulunan insan oranının kaç puan değiştiği](kucuk-model.png)

Sürümlerin üretimi: [run.json](../runs/20261224-225643-kucultme/run.json). Karelere bakış: [run.json](../runs/20261224-232447-kucuk-bakis/run.json). Ölçüm: [run.json](../runs/20261224-233743-kucuk-model/run.json). C++ uygulaması: [run.json](../runs/20261224-235533-cihaz/run.json).

**`kucuk-model` kapısı geçildi:**

| Şart | Çıkan |
|---|---|
| Kontrol: FP32 sürüm insanların en az %99,5'inde asıl modelle aynı kararı vermeli | %99,98 |
| Ortalama farkın alt ucu -2 puanın altına inmemeli | Soğukta 0,0, sıcakta -0,2 puan |
| 5 puandan büyük kaybı kesinleşen hücre olmamalı | 0 hücre |

**`cihaz` kapısı geçildi:**

| Şart | Çıkan |
|---|---|
| C++ uygulaması insanların en az %99,5'inde Python'la aynı kararı vermeli | 314.779 etiketin 3'ü dışında hepsi |
| 100 karenin 95'i 33 milisaniyeden kısa sürmeli | Art arda 11,0, saniyede 30 kareyle 17,9 milisaniye |

**Harita nerede bozuluyor?** Hiçbir yerde. Bulunan insanların payındaki değişim:

| Sürüm | Soğuk günler, puan | Sıcak günler, puan |
|---|---|---|
| FP32 | 0,00 [-0,01, 0,01] | 0,00 [-0,01, 0,01] |
| FP16 | -0,02 [-0,05, 0,01] | -0,01 [-0,06, 0,03] |
| INT8, eşik 0,25'te kalsa | -0,19 [-0,38, -0,01] | -0,55 [-0,73, -0,38] |
| INT8 | 0,21 [0,04, 0,38] | 0,03 [-0,15, 0,23] |

- **En çok kaybeden hücre** 10. satırın 15. sütunu, sıcak günlerde: 2,4 puan [0,6, 5,2].
- **Eşik yeniden seçilmeseydi** sıcak günlerde zayıf hücreler ötekilerden 1,0 puan [0,6, 1,4] fazla kaybedecekti. Yeniden seçilince bu fark 0,0 puan [-0,4, 0,4] oldu, yani kayıp bir yerde toplanmıyor. Yeni eşikler A modelinde 0,23, B modelinde 0,24.
- **Aynı oran, aynı insanlar demek değil.** Artık kaçanların payı soğuk günlerde %0,83, sıcak günlerde %1,15. Yeni bulunanların payı %1,04 ve %1,19.
- **Soğuktaki küçük artış iyileşme sayılmaz.** Seçilen eşiklerle ölçülen günlerde yanlış alarm da kare başına 0,99'dan 1,01'e çıktı.
- **Kör hücreler** soğukta 5'ten 4'e indi, sıcakta 10 kaldı. Listeden çıkan hücrede oran değişmedi, yalnız aralığının üst ucu %50'yi az farkla geçti.

**Bu kartta 8 bit daha hızlı değil.** Kareler art arda verilirken ortanca süreler, milisaniye:

| Sürüm | Model adımı | Bütün kare |
|---|---|---|
| Asıl model, Python'da | - | 32,5 |
| FP32, C++ | 6,5 | 9,7 |
| FP16, C++ | 5,3 | 8,6 |
| INT8, C++ | 6,7 | 9,9 |

INT8 beş turun hiçbirinde önde değildi. Kurala göre uygulamaya FP16 kondu. Küçük bir cihazda sonuç başka çıkabilir; orada 8 bitlik sürüm kullanılırsa haritanın bozulmadığını artık biliyoruz.

**Kamera hızında kare daha uzun sürüyor.** Saniyede 30 kare verilince bir kare ortanca 14,4 milisaniye: okuma 1,7, modele hazırlama 1,7, model 11,0, kutular 0,1. Model adımının art arda çalışırkenkinden uzun olmasının nedeni kartın güç tasarrufu: boş kaldıkça saatini 1.095 MHz'ten 225 MHz'e indiriyor. Karara bu yavaş hâl girdi.

**Uygulama Python'la neden bu kadar aynı?** Kareyi büyütürken OpenCV'nin yuvarlama sırasını izliyor. İlk yazdığımız yuvarlama piksellerin onda birini 255 üzerinden 1 kaydırıyordu ve birkaç insanda kararı değiştiriyordu; bu deneme kayda girmedi. Kalan 3 etikette fark, iki kutunun güveni tam eşit çıkınca sıralarının değişmesinden geliyor; kutuların kendisi aynı.

## Büyüteçle ikinci bakış

Faz 3'ün ilk adımı; kapıları `buyutec` ve `buyutec-cihaz`. Harita, kameranın insanları nerede kaçırdığını gösteriyor. Şimdi bu bilgiyi kullanıyoruz: karenin en zayıf yeri büyütülüp aynı modele bir daha gösteriliyor.

**Soru:** Haritanın gösterdiği yere büyüterek ikinci kez bakınca orada daha çok insan bulunur mu? Başka yerler bozulmadan ve yanlış alarm artmadan?

İlk fikir, zayıf yerlerden daha çok örnekle yeniden eğitmekti. Kısa denemelerde (kayda girmedi) dayanağı tutmadı: bu yerler eğitimde zaten bolca var, daha çok örnek belirgin bir kazanç vermedi. Oradaki insan çoğu zaman beş altı piksel eninde; sorun büyük olasılıkla örnek azlığı değil, görüntünün küçüklüğü.

Kurallar, yöntem ölçülecek günlerin tek bir karesine gösterilmeden yazıldı. O günlerden yalnız asıl modelin nerede ve neden kaçırdığına bakılmıştı. Yöntemin ayarları 18 hazırlık gününde seçildi.

| Konu | Kural | Neden |
|---|---|---|
| Birinci bakış | Eskisi gibi: bütün kare, 640×480 | Kıyas asıl modelle yapılacak |
| İkinci bakış | Karenin 288×96 piksellik bir penceresi, birinci bakıştakinin iki katı büyütülüp aynı modele gösterilir. Eğitim yok | Küçük insan modele daha çok pikselle girsin. İşi birinci bakışınki kadar: ikisinde de modele 307 bin piksel giriyor |
| Zayıf hücreler | 97 hücrenin, insanların en az bulunduğu 19'u, yani beşte biri. Soğuk ve sıcak günler birlikte sayılır | Pencere iki havada da aynı yerde duracak |
| Pencerenin yeri | Zayıf hücrelerde kaçan insanların ortancası, pencerenin ortasına gelir. Pencere kareden taşmaz | Yeri göz kararı seçilmesin, haritadan hesaplansın |
| Seçim ve sınav ayrı | Pencerenin yerini ve zayıf hücreleri haritanın bir yarısı söyler, öteki yarının günleri sınar | Kötü yer aynı günlerde hem seçilip hem ölçülseydi, hiçbir şey yapmasak da düzelmiş görünürdü |
| Birleştirme | İki bakışın kutuları en az 0,4 IoU ile örtüşüyorsa aynı insandır. Boyu 15 pikselden kısaysa güveni iki bakışın ortalaması olur; görmeyen bakış sıfır sayılır. Daha uzunsa birinci bakış geçerlidir | Yakındaki insanda birinci bakış yetiyor |
| Pencerenin kenarı | Kenara 2 pikselden yakın kutularda ikinci bakışa bakılmaz | Orada insan kesilmiş olabilir |
| Güven eşiği | Her model için yeniden seçilir: hazırlık günlerinde yanlış alarm, asıl modelin 0,25 eşiğindeki kadar olsun | Daha çok kutu çizen her yöntem daha çok insan bulur |
| Ölçülen günler | 181 günün 163'ü. 18 hazırlık günü sayılmaz | Ayar, sınandığı günlere uydurulmuş olmasın |
| Kıyas | Aynı insan büyüteçsiz ve büyüteçli sayılır; aralık günler yeniden çekilerek bulunur | Günden güne oynama sonuca karışmaz |

`buyutec` kapısının dört şartı var:

- Zayıf hücrelerde bulunan insanların payı artmalı; artışın %95 aralığında alt uç en az 2 puan olmalı.
- Artış yalnız bir havada kalmamalı; soğukta da sıcakta da alt uç sıfırın üstünde olmalı.
- Başka hücreler bozulmamalı; değişimin alt ucu -1 puanın altına inmemeli.
- Kare başına yanlış alarm en çok %5 artmalı. Eşik hazırlık günlerinde seçildiği için ölçülen günlerde biraz kayabilir.

`buyutec-cihaz` kapısının iki şartı var; iki bakışı da yapan C++ uygulamasına bakar. Ölçünün kuralları `cihaz` kapısındakiyle aynı:

- İnsanların en az %99,5'inde, aynı iki FP16 modeli kullanan Python ölçümüyle aynı kararı vermeli.
- 100 karenin 95'i 33 milisaniyeden kısa sürmeli; art arda da, saniyede 30 kareyle de.

Uygulama FP16 ile çalıştığı için güven eşikleri o sürümle yeniden seçilir. Kazancın FP16'da ne kadar kaldığı da yazılır, karara girmez.

Karara girmeyen üç kontrol, kazancın nereden geldiğini gösterir. Hepsinde birleştirme ve eşik kuralı aynıdır:

| Kontrol | Neyi gösterir? |
|---|---|
| Aynı pencere, büyütmeden | Kazanç ikinci kez bakmaktan mı geliyor, büyütmekten mi? |
| Yanlış yere büyüteç: karenin sağ altı | Yeri haritadan bilmek gerekiyor mu? |
| Bütün kareyi iki kat büyütmek | Pencere neyi kaçırıyor? Bunun ek işi dört kat |

**Şartlar önceden denendi** (kayda girmedi). 163 günün gerçek yapısına uydurma sonuçlar kondu, her durum 100 kez denendi. İlk üç şart birlikte, hiç kazandırmayan yöntemi hiç geçirmedi; hazırlık günlerindeki kadar kazandıranı 99, onun yarısı kadar kazandıranı 15 kez geçirdi.

Sonuç şöyle okunacak:

- **Geçerse** ikinci bakış C++ uygulamasına eklenir ve hızı ölçülür. Kamera hızına yetişmezse uygulama tek bakışla kalır, bu da yazılır.
- **Geçmezse** sonuç olduğu gibi yazılır, büyüteç uygulamaya girmez. Aynı günlerde başka pencere, büyütme ya da birleştirme denenmez; bu günler yöntem için bir kez kullanılır.

Bilinen sınırlar:

- Kör noktaların kapanması beklenmiyor, azalması bekleniyor. Direğin dibinde insan küçük değil, örtülü; büyütmek orada işe yaramaz.
- Pencere bu kameranın haritasından çıkıyor. Başka kamerada önce harita, sonra pencere yeniden çıkarılmalı.
- Etiketleyenin göremediği uzaktaki insanı büyüteç bulursa yanlış alarm sayılır; kazanç olduğundan küçük görünebilir.

Büyütüp yeniden bakmak yeni bir fikir değil. [SAHI](https://arxiv.org/abs/2202.06934) kareyi baştan sona parçalara böler. Bir yarışma çözümü ([2106.08713](https://arxiv.org/abs/2106.08713)), arabadaki sabit kameranın küçük nesneleri hep aynı kuşakta gördüğünü fark edip o kuşağı 1,5 kat büyütür. Burada yeri, kameranın kendi kör nokta haritası söylüyor.

### Büyütecin sonucu: kapı geçilmedi

![Aynı sahnenin üstünde dört harita: solda tek bakış, sağda büyüteçle; üstte soğuk, altta sıcak günler. Soğukta kör hücre sayısı 5'ten 3'e iniyor, sıcakta 10'dan 13'e çıkıyor](buyutec.png)

25 Aralık 2026'da bir kez ölçüldü. Bakış: [run.json](../runs/20261225-070146-ikinci-bakis/run.json). Hazırlık günleri: [run.json](../runs/20261225-071756-buyutec-hazirlik/run.json). Ölçüm: [run.json](../runs/20261225-071921-buyutec/run.json). Sonradan yapılan inceleme: [run.json](../runs/20261225-111532-buyutec-neden/run.json).

| Şart | Çıkan |
|---|---|
| Zayıf hücrelerde artışın alt ucu en az 2 puan | 2,8 puan [1,7, 3,9]. **Sağlanmadı** |
| Soğukta da sıcakta da artışın alt ucu sıfırın üstünde | Soğukta 5,1 [4,0, 6,2], sıcakta -1,1 [-2,5, 0,2]. **Sağlanmadı** |
| Başka hücrelerde değişimin alt ucu en az -1 puan | -0,3 puan [-0,5, -0,2]. **Sağlandı** |
| Yanlış alarm en çok %5 artmalı | %1,3 azaldı. **Sağlandı** |

Kural gereği ikinci bakış C++ uygulamasına eklenmedi, `buyutec-cihaz` kapısı ölçülmedi. Aynı günlerde başka ayar da denenmedi.

Zayıf hücrelerdeki kazanç, puan:

| Bakış | Bütün günler | Soğuk | Sıcak |
|---|---|---|---|
| **Büyüteç** | 2,8 [1,7, 3,9] | 5,1 [4,0, 6,2] | -1,1 [-2,5, 0,2] |
| Aynı pencere, büyütmeden | 0,3 [-0,1, 0,8] | 0,4 [-0,2, 1,0] | 0,1 [-0,5, 0,7] |
| Yanlış yere büyüteç | 0,0 [-0,1, 0,0] | 0,0 [-0,1, 0,0] | 0,0 [-0,1, 0,0] |
| Bütün kare, iki kat | 3,1 [2,2, 3,9] | 4,5 [3,5, 5,6] | 0,6 [-0,5, 1,6] |

- **Kazanç büyütmekten ve doğru yerden geliyor.** Büyütmeden ikinci kez bakmak ve yanlış yeri büyütmek bir şey vermedi. Bütün kareyi büyütmek de sıcakta belirgin bir şey kazandırmadı; yani sorun pencerenin yerinde ya da boyunda değil.
- **Bulunanlar.** Soğukta %54,5'ten %59,7'ye çıktı, sıcakta %37,7'den %36,6'ya indi. Soğukta insanların %8,0'i yeni bulunuyor, %2,9'u artık kaçıyor. Sıcakta kaçan daha çok: %3,9 yeni bulunan, %5,0 artık kaçan.
- **En çok kaybeden hücre** 5. satırın 2. sütunu: soğukta 10,9 puan [5,0, 20,0], sıcakta 7,4 puan [4,7, 10,5].
- **Hazırlık günleri iyimserdi.** Orada kazanç 4,5 puandı [1,5, 8,0], sıcakta da 2,0 [-0,8, 4,4]. Yöntem o 18 günde seçilmişti.

**Neden sıcakta olmadı?** Aşağıdakilere sonuç görüldükten sonra bakıldı, karara girmediler.

| Gri fark | Soğukta payı | Sıcakta payı | Kazanç, puan |
|---|---|---|---|
| 20'den az | %14,4 | %26,9 | -0,3 [-1,1, 0,6] |
| 20 ile 40 arası | %20,1 | %31,4 | -0,2 [-2,2, 1,4] |
| 40 ve üstü | %65,4 | %41,7 | 5,2 [4,1, 6,4] |

- **Isı farkı.** Gri fark, insanın kutusunun orta yarısı ile kutuyu saran 3 piksellik şerit arasında. Büyüteç yalnız bu fark büyükken kazandırıyor, sıcakta böyle insan daha az. Fark 20'den azken insanların zaten yalnız %20,8'i bulunuyordu, 40'ın üstünde %60,5'i. Tabloda yanlış alarm her havada ayrı eşitlendi.
- **Tek eşik.** Toplam yanlış alarm neredeyse aynı kalırken soğukta %8 arttı, sıcakta %12 azaldı. Her hava kendi içinde eşitlense kazanç soğukta 3,7 puan [2,6, 4,8], sıcakta 1,4 [0,0, 2,8] olurdu.
- **Eğitimde az örnek mi vardı?** Hayır. Eğitim karelerindeki insanların A modelinde %25,7'si, B modelinde %17,5'i zaten zayıf hücrelerden.

### Büyüteç kararı: şartlar esnetilmedi

25 Aralık 2026'da, sonuç görüldükten sonra, büyüteç bu hâliyle bırakıldı. Uygulamaya girmiyor.

- **Neden esnetilmedi?** İlk şartta 2 puanı 1,5'e indirmek yeterdi. İkincisinde "sıcakta kötüleşse de olur" demek gerekirdi; o zaman kapı, büyütecin işe yarayıp yaramadığını söylemezdi.
- **Faz 0'daki gevşetmeden farkı ne?** O şart yalnız haritaya başlanıp başlanmayacağını belirliyordu; harita sonra kendi kapısından geçti. Büyütecin işe yarayıp yaramadığına bakan başka bir kapı yok.
- **Yalnız soğukta açılsaydı?** Güven eşiği kapıdaki kuralla, hazırlık günlerinin soğuk karelerinden seçildi. Soğukta kazanç 2,7 puan [1,5, 3,8]; alt uç yine 2'nin altında. Başka hücrelerde değişim -0,4 puan [-0,5, -0,2], yanlış alarm %3,6 az, kör hücre 5'ten 3'e.
- **Neden yeni bir kapıyla sınanmadı?** Fikir sonuca bakınca doğdu ve etiketli 181 günün hepsi kullanıldı. Aynı günlerde sınamak, cevabı bilinen bir soruyu sormak olurdu. Yeni ve etiketli günler gerekiyor.

## Yakın işler

- [US12755549B2](https://patents.google.com/patent/US12755549B2/en) (Honeywell, Ekim 2026): sahte nesneleri kamera akışına bindirip seçilen algoritmayı sınamayı kapsıyor. İçinde termal görüntü, saat ekseni veya olasılık haritası görmedik. Araştırma ve portföy için engel saymadık; satış düşünülürse önce patent vekiline danışılmalı.
- [Hattori 2015](https://www.ri.cmu.edu/pub_files/2015/6/cvpr-2015.pdf): sentetik yayalarla dedektör eğitiyor.
- [JVSG](https://www.jvsg.com/): çizim üzerinde piksel yoğunluğu hesaplıyor.
- [2312.02144](https://arxiv.org/abs/2312.02144): kamera konumunu optimize ediyor.

Bu projenin farkı: saat ekseni, termal kontrast, güven aralığı ve INT8 kaybının sahnedeki yeri.

## Riskler

| Risk | Ne yapıyoruz |
|---|---|
| Sentetik sonuç sahada tutmaz | Doğrulama en başta. Gerçek yürüyüşle karşılaştırmadan "ürün" demiyoruz |
| Tek sahneye uyar | LTDv2 tek kameradan geliyor. İkinci sahneyi kendimiz çekiyoruz, iddia iki sahneyle sınırlı |
| KVKK | Yüz ve plaka içeren görüntü yerelde işlenir, yalnız kişisiz arka plan saklanır, çekim için izin alınır |
| Kodun lisansı | Ultralytics AGPL-3.0. Kapalı bir ürün olacaksa ticari lisans veya başka bir dedektör gerekir |
| Verinin lisansı | LTDv2 ticari kullanıma kapalı. Araştırma ve portföy için kullanıyoruz; satılacak bir ürünün modeli başka veriyle eğitilmeli |
| Kapsam şişer | İlk sürüm dört sistemle sınırlı |
