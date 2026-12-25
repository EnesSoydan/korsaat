# Günlük

Ne yaptığımızı, nerede takıldığımızı ve nasıl çözdüğümüzü proje ilerledikçe buraya yazıyoruz. Haritanın ve yerleştirmenin adımları, resimlerle birlikte [ayrı bir sayfada](nasil-calisiyor.md).

## 23 Aralık 2026: ölçüm kodu ve veri hazır

### Neyi öğrenmek istiyoruz?

Termal kamera ışığı değil ısıyı görür. Gece insan zeminden sıcaktır ve görüntüde parlar. Öğleden sonra güneş zemini ısıtır, insan çevresinden zor ayrılır. Bunu karelerde gözle gördük. Bilmediğimiz şey, modelin bu yüzden kaç insan kaçırdığı.

Faz 0 bunu soruyor: aynı kamera, günün bazı saatlerinde belirgin biçimde daha mı az insan yakalıyor?

Ölçeceğimiz fark, hangi günlere denk geldiğimize göre biraz oynar. Bu yüzden tek sayı değil, gerçek farkın bulunabileceği aralığı veriyoruz (güven aralığı). Aralığın alt ucu en az 10 puansa proje sürer. Değilse durur, sonuç da öyle yazılır.

### Ne yaptık?

1. **Ölçüm kodunu yazdık.** [recall.py](../src/korsaat/recall.py), etiketli insanların her saatte yüzde kaçının bulunduğunu hesaplar; buna yakalama oranı diyoruz. Sonra en iyi ve en kötü saat arasındaki farkı aralığıyla verir.
2. **Kuralları önceden yazdık.** Kimin bulunmuş sayılacağı ve günlerin nasıl ayrılacağı [tasarim.md](tasarim.md) dosyasında, "Ölçüm kuralları" bölümünde. Kuralı sonucu gördükten sonra seçseydik, istediğimiz sonucu da seçebilirdik.
3. **Veriyi indirdik.** [download.py](../scripts/download.py) etiketleri, seçtiğimiz kareleri ve hazır YOLO dosyasını aldı.

| | Etiketli verinin tamamı | Seçtiğimiz |
|---|---|---|
| Gün | 181 | 181 (A grubu 91, B grubu 90) |
| İki dakikalık klip | 3.366 | 3.357 |
| Kare | 373.149 | 30.960 (her saatten 1.290) |
| İnsan | 53.575 | 48.706 |
| İnsan etiketi | 2.474.456 | 182.161 |

Bir insan, göründüğü her karede ayrı bir etiket alır. Aynı kişi başka bir klipte yeniden sayılır, çünkü etiketler kişiyi yalnız klip boyunca izliyor. İnsanın en az gün görüldüğü saat 04; onda bile 41 ayrı gün var. Sayıların kaydı: [run.json](../runs/20261223-190154-ltd-indirme/run.json).

### Ne kullandık?

| Araç | Bizde ne yapıyor |
|---|---|
| LTDv2 | Danimarka'da bir limanı aylarca çeken sabit termal kameranın etiketli kareleri |
| YOLO26n | Görüntüde insan bulan hazır, küçük model. İndirdik, henüz eğitmedik |
| NumPy, SciPy | Oranları ve güven aralıklarını hesaplar |
| requests | Dosyaları ve zip'in içindeki kareleri indirir |
| pytest, ruff | Testleri ve kod denetimini çalıştırır. GitHub Actions her gönderimde yineler |
| `run.json` | Her çalıştırmanın sonucunu, kodun hangi sürümüyle alındığını da yazarak saklar |

### Nerede takıldık, nasıl çözdük?

| Sorun | Çözüm |
|---|---|
| İlk seçtiğimiz veri seti yanlıştı. Kaggle'daki eski sürümde yalnız 900 kadar etiketli kare var, lisansı da başka | Etiketli sürümü (LTDv2) Hugging Face'te bulduk. Ticari kullanıma kapalı olduğunu belgelere yazdık |
| Kareler 48 GB'lık tek bir zip'in içindeydi | Zip'in sonunda, hangi dosyanın nerede durduğunu yazan bir dizin var. Önce onu okuduk, sonra yalnız seçtiğimiz kareleri istedik |
| Yazarların hazır ayrımında aynı gün hem eğitimde hem sınamada var. Model o günü ezberler, olduğundan iyi görünür | Günleri A ve B diye ikiye ayırdık. Her günü, o günü hiç görmemiş model ölçecek |
| Gece 01-05 arasında klip az. Model bu saatleri az görürse eğitimin kusurunu kameraya yazarız | Her saatten eşit sayıda kare aldık |
| Uzaktaki insan küçük görünür, zor bulunur. Uzaktan geçenin çok olduğu saat haksız yere kötü çıkar | İnsanları kutu boyuna göre üç gruba ayırıp her saatte aynı ağırlıkla sayıyoruz |
| 24 saatin 276 çifti var. Saatler eşit olsa bile birinde şans eseri büyük fark çıkar. İlk yöntemimizin aralığı da olması gerekenden dardı | Aralığı bütün çiftlerde aynı anda geçerli olacak kadar genişlettik, yapay veride sınadık |
| Testler geçiyordu, ama hatayı gerçekten yakalar mıydı? | Kodu beş yerinden bilerek bozduk. Testler dördünü yakaladı, beşincisi için yeni test yazdık |
| Etiketler şüpheliydi: bazı kutular uzun süre hiç kıpırdamıyordu | On iki kareyi kutularıyla çizip baktık. Kutular insanların üstünde, ama çok uzaktaki bazı insanlar etiketlenmemiş |
| Bazı insanlar yalnız birkaç piksel ve gece daha sık görülüyorlar. Sayılsalar gece, kamera kör olmasa bile kötü çıkardı | Boyu 8 pikselden kısa olanları ana ölçümden çıkardık, ayrı raporlayacağız |

## 23 Aralık 2026: ne kadar küçük bir farkı görebiliriz?

Kapı, saatler arasındaki farkın alt ucu en az 10 puan olsun diyor. Elimizdeki veri böyle bir kararı vermeye yetiyor mu? Bunu eğitimden önce bilmek istedik; sonucu gördükten sonra eşiği değiştirmek kendimizi kandırmak olurdu.

**Nasıl baktık?** Günleri, saatleri ve insanları gerçek kayıttan aldık, yalnız kimin bulunduğunu uydurduk. Saatler arasına örneğin 15 puanlık bir fark koyduk, sanki gerçek ölçümmüş gibi kapıya sorduk ve bunu 200 kez yineledik. Betik: [gate_power.py](../scripts/gate_power.py).

**Ne çıktı?** Gerçek fark 20 puansa kapı neredeyse her zaman geçiliyor. 15 puansa şansa kalıyor, 10-12 puansa neredeyse hiç geçilmiyor. Tablonun tamamı [tasarim.md](tasarim.md) dosyasında, sayıların kaydı [run.json](../runs/20261223-190933-kapi-gucu/run.json) dosyasında.

**Ne karar verdik?** Eşiği değiştirmedik, 10 puanda kaldı. Kapı küçük farkları kaçırabilir, ama olmayan bir farka "var" demesi çok zor. Zayıf bir etkinin üstüne koca bir ürün kurmaktansa bunu tercih ediyoruz.

## 24 Aralık 2026: iki modeli eğittik

A modeli yalnız A günlerini, B modeli yalnız B günlerini gördü. İkisi de aynı hazır YOLO26n'den başladı ve aynı ayarlarla 30 tur eğitildi. İki eğitim ekran kartında toplam 2 saat 42 dakika sürdü.

**Sağlıklı bitti mi?** Evet. İkisinde de en iyi tur 26. oldu, puan 20. turdan sonra neredeyse düzleşti. Daha uzun eğitmek pek bir şey kazandırmazdı.

**Bir model, ölçeceği günü eğitimde gördü mü?** Hayır. Eğitime verilen dosya listelerini ayrıca denetledik, iki modelin gördüğü ortak gün yok. Kayıtlar: [A](../runs/20261223-200248-egitim-a/run.json), [B](../runs/20261223-212642-egitim-b/run.json).

| Sorun | Çözüm |
|---|---|
| Ultralytics eğitim yöntemini toplam adım sayısına bakıp kendi seçiyor. İki grubun kare sayısı farklı, iki modele ayrı yöntem verebilirdi | Yöntemi ve ayarlarını elle yazdık, ikisinde de aynı |
| En iyi turu öteki grubun günleriyle seçseydik model sınav sorularını önceden görmüş olurdu | Her model bu iş için kendi günlerinden onda birini ayırdı |
| Model her saatten eşit sayıda kare görüyor, ama gece az insan geçtiği için gece insanını daha az görüyor | Düzeltemedik, eğitimden önce bilinen sınır olarak yazdık. Gece kötü çıkarsa ısıya bağlamadan önce bunu denetleyeceğiz |
| Ölçüm kayıtlarında bilgisayardaki kullanıcı adı görünebiliyordu | Kaydı yazan kod adı her yazılışta gizliyor, üç projede de düzelttik |
| Ölçüm kodu yanlış olsaydı bunu gerçek sonuca bakarak anlayamazdık | Önce cevabını bildiğimiz uydurma tahminlerle sınadık. Kodu altı yerinden bilerek bozduk, testler altısını da yakaladı |

## 24 Aralık 2026: ölçtük, kapı geçilmedi

![Saat saat bulunan insanların yüzdesi ve yanlış alarm sayısı](saatler.png)

**Ne çıktı?** Saatler arasında fark var, ama en az 10 puan olduğunu gösteremedik. Farkı en kesin olan iki saat 22 ile 09; aralarında 8,8 puan var [1,7, 15,9]. Kapı alt ucun en az 10 olmasını istiyordu. Kayıt: [run.json](../runs/20261223-224701-saatler/run.json).

**Grafikte 06 ile 18 birbirinden daha uzak, neden 22 ile 09?** 18'in aralığı geniş, değerine daha az güveniyoruz. Kapı en uçtaki iki noktayı değil, farkından en emin olduğumuz iki saati seçiyor.

**Bu "fark yok" demek mi?** Hayır, "yeterince büyük olduğunu kanıtlayamadık" demek. Bu veriyle 10-12 puanlık bir farkın kapıdan neredeyse hiç geçemeyeceğini eğitimden önce hesaplamış, bunu göze almıştık. Eşiği şimdi indirmek soruyu cevaba uydurmak olurdu.

| İnsanlar | Modelin bulduğu |
|---|---|
| Yakın: 24 piksel ve üstü | %94,3 [93,1, 95,3] |
| Orta: 15-24 piksel | %85,7 [84,1, 87,2] |
| Uzak: 8-15 piksel | %54,5 [52,1, 56,9] |
| Kalabalıktakiler, kapının dışında | %56,9 [55,0, 58,8] |
| 8 pikselden kısalar, kapının dışında | %15,1 [12,9, 17,5] |

Başka ne öğrendik?

- **Uzaklık saatten çok daha belirleyici.** Yakındaki insanla uzaktaki arasında yaklaşık 40 puan var.
- **Gece kötü çıkmadı.** Modeller eğitimde en az insanı 04 ve 05'te gördü, ama bu iki saat iyi saatler arasında: %82,6 [78,0, 86,8] ve %83,3 [79,0, 87,7]. Yani önceden yazdığımız o kusur, gündüzün daha düşük çıkmasını açıklamıyor.
- **Yanlış alarm gündüz daha çok.** 100 karede saat 16'da 187 [159, 217], saat 04'te 46 [23, 73]. Ama gündüz karede daha çok insan da var; bu sayı tek başına gündüzün daha kötü olduğunu göstermez.
- **Nedenini bilmiyoruz.** Gündüz zeminin ısınması olabilir, bunu ölçmedik.

**Sonuca neden güveniyoruz?** Sonucu görmeden önce, projenin hesap kodunu hiç kullanmayan ikinci bir betik yazdık. Aynı tahminlerden aynı oranları buldu. Boy gruplarını inceltmek ya da her uzaklığa ayrı bakmak da kapıyı geçirmiyor; bu denemeler kayda girmedi.

| Sorun | Çözüm |
|---|---|
| Grafik 22'ye "en iyi", 09'a "en kötü" diyordu. Oysa en yüksek nokta 06, en düşük nokta 18 | Etiketleri kaldırdık. Grafik artık farkı en kesin olan iki saati söylüyor |

## 24 Aralık 2026: ikinci soru, sıcaklık

![Hava sıcaklığına göre bulunan insanların yüzdesi ve yanlış alarm sayısı](sicaklik.png)

**Ne çıktı?** Kapı yine geçilmedi: iki şarttan biri sağlandı, öteki kıl payı sağlanmadı. Kayıt: [run.json](../runs/20261223-233549-sicaklik/run.json).

| Şart | İstenen | Çıkan |
|---|---|---|
| En soğuk ile en sıcak hava arasındaki fark | Alt ucu en az 10 puan | 14,9 puan [11,2, 18,6], sağlandı |
| Aynı sıcaklıkta 2020 ile 2021 arasındaki fark | En çok 7,5 puan | 7,85 puan [-1,4, 17,1], sağlanmadı |

**İkinci şart ne işe yarıyordu?** Soğuk günlerin hepsi 2021'in ilk aylarından, sıcak günlerin neredeyse hepsi 2020 yazından. Bu iki dönem arasında başka bir şey de değiştiyse onu sıcaklık sanırız. Bu yüzden iki dönemi bir de aynı sıcaklıkta karşılaştırdık. Fark orada da çıktı: hava aynı derecedeyken model 2021 günlerinde daha çok insan buldu. Aralığı geniş, yani kesin değil; ama bu şart zaten kesin kanıt değil, göz ardı edilemeyecek bir ihtimal arıyordu.

**Yalnız 0,35 puan geçti, yine de geçmiş sayamaz mıyız?** Hayır. Eşiği ölçümden önce yazmıştık; sonucu görünce oynatırsak hiçbir eşiğin anlamı kalmaz. Üstelik arkasında gerçek bir neden var. Kapıdan sonra, kayda girmeyen bir incelemede her dönemin kendi içine baktık: sıcaklık arttıkça yakalama yine düşüyor, ama iki dönem birlikte bakınca görünenden daha yavaş. Yani farkın bir bölümü sıcaklıkla, bir bölümü iki dönem arasında değişen başka bir şeyle geliyor.

**Kamera mı değişmiş?** Buna dair bir iz bulamadık. Aynı incelemede arka planı ay ay karşılaştırdık: kışın farklılaşıyor, nisanda yaz haline yaklaşıyor. Değişen, kameradan çok mevsim gibi duruyor. Tam olarak ne olduğunu bu veriyle ayıramıyoruz.

Başka ne öğrendik?

| İnsanlar | 1 derecenin altında | 15 derece ve üstünde |
|---|---|---|
| Yakın | %96,9 [95,6, 98,1] | %92,3 [91,1, 93,4] |
| Orta | %94,9 [93,2, 96,2] | %77,8 [75,8, 79,9] |
| Uzak | %63,3 [59,2, 67,9] | %39,9 [36,0, 44,3] |

- **Kayıp uzakta büyüyor.** Model uzaktaki on insandan soğuk günlerde yaklaşık dördünü, sıcak günlerde altısını kaçırıyor.
- **Sıcak günlerde yanlış alarm da çok.** 100 karede 72 [60, 84] yerine 143 [124, 161].
- Bunlar "soğuk ve sıcak günlerde" diye okunmalı, "sıcaklık yüzünden" diye değil.

**Sonuca neden güveniyoruz?** Kural, kod ve kapının görebildiği fark ölçümden önce commit'lendi. Ölçüm kodu, cevabını bildiğimiz dört uydurma durumda doğru sonucu verdi; birinde yalnız kamera değişmişti, onu iki yıl şartı yakaladı. Gerçek sayıları da projenin hesap kodunu kullanmayan ayrı bir betik yeniden hesapladı, aynısı çıktı.

| Sorun | Çözüm |
|---|---|
| İlk kapının ne kadar küçük bir farkı gördüğünü fazla iyimser hesaplamışız; model günden güne varsaydığımızdan daha çok oynuyor | Gerçeğe yakın üçüncü bir durum ekledik. 20 puanlık farkı görme olasılığı %88,5 [83, 93], 15 puanlığı %16 [11, 22]. İlk kapının sonucu değişmiyor |

## 24 Aralık 2026: eşiği gevşetip devam ediyoruz

**Ne karar verdik?** İki kapı da geçilmemişti, kural projeyi kapatmaktı. Amaca dair küçük de olsa bir sonuç elde etmek için sürdürmeye karar verdik. İki yıl arasındaki farkın sınırını 7,5'ten 10 puana gevşettik; ölçülen fark 7,85 puandı.

**Yukarıda "eşiği oynatırsak hiçbir eşiğin anlamı kalmaz" yazıyor. Ne değişti?** Sonuç değişmedi, onunla ne yapacağımız değişti. Bu kapıyı artık kanıt saymıyoruz: sıcaklığın payını hâlâ ayıramıyoruz, haritada da bunu iddia etmeyeceğiz. Güveni haritanın kendi kapısından bekliyoruz. O henüz ölçülmedi, eşiği de aynı.

| Sorun | Çözüm |
|---|---|
| README'deki akış şemasında yazıların sağı bazı tarayıcılarda kesiliyordu. GitHub şemayı tarayıcıda o an çiziyor, kutu yazıdan dar kalabiliyor | Şemayı resme çevirdik. Çizen betik ([draw_flow.py](../scripts/draw_flow.py)) yerine sığmayan bir yazı görürse duruyor |

## 24 Aralık 2026: kör nokta haritası

![Soğuk ve sıcak günler için iki harita. Sayılar, hücreden geçen insanların yüzde kaçının bulunduğu](harita.png)

Resimde köşesi noktalı 11 hücre bu ölçümde yoktu; [az geçilen yerler](#24-aralık-2026-az-geçilen-yerleri-ölçmek) ölçülünce eklendi.

**Ne yaptık?** Görüntüyü 24×24 piksellik hücrelere böldük, kayıttaki her insanı ayağının bastığı hücrede saydık. Yeni eğitim ve indirme gerekmedi, ilk ölçümün sakladığı tahminleri kullandık. Kuralları, kodu ve kapının ne kadar küçük bir etkiyi görebildiğini, kimin nerede bulunduğuna bakmadan önce commit'ledik.

**Ne çıktı?** Kapı geçildi, iki şartı da iki harita birden sağladı. Kayıt: [run.json](../runs/20261224-014514-harita/run.json).

| Şart | Soğuk harita | Sıcak harita |
|---|---|---|
| Günlerin iki yarısı hücreleri benzer sıraya koymalı, uyum en az 0,6 | 0,83 [0,73, 0,89] | 0,87 [0,79, 0,92] |
| Harita, yalnız uzaklığa bakan tahminden daha uyumlu olmalı, farkın alt ucu sıfırdan büyük | 0,12 [0,02, 0,22] | 0,17 [0,09, 0,25] |

**Bu ne demek?** Kamera insanları her gün başka yerde değil, hep aynı yerlerde kaçırıyor. Günlerin bir yarısında en kötü çıkan beşte bir hücreye öteki yarıda baktık: insanların soğuk günlerde %59,3'ü [56,6, 62,0], sıcak günlerde %42,4'ü [39,4, 45,6] bulunmuş. En iyi beşte bir hücrede bu oran %96,9 [95,5, 98,0] ve %94,9 [92,8, 96,5].

**Haritada ne görünüyor?**

- **Kör hücreler:** insanların yarısından çoğunun kaçtığı yerler. Soğukta 4, sıcakta 8 tane. Çoğu sahnenin uzak ucunda, insanların görüntüde çok küçük kaldığı yerde.
- **Direk ve halatlar:** buradaki hücreler, aynı uzaklıktaki öteki yerlerden de kötü. Aşağıdaki resimde uzaklığın payı çıkarıldı.

![Aynı sahnede, hücrelerin aynı uzaklıktaki öteki yerlerden kaç puan farklı olduğu](harita-esit-uzaklik.png)

**Neden oralar?** Ölçmedik. Kaçan insanlardan örnek karelere baktık: direğin yanındakilerin çoğu kısmen direğin arkasında kalmış, halat bölgesindekilerin önünden halat geçiyor. Oralardan hep aynı saatlerde geçiliyor olabilir miydi? İnsanları günün aynı altı saatlik diliminde karşılaştırınca farklar neredeyse aynı kaldı. Bu iki inceleme kayda girmedi.

**Sonuca neden güveniyoruz?** Kapının baktığı sayıları, projenin harita kodunu kullanmayan ayrı bir betikle yeniden hesapladık, aynısı çıktı. Yerin hiç etkisinin olmadığı 1.000 uydurma denemenin hiçbirinde de kapı geçilmemişti. Yine de soğuk harita ikinci şartı az farkla geçti: uzaklıktan fazlasını söylüyor, ne kadar fazlasını söylediği belirsiz.

| Sorun | Çözüm |
|---|---|
| Kamera sekiz ayda kımıldadıysa aynı hücre başka bir yere bakardı | Kaymayı görüntülerin kendisinden ölçtük: 1 pikselden az, hücre ise 24 piksel |
| Uzaktakiler her gün kaçıyor. Harita yalnız bunu tekrarlasa da "tutuyor" görünürdü | Haritayı, yeri bilmeyip yalnız uzaklığa bakan bir tahminle yarıştırdık |
| Bir yerin kötü olduğunu aynı günlerde hem seçip hem ölçmek, şansı da kötülük gibi gösterir | Yeri günlerin bir yarısında seçip öteki yarısında ölçtük |
| Günleri yeniden çekince iki yarının uyumu olduğundan düşük çıkıyordu; her çekiliş iki yarıya da fazladan gürültü ekliyor | Aralığı kurarken çekilişlerin nerede toplandığına değil, ne kadar oynadığına baktık |
| Koda bilerek hata koyunca testlerin bir bölümünü yakalamadığını gördük | Eksik testleri ekledik, denediğimiz hataların hepsi artık yakalanıyor |
| Haritanın arkasına sahnenin görüntüsü gerekiyordu, ama insan görünen kare paylaşmak istemiyorduk | Her günden bir gündüz karesi alıp ortancasını çizdik. Geçip gidenler kayboluyor, sahne kalıyor |

## 24 Aralık 2026: görüntüye insan yerleştirmek

![Dört harita: solda gerçek insanlar, sağda bizim koyduklarımız; üstte soğuk, altta sıcak günler. Kör hücreler iki yanda da sol üstte](yerlestirme.png)

**Ne yaptık?** Kayıttaki bir insanı kesip aynı dakikanın bir karesinde başka bir yere koyduk ve modelin onu bulup bulmadığına baktık. Bunu 86 hücrede toplam 66.758 kez yaptık, çıkan haritayı gerçek insanların haritasıyla karşılaştırdık. Kuralları ölçümden önce yazdık.

**Önce yapıştırmanın kendisini denedik.** İnsanı silip aynı yere geri koyunca bulunma oranı değişmedi. Sonra daha zorunu yaptık: aynı kişinin yakındaki görüntüsünü küçültüp uzaktaki görüntüsünün yerine koyduk. Gerçeğinin %84,6'sı, bizim koyduğumuzun %86,7'si bulundu. Fark 2,1 puan [1,5, 2,7], sınırımız 5 puandı. Kayıt: [run.json](../runs/20261224-025345-kontrol/run.json).

**Ne çıktı?** Kapı geçildi, iki şartı da iki harita birden sağladı. Kayıt: [run.json](../runs/20261224-025921-yerlestirme/run.json).

| Şart | Soğuk harita | Sıcak harita |
|---|---|---|
| Konan insanların haritası, gerçek haritayla benzer sırayı vermeli; uyum en az 0,6 | 0,83 [0,77, 0,87] | 0,91 [0,87, 0,94] |
| Yalnız uzaklığa bakan tahminden daha uyumlu olmalı; farkın alt ucu sıfırdan büyük | 0,086 [0,008, 0,164] | 0,147 [0,072, 0,223] |

**Bu ne demek?** Kameranın nerede insan kaçırdığını, kayıttan kesip taşıdığımız insanlarla da bulabiliyoruz. Soğukta kör olan 4 hücrenin 3'ü, sıcakta kör olan 8 hücrenin 7'si bu yolla da kör çıktı. Birer hücre de yalnız konan insanlarla kör çıktı; ikisi de gerçekte zayıf yerlerdi.

**Neyi daha yapamıyoruz?** İnsanı nereye ve hangi boyda koyacağımızı, oradan gerçekten geçmiş insanların etiketlerinden aldık. Kimsenin geçmediği yerde böyle bir etiket yok. O durumu denemek için yeri ve boyu yalnız zeminin eğiminden alıp haritayı bir daha çıkardık. Bu harita, yalnız uzaklığa bakan tahminden iyi olduğunu gösteremedi. Kaybın çoğu iki yerden geliyor: direğin yanı ve insanın bacaklarının görünmediği yerler. Etiketler, insanın orada ne kadarının göründüğünü de söylüyormuş; zeminin eğimi bunu bilmiyor, insanı olduğundan daha görünür koyuyor.

**Sonuca neden güveniyoruz?** Yalnız uzaklığı bilen bir yerleştirme, 1.000 uydurma denemenin hiçbirinde bu kapıdan geçemedi. Kapının sayılarını projenin harita kodunu kullanmayan ayrı bir betik yeniden hesapladı, aynısı çıktı. Yine de soğuk harita ikinci şartı kıl payı geçti: farkın alt ucu 0,008.

| Sorun | Çözüm |
|---|---|
| Kesilen insanın arkasındaki zemin de onunla geliyordu | Aynı klibin karelerinden insansız bir zemin çıkardık, insanı bu zeminden farkı olarak taşıdık |
| Küçülttüğümüz insan, uzaktaki gerçek insandan bulanık çıktı; kamera küçük ayrıntıları kendisi keskinleştiriyor | Kaybolan keskinliği geri verdik. Miktarını, aynı kişinin yakın ve uzak görüntülerini karşılaştırarak bulduk |
| İnsan güneşli yerden gölgeye taşınınca parlaklığı ne olmalı? | İki yolu 21 hazırlık gününde denedik. Kendi parlaklığını aynen taşımak gerçeğe daha yakın çıktı |
| Direk ve halatlar konan insanın arkasında kalsa harita en önemli kör yerleri göremezdi | Yerlerini ve ne kadar örttüklerini karelerden ölçtük, konan insanın da önünde kalıyorlar. Engelleri bilgisayara buldurmayı da denedik, olmayan engeller gösterdi |
| İlk deneme, kutusu direğin üstüne düşen bir etikette durdu: konan insan hiç görünmüyordu | Yarısından azı görünecek insanı koymuyoruz. Ölçüm günlerine daha bakmamıştık |
| Testler, koda bilerek koyduğumuz 28 hatanın 10'unu yakalamadı | Eksik testleri ekledik, şimdi hepsi yakalanıyor |

## 24 Aralık 2026: sahneyi ısınmasından okumak

![Solda yüzeylere ayrılmış sahne, sağda yüzeylerin gün içindeki ısınma eğrileri](yuzeyler.png)

**Ne istiyorduk?** Haritayı, etiketi olmayan yerlere taşımak. Bunun için bir insanın orada ne kadarının görüneceğini sahnenin kendisinden bilmemiz gerekiyordu.

**Önce bir şey öğrendik.** Bu sahnede hiç geçilmeyen yürünebilir yer neredeyse yok. Haritaya girecek kadar geçilmemiş 20 hücre var: rıhtımın kenarı, direğin solu, sağdaki çalıların arkası, binaların önü.

**Ne yaptık?** Her pikselin günün 24 saatinde ne kadar sıcak göründüğünü çıkardık ve benzer ısınanları bir araya topladık. Beton, su, metal ve çalı farklı ısındığı için yol, su, duvar, direk ve kutular kendiliğinden ayrıldı. Sonra şu kuralı ekledik: görüntüde alt ucu insanın ayağından aşağıda olan şey insanın önündedir.

**Ne çıktı?** Yüzeyler güzel ayrıldı, ama ilk sınav geçilmedi. Bacakların gizlendiği hücreleri bulmanın F1'i en iyi ayarda 0,63 çıktı, şart 0,7'ydi. Kuralımız gereği modeli hiç çalıştırmadık. Kayıt: [run.json](../runs/20261224-200307-yuzeyler/run.json).

| Sorun | Ne öğrendik? |
|---|---|
| "Bacağı gizli" sandığımız insanların bir kısmının önünde hiçbir şey yok: kimini görüntünün kenarı kesiyor, kimi büyük olasılıkla oturuyor | Doğru cevap saydığımız şeyin nedenine, şartı yazmadan önce bakmalıydık |
| Üçüncü sınav, kusursuz bir haritayı bile çoğu zaman geçirmiyordu. Bunu ölçümden önce uydurma sonuçlarla gördük: [run.json](../runs/20261224-195837-seyrek-gucu/run.json) | Etiket sayısı insan sayısı değil. 1.614 etiket 787 ayrı insandan geliyor |

## 24 Aralık 2026: az geçilen yerleri ölçmek

![Uzaklığın payı çıkarılmış iki harita. Direğin altı boydan boya turuncu; en büyük fark, sıcak günlerde direğin dibinde eksi 69 puan](harita-esit-uzaklik.png)

**Ne yaptık?** Tahmin tutmayınca ölçtük. İlk seçimin kuralını sekiz kat sık uyguladık ve yalnız az geçilen 20 hücreden birinde insan olan kareleri indirdik: 10.454 kare, 511 MB. Kuralları ve şartları kareler inmeden önce yazdık.

**Ne çıktı?** Kapı geçildi. Kayıt: [run.json](../runs/20261224-205033-seyrek-olcum/run.json).

| Şart | Çıkan |
|---|---|
| En az 10 az geçilen hücre haritaya girmeli | 11 hücre |
| Yeni kareler bilinen hücrelerde eski haritayı vermeli, uyum en az 0,75 | Soğukta 0,82, sıcakta 0,91 |

**Bu ne demek?** Harita 86 hücreden 97'ye çıktı. Rıhtımın kenarında insanların çoğu bulunuyor. Asıl sürpriz direğin dibi: kameraya yakın olduğu hâlde sıcak günlerde insanların yalnız %25 [15, 39] bulunuyor. O zamana kadar bulduğumuz bütün kör hücreler sahnenin uzak ucundaydı.

| Sorun | Çözüm |
|---|---|
| Etiketler, insan direğin tam arkasındayken de çizilmiş olabilirdi; o insanı kimse göremez | Kutusunun çoğu direğin üstünde kalan etiketleri çıkarıp yeniden saydık. Oran neredeyse aynı kaldı: %27 |
| Yeni kareler başka bir kuralla seçilseydi yeni hücreler eskileriyle karşılaştırılamazdı | Aynı kuralı daha sık uyguladık. Bilinen hücreleri de yeniden sayıp eski haritayla karşılaştırdık |
| Bir hücreden az insan geçiyorsa oran o kişilere bağlı kalır | Aralığı 40 puandan geniş çıkan hücreyi almadık; 12 hücreden biri böyle elendi |

## 25 Aralık 2026: modeli küçültmek

![Aynı sahnenin üstünde dört harita; üstte eşik aynı, altta yeniden seçilmiş. Sayılar, 8 bitlik modelde bulunan insan oranının kaç puan değiştiği](kucuk-model.png)

**Ne istiyorduk?** Modeli küçük bir cihazda da çalıştırabilmek. Bunun için içindeki sayılar 32 bitten 8 bite yuvarlanır. Genelde yalnız ortalama başarının ne kadar düştüğüne bakılır. Bizde harita var, kaybın nerede toplandığını da görebiliriz.

**Ne yaptık?** İki modelin de 32, 16 ve 8 bitlik sürümünü TensorRT ile ürettik. Her sürüm haritanın bütün karelerine baktı ve aynı insanlar yeniden sayıldı. Sonra modeli Python olmadan çalıştıran küçük bir C++ uygulaması yazdık. Kuralları ve şartları ölçmeden önce yazdık.

**Ne çıktı?** İki kapı da geçildi. Kayıtlar: [küçük model](../runs/20261224-233743-kucuk-model/run.json), [C++ uygulaması](../runs/20261224-235533-cihaz/run.json).

| Şart | Çıkan |
|---|---|
| 8 bitte ortalama farkın alt ucu -2 puanın altına inmemeli | Soğukta 0,0, sıcakta -0,2 puan |
| 5 puandan büyük kaybı kesinleşen hücre olmamalı | 0 hücre |
| C++ uygulaması insanların en az %99,5'inde Python'la aynı kararı vermeli | 314.779 etiketin 3'ü dışında hepsi |
| 100 karenin 95'i 33 milisaniyeden kısa sürmeli | 17,9 milisaniye |

**Bu ne demek?** Model 8 bite inince harita bozulmuyor. Her 100 insandan yaklaşık 1'i artık kaçıyor, 1'i de yeni bulunuyor. Bu ekran kartında 8 bit 16 bitten hızlı çıkmadığı için uygulamaya 16 bitlik sürümü koyduk. 8 bitin kazancı küçük cihazlarda bekleniyor, orada denemedik.

| Sorun | Çözüm |
|---|---|
| Küçültme güven puanlarını biraz düşürüyor. Eşik aynı kalsa bu, zayıf yerlerde toplanan bir kayıp gibi görünüyor | Eşiği, yanlış alarm eşit kalacak biçimde yeniden seçtik. Bu tuzağı ölçmeden önce uydurma kutularla görmüştük |
| C++ uygulaması ilk denemede birkaç insanda Python'dan farklı karar verdi | Kareyi büyütürken yuvarlama farklıymış. OpenCV'nin yuvarlama sırasını kullanınca her piksel aynı oldu, bunu teste de bağladık |
| TensorRT kapalı lisanslı, projenin gerisi AGPL; ikisi aynı programda birleştirilemez | C++ uygulaması ayrı klasörde, MIT lisansıyla. İçinde AGPL'li kod yok, NVIDIA'nın dosyaları da depoda değil |

## 25 Aralık 2026: kör noktalara büyüteç

![Aynı sahnenin üstünde dört harita: solda tek bakış, sağda büyüteçle; üstte soğuk, altta sıcak günler. Soğukta kör hücre sayısı 5'ten 3'e iniyor, sıcakta 10'dan 13'e çıkıyor](buyutec.png)

**Ne istiyorduk?** Harita kameranın nerede insan kaçırdığını söylüyor. Bu bilgiyle kaçanları azaltmak istedik.

**Ne yaptık?** Önce zayıf yerlerden daha çok örnekle eğitmeyi düşündük. Eğitimde o yerlerden zaten bolca örnek varmış, bu fikri bıraktık. Onun yerine haritanın en zayıf yerini iki kat büyütüp aynı modele bir daha gösterdik. Uzaktaki insanda iki bakışın güveninin ortalamasını aldık. Kuralları ve şartları ölçmeden önce yazdık, yöntemi ayarladığımız 18 günü ölçüme katmadık.

**Ne çıktı?** Kapı geçilmedi. Kayıt: [run.json](../runs/20261225-071921-buyutec/run.json).

| Şart | Çıkan |
|---|---|
| Zayıf yerlerde artışın alt ucu en az 2 puan | 2,8 puan [1,7, 3,9]. Sağlanmadı |
| Soğukta da sıcakta da kazandırmalı | Soğukta 5,1 [4,0, 6,2], sıcakta -1,1 [-2,5, 0,2]. Sağlanmadı |
| Başka yerler en çok 1 puan bozulmalı | -0,3 puan [-0,5, -0,2]. Sağlandı |
| Yanlış alarm en çok %5 artmalı | %1,3 azaldı. Sağlandı |

**Bu ne demek?** Soğuk günlerde büyüteç işe yarıyor: zayıf yerlerde bulunan insan %54,5'ten %59,7'ye, kör hücre 5'ten 3'e. Sıcak günlerde yaramıyor. Nedenine sonradan baktık: büyüteç yalnız çevresinden belirgin ayrılan insanda kazandırıyor, sıcakta böyle insan az. Büyütmek piksel ekler, ısı farkı ekleyemez. Kayıt: [run.json](../runs/20261225-111532-buyutec-neden/run.json).

İki havada da kazanç istediğimiz için büyüteci C++ uygulamasına eklemedik. Aynı günlerde yeni ayar da denemedik; o zaman sonuca göre ayar seçmiş olurduk.

| Sorun | Ne öğrendik? |
|---|---|
| Hazırlık günlerinde kazanç 4,5 puan görünüyordu, sıcakta bile artıydı. Kalan günlerde küçüldü | Yöntem ayarlandığı günlerde olduğundan iyi görünebilir. Ayar günlerini ölçümden ayırmasaydık fark etmezdik |
| Tek güven eşiği soğukta %8 daha çok, sıcakta %12 daha az yanlış alarma izin verdi | Toplamı eşitlemek yetmiyor. Eşik havaya göre seçilmeli |
| Yalnız ortalamaya baksaydık "2,8 puan iyileşti" deyip geçecektik | Şartı soğuk ve sıcak için ayrı yazmak, sıcaktaki kaybı gösterdi |

**Şartı esnetsek miydi?** Konuştuk, esnetmedik. İlk şart için küçük bir esnetme yeterdi, ama ikincisi için sıcaktaki kaybı kabul etmemiz gerekirdi. Büyüteci yalnız soğukta açmayı da hesapladık: kazanç 2,7 puan [1,5, 3,8], alt ucu yine şartın altında. Bunu sınayacak yeni gün kalmadığı için büyüteci bu sonuçla bıraktık.

## 25 Aralık 2026: açmadan önce denetim

**Ne istiyorduk?** Depoyu herkese açmadan önce, yazdığımız her şeyin arkasında bir kayıt olduğundan emin olmak.

| Neye baktık? | Ne çıktı? |
|---|---|
| README'deki sayılar. Aralıklı 51 sayıyı kayıtlarda aradık, geri kalanları yeniden hesapladık | Hepsi tuttu. İki dildeki README aynı sayıları veriyor |
| Eski commit'ler. Kişisel bilgi, anahtar, bilgisayar yolu ve firma adı aradık | Yok |
| Resimler. Arkadaki sahnenin ve gerçek karelerin nereden geldiğine baktık | Sahne günlerin ortancası. Üç gerçek karede etiketli insan yok |
| Lisanslar. Verinin, modelin ve kodun lisansını karşılaştırdık | Verinin lisansına bağlantı eksikti, ekledik |
| Test günlükleri. Depo açılınca onlar da görünüyor; aynı şeyleri orada da aradık | Yok |
| Paketler. Bilinen açıkları [osv.dev](https://osv.dev/) üzerinden aradık | 103 paketin 4'ünde var, hepsi düşük ya da orta. Zarar için kötü niyetli bir dosya açmak gerekiyor; betikler yalnız kendi modelimizi ve veri setini açıyor |

Projenin kimin için olduğunu ve neyi başarması gerektiğini [bir sayfaya](gereksinim.md) yazdık.

## 25 Aralık 2026: tanıtım videosu

**Ne istiyorduk?** Projeyi bir dakikadan kısa sürede, gerçek insan görüntüsü göstermeden anlatmak.

**Ne yaptık?** Boş sahnede yürüyen bir insan çizdik ve kareleri kendi C++ uygulamamıza verdik; videodaki mavi kutular onun kararı. Uygulama çizimi yakında buluyor, direğin arkasında ve boyu 10 pikselin altına inince kaybediyor. Kayıttaki gerçek insanlar videoda yalnız nokta. Bu bir gösterim, ölçüm değil: tek çizim, tek yol. Kayıt: [run.json](../runs/20261225-120005-yuruyen-cizim/run.json).

| Sorun | Çözüm |
|---|---|
| Çizim, gerçek insanların yarısı kadar belirgindi. Model onu haksız yere erken kaybediyordu | Zeminden farkını, soğuk günlerdeki 6.000 gerçek etiketin ortancasına eşitledik: 54 gri seviye |
| Yol, kimsenin yürümediği beyaz bir yapının üstünden geçiyordu | Yolu gerçek etiketlerin en sık olduğu kuşaktan geçirdik |
| Her karede değişen kamera gürültüsü sıkışmıyordu. README'deki 10 saniyelik parça 14 MB tuttu | Gürültüyü bütün karelerde aynı tuttuk. Parça 1,5 MB'a indi |

**README'yi sonra kısalttık.** Her adımın sonucunu oraya ekleye ekleye 2.903 kelimeye çıkmıştı; baktığımız altı bilinen projede bu 600 ile 1.200 arasında. Şimdi bir hareketli resim, dört kare, üç bulgu ve bir tablo var. Ayrıntının hepsi [sonuçlar](sonuclar.md) ve [kurulum](kurulum.md) sayfalarına taşındı, silinen olmadı.

Depo 25 Aralık 2026'da herkese açıldı. Sonra onu hesapsız indirip README'deki ilk adımları denedik; testler geçti.

## Sırada ne var?

Bu kameranın etiketli günlerinin hepsini kullandık; yeni bir soru için izin alınmış bir alanda kendi çekimimiz gerekiyor.
