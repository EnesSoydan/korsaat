# KörSaat

Termal bir güvenlik kamerası insanları nerede kaçırıyor? 181 günlük kayıttan haritasını çıkardım. Görüntüye kendi yerleştirdiğim insanlar da çoğunlukla aynı yerleri gösterdi.

**Türkçe** | [English](README.en.md)

![Kısa animasyon. Çizilmiş bir insan boş limanda kameradan uzaklaşıyor. Yakındayken model onu mavi kutuyla buluyor; direğin arkasında ve sahnenin uzak ucunda göremiyor. Ardından sıcak günlerin haritası geliyor: çoğu uzak uçta, on kör hücre](docs/tanitim.gif)

[Videonun tamamını indir](docs/tanitim.mp4?raw=true) (52 saniye, sessiz, 3,4 MB). Yürüyen kişi çizim, kutular C++ uygulamasının kararı. Haritadaki sayılar, hücreden geçen gerçek insanların yüzde kaçının bulunduğu.

> [!NOTE]
> **Bu sahnedeki çalışma bitti.** Amacım, kameranın insan kaçırdığı yerleri sahaya kimseyi göndermeden gösteren bir haritaydı. Harita çıktı ve görmediği günlerde de tuttu; görüntüye yerleştirdiğim insanlar çoğunlukla aynı zayıf yerleri gösterdi. Modeli 8 bite küçültmek haritayı bozmadı. C++ uygulaması Python'la aynı kararları kamera hızında veriyor.
>
> **Tutmayanlar da burada.** Kaybın saate göre yeterince değiştiğini gösteremedim. Sıcaklık kapısı kıl payı kaldı; bir şartını gevşetip devam ettim, gerekçesi [aşağıda](#şartlar-sağlandı-mı). Bir yerin zayıf olup olmadığını oranın etiketlerine bakmadan söyleyemedim. En zayıf yeri büyütüp modele bir daha göstermek soğuk günlerde işe yaradı, sıcak günlerde yaramadı.
>
> Yöntemi başka bir sahnede denemek için izin alınmış bir alanda kendi çekimim gerekiyor.

![Aynı sahnenin üstünde iki harita, soğuk ve sıcak günler. Sayılar, hücreden geçen insanların yüzde kaçının bulunduğu. En düşük oranlar sol üstte, sahnenin uzak ucunda: soğuk günlerde kör hücrelerde yüzde 18 ile 41, sıcak günlerde yüzde 9 ile 34 arasında. Sıcak günlerde kör hücrelerden biri kameraya yakın, direğin dibinde: yüzde 25. Direğin çevresindeki öteki hücrelerde de oran komşularından düşük. Sağ altta insanların çoğu bulunuyor](docs/harita.png)

## Fikir

Güvenlik kameraları [yürüyüş testiyle](https://www.farsight.co.uk/blog/the-walk-test-why-cctv-testing-matters/) denenir: biri sahada yürür, alarm gelir mi diye bakılır. Bu test yalnız o saatin ve o havanın sonucudur.

Termal kamera ışığı değil ısıyı görür. Güneş zemini ısıtınca insan çevresinden daha zor ayrılabilir. Bu doğruysa kameranın kör saatleri olmalı: gece bulduğu insanı öğleden sonra kaçırmalı. KörSaat'in amacı bu saatleri ve yerleri, sahaya kimseyi göndermeden haritalamak.

İlk soru bu yüzden şuydu: **model, gerçekten orada olan insanların yüzde kaçını buluyor ve bu oran neye göre değişiyor?**

![Temsili çizim: yakındaki ve ortadaki insanlar kutu içinde bulunmuş, uzaktaki dört insandan ikisi kaçmış, ısınmış bir motor yanlış alarm vermiş](docs/olcum.svg)

Bulunanların oranına **yakalama oranı** (recall) diyorum.

## Nasıl çalışıyor?

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/akis-koyu.png">
  <img src="docs/akis.png" alt="Akış. 1, veri: etiketlerden (181 gün, 373.149 kare) her saatten 1.290, toplam 30.960 kare seçilir, 48 GB'lık zip'ten yalnız bunlar indirilir. 2, eğitim ve ölçüm: A modeli A günleriyle, B modeli B günleriyle eğitilir; her model öteki grubun günlerini ölçer, sonuç etiketle karşılaştırılır. 3, karar: saat kapısı ve sıcaklık kapısı geçilmez, yıl farkının sınırı 7,5 puandan 10'a çıkarılıp devam edilir. 4, harita: görüntü 86 hücreye ayrılır, soğuk ve sıcak günlerin haritası görmediği günlerde sınanır, kapı geçilir; soğukta 4, sıcakta 8 hücre kör çıkar. 5, yerleştirme ve az geçilen yerler: kayıttan kesilen insan başka bir yere konur, kontrol deneyi geçilir; konan insanlar aynı zayıf yerleri verir, kapı geçilir; 10.454 kare daha inince 11 hücre haritaya girer, toplam 97 olur. 6, cihaz: modelin sayıları 16 ve 8 bite yuvarlanır, harita aynı kalır, kapı geçilir; C++ uygulaması Python'la aynı kararları kamera hızında verir, kapı geçilir. 7, büyüteç: haritanın söylediği en zayıf yer iki kat büyütülüp modele yeniden gösterilir; zayıf yerlerde soğuk günlerde daha çok insan bulunur, sıcak günlerde bulunmaz, kapı geçilmez.">
</picture>
</p>

1. **Kare seçimi.** Veri, Danimarka'da bir limanı sekiz ay izleyen sabit bir termal kameradan geliyor ([LTDv2](https://huggingface.co/datasets/vapaau/LTDv2)). Gece 01-05 arasında kayıt az. Model bu saatleri eğitimde az görseydi, ondan gelen kusuru kameranın kusuru sanabilirdim; bu yüzden her saatten eşit sayıda kare aldım.
2. **Kısmi indirme.** Kareler 48 GB'lık tek bir zip'in içinde. Betik önce zip'in sonundaki dizini okuyor, sonra yalnız seçilen kareleri istiyor. Etiketlerle birlikte yaklaşık 2,6 GB iniyor; az geçilen yerlerin kareleri 511 MB daha.
3. **İki katlı çapraz doğrulama.** Aynı günün kareleri birbirine çok benzer; bir günü eğitimde gören model o günü ezberden bilir. Günleri A ve B diye ikiye ayırdım, iki modeli aynı ayarlarla eğittim. Her günü, o günü hiç görmemiş model ölçtü.
4. **Etiketle karşılaştırma.** Modelin kutusu etiketteki kutuyla yeterince örtüşüyorsa (IoU en az 0,5) insan bulunmuş sayılıyor. Modelin güven eşiği her yerde 0,25.
5. **Eşit şartlar.** Uzaktaki insan görüntüde küçüktür, zor bulunur. Uzaktan geçenin çok olduğu saat haksız yere kötü görünmesin diye yakın, orta ve uzaktakilerin payını her saatte aynı tuttum.
6. **Güven aralığı.** Aynı günün kareleri ayrı deneme sayılmaz. Bu yüzden aralıkları kareleri değil, günleri yeniden çekerek hesapladım (bootstrap).
7. **Harita.** Görüntüyü 24×24 piksellik hücrelere böldüm, her insanı ayağının bastığı hücrede saydım. Yeterince ayrı günde insan geçen 86 hücre kaldı. Günlerin yarısından çıkan haritayı öteki yarısında sınadım, orada bir de yalnız uzaklığa bakan bir tahminle yarıştırdım. Az geçilen yerler için sonra aynı kuralla 10.454 kare daha indirdim; oradan 11 hücre daha girdi. Bunların köşesinde bir nokta var.
8. **Yerleştirme.** Kayıttaki bir insanı kesip aynı dakikanın bir karesinde başka bir yere koydum, modelin onu bulup bulmadığına baktım. Direk ve halatlar konan insanın da önünde kalıyor. Kayıp yapıştırmanın kendisinden gelmesin diye önce bir kontrol deneyi yaptım: bir insanın yakındaki görüntüsünü küçültüp aynı insanın uzaktaki görüntüsünün yerine koydum. Model onu gerçeğinden 2,1 puan [1,5, 2,7] daha kolay buldu; sınırım 5 puandı.
9. **Küçültme.** Modelin sayılarını 32 bitten 16 ve 8 bite yuvarlayıp TensorRT ile ekran kartına göre derledim. Her sürüm haritanın bütün karelerine baktı; aynı insanları iki sürümde de saydım. Güven eşiğini her sürümde, yanlış alarm eşit kalacak biçimde yeniden seçtim.
10. **Büyüteç.** Haritanın en zayıf yerini iki kat büyütüp aynı modele bir daha gösterdim. Uzaktaki insanda iki bakışın güveninin ortalamasını aldım. Büyütülecek yeri günlerin bir yarısından seçtim, öteki yarısında sınadım. Yöntemi ayarladığım 18 günü ölçüme katmadım.
11. **Kapı.** Devam etmek için gereken sayıları ölçümden önce [kapi.toml](kapi.toml) dosyasına yazdım. Birini sonucu gördükten sonra gevşettim; hangisini ve neden, [aşağıda](#şartlar-sağlandı-mı).

Haritanın ve yerleştirmenin her adımı, görüntüye uygulanan işlemlerle birlikte resimli olarak [docs/nasil-calisiyor.md](docs/nasil-calisiyor.md) sayfasında. Kuralların tamamı, gerekçeleriyle birlikte [docs/tasarim.md](docs/tasarim.md#ölçüm-kuralları) dosyasında.

## Ne çıktı?

Köşeli parantezler %95 güven aralığı, yani gerçek değerin bulunabileceği yer.

### Nerede kaçırıyor?

- **Kör yerlerin çoğu sahnenin uzak ucunda.** Soğuk günlerde 5, sıcak günlerde 10 hücrede insanların yarısından çoğu kaçıyor. Soğukta kör olan beş hücre sıcakta da kör. Hepsi [yukarıdaki haritada](docs/harita.png) beyaz çerçeveli.
- **Biri kameraya yakın.** Direğin dibindeki hücrede sıcak günlerde insanların yalnız %25'i [15, 39] bulunuyor. Aynı boyda görünen insanlar başka yerlerde 69 puan [54, 79] daha çok bulunuyor.
- **Harita görmediği günlerde de tutuyor.** Bunu ilk 86 hücreyle sınadım. Günlerin bir yarısında en kötü çıkan beşte bir hücreye öteki yarıda baktım. İnsanların soğuk günlerde %59,3'ü [56,6, 62,0], sıcak günlerde %42,4'ü [39,4, 45,6] bulunmuş. En iyi beşte bir hücrede bu oran %96,9 [95,5, 98,0] ve %94,9 [92,8, 96,5].
- **Uzaklık her şeyi açıklamıyor.** Bazı hücreler, aynı uzaklıktaki öteki yerlerden de kötü. Bunları da günlerin bir yarısında seçip öteki yarısında ölçtüm: soğukta 13,2 puan [10,7, 15,7], sıcakta 15,6 puan [12,7, 18,6] gerideler. Çoğu direğin çevresinde, bir bölümü halatların arkasında.

![Uzaklığın payı çıkarılmış iki harita, soğuk ve sıcak günler. Sayılar, hücrenin aynı uzaklıktaki öteki yerlerden kaç puan farklı olduğu. Direğin çevresi ve halatların arkası iki haritada da daha kötü; farklar 11 ile 69 puan arasında, en büyüğü sıcak günlerde direğin dibinde. Birkaç hücre 10 ile 14 puan daha iyi](docs/harita-esit-uzaklik.png)

### Konan insanlar aynı yerleri gösteriyor mu?

![Aynı sahnenin üstünde dört harita: solda gerçek insanlar, sağda görüntüye konanlar; üstte soğuk, altta sıcak günler. Dördünde de en düşük oranlar sol üstte, sahnenin uzak ucunda. Kör hücrelerde soğuk günlerde gerçek insanların yüzde 30 ile 41'i, konanların yüzde 20 ile 40'ı bulunuyor; sıcak günlerde yüzde 10 ile 34'ü ve yüzde 2 ile 40'ı](docs/yerlestirme.png)

- **Çoğunlukla evet.** 86 hücreye toplam 66.758 insan koydum. Soğukta kör olan 4 hücrenin 3'ü, sıcakta kör olan 8 hücrenin 7'si konan insanlarla da kör çıktı.
- **Sıraya güvenilir, tek tek yüzdelere değil.** Konan insanlar hücrelerin çoğunda gerçeklerden birkaç puan kolay, sahnenin en uzak sırasında ise daha zor bulunuyor.
- **Etiketi olmayan yerde tahmin tutmadı.** İnsanın yerini ve boyunu, oradan gerçekten geçmiş insanların etiketlerinden aldım. Kimsenin geçmediği yerde etiket yok. Yeri ve boyu yalnız zeminin eğiminden alınca harita, yalnız uzaklığa bakan tahminden iyi olduğunu gösteremedi. Eksik kalan bilgi, insanın orada ne kadarının görüneceği. Bunu sahnenin gün içinde nasıl ısındığından çıkarmayı da denedim: yol, duvar ve direk ayrıldı, ama insanın nerede örtüleceğini söylemeye yetmedi ([günlük](docs/gunluk.md)). Az geçilen yerleri bu yüzden tahminle değil, daha çok kare indirip oradan geçen gerçek insanlarla ölçtüm.

### Model küçültülünce harita değişiyor mu?

Küçük cihazlarda modelin içindeki sayılar 32 bitten 8 bite yuvarlanır (INT8). Model küçülür, ama biraz ayrıntı kaybeder. Genelde yalnız ortalama kayba bakılır. Ben kaybın haritada nerede toplandığına baktım: haritanın 97 hücresinden geçen insanları hem asıl modelle hem 8 bitlik sürümle saydım.

![Aynı sahnenin üstünde dört harita; sayılar, 8 bitlik modelde bulunan insan oranının kaç puan değiştiği. Üst sırada eşik aynı: sıcak günlerin kayıpları sahnenin uzak ucunda toplanıyor, 1 ile 4 puan arasında. Alt sırada eşik yeniden seçilmiş: kayıplar 1 ya da 2 puan ve dağınık; en büyük değişim soğuk günlerde tek bir hücrede 7 puanlık kazanç](docs/kucuk-model.png)

- **Harita aynı kaldı.** Bulunan insanların payı soğuk günlerde 0,2 puan [0,0, 0,4], sıcak günlerde 0,0 puan [-0,2, 0,2] değişti. En çok kaybeden hücrede kayıp 2,4 puan [0,6, 5,2]. Kör yerler de aynı; yalnız bir hücrenin aralığı, oranı değişmeden, %50 sınırını az farkla geçti.
- **Bulunan insanlar birebir aynı değil.** Her 100 insandan yaklaşık 1'i artık kaçıyor, 1'i de yeni bulunuyor; ikisi birbirini götürüyor.
- **Güven eşiğini yeniden seçmek gerekti.** Küçültme, modelin güven puanlarını biraz düşürüyor. Eşik 0,25'te kalsaydı sıcak günlerde 0,6 puan [0,4, 0,7] kayıp çıkacaktı; hem de zaten zayıf olan yerlerde ötekilerden 1,0 puan [0,6, 1,4] fazla. Eşiği, yanlış alarm asıl modeldeki kadar olacak biçimde yeniden seçtim ve bunu her modelin ölçmediği günlerde yaptım.
- **C++ uygulaması Python'la aynı kararları veriyor.** Modeli Python olmadan çalıştıran küçük bir [uygulama](cpp/README.md) yazdım. 314.779 insan etiketinin 3'ü dışında hepsinde Python'daki ölçümle aynı kararı verdi. 100 karenin 95'ini, okumaktan kutuları yazmaya kadar, 17,9 milisaniyeden kısa sürede bitirdi; saniyede 30 kare için 33 milisaniye yeter.
- **Bu ekran kartında 16 bit daha hızlı.** Model adımı 8 bitte 6,7, 16 bitte 5,3 milisaniye sürdü. 8 bitin kazancı küçük cihazlarda bekleniyor; orada denemedim. Bu kartta uygulama 16 bitlik sürümle çalışıyor.

### Kör noktalar büyüterek kapanır mı?

En zayıf yerlerde kaçan bir insan çoğu zaman yalnız 4×10 piksel. Ben de haritanın en zayıf yerini, karenin dörtte birini, iki kat büyütüp aynı modele bir daha gösterdim. Yeni eğitim yok. Sonucu, yöntemi ayarlarken kullanmadığım 163 günde ölçtüm.

![Aynı sahnenin üstünde dört harita: solda tek bakış, sağda büyüteçle; üstte soğuk, altta sıcak günler. Soğuk günlerde sol üstteki dört kör hücre 4 ile 10 puan toparlanıyor, kör hücre sayısı 5'ten 3'e iniyor. Sıcak günlerde sol üstteki hücreler birkaç puan artarken direğin sağındakiler azalıyor, kör hücre sayısı 10'dan 13'e çıkıyor](docs/buyutec.png)

- **Soğuk günlerde bir ölçüde.** En zayıf hücrelerde bulunan insanların payı %54,5'ten %59,7'ye çıktı; 5,1 puan [4,0, 6,2]. Kör hücre 5'ten 3'e indi.
- **Sıcak günlerde hayır.** Aynı pay %37,7'den %36,6'ya indi; -1,1 puan [-2,5, 0,2]. Kör hücre 10'dan 13'e çıktı. Şartım iki havada da kazandırmasıydı; sağlanmadı, büyüteci uygulamaya eklemedim.
- **Eksik olan piksel değil, ısı farkı.** Kazanç yalnız çevresinden belirgin ayrılan insanlarda var (255 üzerinden en az 40 gri seviye): 5,2 puan [4,1, 6,4]. Ötekilerde sıfıra yakın. Zayıf yerlerden geçenlerin soğukta %65'i, sıcakta %42'si belirgin. Büyütmek piksel ekler, ısı farkı ekleyemez; bütün kareyi büyütmek de sıcakta belirgin bir şey kazandırmadı.
- **Kazanç büyütmekten geliyor.** Aynı yere büyütmeden ikinci kez bakmak 0,3 puan [-0,1, 0,8], yanlış yeri büyütmek 0,0 puan [-0,1, 0,0] verdi.
- **Tek güven eşiği iki havaya uymuyor.** Toplam yanlış alarm aşağı yukarı aynı kalırken soğukta %8 arttı, sıcakta %12 azaldı. Her hava kendi içinde eşitlense kazanç soğukta 3,7 puan [2,6, 4,8], sıcakta 1,4 puan [0,0, 2,8] olurdu.
- **Yalnız soğukta açmak da yetmiyor.** Güven eşiğini hazırlık günlerinin soğuk karelerinden seçince soğuktaki kazanç 2,7 puan [1,5, 3,8]; alt ucu şartım olan 2 puanın altında. Etiketli günlerin hepsini kullandığım için bunu sınayacak yeni gün de yok.

Isı farkına, tek eşiğe ve yalnız soğukta açmaya sonucu gördükten sonra baktım; hiçbiri karara girmedi.

### Uzaklık, sıcaklık, saat

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/ozet-koyu.png">
  <img src="docs/ozet.png" alt="Bulunan insanların yüzdesi. Uzaklığa göre 94,3'ten 54,5'e, hava sıcaklığına göre 85,3'ten 70,4'e iniyor; saatler birbirine daha yakın">
</picture>
</p>

- **En belirgin etken uzaklık.** Model yakındaki insanların %94,3'ünü [93,1, 95,3], uzaktakilerin %54,5'ini [52,1, 56,9] buluyor.
- **Sıcak günlerde daha az buluyor.** Hava 1 derecenin altındayken oran %85,3 [83,6, 87,1], 15 derece ve üstündeyken %70,4 [68,4, 72,5]. Bu farkın ne kadarının sıcaklıktan geldiğini ayıramıyorum; nedeni bir sonraki bölümde.
- **Saatler birbirine daha yakın.** Farkı en kesin olan iki saat 22 ile 09: %83,3 [81,1, 85,5] ve %74,5 [70,9, 77,9].

Daha ayrıntılı grafikler: [saat saat](docs/saatler.png), [sıcaklığa göre](docs/sicaklik.png). Sayıların kaydı: [harita](runs/20261224-014514-harita/run.json), [az geçilen yerler](runs/20261224-205033-seyrek-olcum/run.json), [küçük model](runs/20261224-233743-kucuk-model/run.json), [C++ uygulaması](runs/20261224-235533-cihaz/run.json), [büyüteç](runs/20261225-071921-buyutec/run.json), [büyütecin nedeni](runs/20261225-111532-buyutec-neden/run.json), [videodaki çizim](runs/20261225-120005-yuruyen-cizim/run.json), [yerleştirme](runs/20261224-025921-yerlestirme/run.json), [kontrol deneyi](runs/20261224-025345-kontrol/run.json), [saat](runs/20261223-224701-saatler/run.json), [sıcaklık](runs/20261223-233549-sicaklik/run.json).

## Şartlar sağlandı mı?

Devam etmenin şartlarını sonucu görmeden önce yazmıştım. İlk kapı geçilmeyince projeyi kapatmadan önce bir soru daha sordum: belki belirleyici olan saat değil, havanın sıcaklığıdır. Üçüncü kapı haritanın kendisi, dördüncüsü görüntüye konan insanlar, beşinci ve altıncısı az geçilen yerler, yedinci ve sekizincisi küçültülen model ve C++ uygulaması, sonuncusu büyüteç için. Onların şartlarını da ölçmeden önce yazdım.

| Kapı | Şart | Çıkan |
|---|---|---|
| 1.&nbsp;Saat | İki saat arasındaki farkın alt ucu en az 10 puan | 8,8 puan [1,7, 15,9]. **Sağlanmadı** |
| 2.&nbsp;Sıcaklık | En soğuk ile en sıcak hava arasındaki farkın alt ucu en az 10 puan | 14,9 puan [11,2, 18,6]. **Sağlandı** |
| 2.&nbsp;Sıcaklık | Aynı sıcaklıkta 2020 ile 2021 arasındaki fark en çok 7,5 puan | 7,85 puan [-1,4, 17,1]. **Sağlanmadı** |
| 3.&nbsp;Harita | Günlerin iki yarısı hücreleri benzer sıraya koymalı, uyum en az 0,6 | Soğukta 0,83 [0,73, 0,89], sıcakta 0,87 [0,79, 0,92]. **Sağlandı** |
| 3.&nbsp;Harita | Harita, yalnız uzaklığa bakan tahminden daha uyumlu olmalı; farkın alt ucu sıfırdan büyük | Soğukta 0,12 [0,02, 0,22], sıcakta 0,17 [0,09, 0,25]. **Sağlandı** |
| 4. Yerleştirme | Konan insanların haritası hücreleri gerçek haritayla benzer sıraya koymalı, uyum en az 0,6 | Soğukta 0,83 [0,77, 0,87], sıcakta 0,91 [0,87, 0,94]. **Sağlandı** |
| 4. Yerleştirme | Bu harita da yalnız uzaklığa bakan tahminden daha uyumlu olmalı; farkın alt ucu sıfırdan büyük | Soğukta 0,086 [0,008, 0,164], sıcakta 0,147 [0,072, 0,223]. **Sağlandı** |
| 5. Etiketsiz tahmin | Bacakların gizlendiği hücreleri yalnız sahneye bakarak bulmanın F1'i en az 0,7 | 0,63. **Sağlanmadı**, sonraki şartlara geçilmedi |
| 6. Az geçilen yerler | 20 az geçilen hücrenin en az 10'u, eski kuralla ve en çok 40 puanlık aralıkla haritaya girmeli | 11 hücre. **Sağlandı** |
| 6. Az geçilen yerler | Yeni kareler bilinen hücrelerde eski haritayı vermeli, uyum en az 0,75 | Soğukta 0,82, sıcakta 0,91. **Sağlandı** |
| 7. Küçük model | 8 bitte bulunan insanların payı en çok 2 puan düşmeli; farkın alt ucu en az -2 puan | Alt uç soğukta 0,0, sıcakta -0,2 puan. **Sağlandı** |
| 7. Küçük model | 5 puandan büyük kaybı kesin olan hücre çıkmamalı | 0 hücre. **Sağlandı** |
| 8.&nbsp;Cihaz | C++ uygulaması insanların en az %99,5'inde Python'la aynı kararı vermeli | 314.779 etiketin 3'ü dışında hepsi. **Sağlandı** |
| 8.&nbsp;Cihaz | 100 karenin 95'i en çok 33 milisaniye sürmeli | 17,9 ms. **Sağlandı** |
| 9. Büyüteç | Zayıf hücrelerde bulunan insan payı artmalı; artışın alt ucu en az 2 puan | 2,8 puan [1,7, 3,9]. **Sağlanmadı** |
| 9. Büyüteç | Soğukta da sıcakta da artmalı; artışların alt ucu sıfırdan büyük | Soğukta 5,1 [4,0, 6,2], sıcakta -1,1 [-2,5, 0,2]. **Sağlanmadı** |
| 9. Büyüteç | Başka hücreler aynı kalmalı; değişimin alt ucu en az -1 puan | -0,3 puan [-0,5, -0,2]. **Sağlandı** |
| 9. Büyüteç | Yanlış alarm en çok %5 artmalı | %1,3 azaldı. **Sağlandı** |

Bir kapının geçilmesi için bütün şartlarının sağlanması gerekiyor. 2, 3 ve 4. kapılardaki aralıklar %97,5, çünkü aynı veriye yeniden bakıyordum.

**Saat.** Aralığın alt ucu 1,7 puan, yani gerçek fark çok küçük de olabilir. Bu "saatler arasında fark yok" demek değil, "yeterince büyük olduğunu gösteremedim" demek.

**Sıcaklık.** Fark büyük, ama en soğuk 67 günün hepsi 2021'den, en sıcak 64 günün 61'i 2020'den. Sıcaklık değişirken yıl da değişiyor, hangisinin farkı doğurduğu belli değil. Böyle bir etkene karıştırıcı değişken (confounder) deniyor. Bunu denetlemek için iki yılı aynı sıcaklıkta karşılaştırdım; fark orada da çıktı.

**Neden devam ettim?** Soğukla sıcak arasındaki fark büyüktü. İkinci kapıda eksik kalan tek şart yıl farkıydı, o da sınırı 0,35 puan aştı. Bu sınırı 7,5'ten 10 puana çıkardım; 10 puan, baştan beri önemli saydığım en küçük fark. Eşiği sonucu gördükten sonra değiştirdiğim için ikinci kapının artık geçilmesi bir kanıt değil, bilerek aldığım bir risk. Bu yüzden haritada kaybı "sıcaklık yüzünden" diye değil, "soğuk ve sıcak günlerde" diye yazıyorum.

**Harita.** Uyum, iki yarının hücreleri ne kadar aynı sıraya koyduğunu söylüyor (Spearman): 1 aynı sıra, 0 ilgisiz. İlk şart tek başına az şey söyler, çünkü uzaktakiler günlerin iki yarısında da kaçıyor. Yerin hiç etkisinin olmadığı 1.000 uydurma denemede bu şart %75 [72, 78] oranında yine sağlandı, ama kapının tamamı hiç geçilmedi. Ayırt eden ikinci şart; onu sıcak harita rahat, soğuk harita az farkla geçti. Bu kapının şartlarını sonradan değiştirmedim.

**Yerleştirme.** İkinci şartı soğuk harita kıl payı geçti: farkın alt ucu 0,008. Bu şartı üçüncü kapıdan sonra, bu ölçümden önce ekledim. Yalnız uzaklığı bilen bir yerleştirme, 1.000 uydurma denemenin hiçbirinde bu kapıdan geçemedi. Ama kapı, yerin etkisini bütünüyle yakaladığımı göstermiyor; dörtte birini yakalayan bir yerleştirme de %82 [76, 87] olasılıkla geçerdi.

**Büyüteç.** Yöntemi 18 hazırlık gününde ayarladım. Kazanç orada 4,5 puandı [1,5, 8,0], sıcak günlerde bile 2,0 [-0,8, 4,4]. Yöntemi hiç denemediğim 163 günde 2,8 puana indi, sıcakta kayboldu. Bir yöntem, ayarlandığı günlerde olduğundan iyi görünebilir; ayar günlerini bu yüzden ölçüme katmadım. Şartları sonradan değiştirmedim: ilki küçük bir gevşetmeyle geçilirdi, ama ikincisi için sıcak günlerdeki kaybı kabul etmem gerekirdi.

**Bu ölçüm büyük bir farkı görebilir miydi?** Evet. Kapıları, cevabı belli uydurma verilerle denedim. Saatler arasında gerçekten 20 puan fark olsaydı ilk kapı bunu %88,5 [83, 93] olasılıkla görürdü. 15 puanlık farkı ise %16 [11, 22] olasılıkla görürdü, yani orta büyüklükte bir farkı kaçırmış olabilirim. Tablonun tamamı [tasarim.md](docs/tasarim.md#kapı-ne-kadar-küçük-bir-farkı-görür) dosyasında.

**Sıcaklığın payını kesin ayırmak için ne gerekir?** Aynı kameradan, soğuk ve sıcak günleri birden fazla yılda tekrar eden bir kayıt. LTDv2 sekiz aylık; hiçbir mevsim iki kez geçmiyor.

## Neler kullandım?

| Araç | Ne için |
|---|---|
| Python 3.12, [uv](https://docs.astral.sh/uv/) | Kod ve çalışma ortamı |
| PyTorch 2.11, [Ultralytics](https://github.com/ultralytics/ultralytics) | Hazır YOLO26n'yi tek sınıfla (insan) eğitmek. İki eğitim, 8 GB'lık bir RTX 4060 Laptop'ta toplam 2 saat 42 dakika sürdü |
| NumPy, SciPy | Kutuları eşleştirmek, yakalama oranı ve güven aralıkları, insanı kesip başka yere koymak |
| requests | Zip'in içinden yalnız gereken kareleri indirmek |
| TensorRT 11.5, NVIDIA ModelOpt | Modeli 16 ve 8 bite küçültüp ekran kartına göre derlemek |
| C++20, CUDA, CMake | Modeli Python olmadan çalıştıran [uygulama](cpp/README.md) |
| Matplotlib | Grafikler |
| OpenCV, Pillow, [ffmpeg](https://ffmpeg.org/) | Tanıtım videosu |
| pytest, Ruff, GitHub Actions | Testler ve kod denetimi, her gönderimde |
| `kapi.toml`, `run.json` | Şartlar ölçümden önce yazılıyor; her ölçümün sonucu, hangi commit ile alındığıyla birlikte saklanıyor |

**Yöntemler:** iki katlı çapraz doğrulama, gün bazında bootstrap, birçok saati birlikte karşılaştırırken eşzamanlı güven aralığı, uydurma verilerle güç analizi (kapının ne kadar küçük bir farkı görebildiği), karıştırıcı değişken denetimi, haritayı yalnız uzaklığı bilen basit bir tahminle yarıştırma (baseline), yapıştırmanın kendisini sınayan kontrol deneyi, 8 bite nicemleme (INT8 quantization), aynı insanların iki sürümde karşılaştırılması (eşleştirilmiş kıyas), en zayıf yeri büyütüp ikinci kez bakma (crop and zoom), yöntemin ayarlandığı günleri ölçümden ayırma.

## Elde ne var?

- **Bir harita.** Bu kameranın nerede insan kaçırdığını gösteriyor ve çıkarıldığı günlerin dışında da tutuyor.
- **Bir sınama yöntemi.** Kameranın zayıf yerlerini, sahaya kimseyi göndermeden, kayıttan kesip taşıdığım insanlarla bulabiliyorum. Şimdilik yalnız daha önce insan geçmiş yerlerde.
- **Üç bulgu.** Bir kameranın başarısını tek sayıyla anlatmak yanıltıcı: aynı model yakındaki insanların neredeyse hepsini, uzaktakilerin yarısından biraz fazlasını buluyor. Uzaklık aynıyken de yer önemli: direğin çevresinde ve halatların arkasında daha çok insan kaçıyor. En kötü yerlerden biri kameraya yakın, direğin dibinde. Uzaktaki insanı büyütmek de ancak çevresinden ısısıyla ayrılıyorsa işe yarıyor.
- **Python istemeyen bir uygulama.** Modeli C++ ve TensorRT ile çalıştırıyor; Python'daki ölçümle aynı kararları kamera hızında veriyor.
- **Yeniden kullanılan parçalar.** Ölçüm kaydı (`runs.py`) ve güven aralıkları (`stats.py`) sonraki projelerime de taşındı.
- **Bir düzen.** Şartlar ölçümden önce yazılıyor, her sonuç hangi kodla alındığıyla saklanıyor. Sonradan değişen tek eşiğin eski hali ve nedeni de kayıtlı.

## Sınırlar

- Tek kamera, tek liman, tek küçük model. Başka bir sahneye veya daha büyük bir modele genellenemez.
- Kamera uzun dalga kızılötesi (LWIR). Sonuç, orta dalga (MWIR) veya normal kameralar için bir şey söylemez.
- Etiketler tam değil; çok uzaktaki bazı insanlar etiketlenmemiş. Etiketleyenin göremediği insan ölçüme hiç girmiyor.
- Kalabalıkta üst üste binenler (%56,9 [55,0, 58,8]) ve 8 pikselden kısa görünenler (%15,1 [12,9, 17,5]) yukarıdaki oranlara girmiyor, ayrı ölçüldü.
- Haritadaki oranlar tek kareye göre. Bir insan hücreden geçerken birçok karede görünür; kör hücre "oradan geçen hiç fark edilmez" demek değil.
- Haritadaki her hücrenin aralığı tek başına %95. Birkaç hücre şansa sapmış olabilir; sınadığım şey tek tek hücreler değil, haritanın bütünü.
- Görüntüye koyduğum insanların gölgesi ve ıslak zemindeki yansıması yok. Rıhtımdaki bir kutunun arkasında kalması gereken insan da önündeymiş gibi görünüyor.
- Süreleri bu bilgisayarın ekran kartında (RTX 4060 Laptop) ölçtüm, küçük bir cihazda denemedim. Bu kart boş kaldıkça yavaşlıyor; başka kartta süreler değişir.
- Isı farkını görüntünün gri seviyesinden ölçtüm. Gerçek derece farkı değil.
- Nedenini ölçmedim. "Sıcak günlerde daha az buluyor" diyebiliyorum, "sıcaklık yüzünden" diyemiyorum. Direkle halatların insanların önünü kapattığını örnek karelerde gördüm, kaybın ne kadarının bundan geldiğini bilmiyorum.

## Kendin dene

[uv](https://docs.astral.sh/uv/) gerekir; Python 3.12'yi kendisi kurar. Testler ve özet grafiği için veri ya da ekran kartı gerekmez:

```bash
git clone https://github.com/EnesSoydan/korsaat
cd korsaat
uv sync
uv run pytest
uv run scripts/draw_summary.py   # uzaklık, sıcaklık ve saat grafiğini çizer
```

Ölçümü baştan yapmak saatler sürer ve NVIDIA ekran kartı ister:

```bash
uv sync --extra train                   # PyTorch (CUDA 12.8) ve Ultralytics, birkaç GB
uv run scripts/download.py              # etiketler, seçilen kareler, hazır YOLO
uv run scripts/train.py A               # A günleriyle eğit
uv run scripts/train.py B               # B günleriyle eğit
uv run scripts/measure.py               # birinci soru: saat
uv run scripts/measure_temperature.py   # ikinci soru: sıcaklık
uv run scripts/measure_map.py           # harita ve sınavı
uv run scripts/download_rare.py         # az geçilen yerlerin kareleri, 511 MB
uv run scripts/measure_rare.py          # az geçilen hücreler ve kontrolü
uv run scripts/draw_map.py              # haritayı sahnenin üstüne çizer
uv run scripts/calibrate_scene.py       # zeminin eğimi, direk ve halatlar
uv run scripts/measure_control.py       # yapıştırmanın kendisini sınar
uv run scripts/measure_placed_map.py    # konan insanlarla harita ve sınavı
uv run scripts/draw_placed_map.py       # iki haritayı yan yana çizer
uv run scripts/draw_steps.py            # adımların resimlerini çizer
uv run scripts/draw_scene.py            # direğin, halatların ve yolun resmini çizer
uv run scripts/measure_surfaces.py      # sahneyi ısınmasından yüzeylere ayırır
uv run scripts/draw_surfaces.py         # yüzeylerin resmini çizer
```

Küçültme için [TensorRT 11.5](https://developer.nvidia.com/tensorrt) zip dosyasını NVIDIA'dan indirip açman gerekir. Araçları eğitimden ayrı bir ortama kurulur (PowerShell):

```powershell
$env:TENSORRT_DIR = "...\TensorRT-11.5.0.63"
$env:UV_PROJECT_ENVIRONMENT = ".venv-trt"
uv sync --extra train --extra tensorrt
uv pip install --python .venv-trt "$env:TENSORRT_DIR\python\tensorrt-11.5.0.63-cp312-none-win_amd64.whl"
uv run --no-sync scripts/shrink.py          # 32, 16 ve 8 bitlik sürümler, yarım saat
uv run --no-sync scripts/look_shrunk.py     # sürümler ölçümün karelerine bakar
uv run --no-sync scripts/measure_shrunk.py  # haritanın farkı
uv run --no-sync scripts/draw_shrunk.py     # farkın haritasını çizer
uv run --no-sync scripts/measure_device.py  # C++ uygulaması; önce derlenmeli
uv run --no-sync scripts/look_twice.py      # en zayıf yeri büyütüp modele yeniden gösterir
uv run --no-sync scripts/measure_twice.py   # büyütecin kazancı ve kontrolleri
uv run --no-sync scripts/explain_twice.py   # sıcak günlerde neden kazandırmadı
uv run --no-sync scripts/draw_twice.py      # önceki ve sonraki harita
uv run --no-sync scripts/walk_drawn.py      # videoda yürüyen çizim; kutuları C++ uygulaması verir
uv run --no-sync scripts/draw_video.py      # tanıtım videosu; ffmpeg ister
```

Adında `twice` geçen dördü büyüteç için. TensorRT istemezler, ama küçültme adımının sakladığı kutuları kullanırlar. Son ikisi videoyu çiziyor.

C++ uygulamasının derlenmesi [cpp/README.md](cpp/README.md) sayfasında.

## Klasörler

| Yol | İçinde ne var |
|---|---|
| `src/korsaat/` | `ltd.py` veri seti ve kısmi indirme, `recall.py` saat başına yakalama, `temperature.py` sıcaklığa göre yakalama, `scene_map.py` harita ve sınavı, `surfaces.py` ısınmasından yüzeylere ayrılmış sahne, `scene.py` boş sahne ve öndeki engeller, `placement.py` insanı kesip başka yere koymak, `shrunk.py` iki sürümü aynı insanlarla karşılaştırmak, `second_look.py` büyütülecek yer ve iki bakışı birleştirmek, `stats.py` güven aralıkları, `runs.py` ölçüm kaydı |
| `scripts/` | İndirme, eğitim, ölçüm ve grafik betikleri. `gate_power.py`, `temperature_power.py`, `map_power.py` ve `placement_power.py`, kapıların ne kadar küçük bir farkı görebildiğini hesaplar |
| `cpp/` | Modeli TensorRT ile, Python olmadan çalıştıran C++ uygulaması; kendi lisansı MIT |
| `tests/` | Testler |
| `kapi.toml` | Devam etmenin şartları |
| `runs/` | Her ölçümün kaydı (`run.json`) |
| `docs/` | [nasil-calisiyor.md](docs/nasil-calisiyor.md): haritanın ve yerleştirmenin adımları, resimlerle. [gunluk.md](docs/gunluk.md): ne zaman ne yaptık, nerede takıldık, nasıl çözdük. [tasarim.md](docs/tasarim.md): ölçüm kuralları ve henüz yapılmayan parçaların tasarımı. [gereksinim.md](docs/gereksinim.md): kimin için, neyi başarmalı |
| [PLAN.md](PLAN.md) | Fazlar ve sonuçları |

## Veri ve kaynaklar

- **Veri:** [LTDv2](https://huggingface.co/datasets/vapaau/LTDv2), Parola ve ark., 2025 ([makale](https://doi.org/10.36227/techrxiv.175339329.95323969/v1)). Lisansı [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.tr); ticari kullanıma kapalı. Bu depoda veri setinin dosyaları yok, betik kaynağından indiriyor. Harita resimlerinde arkada görünen sahne o karelerden üretildi: her günden bir gündüz karesinin ortancası, içinde insan yok. Adımları anlatan resimlerde üç gerçek kare de var; onlarda da gerçek insan yok, görünen insanlar çizim. Videoda gerçek kare yok: sahne yine günlerin ortancası, yürüyen kişi çizim, kayıttaki insanlar yalnız nokta. Bu yüzden resimler de video da ticari işte kullanılamaz.
- **Model:** YOLO26n, Ultralytics, AGPL-3.0. Eğitilmiş ağırlıklar depoda yok.
- **Kod:** AGPL-3.0, metni [LICENSE](LICENSE) dosyasında. Eğitim ve ölçüm betikleri aynı lisanslı Ultralytics'i kullanıyor. `cpp/` klasörü ayrı, [MIT](cpp/LICENSE) lisanslı.
- **TensorRT ve CUDA:** NVIDIA'nın kapalı lisanslı yazılımları. Dosyaları depoda yok.
