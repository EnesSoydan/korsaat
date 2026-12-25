# Nasıl çalışıyor?

Bu sayfa haritanın nasıl çıktığını, hangi görüntü işleminin nerede kullanıldığını ve sonucu nasıl ölçtüğümüzü anlatıyor. Ne zaman ne yaptığımız [günlükte](gunluk.md), kuralların gerekçeleri [tasarımda](tasarim.md).

**Kısaca:** Kimin nerede durduğunu veri setinin etiketlerinden biliyoruz. Etiket, seti hazırlayan ekibin insanın çevresine koyduğu kutu. Aynı karelere YOLO'yu baktırıyoruz, kimi bulduğunu ve kimi kaçırdığını sayıyoruz. Görüntüyü hücrelere bölüp her hücrenin oranını renge çeviriyoruz. Saymayı da boyamayı da kod yapıyor.

Burada dört ayrı iş var:

- **Harita (1. bölüm)** kayıttaki gerçek insanlardan çıkıyor. İçinde yapay insan yok.
- **Yerleştirme (2. bölüm)** haritadan sonraki ayrı bir deney. Gerçek insanları kayıttan kesip başka yere koyuyoruz, haritayı bir de böyle çıkarıp ilkiyle karşılaştırıyoruz.
- **Küçültme (4. bölüm)** modelin kendisini küçültüyor. Aynı gerçek insanları küçük modelle yeniden sayıp haritanın değişip değişmediğine bakıyoruz.
- **Büyüteç (5. bölüm)** haritanın en zayıf yerini büyütüp aynı modele bir daha gösteriyor. Orada daha çok insan bulunuyor mu diye bakıyoruz.

Resimlerdeki insan figürleri çizim, çünkü kayıttaki insanları göstermiyoruz. Ölçümlere çizim girmedi.

## Hangi işlem nerede var?

| İşlem | Ne yapar? | Nerede kullandık? |
|---|---|---|
| **Ortanca** (medyan) | Aynı pikselin birçok karedeki değerini sıraya dizer, ortadakini alır. Geçip giden insan silinir | Haritanın arkasındaki sahnede; insanı keserken gereken boş zeminde |
| **Kapama** (closing) | Beyaz alanı önce genişletir, sonra aynı kadar daraltır. Küçük delikler dolar | Yalnız insanı keserken çıkan siyah beyaz maskede. Görüntünün kendisine uygulanmıyor |
| **Açma** (opening) | Önce daraltır, sonra genişletir. Küçük beyaz lekeler silinir | Hiçbir yerde. Aşağıda yalnız karşılaştırma için resmi var |

Ortanca, ortalama değildir. Görüntü gri olduğu için her pikselde 0 ile 255 arasında tek bir sayı var. Uydurma bir örnek: bir pikselin beş gündeki değeri 100, 102, 103, 104 ve 250; sonuncusunda oradan sıcak biri geçiyor. Ortalama 132 çıkar, insanın izi kalır. Ortanca 103'tür, iz kalmaz.

Haritanın arkasındaki sahneye açma uygulanmış gibi gelebilir, çünkü ortanca da küçük ve geçici şeyleri yok eder. Fark şu: açma bir pikseli aynı karedeki komşularıyla karşılaştırır, ortanca aynı pikselin başka günlerdeki hâliyle. Sahneyi çizerken 64 gri tona indirip büyütüyoruz; pürüzsüz görünmesinde bunun da payı var.

Bunların hiçbiri gerçek insanların ölçümüne girmiyor. YOLO orada veri setindeki kareye olduğu gibi bakıyor.

## 1. Harita nasıl çıktı?

<p><img src="harita-adimlari.png" width="560" alt="Altı adım. 1, üç ayrı günün gündüz kareleri, içlerinde çizilmiş insanlar. 2, bütün günlerin ortancası: insanlar silinmiş, sahne kalmış. 3, sahnenin üstünde noktalar: bulunan insanlar mavi, kaçanlar turuncu; turuncular sol üstte, uzakta toplanıyor. 4, altı hücre yakından, her birinde bulunan ve geçen insan sayısı; örneğin 246 bölü 654. 5, aynı hücreler oranlarına göre boyanmış, yüzde 38 ile 92 arasında. 6, bütün harita, sekiz kör hücre beyaz çerçeveli"></p>

Parantez içindeki numaralar resimdeki adımlar.

1. **Arka plan (1, 2).** Her günden bir gündüz karesi alıyoruz, her piksel için bu günlerin ortancasını hesaplıyoruz. İnsanlar ve araçlar yer değiştirdiği için siliniyor. Kod: `median_scene`, [draw_map.py](../scripts/draw_map.py).
2. **Bulundu mu? (3).** Etiketteki kutu insanın durduğu yeri, YOLO'nunki bulduğunu düşündüğü yeri gösterir. İki kutunun ortak alanı, birlikte kapladıkları alanın en az yarısıysa insanı bulunmuş sayıyoruz. Bu orana **IoU** denir. YOLO'nun kutuya verdiği güven de en az 0,25 olmalı. Boyu 8 pikselden kısa olanlar ve kalabalıkta üst üste binenler hesaba girmiyor. Kod: `found_people`, [recall.py](../src/korsaat/recall.py).
3. **Hücreler (4).** Görüntüyü 24×24 piksellik hücrelere bölüyoruz, insanı ayağının bastığı hücrede sayıyoruz. Yeterince ayrı günde insan geçen 86 hücre haritaya giriyor. Az geçilen 11 hücre, daha çok kare indirince sonradan eklendi; nasıl olduğu aşağıda. Kod: `foot_cell` ve `map_cells`, [scene_map.py](../src/korsaat/scene_map.py).
4. **Oran (5).** Bulunan insan bölü geçen insan. Adı **yakalama oranı** (recall). Turuncunun koyuluğu kaçanların payı. Kod: `cell_rate`, aynı dosyada.
5. **Aralık (6).** Her oranın bir %95 güven aralığı var; nasıl bulunduğu aşağıda. Aralığın üst ucu bile %50'nin altındaysa hücreye **kör** diyoruz. Kod: `cell_rate`, aynı dosyada.

Renkler ne sıcaklığı ne de modelin görüntüde nereye baktığını gösteriyor. Her renk, o hücrede sayılmış bir oran.

### Örnek: aynı karedeki iki insan

25 Mayıs 2020, 18.49 klibinden bir kare. Konumlar piksel, satır ve sütunlar 0'dan sayılıyor.

| | Yakındaki | Uzaktaki |
|---|---|---|
| Etiketin sol üst köşesi | (290, 159) | (116, 103) |
| Eni ve boyu | 18×42 | 5×10 |
| En iyi örtüşen YOLO kutusu | IoU 0,73: **bulundu** | IoU 0,41: **kaçtı** |
| Ayağı, kutunun alt kenarının ortası | (299, 201) | (118, 113) |
| 24'e bölüp kalanı atınca hücresi | 12. sütun, 8. satır | 4. sütun, 4. satır |
| O hücrenin sayacı | geçen +1, bulunan +1 | geçen +1 |
| Bütün sıcak günler sayılınca | 326 / 339, yani %96 [93, 99] | 2.014 / 3.708, yani %54 [49, 59] |
| Hücrenin rengi | neredeyse renksiz | belirgin turuncu |

Kod bunu ölçüme giren 132.708 etiketin hepsi için yapıyor; aynı insan, göründüğü her karede yeniden sayılıyor. Yöntemin adı **ızgarada sayma** (spatial binning, 2D histogram): noktaları eşit hücrelere dağıtıp her hücrede bir sayı hesaplamak. Hazır bir ısı haritası aracı kullanmadık. Saymayı NumPy, çizimi Matplotlib yapıyor.

### %95 güven aralığı nasıl bulunuyor?

<p><img src="aralik.png" width="560" alt="Dört kutu. 1, 90 günün her birinde bulunan insanların yüzdesi; noktalar sıfırdan yüze kadar dağılmış, ortalama 54. 2, 10.000 çekilişin sonucu: 54'ün çevresinde çan biçiminde toplanıyor, ortadaki yüzde 95'i 49 ile 59 arasında. 3, aralık yüzde 90 için 50,2 ile 58,5, yüzde 95 için 49,3 ile 59,3, yüzde 99 için 47,7 ile 60,7. 4, çekiliş sayısı 1.000, 10.000 ya da 100.000 olunca aralık neredeyse aynı kalıyor"></p>

Resimdeki, yukarıdaki örnekte uzakta duran insanın hücresi.

1. **Günlerin tablosu (1).** Bu hücreden 90 ayrı sıcak günde geçilmiş. Her gün için iki sayı var: geçen ve bulunan. Model bu iş için yeniden çalışmıyor.
2. **Çekiliş (2).** 90 günün içinden rastgele 90 gün çekiyoruz; aynı gün birkaç kez gelebilir, bazıları hiç gelmez. Oranı bu günlerle baştan hesaplıyoruz. İlk üç çekiliş %56,7, %52,7 ve %51,1 verdi. Bunu 10.000 kez yapıyoruz; yöntemin adı **bootstrap**.
3. **Aralık (2).** 10.000 sonucu sıraya dizip alttan ve üstten %2,5'ini atıyoruz. Kalanın iki ucu aralık: %54 [49, 59]. Az günle hesaplanan hata gerçeğinden küçük çıktığı için aralığı biraz da açıyoruz, yüz günde %2 kadar. Kod: `day_bootstrap`, [stats.py](../src/korsaat/stats.py).

**%95'i 10.000 çekiliş vermiyor, biz seçiyoruz (4).** Çekilişler oranın ne kadar oynadığını gösterir. %95, bu oynamanın ne kadarını aralığa aldığımız. 100.000 çekiliş de aynı aralığı veriyor.

**Neden %95 (3)?** Bilimde yerleşmiş bir alışkanlık, matematiksel bir zorunluluk değil. Ölçümü başka günlerle tekrar tekrar yapsak, %95'lik aralıkların yaklaşık yirmide biri gerçek oranı kaçırır. %90'da onda biri, %99'da yüzde biri kaçırır, ama emin olmanın bedeli daha geniş bir aralık. Bu hücrede %90 seçseydik "insanların yarısından çoğu bulunuyor" derdik; %95 ile diyemiyoruz. Düzeyi, sonuca göre seçmemek için ölçümden önce yazdık. İlk kapıdan sonraki kapılarda %97,5 kullandık, çünkü aynı veriye yeniden bakıyorduk; her yeni soru, şans eseri "evet" çıkma ihtimalini artırır.

**Neden görüntüleri değil günleri çekiyoruz?** Aynı günün görüntüleri birbirine çok benzer, ayrı kanıt sayılmaz. Bu hücrede görüntüleri çekseydik aralık 10 puan yerine 3,5 puan genişlikte çıkar, kendimizi olduğumuzdan emin sanırdık.

### Az geçilen yerler nasıl eklendi?

İlk seçimde her saatten 1.290 kare vardı ve az geçilen 20 hücreden yeterince insan yakalayamamıştı. Aynı kuralı sekiz kat sık uyguladık, yalnız o hücrelerden birinde insan olan kareleri indirdik ve aynı iki modele gösterdik. 11 hücrenin oranı yeterince kesin çıktı. Yeni kareler bilinen hücrelerde de eski haritayı verdi; uyum soğukta 0,82, sıcakta 0,91. Bu hücreler [haritada](harita.png) köşelerindeki noktayla ayırt ediliyor. Kod: [download_rare.py](../scripts/download_rare.py), [measure_rare.py](../scripts/measure_rare.py).

### Uzaklığın payını çıkarınca

[İkinci haritada](harita-esit-uzaklik.png) her insanın sonucundan, onunla aynı boyda görünenlerin ortalaması çıkarılıyor. Uzaklığın payı böylece gidiyor, yerin payı kalıyor. Direğin ve halatların etkisi orada görülüyor.

## 2. İnsan nasıl kesilip başka yere kondu?

Gerçek insanlar yalnız geçtikleri yeri gösterir. Kimsenin geçmediği yeri ölçmek için oraya insan koymak gerekiyor. Önce bu yöntemin, gerçek insanların geçtiği yerlerde aynı sonucu verip vermediğine baktık. İnsan ortanca sahneye değil, kesildiği bir dakikalık klibin gerçek bir karesine konuyor; böylece hava da kameranın ayarı da aynı kalıyor.

<p><img src="yerlestirme-adimlari.png" width="560" alt="Sekiz adım ve bir karşılaştırma. 1, zemini gerçek bir karede, elinde çanta olan çizilmiş bir insan. 2, aynı yerin boş hâli. 3, ikisinin farkı: zemin siyah, insan parlak. 4, eşikten sonra beyaz siluet; çantanın yerinde delik, çevrede küçük lekeler. 5, kapama ve doldurmadan sonra delik dolmuş, lekeler atılmış. Karşılaştırma: açma uygulansaydı lekeler ve elin bir kısmı silinir, delik kalırdı. 6, direğin yanındaki yeni yer. 7, küçültülmüş insan orada, direğin önünde. 8, direk önde, insanın bir bölümü arkasında kalmış"></p>

1. **Boş sahne (2).** Bir dakikalık klibin karelerini üst üste koyuyoruz, insanların kapattığı pikselleri saymadan ortancayı alıyoruz. Kod: `empty_scene`, [scene.py](../src/korsaat/scene.py).
2. **Fark (3).** Kareden boş sahneyi çıkarınca zemin sıfıra iniyor, insan kalıyor. Adı arka plan çıkarma (background subtraction).
3. **Eşik (4).** Farkı hafifçe yumuşatıyoruz. Kameranın gürültüsünün üç katını ve 5 gri seviyeyi aştığı piksel insan sayılıyor. Çıkan siyah beyaz resme **maske** denir. Zeminle aynı sıcaklıktaki çanta veya mont farkta görünmüyor, maskede delik açıyor.
4. **Kapama ve doldurma (5).** Gövdenin ortasını her zaman insan sayıyoruz. Delikler doluyor, gövdeye değmeyen lekeler atılıyor. Değişen yalnız maske; insanın parlaklığına dokunmuyoruz. Kod: `silhouette`, [placement.py](../src/korsaat/placement.py).
5. **Yeri ve boyu (6, 7).** İkisi de, oradan aynı havada geçmiş gerçek bir insanın etiketinden geliyor. Etikette bacakları görünmüyorsa boyunu zeminin eğiminden buluyoruz; insan uzaklaştıkça görüntüde düzenli olarak küçülür. Küçültmeden önce görüntüyü hafifçe bulanıklaştırıyoruz, yoksa ince ayrıntılar bozuluyor. Kamera küçük ayrıntıları kendisi keskinleştirdiği için sonra bir miktar keskinliği geri veriyoruz. Kod: `place`, aynı dosyada.
6. **Direk ve halatlar (8).** Her pikselde, arkadan geçen birinin ne kadarının göründüğünü önceden ölçtük: direkte sıfır, halatlarda bir bölümü. Konan insanı bu payla çarpınca engel önde kalıyor. Kod: `seen_map`, [scene.py](../src/korsaat/scene.py).

Sonra kareye yine, o günü eğitimde görmemiş model bakıyor. Harita, 1. bölümdeki yolla bu kez konan insanlardan çıkıyor.

### Direk, halatlar ve yol nereden geldi?

<p><img src="sahne-adimlari.png" width="560" alt="Dört kutu. 1, günlerin ortancası olan sahne: ortada direk, önde halatlar, geride yol ve binalar. 2, aynı sahnede insanların örtüldüğü pikseller turuncu; halatlar ince çizgiler hâlinde görünüyor. 3, kullanılan engeller: direk dolu turuncu, dokuz halat ince çizgi. 4, yolun dört noktasında, orada duran insanın boyunu gösteren çubuklar; uzakta 15, yakında 59 piksel"></p>

Haritanın arkasındaki direk, yol ve binalar görüntünün kendisi. Hiçbirini çizmedik, işaretlemedik. İnsan yerleştirirken ise iki şeyi bilmek gerekti: önünde ne duruyor ve orada kaç piksel görünür?

1. **Örtülen yerler (2).** İnsan halatın arkasından geçerken halatın üstündeki pikseller değişmiyor. Her pikselde, arkadan geçen insanların ne kadarının göründüğünü saydık; halatlar kendiliğinden çizgi çizgi ortaya çıktı. Kod: `look_behind`, [calibrate_scene.py](../scripts/calibrate_scene.py).
2. **Halatlar (3).** Kod, gösterdiğimiz bölgelerde bütün düz çizgileri deneyip en çok örtenleri sıraladı. Sahnedeki halatlara uyan dokuzunu biz seçtik. Her birinin ne kadar örttüğünü 21 hazırlık gününde ölçtük.
3. **Direk (3).** Arkasındaki insan hiç görünmüyor. Kenarlarını sahne resminden elle okuduk, sonra ölçüme göre düzelttik.
4. **Yolun eğimi (4).** Yolu ayrı bir bölge olarak işaretlemedik. Yürüyenlerin etiketlerinden, ayağın yerine göre boyu veren bir doğru bulduk: ayak görüntüde ne kadar aşağıdaysa insan o kadar uzun görünüyor. Kod: `fit_ground`, [scene.py](../src/korsaat/scene.py).

Direğin ve halatların yerleri `calibrate_scene.py` içinde sabit sayılar olarak duruyor; onları arayan betik depoda yok. Haritaların üstündeki "direk" ve "halatlar" yazılarını da elle koyduk.

## 3. Doğru olduğunu nasıl sınadık?

<p><img src="sinavlar.png" width="560" alt="Dört grafik, her nokta bir hücre. Solda A günlerinin oranı ile B günlerinin oranı, uyum soğukta 0,83, sıcakta 0,87. Sağda gerçek insanların oranı ile konan insanların oranı, uyum soğukta 0,83, sıcakta 0,91. Noktalar dördünde de eşitlik çizgisinin çevresinde toplanıyor"></p>

**Uyum**, iki ölçümün hücreleri aynı sıraya koyma derecesi (Spearman): 1 aynı sıra, 0 ilgisiz. Yüzdeye değil sıraya bakıyoruz, çünkü haritadan beklediğimiz en kötü yeri göstermesi. Köşeli parantezler güven aralığı: kontrol deneyinde %95, ötekilerde %97,5.

| Soru | Nasıl baktık? | Ne çıktı? |
|---|---|---|
| Model o günü ezberlemiş olabilir mi? | A günleriyle eğitilen model B günlerini, B ile eğitilen A günlerini ölçtü. Adı **iki katlı çapraz doğrulama** | Hiçbir günü, o günü görmüş model ölçmedi |
| Harita başka günlerde de tutuyor mu? | A ve B günlerinden ayrı ayrı harita çıkarıp ikisini karşılaştırdık | Uyum soğukta 0,83 [0,73, 0,89], sıcakta 0,87 [0,79, 0,92] |
| Yalnız "uzaktaki kaçar" mı diyor? | Uzaklığı bilen ama yeri bilmeyen basit bir tahminle yarıştırdık (**baseline**) | Haritanın uyumu soğukta 0,12 [0,02, 0,22], sıcakta 0,17 [0,09, 0,25] daha yüksek |
| Kesip koymak sonucu bozuyor mu? | İnsanı kesip aynı yere geri koyduk. Sonra yakındaki hâlini küçültüp uzaktaki hâlinin yerine koyduk (**kontrol deneyi**) | İlkinde oran değişmedi. İkincisinde 2,1 puan [1,5, 2,7] daha kolay bulundu; sınırımız 5 puandı |
| Konan insanlar da aynı yerlerde mi kaçıyor? | Konan ve gerçek insanların haritasını karşılaştırdık | Uyum soğukta 0,83 [0,77, 0,87], sıcakta 0,91 [0,87, 0,94] |
| Şansla geçmiş olabilir miyiz? | Uzaklıktan başka bir şey bilmeyen haritalarla, her kapı için 1.000 uydurma deneme yaptık (**güç analizi**) | Hiçbiri geçmedi |

Kayıtlar: [harita](../runs/20261224-014514-harita/run.json), [az geçilen yerler](../runs/20261224-205033-seyrek-olcum/run.json), [kontrol deneyi](../runs/20261224-025345-kontrol/run.json), [yerleştirme](../runs/20261224-025921-yerlestirme/run.json), güç analizi [harita](../runs/20261224-014237-harita-gucu/run.json) ve [yerleştirme](../runs/20261224-025802-yerlestirme-gucu/run.json) için.

## 4. Model küçültülünce ne oluyor?

Küçük bir cihazda modelin içindeki sayılar 32 bitten 8 bite yuvarlanır. Buna **nicemleme** (quantization) deniyor. Haritanın bundan etkilenip etkilenmediğine baktık.

<p><img src="kucultme-adimlari.png" width="560" alt="Dört kutu. 1, bir ağırlık: 32 bitte -2,517, 8 bitte en yakın adıma çekilince -2,540. 2, insanların asıl modeldeki ve 8 bitteki güveni; noktalar köşegenin çevresinde, taraf değiştirenlerin çoğu 0,25 eşiğinin yakınında. 3, eşik değiştikçe yanlış alarm; aynı yanlış alarm için eşik 0,25 yerine 0,23 olmalı. 4, bulunanların payındaki değişim: eşik aynıyken soğukta -0,2, sıcakta -0,6 puan; yeni eşikle 0,2 ve 0,0 puan; hepsi izin verilen -2 puanın çok üstünde"></p>

1. **Yuvarlama.** 8 bit, -127 ile 127 arasındaki tam sayıları tutar. Her süzgecin en büyük ağırlığı 127'ye bölünür, çıkan sayı **adım** olur. Öteki ağırlıklar en yakın adıma çekilir. Katmanların ara değerleri kareye göre değiştiği için onların adımı 512 örnek kareyle bulunur (**kalibrasyon**). Bu kareler modelin kendi eğitim günlerinden.
2. **Güvenlerin kayması.** Yuvarlanan model aynı insana biraz farklı güven verir. Taraf değiştirenlerin çoğu, güveni zaten eşiğe yakın olan uzaktaki insanlar. Resmin kenarındaki noktalarda kutu, sürümlerden birinde insana yeterince oturmamış.
3. **Yeni eşik.** Eşiği, kare başına yanlış alarm asıl modeldeki kadar olacak biçimde yeniden seçtik. Aynı kalsaydı küçük bir kayma, kör yerlerde toplanan bir kayıp gibi görünecekti.
4. **Aynı insanlarla sayım.** Her insana iki sürüm de baktı. Hücrenin farkı bu eşlerden çıkıyor, günden güne oynama karışmıyor (**eşleştirilmiş kıyas**).

Sonuç: harita aynı kaldı. Farkın hücre hücre hâli:

![Aynı sahnenin üstünde dört harita; üstte eşik aynı, altta yeniden seçilmiş. Sayılar, 8 bitlik modelde bulunan insan oranının kaç puan değiştiği](kucuk-model.png)

Kayıtlar: [küçük model](../runs/20261224-233743-kucuk-model/run.json), [C++ uygulaması](../runs/20261224-235533-cihaz/run.json). Kuralları [tasarımda](tasarim.md#küçültülmüş-model).

## 5. En zayıf yeri büyütünce ne oldu?

Zayıf yerlerde kaçan insan çoğu zaman yalnız 4×10 piksel. Model ona daha çok pikselle bakarsa daha çoğunu bulur mu?

<p><img src="buyutec-adimlari.png" width="560" alt="Altı kutu. 1, sahnenin üstünde en zayıf 19 hücre turuncu; çoğu sol üstte, büyütülen pencerenin içinde. 2, çizilmiş aynı insan birinci bakışta 33, ikinci bakışta 65 piksel boyunda. 3, gerçek bir insanın güveni birinci bakışta 0,20, ikincide 0,45, ortalaması 0,33; eşik 0,28. 4, zayıf yerlerde kazanç: soğukta artı 5,1, sıcakta eksi 1,1 puan; büyütmeden 0,3, yanlış yere 0,0, bütün kareyi büyütünce 3,1. 5, çevresinden az ve orta ayrılan insanlarda kazanç yok, çok ayrılanlarda 5,2 puan. 6, çok ayrılanların payı soğukta yüzde 65, sıcakta 42"></p>

1. **Yer (1).** İnsanların en az bulunduğu 19 hücreyi alıyoruz. 288×96 piksellik pencerenin ortası, oralarda kaçanların ortancasına geliyor; pencere kareden taşıyorsa içeri kayıyor. Yeri günlerin bir yarısı seçiyor, öteki yarısı sınıyor. Kod: `choose_window`, [second_look.py](../src/korsaat/second_look.py).
2. **Büyütme (2).** Model kareyi zaten 1,67 kat büyütülmüş olarak görüyor. Pencere bunun iki katı büyütülüyor. Görüntüye yeni bilgi eklenmiyor, aynı insan modele daha iri geliyor. Kod: `look_at`, [look_twice.py](../scripts/look_twice.py).
3. **Birleştirme (3).** İki bakışın kutuları en az 0,4 IoU ile örtüşüyorsa aynı insan sayılıyor, güvenlerinin ortalaması alınıyor. Yalnız bir bakış gördüyse öteki sıfır sayılıyor. Boyu 15 piksel ve üstünde olanlarda ikinci bakışa bakılmıyor. Kod: `join`, `second_look.py`.
4. **Yeni eşik.** Daha çok kutu çizen her yöntem daha çok insan bulur. Bu yüzden eşiği, 18 hazırlık gününde yanlış alarm eskisi kadar olacak biçimde yeniden seçtik.
5. **Sayım (4).** Aynı insanlar büyüteçsiz ve büyüteçli sayıldı; hazırlık günleri bu sayıma girmedi. Şart, iki havada da kazançtı. Soğukta 5,1 puan [4,0, 6,2] çıktı, sıcakta -1,1 [-2,5, 0,2]. Kapı geçilmedi.

**Griler ne söylüyor (4)?** Büyütmeden ikinci kez bakmak ve yanlış yeri büyütmek bir şey kazandırmadı. Yani kazanç, doğru yeri büyütmekten geliyor. Bütün kareyi büyütmek dört kat ek işle 3,1 puan verdi, yalnız pencereyi büyütmek 2,8.

**Neden sıcakta olmadı (5, 6)?** Her insanın kutusunun ortasını, kutuyu saran şeritle karşılaştırdık: kaç gri seviye fark var? Fark 40'tan büyükse büyüteç kazandırıyor, küçükse kazandırmıyor. Sıcak günlerde böyle belirgin insan daha az, büyük olasılıkla zemin de ısındığı için. Büyüteç piksel ekler, ısı farkı ekleyemez. Kod: `heat_gaps`, [explain_twice.py](../scripts/explain_twice.py). Buna sonucu gördükten sonra baktık, karara girmedi.

**Yalnız soğukta açsak?** Onu da hesapladık. Güven eşiğini yalnız soğuk hazırlık karelerinden seçince soğuktaki kazanç 2,7 puan [1,5, 3,8]; alt ucu yine 2 puanın altında. Etiketli günlerin hepsi kullanıldığı için bunu sınayacak yeni gün de yok. Büyüteç bu yüzden uygulamada yok.

Önceki ve sonraki harita:

![Aynı sahnenin üstünde dört harita: solda tek bakış, sağda büyüteçle; üstte soğuk, altta sıcak günler. Soğukta kör hücre sayısı 5'ten 3'e iniyor, sıcakta 10'dan 13'e çıkıyor](buyutec.png)

Kayıtlar: [ölçüm](../runs/20261225-071921-buyutec/run.json), [hazırlık günleri](../runs/20261225-071756-buyutec-hazirlik/run.json), [neden](../runs/20261225-111532-buyutec-neden/run.json). Kuralları [tasarımda](tasarim.md#büyüteçle-ikinci-bakış).

Sonucun neyi göstermediği [sonuçlar sayfasının sınırlar bölümünde](sonuclar.md#sınırlar).
