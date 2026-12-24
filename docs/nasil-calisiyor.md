# Nasıl çalışıyor?

Bu sayfa haritanın nasıl çıktığını, hangi görüntü işleminin nerede kullanıldığını ve sonucu nasıl ölçtüğümüzü anlatıyor. Ne zaman ne yaptığımız [günlükte](gunluk.md), kuralların gerekçeleri [tasarımda](tasarim.md).

**Kısaca:** Kimin nerede durduğunu veri setinin etiketlerinden biliyoruz. Etiket, seti hazırlayan ekibin insanın çevresine koyduğu kutu. Aynı karelere YOLO'yu baktırıyoruz, kimi bulduğunu ve kimi kaçırdığını sayıyoruz. Görüntüyü hücrelere bölüp her hücrenin oranını renge çeviriyoruz. Saymayı da boyamayı da kod yapıyor.

Burada iki ayrı iş var:

- **Harita (1. bölüm)** kayıttaki gerçek insanlardan çıkıyor. İçinde yapay insan yok.
- **Yerleştirme (2. bölüm)** haritadan sonraki ayrı bir deney. Gerçek insanları kayıttan kesip başka yere koyuyoruz, haritayı bir de böyle çıkarıp ilkiyle karşılaştırıyoruz.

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
3. **Hücreler (4).** Görüntüyü 24×24 piksellik hücrelere bölüyoruz, insanı ayağının bastığı hücrede sayıyoruz. Yeterince ayrı günde insan geçen 86 hücre haritaya giriyor. Kod: `foot_cell` ve `map_cells`, [scene_map.py](../src/korsaat/scene_map.py).
4. **Oran (5).** Bulunan insan bölü geçen insan. Adı **yakalama oranı** (recall). Turuncunun koyuluğu kaçanların payı. Kod: `cell_rate`, aynı dosyada.
5. **Aralık (6).** Her oranın bir %95 aralığı var. Aynı günün kareleri birbirine çok benzediği için kareleri değil günleri yeniden çekiyoruz: aynı gün birden çok kez gelebilecek şekilde, aynı sayıda gün seçip oranı baştan hesaplıyoruz. Bunu 10.000 kez yapınca oranın ne kadar oynadığı görülüyor; yöntemin adı **bootstrap**. Aralığın üst ucu bile %50'nin altındaysa hücreye **kör** diyoruz. Kod: `day_bootstrap`, [stats.py](../src/korsaat/stats.py).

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

## 3. Doğru olduğunu nasıl sınadık?

<p><img src="sinavlar.png" width="560" alt="Dört grafik, her nokta bir hücre. Solda A günlerinin oranı ile B günlerinin oranı, uyum soğukta 0,83, sıcakta 0,87. Sağda gerçek insanların oranı ile konan insanların oranı, uyum soğukta 0,83, sıcakta 0,91. Noktalar dördünde de eşitlik çizgisinin çevresinde toplanıyor"></p>

**Uyum**, iki ölçümün hücreleri aynı sıraya koyma derecesi (Spearman): 1 aynı sıra, 0 ilgisiz. Yüzdeye değil sıraya bakıyoruz, çünkü haritadan beklediğimiz en kötü yeri göstermesi. Köşeli parantezler güven aralığı.

| Soru | Nasıl baktık? | Ne çıktı? |
|---|---|---|
| Model o günü ezberlemiş olabilir mi? | A günleriyle eğitilen model B günlerini, B ile eğitilen A günlerini ölçtü. Adı **iki katlı çapraz doğrulama** | Hiçbir günü, o günü görmüş model ölçmedi |
| Harita başka günlerde de tutuyor mu? | A ve B günlerinden ayrı ayrı harita çıkarıp ikisini karşılaştırdık | Uyum soğukta 0,83 [0,73, 0,89], sıcakta 0,87 [0,79, 0,92] |
| Yalnız "uzaktaki kaçar" mı diyor? | Uzaklığı bilen ama yeri bilmeyen basit bir tahminle yarıştırdık (**baseline**) | Haritanın uyumu soğukta 0,12 [0,02, 0,22], sıcakta 0,17 [0,09, 0,25] daha yüksek |
| Kesip koymak sonucu bozuyor mu? | İnsanı kesip aynı yere geri koyduk. Sonra yakındaki hâlini küçültüp uzaktaki hâlinin yerine koyduk (**kontrol deneyi**) | İlkinde oran değişmedi. İkincisinde 2,1 puan [1,5, 2,7] daha kolay bulundu; sınırımız 5 puandı |
| Konan insanlar da aynı yerlerde mi kaçıyor? | Konan ve gerçek insanların haritasını karşılaştırdık | Uyum soğukta 0,83 [0,77, 0,87], sıcakta 0,91 [0,87, 0,94] |
| Şansla geçmiş olabilir miyiz? | Uzaklıktan başka bir şey bilmeyen haritalarla, her kapı için 1.000 uydurma deneme yaptık (**güç analizi**) | Hiçbiri geçmedi |

Kayıtlar: [harita](../runs/20261224-014514-harita/run.json), [kontrol deneyi](../runs/20261224-025345-kontrol/run.json), [yerleştirme](../runs/20261224-025921-yerlestirme/run.json), güç analizi [harita](../runs/20261224-014237-harita-gucu/run.json) ve [yerleştirme](../runs/20261224-025802-yerlestirme-gucu/run.json) için.

Sonucun neyi göstermediği [README'nin sınırlar bölümünde](../README.md#sınırlar).
