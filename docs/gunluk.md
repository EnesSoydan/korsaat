# Günlük

Ne yaptığımızı, nerede takıldığımızı ve nasıl çözdüğümüzü proje ilerledikçe buraya yazıyoruz.

## 23 Aralık 2026: ölçüm kodu ve veri hazır

### Neyi öğrenmek istiyoruz?

Termal kamera ışığı değil ısıyı görür. Gece insan zeminden sıcaktır ve görüntüde parlar. Öğleden sonra güneş zemini ısıtır, insan çevresinden zor ayrılır. Bunu karelerde gözle gördük. Bilmediğimiz şey, modelin bu yüzden kaç insan kaçırdığı.

Faz 0 bunu soruyor: aynı kamera, günün bazı saatlerinde belirgin biçimde daha mı az insan yakalıyor?

Ölçeceğimiz fark, hangi günlere denk geldiğimize göre biraz oynar. Bu yüzden tek sayı değil, gerçek farkın bulunabileceği aralığı veriyoruz (güven aralığı). Aralığın alt ucu en az 10 puansa proje sürer. Değilse durur, sonuç da öyle yazılır.

### Ne yaptık?

1. **Ölçüm kodunu yazdık.** [recall.py](../src/korsaat/recall.py), etiketli insanların her saatte yüzde kaçının bulunduğunu hesaplar; buna yakalama oranı diyoruz. Sonra en iyi ve en kötü saat arasındaki farkı aralığıyla verir.
2. **Kuralları önceden yazdık.** Kimin bulunmuş sayılacağı ve günlerin nasıl ayrılacağı [tasarim.md](tasarim.md) dosyasında, "İlk ölçümün kuralları" bölümünde. Kuralı sonucu gördükten sonra seçseydik, istediğimiz sonucu da seçebilirdik.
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

## Sırada ne var?

1. YOLO'yu iki kez eğitmek. A günleriyle eğitilen model B günlerini, B günleriyle eğitilen model A günlerini ölçecek.
2. Saat saat yakalama oranını çizmek ve kapıya bakmak.
