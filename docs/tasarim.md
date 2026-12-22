# Tasarım

İlk sürümde yalnız 1, 3, 4 ve 5 numaralı sistemler var. Ötekiler ilk sürümün kapısı geçilince açılır.

## 1. Kalibrasyon

- **Kurulum:** ChArUco tahtasıyla odak ve lens bozulması bulunur (OpenCV, gerekirse C++ ve Ceres). Tahta yoksa yürüyenlerin ayak ve baş noktalarından kamera yüksekliği ve eğimi kestirilir, zemine homografi çıkarılır.
- **Zorluk:** Tek görüntüde ölçek belirsizdir. İnsan boyunu 1,70 m varsayıp 10 cm yanılmak bütün mesafeleri yaklaşık %6 kaydırır. Termal kamera basılı tahtayı görmez.
- **Çözüm:** Sahadan bilinen tek bir uzunluk al (kapı, park çizgisi) ve hata payını haritaya taşı. Termal için delikli tahtayı ısıt.

## 2. Sahne modeli

- **Kurulum:** Medyan arka plan, segmentasyonla yürünebilir alan maskesi, örtülme için tek görüntüden derinlik. Her saat dilimi için gerçek arka plan kaydedilir.
- **Zorluk:** Yerleştirilen kişi direğin önünde mi, arkasında mı? Yanlışsa harita sahte kör nokta üretir. Gün ışığını yapay değiştirmek de inandırıcı olmaz.
- **Çözüm:** Derinliği örtme maskesi olarak kullan, elle düzeltmeye izin ver. Işığı simüle etme, o saatin gerçek karesini kullan.

## 3. Hedef fabrikası

- **Kurulum:** RGB için Unity'den insan görüntüleri. Termal için insan ile zemin arasındaki kontrast LTD'den sıcaklık, nem, güneş ve saate bağlı regresyonla öğrenilir. Bulanıklık ve gürültü [NRTK](https://github.com/Kitware/nrtk) ile eklenir.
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

## Veri

[LTD](https://vap.aau.dk/ltd/) aynı termal sahneyi 188 gün izliyor: 1.689 klip, 1,07 milyon etiketli kare, 6,87 milyon kutu, hava verisi. Lisansı CC BY 4.0, kaynak göstermek şart. [Kaggle'dan](https://www.kaggle.com/datasets/ivannikolov/longterm-thermal-drift-dataset) iniyor.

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
| Tek sahneye uyar | LTD tek kameradan geliyor. İkinci sahneyi kendimiz çekiyoruz, iddia iki sahneyle sınırlı |
| KVKK | Yüz ve plaka içeren görüntü yerelde işlenir, yalnız kişisiz arka plan saklanır, çekim için izin alınır |
| Lisans | Ultralytics AGPL-3.0. Kapalı bir ürün olacaksa ticari lisans veya başka bir dedektör gerekir |
| Kapsam şişer | İlk sürüm dört sistemle sınırlı |
