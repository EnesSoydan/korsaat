# Plan

Kapıların sayısal hâli [kapi.toml](kapi.toml) dosyasında. Bir fazın kapısı geçilmeden sonrakine başlanmaz.

## Faz 0: ilk adım

**Soru:** Aynı kameranın yakalama oranı saatten saate gerçekten değişiyor mu?

- [ ] Ultralytics varsayılan olarak kullanım istatistiği gönderiyor; kapat: `uv run yolo settings sync=False`
- [ ] LTD'yi indir, `data/ltd/` altına aç. Boyutu bilinmiyor; indirmeden önce Kaggle sayfasından bak.
- [ ] Eğitim ve ölçüm günlerini ayır. Aynı gün iki tarafta birden olmasın.
- [ ] Hazır YOLO'yu eğitim günlerinde tek sınıfla (insan) eğit. Kareleri bütün saatlerden dengeli seç; yoksa gece düşüşü kameranın değil eğitimin kusuru olur.
- [ ] Ölçüm günlerinde saat başına yakalama oranını aralığıyla çiz. Gece az insan geçer; geniş aralığı kötü kamera sanma.
- [ ] En iyi ve en kötü saati ölçüm günlerinin yarısında seç, farkı öteki yarısında ölç. Aynı günlerde hem seçip hem ölçersen fark her zaman büyük çıkar.

**Bitti koşulu:** Farkın %95 alt sınırı en az 10 puan. Eğri düz çıkarsa fikir zayıftır; proje durur, sonuç yazılır.

## Faz 1: ilk sürüm

Kapsam: LTD ile bir RGB sahne, tek sınıf (insan), Python arayüzü, güven aralıklı harita.

- [ ] Zemin homografisi: görüntüdeki nokta zeminde kaç metre uzakta?
- [ ] Hedef fabrikası: insan görüntüsünü ham ve Poisson yöntemiyle yerleştir.
- [ ] Kontrol deneyi: gerçek kişiyi kesip aynı yere geri yapıştır. Yakalama oranı değişiyorsa kusur yapıştırmadadır, haritaya geçme.
- [ ] Sınama motoru: her nokta ve saat için yeterli sayıda deneme yap.
- [ ] Harita: yakalama olasılığını piksel boyu, kontrast ve konuma bağla; her hücrede aralığını göster.
- [ ] İkinci sahne: izin alınmış bir alanda kendi yürüyüş çekimin.

**Bitti koşulu:** Harita ile gerçekte ölçülen yakalama oranı arasında Spearman en az 0,6. Altında kalırsa modül ekleme, hedef fabrikasını düzelt.

## Sonra

Sahne modeli ve örtülme, C++/TensorRT uç birimi ve INT8 haritası, kaçırma nedenini açıklayan VLM, düzeltme ve çoklu kamera. Sırası Faz 1 bitince belirlenir.
