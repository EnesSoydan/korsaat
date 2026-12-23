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
- [ ] Hazır YOLO'yu tek sınıfla (insan) iki kez eğit.
  - Her saat eğitimde eşit ağırlıkla görülsün; iki grupta saat başına düşen kare sayısı aynı değil.
  - Ultralytics kullanım istatistiği göndermesin: betik `YOLO_OFFLINE=true` ile başlasın.
  - Eğitim yöntemi (`optimizer`) elle seçilsin. Otomatik seçim toplam adım sayısına bakıyor; iki grubun kare sayısı farklı olduğu için iki modele ayrı yöntem verebilir.
- [ ] Saat başına yakalama oranını aralığıyla, yanlış alarmı da yanında çiz. Gece az insan geçer; geniş aralığı kötü kamera sanma.
- [ ] En iyi ve en kötü saat arasındaki farkı ölç, kapı kaydını yaz.

**Bitti koşulu:** Farkın %95 alt sınırı en az 10 puan. Eğri düz çıkarsa fikir zayıftır; proje durur, sonuç yazılır.

## Faz 1: ilk sürüm

Kapsam: LTDv2 ile bir RGB sahne, tek sınıf (insan), Python arayüzü, güven aralıklı harita.

- [ ] Zemin homografisi: görüntüdeki nokta zeminde kaç metre uzakta?
- [ ] Hedef fabrikası: insan görüntüsünü ham ve Poisson yöntemiyle yerleştir.
- [ ] Kontrol deneyi: gerçek kişiyi kesip aynı yere geri yapıştır. Yakalama oranı değişiyorsa kusur yapıştırmadadır, haritaya geçme.
- [ ] Sınama motoru: her nokta ve saat için yeterli sayıda deneme yap.
- [ ] Harita: yakalama olasılığını piksel boyu, kontrast ve konuma bağla; her hücrede aralığını göster.
- [ ] İkinci sahne: izin alınmış bir alanda kendi yürüyüş çekimin.

**Bitti koşulu:** Harita ile gerçekte ölçülen yakalama oranı arasında Spearman en az 0,6. Altında kalırsa modül ekleme, hedef fabrikasını düzelt.

## Sonra

Sahne modeli ve örtülme, C++/TensorRT uç birimi ve INT8 haritası, kaçırma nedenini açıklayan VLM, düzeltme ve çoklu kamera. Sırası Faz 1 bitince belirlenir.
