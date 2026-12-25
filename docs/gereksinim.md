# Gereksinim: bir sayfa

KörSaat kimin için, neyi başarmalı ve başardığını nereden anlıyoruz?

Kullanıcılarla henüz konuşulmadı. İlk iki bölüm bu yüzden varsayım; aşağıdaki sayılar ise ölçüldü.

## Kimin için?

Bir alanı termal kamerayla izleyen güvenlik ekibinde, kamerayı kuran ve bakımını yapan kişi. Ekran başındaki görevli alarmı görür; alarmın nerede hiç gelmeyeceğini kurulumu yapanın bilmesi gerekir.

## Sorun ne?

Kamera yürüyüş testiyle denenir: biri sahada yürür, alarm gelir mi diye bakılır. Bu test yalnız o saatin, o havanın ve yürünen yolun sonucudur. Kameranın uzakta, direğin dibinde ya da sıcak bir günde kimi kaçırdığı görünmez.

## Ne yapıyor?

Kameranın kendi kaydından bir kör nokta haritası çıkarıyor: sahnenin neresinde, soğuk ve sıcak günlerde, insanların yüzde kaçı bulunuyor? Harita, ikinci kameranın nereye konacağına ve hangi yerin devriyeye bırakılacağına karar vermek için.

## Tek ana ölçüt

**Haritanın zayıf dediği yer, hiç görmediği günlerde de zayıf çıkıyor mu?**

Günlerin iki yarısından çıkan haritalar yerleri benzer sıraya koymalı; uyum (Spearman) en az 0,6 olmalı. Ölçülen: soğuk günlerde 0,83 [0,73, 0,89], sıcak günlerde 0,87 [0,79, 0,92].

Bu ölçütü seçtik, çünkü haritaya bakıp karar veren kişi onun yarın da doğru olmasına güveniyor. Modelin ortalama başarısı bunu söylemez.

## Neler olmalı?

| Ne olmalı? | Ne çıktı? |
|---|---|
| Harita, "uzaktaki zor görülür" demekten fazlasını söylemeli | **Sağlandı.** Yalnız uzaklığa bakan tahmini geçti |
| Sahaya kimse gitmeden sınanabilmeli | **Bir bölümü sağlandı.** Görüntüye konan insanlar, daha önce insan geçmiş yerlerde aynı zayıf yerleri gösterdi. Hiç geçilmemiş yerlerde gösteremedi |
| Model küçülünce harita bozulmamalı | **Sağlandı.** 8 bitlik sürüm aynı haritayı verdi |
| Kamera hızında çalışmalı: 100 karenin 95'i en çok 33 ms | **Sağlandı.** C++ uygulaması, RTX 4060 Laptop'ta 17,9 ms |
| Zayıf yerler sonradan düzeltilebilmeli | **Sağlanmadı.** En zayıf yeri büyütmek yalnız soğuk günlerde işe yaradı |

Şartların hepsi [kapi.toml](../kapi.toml) dosyasında, sonuçları [sonuçlar sayfasında](sonuclar.md#şartlar-sağlandı-mı).

## Neyi yapmıyor?

- Kimseyi tanımıyor, yalnız "burada insan var" diyor.
- Alarm vermiyor. İnsanların yerini dosyaya yazıyor.
- Haritası başka kameraya taşınmıyor. Her kameranın haritası kendi kaydından çıkarılmalı.
- Bu hâliyle ticari işte kullanılamıyor; verinin lisansı izin vermiyor.

## Neyi bilmiyoruz?

- Kullanıcı haritayı görünce gerçekten bir şey değiştirir mi? Bunu ancak görüşmeler söyler.
- Yeni bir kamerada kaç günlük etiket yeter? Etiketsiz tahmini denedik, tutmadı.
- Başka bir sahnede, başka bir modelle de tutar mı? Tek kamerada ölçtük.
