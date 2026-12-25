# KörSaat

Termal bir güvenlik kamerası insanları nerede kaçırıyor? 181 günlük kayıttan kör nokta haritasını çıkardım.

**Türkçe** | [English](README.en.md)

[![Kısa animasyon. Çizilmiş bir insan boş limanda kameradan uzaklaşıyor. Yakındayken model onu mavi kutuyla buluyor, uzakta göremiyor. Ardından kör nokta haritası geliyor](docs/tanitim.gif)](https://enessoydan.github.io/assets/projects/korsaat_tanitim.mp4)

[▶ Videoyu izle](https://enessoydan.github.io/assets/projects/korsaat_tanitim.mp4) (52 saniye, sessiz). Yürüyen kişi çizim, kutular C++ uygulamasının kararı.

## Nasıl yaptım?

![Dört kare. 1, kayıt: boş liman sahnesi, 181 gün, sabit kamera. 2, sayım: kayıttaki insanlar nokta olarak, mavi bulunan, turuncu kaçan. 3, harita: hücrelerde bulunanların yüzdesi, kör hücreler beyaz çerçeveli. 4, uygulama: C++ uygulaması çizilmiş insanı kutu içine almış](docs/adimlar.jpg)

1. **Kayıt.** Danimarka'da bir limanı sekiz ay izleyen sabit bir termal kamera. Her günü, o günü eğitimde hiç görmemiş model ölçtü.
2. **Sayım.** Her insan için tek soru: model onu buldu mu, kaçırdı mı?
3. **Harita.** Görüntüyü hücrelere böldüm, bulunanların oranını renge çevirdim.
4. **Uygulama.** Modeli küçültüp C++ ve TensorRT ile Python'suz çalıştırdım.

**Araçlar:** Python, PyTorch, YOLO26n, TensorRT, C++20, CUDA, NumPy, SciPy, OpenCV, GitHub Actions

## Ne buldum?

- **Soğuk günlerde 97 hücrenin 5'i, sıcak günlerde 10'u kör.** Oradan geçen insanların yarısından çoğu kaçıyor ([iki harita yan yana](docs/harita.png)).
- **En belirgin etken uzaklık.** Model yakındaki insanların %94,3'ünü, uzaktakilerin %54,5'ini buluyor.
- **Ama yalnız uzaklık değil.** Kör hücrelerden biri kameranın yakınında, direğin dibinde.

| Tuttu | Tutmadı |
|---|---|
| Günlerin yarısından çıkan harita, öteki yarısında da geçerli | Kaybın saate göre yeterince değiştiğini gösteremedim |
| Görüntüye yerleştirdiğim insanlar çoğunlukla aynı zayıf yerleri gösterdi | Sıcaklığın etkisini yıl farkından ayıramadım; bu şartı gevşetip devam ettim |
| 8 bite küçülen model haritayı bozmadı | Etiketlere bakmadan kör nokta bulamadım |
| C++ uygulaması kamera hızında: 100 karenin 95'i 17,9 ms'den kısa | En zayıf yeri büyütmek yalnız soğuk günlerde işe yaradı |

Geçme şartlarını ölçümden önce yazdım. Nedenler, bütün sayılar, güven aralıkları ve sınırlar [sonuçlar sayfasında](docs/sonuclar.md).

## Kendin dene

[uv](https://docs.astral.sh/uv/) gerekir. Testler veri ya da ekran kartı istemez.

```bash
git clone https://github.com/EnesSoydan/korsaat
cd korsaat
uv sync
uv run pytest
```

Ölçümü baştan yapmak ve C++ uygulamasını derlemek için [kurulum sayfası](docs/kurulum.md).

## Daha fazlası

[Adımlar, resimlerle](docs/nasil-calisiyor.md) · [Sonuçlar](docs/sonuclar.md) · [Günlük: nerede takıldık, nasıl çözdük](docs/gunluk.md) · [Ölçüm kuralları](docs/tasarim.md) · [Kimin için?](docs/gereksinim.md) · [C++ uygulaması](cpp/README.md)

**Veri:** [LTDv2](https://huggingface.co/datasets/vapaau/LTDv2) (Parola ve ark., 2025), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.tr); resimler ve video da ticari işte kullanılamaz. Hiçbirinde gerçek insan görünmüyor. **Kod:** [AGPL-3.0](LICENSE), `cpp/` klasörü [MIT](cpp/LICENSE).
