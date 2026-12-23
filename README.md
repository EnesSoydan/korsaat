# KörSaat

Sabit bir güvenlik kamerasının hangi noktada ve hangi saatte insan kaçırdığını, sahaya kimseyi göndermeden haritalayan test aracı.

Kameralar [yürüyüş testiyle](https://www.farsight.co.uk/blog/the-walk-test-why-cctv-testing-matters/) devreye alınıyor: biri sahada yürür, alarm gelir mi diye bakılır. Bu test tek saatin ve tek havanın sonucudur; başka bir saatte ne olacağını göstermez. KörSaat aynı testi her nokta ve her saat için, kameranın kendi görüntüsüne yerleştirilen insan görüntüleriyle yapmayı hedefliyor.

## Şu anki durum

**Proje ilk fazda durdu.** Harita, yakalama oranının saate veya havaya göre belirgin biçimde değişmesine dayanıyordu. Şartlarını ölçümden önce yazdığımız iki kapı da geçilmedi. Veri, termal bir kameranın 181 günlük kaydı. Köşeli parantezler güven aralığı: sıcaklıkta %97,5, ötekilerde %95.

- **Saat:** Farkı en kesin olan iki saat arasında 8,8 puan [1,7, 15,9] var. En az 10 puan olduğunu gösteremedik.
- **Sıcaklık:** En soğuk ve en sıcak hava arasında 14,9 puan [11,2, 18,6] var. Ama soğuk günler 2021'den, sıcak günler 2020'den geliyor ve aynı sıcaklıkta da iki yıl 7,85 puan [-1,4, 17,1] ayrılıyor; izin verdiğimiz en çok 7,5'ti. Farkın ne kadarının sıcaklıktan geldiğini bu veriyle ayıramıyoruz.
- **Uzaklık:** En belirgin etken bu. Model yakındaki insanların %94,3'ünü [93,1, 95,3], uzaktakilerin %54,5'ini [52,1, 56,9] buluyor.

![Hava sıcaklığına göre bulunan insanların yüzdesi ve yanlış alarm sayısı](docs/sicaklik.png)

![Saat saat bulunan insanların yüzdesi ve yanlış alarm sayısı](docs/saatler.png)

- [docs/gunluk.md](docs/gunluk.md): şimdiye kadar ne yaptık, nerede takıldık, nasıl çözdük
- [PLAN.md](PLAN.md): yapılacaklar
- [docs/tasarim.md](docs/tasarim.md): sistemlerin tasarımı, veri ve ölçüm kuralları

## Kurulum

[uv](https://docs.astral.sh/uv/) gerekir; Python 3.12'yi kendisi kurar.

```
uv sync                  # kod ve testler
uv sync --extra train    # PyTorch (CUDA 12.8) ve Ultralytics, birkaç GB
uv run pytest
uv run scripts/download.py   # veri, yaklaşık 2,7 GB
```

## Klasörler

| Yol | İçinde ne var |
|---|---|
| `src/korsaat/` | Kod. `ltd.py` veri seti, `recall.py` saat başına yakalama, `temperature.py` sıcaklığa göre yakalama, `stats.py` güven aralıkları, `runs.py` ölçüm kaydı |
| `scripts/` | Çalıştırılan betikler. `download.py` veriyi indirir, `gate_power.py` kapının ne kadar küçük bir farkı gördüğünü hesaplar, `train.py` hazır YOLO'yu bir grubun günleriyle eğitir, `measure.py` iki modeli görmedikleri günlerle ölçer, `draw_hours.py` saat grafiğini çizer. `temperature_power.py`, `measure_temperature.py` ve `draw_temperature.py` aynı üç işi sıcaklık için yapar |
| `kapi.toml` | Sonraki faza geçmek için sağlanması gereken sayılar |
| `runs/` | Her ölçümün kaydı; git'e yalnız `run.json` girer |
| `data/` | Veri setleri; git'e girmez |
