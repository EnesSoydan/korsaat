# KörSaat

Sabit bir güvenlik kamerasının hangi noktada ve hangi saatte insan kaçırdığını, sahaya kimseyi göndermeden haritalayan test aracı.

Kameralar [yürüyüş testiyle](https://www.farsight.co.uk/blog/the-walk-test-why-cctv-testing-matters/) devreye alınıyor: biri sahada yürür, alarm gelir mi diye bakılır. Bu test tek saatin ve tek havanın sonucudur; öğlen testi geçen kamera akşam kör olabilir. KörSaat aynı testi her nokta ve her saat için, kameranın kendi görüntüsüne yerleştirilen insan görüntüleriyle yapmayı hedefliyor.

Proje başlangıç aşamasında, henüz ölçülmüş sonuç yok.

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
| `src/korsaat/` | Kod. `ltd.py` veri seti, `recall.py` saat başına yakalama, `stats.py` güven aralıkları, `runs.py` ölçüm kaydı |
| `scripts/` | Çalıştırılan betikler. `download.py` veriyi indirir, `gate_power.py` kapının ne kadar küçük bir farkı gördüğünü hesaplar, `train.py` hazır YOLO'yu bir grubun günleriyle eğitir, `measure.py` iki modeli görmedikleri günlerle ölçer, `draw_hours.py` saat grafiğini çizer |
| `kapi.toml` | Sonraki faza geçmek için sağlanması gereken sayılar |
| `runs/` | Her ölçümün kaydı; git'e yalnız `run.json` girer |
| `data/` | Veri setleri; git'e girmez |
