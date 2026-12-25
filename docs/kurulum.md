# Kurulum

**Türkçe** | [English](setup.md)

## Testler

[uv](https://docs.astral.sh/uv/) gerekir; Python 3.12'yi kendisi kurar. Testler ve özet grafiği için veri ya da ekran kartı gerekmez:

```bash
git clone https://github.com/EnesSoydan/korsaat
cd korsaat
uv sync
uv run pytest
uv run scripts/draw_summary.py   # uzaklık, sıcaklık ve saat grafiğini çizer
```

## Ölçümü baştan yapmak

Saatler sürer ve NVIDIA ekran kartı ister:

```bash
uv sync --extra train                   # PyTorch (CUDA 12.8) ve Ultralytics, birkaç GB
uv run scripts/download.py              # etiketler, seçilen kareler, hazır YOLO
uv run scripts/train.py A               # A günleriyle eğit
uv run scripts/train.py B               # B günleriyle eğit
uv run scripts/measure.py               # birinci soru: saat
uv run scripts/measure_temperature.py   # ikinci soru: sıcaklık
uv run scripts/measure_map.py           # harita ve sınavı
uv run scripts/download_rare.py         # az geçilen yerlerin kareleri, 511 MB
uv run scripts/measure_rare.py          # az geçilen hücreler ve kontrolü
uv run scripts/draw_map.py              # haritayı sahnenin üstüne çizer
uv run scripts/calibrate_scene.py       # zeminin eğimi, direk ve halatlar
uv run scripts/measure_control.py       # yapıştırmanın kendisini sınar
uv run scripts/measure_placed_map.py    # konan insanlarla harita ve sınavı
uv run scripts/draw_placed_map.py       # iki haritayı yan yana çizer
uv run scripts/draw_steps.py            # adımların resimlerini çizer
uv run scripts/draw_scene.py            # direğin, halatların ve yolun resmini çizer
uv run scripts/measure_surfaces.py      # sahneyi ısınmasından yüzeylere ayırır
uv run scripts/draw_surfaces.py         # yüzeylerin resmini çizer
```

## Küçültme, büyüteç ve video

Küçültme için [TensorRT 11.5](https://developer.nvidia.com/tensorrt) zip dosyasını NVIDIA'dan indirip açman gerekir. Araçları eğitimden ayrı bir ortama kurulur (PowerShell):

```powershell
$env:TENSORRT_DIR = "...\TensorRT-11.5.0.63"
$env:UV_PROJECT_ENVIRONMENT = ".venv-trt"
uv sync --extra train --extra tensorrt
uv pip install --python .venv-trt "$env:TENSORRT_DIR\python\tensorrt-11.5.0.63-cp312-none-win_amd64.whl"
uv run --no-sync scripts/shrink.py          # 32, 16 ve 8 bitlik sürümler, yarım saat
uv run --no-sync scripts/look_shrunk.py     # sürümler ölçümün karelerine bakar
uv run --no-sync scripts/measure_shrunk.py  # haritanın farkı
uv run --no-sync scripts/draw_shrunk.py     # farkın haritasını çizer
uv run --no-sync scripts/measure_device.py  # C++ uygulaması; önce derlenmeli
uv run --no-sync scripts/look_twice.py      # en zayıf yeri büyütüp modele yeniden gösterir
uv run --no-sync scripts/measure_twice.py   # büyütecin kazancı ve kontrolleri
uv run --no-sync scripts/explain_twice.py   # sıcak günlerde neden kazandırmadı
uv run --no-sync scripts/draw_twice.py      # önceki ve sonraki harita
uv run --no-sync scripts/walk_drawn.py      # videoda yürüyen çizim; kutuları C++ uygulaması verir
uv run --no-sync scripts/draw_video.py      # tanıtım videosu; ffmpeg ister
uv run --no-sync scripts/draw_overview.py   # README'deki dört kare
```

Adında `twice` geçen dördü büyüteç için. TensorRT istemezler, ama küçültme adımının sakladığı kutuları kullanırlar. Son üçü README'nin videosunu ve resmini hazırlıyor.

## C++ uygulaması

Derlemesi ve kullanımı [cpp/README.md](../cpp/README.md) sayfasında.

## Neler kullandım?

| Araç | Ne için |
|---|---|
| Python 3.12, [uv](https://docs.astral.sh/uv/) | Kod ve çalışma ortamı |
| PyTorch 2.11, [Ultralytics](https://github.com/ultralytics/ultralytics) | Hazır YOLO26n'yi tek sınıfla (insan) eğitmek. İki eğitim, 8 GB'lık bir RTX 4060 Laptop'ta toplam 2 saat 42 dakika sürdü |
| NumPy, SciPy | Kutuları eşleştirmek, yakalama oranı ve güven aralıkları, insanı kesip başka yere koymak |
| requests | Zip'in içinden yalnız gereken kareleri indirmek |
| TensorRT 11.5, NVIDIA ModelOpt | Modeli 16 ve 8 bite küçültüp ekran kartına göre derlemek |
| C++20, CUDA, CMake | Modeli Python olmadan çalıştıran [uygulama](../cpp/README.md) |
| Matplotlib | Grafikler |
| OpenCV, Pillow, [ffmpeg](https://ffmpeg.org/) | Tanıtım videosu |
| pytest, Ruff, GitHub Actions | Testler ve kod denetimi, her gönderimde |
| `kapi.toml`, `run.json` | Şartlar ölçümden önce yazılıyor; her ölçümün sonucu, hangi commit ile alındığıyla birlikte saklanıyor |

**Yöntemler:** iki katlı çapraz doğrulama, gün bazında bootstrap, birçok saati birlikte karşılaştırırken eşzamanlı güven aralığı, uydurma verilerle güç analizi (kapının ne kadar küçük bir farkı görebildiği), karıştırıcı değişken denetimi, haritayı yalnız uzaklığı bilen basit bir tahminle yarıştırma (baseline), yapıştırmanın kendisini sınayan kontrol deneyi, 8 bite nicemleme (INT8 quantization), aynı insanların iki sürümde karşılaştırılması (eşleştirilmiş kıyas), en zayıf yeri büyütüp ikinci kez bakma (crop and zoom), yöntemin ayarlandığı günleri ölçümden ayırma.

## Klasörler

| Yol | İçinde ne var |
|---|---|
| `src/korsaat/` | `ltd.py` veri seti ve kısmi indirme, `recall.py` saat başına yakalama, `temperature.py` sıcaklığa göre yakalama, `scene_map.py` harita ve sınavı, `surfaces.py` ısınmasından yüzeylere ayrılmış sahne, `scene.py` boş sahne ve öndeki engeller, `placement.py` insanı kesip başka yere koymak, `shrunk.py` iki sürümü aynı insanlarla karşılaştırmak, `second_look.py` büyütülecek yer ve iki bakışı birleştirmek, `stats.py` güven aralıkları, `runs.py` ölçüm kaydı |
| `scripts/` | İndirme, eğitim, ölçüm ve grafik betikleri. `gate_power.py`, `temperature_power.py`, `map_power.py` ve `placement_power.py`, kapıların ne kadar küçük bir farkı görebildiğini hesaplar |
| `cpp/` | Modeli TensorRT ile, Python olmadan çalıştıran C++ uygulaması; kendi lisansı MIT |
| `tests/` | Testler |
| `kapi.toml` | Devam etmenin şartları |
| `runs/` | Her ölçümün kaydı (`run.json`) |
| `docs/` | [sonuclar.md](sonuclar.md): bütün sayılar, şartlar ve sınırlar. [nasil-calisiyor.md](nasil-calisiyor.md): adımlar, resimlerle. [gunluk.md](gunluk.md): ne zaman ne yaptık, nerede takıldık, nasıl çözdük. [tasarim.md](tasarim.md): ölçüm kuralları ve henüz yapılmayan parçaların tasarımı. [gereksinim.md](gereksinim.md): kimin için, neyi başarmalı |
| [PLAN.md](../PLAN.md) | Fazlar ve sonuçları |

## Veri ve kaynaklar

- **Veri:** [LTDv2](https://huggingface.co/datasets/vapaau/LTDv2), Parola ve ark., 2025 ([makale](https://doi.org/10.36227/techrxiv.175339329.95323969/v1)). Lisansı [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.tr); ticari kullanıma kapalı. Bu depoda veri setinin dosyaları yok, betik kaynağından indiriyor. Harita resimlerinde arkada görünen sahne o karelerden üretildi: her günden bir gündüz karesinin ortancası, içinde insan yok. Adımları anlatan resimlerde üç gerçek kare de var; onlarda da gerçek insan yok, görünen insanlar çizim. Videoda gerçek kare yok: sahne yine günlerin ortancası, yürüyen kişi çizim, kayıttaki insanlar yalnız nokta. Bu yüzden resimler de video da ticari işte kullanılamaz.
- **Model:** YOLO26n, Ultralytics, AGPL-3.0. Eğitilmiş ağırlıklar depoda yok.
- **Kod:** AGPL-3.0, metni [LICENSE](../LICENSE) dosyasında. Eğitim ve ölçüm betikleri aynı lisanslı Ultralytics'i kullanıyor. `cpp/` klasörü ayrı, [MIT](../cpp/LICENSE) lisanslı.
- **TensorRT ve CUDA:** NVIDIA'nın kapalı lisanslı yazılımları. Dosyaları depoda yok.
