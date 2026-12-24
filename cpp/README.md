# C++ uygulaması

Eğitilen modeli Python olmadan çalıştırır: kareyi okur, insanları bulur, kutuları bir tabloya yazar. Modelin TensorRT sürümünü `scripts/shrink.py` üretir.

| Adım | Nasıl | Dosya |
|---|---|---|
| Kareyi oku | Windows'un kendi resim okuyucusu (WIC) | `image.cpp` |
| Modele hazırla | 384×288'den 640×480'e büyüt. Yuvarlama OpenCV'ninkiyle aynı; eğitimde de o kullanıldı | `image.cpp` |
| Modeli çalıştır | TensorRT, ekran kartında | `engine.cpp` |
| Kutuları seç | Güveni düşük olanları ve üst üste binenleri ele (NMS) | `boxes.cpp` |

## Derle

Gerekenler: Windows, C++ araçlarıyla Visual Studio 2022, CMake 3.24, NVIDIA ekran kartı, [TensorRT 11.5](https://developer.nvidia.com/tensorrt) zip dosyası ve [CUDA Toolkit 12](https://developer.nvidia.com/cuda-toolkit-archive). NVIDIA'nın dosyaları depoda yok; kendi lisanslarını kabul edip indirmen gerekir.

```powershell
$env:TENSORRT_DIR = "...\TensorRT-11.5.0.63"
$env:CUDA_DIR = "...\CUDA\v12.9"
cmake -S cpp -B cpp/build -A x64
cmake --build cpp/build --config Release
```

Kutu hesabının denemesi ekran kartı ve TensorRT istemez:

```powershell
cpp\build\Release\test_boxes.exe
```

## Çalıştır

```powershell
$env:PATH = "$env:TENSORRT_DIR\bin;$env:CUDA_DIR\bin;$env:PATH"
cpp\build\Release\korsaat.exe model.engine kareler.txt kutular.csv sureler.csv 30
```

- `kareler.txt`: her satırda bir karenin tam yolu.
- `kutular.csv`: her satırda bir kutu; karenin sırası, köşeler ve güven.
- `sureler.csv`: isteğe bağlı. Her karenin adım adım süresi, milisaniye.
- Son sayı da isteğe bağlı. Kareleri kameradan gelir gibi saniyede o kadar işler; verilmezse art arda.

Aynı kararları verdiğini ve hızını `scripts/measure_device.py` ölçer.

## Lisans

Bu klasör [MIT](LICENSE) lisanslı, projenin gerisi AGPL-3.0. Burada AGPL lisanslı kod yok; TensorRT ve CUDA kapalı lisanslı oldukları için AGPL'li bir programa bağlanamaz.
