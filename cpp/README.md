# C++ uygulaması

Eğitilen modeli Python olmadan çalıştırır: kareyi okur, insanları bulur, kutuları bir tabloya yazar. Modelin TensorRT sürümünü `scripts/shrink.py` üretir.

1. **Kareyi okur.** Windows'un kendi resim okuyucusu (WIC) açar, ek kitaplık gerekmez (`reader.cpp`).
2. **Modele hazırlar.** 384×288'den 640×480'e büyütür. Yuvarlama OpenCV'ninkiyle aynı, çünkü modelin eğitiminde de o kullanıldı (`prepare.cpp`).
3. **Modeli çalıştırır.** TensorRT, ekran kartında (`engine.cpp`).
4. **Kutuları seçer.** Güveni düşük olanları ve üst üste binenleri eler; adı NMS (`boxes.cpp`).

## Derle

Gerekenler: Windows, C++ araçlarıyla Visual Studio 2022, CMake 3.24, NVIDIA ekran kartı, [TensorRT 11.5](https://developer.nvidia.com/tensorrt) zip dosyası ve [CUDA Toolkit 12](https://developer.nvidia.com/cuda-toolkit-archive). NVIDIA'nın dosyaları depoda yok; kendi lisanslarını kabul edip indirmen gerekir.

```powershell
$env:TENSORRT_DIR = "...\TensorRT-11.5.0.63"
$env:CUDA_DIR = "...\CUDA\v12.9"
cmake -S cpp -B cpp/build -A x64
cmake --build cpp/build --config Release
```

Denemeler ekran kartı ve TensorRT istemez:

```powershell
cpp\build\Release\test_steps.exe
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
