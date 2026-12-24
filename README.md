# KörSaat

Termal bir güvenlik kamerasında insan tespiti saate, havaya ve uzaklığa göre ne kadar değişiyor? 181 günlük kayıtta ölçtüm.

**Türkçe** | [English](README.en.md)

> [!NOTE]
> **Proje ilk fazda durdu.** Amacım, kameranın insan kaçırdığı saatleri ve noktaları gösteren bir harita yapmaktı. Haritaya başlamadan önce böyle saatlerin gerçekten var olduğunu göstermem gerekiyordu. Ölçtüm, önceden yazdığım şartlar sağlanmadı, haritaya başlamadım. Bu depoda o ölçümün kodu, kayıtları ve sonucu var.

## Fikir

Güvenlik kameraları [yürüyüş testiyle](https://www.farsight.co.uk/blog/the-walk-test-why-cctv-testing-matters/) denenir: biri sahada yürür, alarm gelir mi diye bakılır. Bu test yalnız o saatin ve o havanın sonucudur.

Termal kamera ışığı değil ısıyı görür. Güneş zemini ısıtınca insan çevresinden daha zor ayrılabilir. Bu doğruysa kameranın kör saatleri olmalı: gece bulduğu insanı öğleden sonra kaçırmalı. KörSaat bu saatleri, sahaya kimseyi göndermeden haritalayacaktı.

İlk soru bu yüzden şuydu: **model, gerçekten orada olan insanların yüzde kaçını buluyor ve bu oran neye göre değişiyor?**

![Temsili çizim: yakındaki ve ortadaki insanlar kutu içinde bulunmuş, uzaktaki dört insandan ikisi kaçmış, ısınmış bir motor yanlış alarm vermiş](docs/olcum.svg)

Bulunanların oranına **yakalama oranı** (recall) diyorum.

## Nasıl çalışıyor?

```mermaid
flowchart TD
    accTitle: KörSaat'in akışı
    accDescr: Etiketlerden kare seçilir ve indirilir. Günler ikiye ayrılır, iki model eğitilir, her model öteki grubun günlerini ölçer. Sonuç iki kapıdan geçemez ve proje durur.
    subgraph veri["1. Veri"]
        direction LR
        labels["<b>Etiketler</b><br>181 gün, 373.149 kare"]
        chosen["<b>Kare seçimi</b><br>her saatten 1.290,<br>toplam 30.960 kare"]
        frames["<b>Kısmi indirme</b><br>48 GB'lık zip'ten<br>yalnız seçilen kareler"]
        labels --> chosen --> frames
    end
    subgraph model["2. Eğitim ve ölçüm"]
        direction LR
        daysA["<b>A günleri</b><br>91 gün"] -- eğitir --> modelA["<b>A modeli</b><br>YOLO26n"]
        daysB["<b>B günleri</b><br>90 gün"] -- eğitir --> modelB["<b>B modeli</b><br>YOLO26n"]
        modelA -- "B günlerini ölçer" --> match["<b>Etiketle karşılaştırma</b><br>bulundu, kaçtı, yanlış alarm"]
        modelB -- "A günlerini ölçer" --> match
    end
    subgraph karar["3. Karar"]
        direction LR
        hours{{"<b>Kapı 1: saat</b><br>fark en az 10 puan mı?"}}
        weather{{"<b>Kapı 2: sıcaklık</b><br>fark en az 10 puan ve<br>yıldan bağımsız mı?"}}
        hours -- gösterilemedi --> weather
        hours -. geçilseydi .-> map["<b>Kör nokta haritası</b><br>hiç başlanmadı"]
        weather -. geçilseydi .-> map
    end
    veri --> model -- "yakalama oranı ve<br>güven aralığı" --> karar -- "iki kapı da geçilmedi" --> stop(["<b>Proje durdu</b>"])
    classDef stopped stroke:#ec4647,stroke-width:3px
    classDef planned stroke-dasharray:5 5
    classDef band fill:none,stroke:#8c959f
    class stop stopped
    class map planned
    class veri,model,karar band
```

1. **Kare seçimi.** Veri, Danimarka'da bir limanı sekiz ay izleyen sabit bir termal kameradan geliyor ([LTDv2](https://huggingface.co/datasets/vapaau/LTDv2)). Gece 01-05 arasında kayıt az. Model bu saatleri eğitimde az görseydi, ondan gelen kusuru kameranın kusuru sanabilirdim; bu yüzden her saatten eşit sayıda kare aldım.
2. **Kısmi indirme.** Kareler 48 GB'lık tek bir zip'in içinde. Betik önce zip'in sonundaki dizini okuyor, sonra yalnız seçilen kareleri istiyor. Etiketlerle birlikte yaklaşık 2,6 GB iniyor.
3. **İki katlı çapraz doğrulama.** Aynı günün kareleri birbirine çok benzer; bir günü eğitimde gören model o günü ezberden bilir. Günleri A ve B diye ikiye ayırdım, iki modeli aynı ayarlarla eğittim. Her günü, o günü hiç görmemiş model ölçtü.
4. **Etiketle karşılaştırma.** Modelin kutusu etiketteki kutuyla yeterince örtüşüyorsa (IoU en az 0,5) insan bulunmuş sayılıyor. Modelin güven eşiği her yerde 0,25.
5. **Eşit şartlar.** Uzaktaki insan görüntüde küçüktür, zor bulunur. Uzaktan geçenin çok olduğu saat haksız yere kötü görünmesin diye yakın, orta ve uzaktakilerin payını her saatte aynı tuttum.
6. **Güven aralığı.** Aynı günün kareleri ayrı deneme sayılmaz. Bu yüzden aralıkları kareleri değil, günleri yeniden çekerek hesapladım (bootstrap).
7. **Kapı.** Devam etmek için gereken sayıları ölçümden önce [kapi.toml](kapi.toml) dosyasına yazdım. Sağlanmazsa proje durur.

Kuralların tamamı, gerekçeleriyle birlikte [docs/tasarim.md](docs/tasarim.md#ölçüm-kuralları) dosyasında.

## Ne çıktı?

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/ozet-koyu.png">
  <img src="docs/ozet.png" alt="Bulunan insanların yüzdesi. Uzaklığa göre 94,3'ten 54,5'e, hava sıcaklığına göre 85,3'ten 70,4'e iniyor; saatler birbirine daha yakın">
</picture>
</p>

Köşeli parantezler %95 güven aralığı, yani gerçek değerin bulunabileceği yer.

- **En belirgin etken uzaklık.** Model yakındaki insanların %94,3'ünü [93,1, 95,3], uzaktakilerin %54,5'ini [52,1, 56,9] buluyor.
- **Sıcak günlerde daha az buluyor.** Hava 1 derecenin altındayken oran %85,3 [83,6, 87,1], 15 derece ve üstündeyken %70,4 [68,4, 72,5]. Bu farkın ne kadarının sıcaklıktan geldiğini ayıramıyorum; nedeni bir sonraki bölümde.
- **Saatler birbirine daha yakın.** Farkı en kesin olan iki saat 22 ile 09: %83,3 [81,1, 85,5] ve %74,5 [70,9, 77,9].

Daha ayrıntılı grafikler: [saat saat](docs/saatler.png), [sıcaklığa göre](docs/sicaklik.png). Sayıların kaydı: [saat ölçümü](runs/20261223-224701-saatler/run.json), [sıcaklık ölçümü](runs/20261223-233549-sicaklik/run.json).

## Neden durdu?

Devam etmenin şartlarını sonucu görmeden önce yazmıştım. İlk kapı geçilmeyince projeyi kapatmadan önce son bir soru daha sordum: belki belirleyici olan saat değil, havanın sıcaklığıdır. Onun şartlarını da ölçmeden önce yazdım.

| Kapı | Şart | Çıkan | Sonuç |
|---|---|---|---|
| 1. Saat | İki saat arasındaki farkın alt ucu en az 10 puan | 8,8 puan [1,7, 15,9] | Sağlanmadı |
| 2. Sıcaklık | En soğuk ile en sıcak hava arasındaki farkın alt ucu en az 10 puan | 14,9 puan [11,2, 18,6] | Sağlandı |
| 2. Sıcaklık | Aynı sıcaklıkta 2020 ile 2021 arasındaki fark en çok 7,5 puan | 7,85 puan [-1,4, 17,1] | Sağlanmadı |

Kapı 2'nin geçilmesi için iki şartın birlikte sağlanması gerekiyordu. Oradaki aralıklar %97,5, çünkü aynı veriye ikinci kez bakıyordum.

**Saat.** Aralığın alt ucu 1,7 puan, yani gerçek fark çok küçük de olabilir. Bu "saatler arasında fark yok" demek değil, "yeterince büyük olduğunu gösteremedim" demek.

**Sıcaklık.** Fark büyük, ama en soğuk 67 günün hepsi 2021'den, en sıcak 64 günün 61'i 2020'den. Sıcaklık değişirken yıl da değişiyor, hangisinin farkı doğurduğu belli değil. Böyle bir etkene karıştırıcı değişken (confounder) deniyor. Bunu denetlemek için iki yılı aynı sıcaklıkta karşılaştırdım; fark orada da çıktı.

**Yıllar arasındaki fark sınırı yalnız 0,35 puan aştı, neden geçmiş saymadım?** Eşiği sonucu görünce değiştirirsem hiçbir eşiğin anlamı kalmaz.

**Bu ölçüm büyük bir farkı görebilir miydi?** Evet. Kapıları, cevabı belli uydurma verilerle denedim. Saatler arasında gerçekten 20 puan fark olsaydı ilk kapı bunu %88,5 [83, 93] olasılıkla görürdü. 15 puanlık farkı ise %16 [11, 22] olasılıkla görürdü, yani orta büyüklükte bir farkı kaçırmış olabilirim. Tablonun tamamı [tasarim.md](docs/tasarim.md#kapı-ne-kadar-küçük-bir-farkı-görür) dosyasında.

**Devam etmek için ne gerekir?** Aynı kameradan, soğuk ve sıcak günleri birden fazla yılda tekrar eden bir kayıt. LTDv2 sekiz aylık; hiçbir mevsim iki kez geçmiyor.

## Neler kullandım?

| Araç | Ne için |
|---|---|
| Python 3.12, [uv](https://docs.astral.sh/uv/) | Kod ve çalışma ortamı |
| PyTorch 2.11, [Ultralytics](https://github.com/ultralytics/ultralytics) | Hazır YOLO26n'yi tek sınıfla (insan) eğitmek. İki eğitim, 8 GB'lık bir RTX 4060 Laptop'ta toplam 2 saat 42 dakika sürdü |
| NumPy, SciPy | Kutuları eşleştirmek, yakalama oranı ve güven aralıkları |
| requests | Zip'in içinden yalnız gereken kareleri indirmek |
| Matplotlib | Grafikler |
| pytest, Ruff, GitHub Actions | Testler ve kod denetimi, her gönderimde |
| `kapi.toml`, `run.json` | Şartlar ölçümden önce yazılıyor; her ölçümün sonucu, hangi commit ile alındığıyla birlikte saklanıyor |

**Yöntemler:** iki katlı çapraz doğrulama, gün bazında bootstrap, birçok saati birlikte karşılaştırırken eşzamanlı güven aralığı, uydurma verilerle güç analizi (kapının ne kadar küçük bir farkı görebildiği), karıştırıcı değişken denetimi.

## Elde ne kaldı?

- **Bir bulgu.** Bir kameranın başarısını tek sayıyla anlatmak yanıltıcı. Aynı model yakındaki insanların neredeyse hepsini, uzaktakilerin yarısından biraz fazlasını buluyor. Uzaklık ayrı yazılmalı.
- **Yeniden kullanılan parçalar.** Ölçüm kaydı (`runs.py`) ve güven aralıkları (`stats.py`) sonraki projelerime de taşındı.
- **Bir düzen.** Şart ölçümden önce yazılınca karar tartışmaya açık kalmıyor; harita için tek satır kod yazmadan durabildim.

## Sınırlar

- Tek kamera, tek liman, tek küçük model. Başka bir sahneye veya daha büyük bir modele genellenemez.
- Kamera uzun dalga kızılötesi (LWIR). Sonuç, orta dalga (MWIR) veya normal kameralar için bir şey söylemez.
- Etiketler tam değil; çok uzaktaki bazı insanlar etiketlenmemiş. Etiketleyenin göremediği insan ölçüme hiç girmiyor.
- Kalabalıkta üst üste binenler (%56,9 [55,0, 58,8]) ve 8 pikselden kısa görünenler (%15,1 [12,9, 17,5]) yukarıdaki oranlara girmiyor, ayrı ölçüldü.
- Nedenini ölçmedim. "Sıcak günlerde daha az buluyor" diyebiliyorum, "sıcaklık yüzünden" diyemiyorum.

## Kendin dene

[uv](https://docs.astral.sh/uv/) gerekir; Python 3.12'yi kendisi kurar. Testler ve grafikler için veri ya da ekran kartı gerekmez:

```bash
git clone https://github.com/EnesSoydan/korsaat
cd korsaat
uv sync
uv run pytest
uv run scripts/draw_summary.py   # yukarıdaki grafiği kayıtlardan çizer
```

Ölçümü baştan yapmak saatler sürer ve NVIDIA ekran kartı ister:

```bash
uv sync --extra train                   # PyTorch (CUDA 12.8) ve Ultralytics, birkaç GB
uv run scripts/download.py              # etiketler, seçilen kareler, hazır YOLO
uv run scripts/train.py A               # A günleriyle eğit
uv run scripts/train.py B               # B günleriyle eğit
uv run scripts/measure.py               # birinci soru: saat
uv run scripts/measure_temperature.py   # ikinci soru: sıcaklık
```

## Klasörler

| Yol | İçinde ne var |
|---|---|
| `src/korsaat/` | `ltd.py` veri seti ve kısmi indirme, `recall.py` saat başına yakalama, `temperature.py` sıcaklığa göre yakalama, `stats.py` güven aralıkları, `runs.py` ölçüm kaydı |
| `scripts/` | İndirme, eğitim, ölçüm ve grafik betikleri. `gate_power.py` ve `temperature_power.py`, kapıların ne kadar küçük bir farkı görebildiğini hesaplar |
| `tests/` | Testler |
| `kapi.toml` | Devam etmenin şartları |
| `runs/` | Her ölçümün kaydı (`run.json`) |
| `docs/` | [gunluk.md](docs/gunluk.md): adım adım ne yaptık, nerede takıldık, nasıl çözdük. [tasarim.md](docs/tasarim.md): ölçüm kuralları ve yapılmayan parçaların tasarımı |
| [PLAN.md](PLAN.md) | Fazlar ve sonuçları |

## Veri ve kaynaklar

- **Veri:** [LTDv2](https://huggingface.co/datasets/vapaau/LTDv2), Parola ve ark., 2025 ([makale](https://doi.org/10.36227/techrxiv.175339329.95323969/v1)). Lisansı CC BY-NC 4.0; ticari kullanıma kapalı. Bu depoda veri setinden kare veya etiket yok, betik kaynağından indiriyor.
- **Model:** YOLO26n, Ultralytics, AGPL-3.0. Eğitilmiş ağırlıklar depoda yok.
- **Kod:** AGPL-3.0, metni [LICENSE](LICENSE) dosyasında. Eğitim ve ölçüm betikleri aynı lisanslı Ultralytics'i kullanıyor.
