# Arayüz Entegrasyon Rehberi

Bu belge, görüntü işleme çekirdeğinin (`src/`) üzerine arayüz kuracak kişi içindir. Çekirdek hiçbir arayüz kütüphanesine bağlı değildir; Streamlit, Gradio veya başka bir araçla aynı şekilde kullanılabilir.

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest            # tüm testler geçmeli
```

Arayüz kütüphanesi seçildiğinde `requirements.txt` dosyasına eklenmeli.

## Klasör yapısı

| Yol | İçerik |
|---|---|
| `src/io_utils.py` | `resize_to_working_resolution`: görüntüyü çalışma çözünürlüğüne (en uzun kenar ≤ 800 px) indirir |
| `src/auto_detect.py` | `detect_face_points`: yüz noktalarını otomatik bulur (Haar), bulamadıklarını boş bırakır |
| `src/region_select.py` | `FacePoints` sözlüğü ve `points_from_clicks` |
| `src/effects/registry.py` | **Efekt kataloğu**: her efektin adı, fonksiyonu, gerekli noktaları, sürgü aralıkları |
| `src/effects/__init__.py` | `EffectResult` ve `run_effect_safely` |
| `src/analysis.py` | Teknik analiz görselleri (kayma ısı haritası, vektörler, interpolasyon karşılaştırması) |
| `training_samples/` | Geliştirme görselleri |
| `ui/` | Arayüz kodu buraya |

## Temel akış

```python
import cv2
from io_utils import resize_to_working_resolution
from auto_detect import detect_face_points
from effects import run_effect_safely
from effects.registry import EFFECTS, POINT_LABELS, missing_points

image = resize_to_working_resolution(cv2.imread(path))     # 1) yükle + küçült
points = detect_face_points(image)                         # 2) otomatik noktalar

spec = EFFECTS["sassy"]                                    # 3) efekt seç
for key in missing_points(spec, points):                   # 4) eksikleri kullanıcıya tıklat
    print("Tıklayın:", POINT_LABELS.get(key, key))

params = spec.defaults()                                   # 5) sürgülerden gelen değerler
result, error = run_effect_safely(spec.fn, image, points, **params)
if error:
    ...                                                    # hata mesajını göster, uygulama çökmez
else:
    after = result.output                                  # 6) önce: image, sonra: after
```

`src/` klasörü `PYTHONPATH`'e eklenmeli (testler bunu `pytest.ini` ile yapıyor). Örneğin `ui/app.py` içinde:

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
```

## Uyulması gereken kurallar

1. **Görüntü, ekranda gösterilmeden ÖNCE `resize_to_working_resolution` ile küçültülmeli.** Kullanıcının tıkladığı koordinatlar ile efektlerin kullandığı koordinatlar aynı piksel uzayında olmalı. Ekranda ayrıca ölçekleme yapılıyorsa (ör. görüntü 400 px genişlikte gösteriliyorsa), tıklama koordinatı çalışma çözünürlüğüne geri çevrilmeli.
2. **Koordinatlar `(x, y)`**: orijin sol üst köşe, y aşağı doğru artar.
3. **Renk sırası BGR.** OpenCV görüntüleri BGR'dir; ekranda göstermeden önce `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` gerekir.
4. **Efektleri her zaman `run_effect_safely` ile çağırın.** Eksik nokta veya geçersiz değer olduğunda istisna yerine `(None, mesaj)` döner.
5. **Sürgü aralıkları `registry.py`'den alınmalı**, elle yazılmamalı. Aralıklar test ediliyor (`tests/test_registry.py`): uç değerlerde bile görüntü katlanmıyor.
6. **Yan profil:** Kurbağa ve Cilveli Yüz tek gözle de çalışır (`any_of_points`). Cilveli Yüz profilde kaş kaldırmayı uygulamaz.

## Manuel nokta seçimi

### Hangi efekt hangi noktaları ister

| Nokta | Zürafa | Sıkışmış Yüz | Kurbağa | Cilveli Yüz |
|---|---|---|---|---|
| `neck_top` | gerekli | | | |
| `neck_bottom` | gerekli | | | |
| `face_top` | | gerekli | | |
| `chin` | | gerekli | gerekli | gerekli |
| `face_left`, `face_right` | isteğe bağlı | gerekli | gerekli | gerekli |
| `left_eye`, `right_eye` | | | en az biri | en az biri |
| `mouth` | | | | isteğe bağlı |

- **İsteğe bağlı** noktalar sonucu iyileştirir. Zürafa'da `face_left`/`face_right` varsa kafa bloğu bunlara göre genişler. Cilveli Yüz'de `mouth` yoksa ağız, göz ortası ile çene arasındaki eksenin %75'inde varsayılır. Bu isteğe bağlı noktalar `registry.py`'de **yer almıyor**; arayüz bunları ayrıca sunmalı.
- **"En az biri":** İki göz varsa efekt önden çekim modunda, tek göz varsa yan profil modunda çalışır.

### Her nokta tam olarak nereye tıklanır

| Nokta | Tıklanacak yer |
|---|---|
| `left_eye` | **Görüntüde soldaki** gözün göz bebeği (kişinin sağ gözü) |
| `right_eye` | **Görüntüde sağdaki** gözün göz bebeği |
| `chin` | Çenenin en alt ucu (çene kemiği, sakal değil) |
| `face_left` | Görüntüde soldaki yüz kenarı, elmacık kemiği hizasında; **saç ve kulak değil**, yüzün derisinin bittiği yer |
| `face_right` | Aynı şekilde, görüntüde sağdaki yüz kenarı |
| `face_top` | Alnın üstü / saç çizgisi, yüzün orta hattında |
| `neck_top` | Çenenin hemen altında, boynun ortası |
| `neck_bottom` | Boynun bittiği yer (omuz / yaka hizası), boynun ortası |
| `mouth` | İki dudağın birleştiği çizginin ortası |

### Sol / sağ kuralı (önemli)

"Sol" ve "sağ" her zaman **görüntüdeki** tarafı ifade eder, kişinin kendi sağı/solu değil:

- `left_eye` ile `face_left`, görüntüde daha **küçük x** değerine sahip olmalı.
- `right_eye` ile `face_right`, daha **büyük x** değerine sahip olmalı.

Çekirdek bu sırayı şu an **kontrol etmiyor** ve ters girilen noktalar hata vermeden yanlış sonuç üretiyor:

- Gözler ters girilirse Cilveli Yüz kaşı yukarı kaldırmak yerine aşağı indirir ve yanlış gözü kısar.
- `face_left`/`face_right` ters girilirse Sıkışmış Yüz, Kurbağa ve Cilveli Yüz genişlik hesabını yanlış tarafa uygular.

Bu yüzden arayüz, iki nokta da girildiğinde sol noktanın x değeri sağdakinden büyükse ikisini **otomatik olarak yer değiştirmeli** ya da kullanıcıyı uyarmalı.

### Yan profil

- Yalnızca **görünen göz** tıklanır, görünmeyen göz için nokta girilmez. Görünen göz `left_eye` ya da `right_eye` anahtarıyla girilebilir; efektler hangisi varsa onu kullanır.
- `face_left` ve `face_right`, elmacık hizasındaki iki dış kenardır. Bunlardan biri kulağın önü (yüzün arkası), diğeri yüzün ön kenarıdır. Sol/sağ kuralı burada da geçerli: görüntüde soldaki kenar `face_left`.
- Dört efekt de profilde çalışır. Kurbağa ve Cilveli Yüz tek göz görünce ayrı bir profil moduna geçer; Cilveli Yüz bu durumda kaş kaldırmayı uygulamaz. Zürafa ve Sıkışmış Yüz göz noktası istemez.

### Önerilen akış

1. Görüntü yüklenince `detect_face_points` **bir kez** çalıştırılır.
2. Bulunan noktalar görüntünün üzerinde etiketleriyle gösterilir. **Otomatik noktalar yanlış olabilir**, bu yüzden kullanıcı her noktayı sürükleyip düzeltebilmeli ya da yeniden tıklayabilmeli.
3. Seçilen efektin eksik noktaları (`missing_points`) teker teker, `POINT_LABELS` etiketiyle istenir. Sırayla tıklama için `region_select.points_from_clicks(ordered_keys, clicks)` kullanılabilir.
4. Tüm efektler **tek ve ortak** bir `points` sözlüğü kullanır. Efekt değiştirildiğinde sözlük korunur; yalnızca yeni efektin istediği eksik noktalar sorulur.
5. Bir nokta değiştiğinde efekt yeniden çalıştırılır; otomatik tespit tekrar çalıştırılmaz.

### Geçersiz konumlar

Noktalar eksiksiz olsa da konumları geçersizse efekt `run_effect_safely` üzerinden Türkçe bir hata mesajı döndürür. Arayüz bu mesajı kullanıcıya göstermeli. Örnekler:

- `neck_bottom, neck_top'tan daha aşağıda olmalı` (Zürafa)
- `face_top ile chin birbirine çok yakın` (Sıkışmış Yüz)
- `chin göz hizasına çok yakın`
- `left_eye ile right_eye birbirine çok yakın`
- `face_left / face_right yüzün orta hattına çok yakın`
- `mouth noktası çeneye çok yakın` (Cilveli Yüz)

## Efekt kataloğu (`EFFECTS`)

Her `EffectSpec` şunları içerir:

- `key`, `label`: iç ad ve arayüzde gösterilecek Türkçe ad
- `fn`: efekt fonksiyonu
- `required_points`: hepsi gerekli noktalar
- `any_of_points`: en az biri gerekli noktalar (ör. iki gözden biri)
- `params`: her biri `Param(name, label, kind, default, min, max, step, choices)`
  - `kind == "float"`: sürgü (`min`, `max`, `step`)
  - `kind == "choice"`: seçim kutusu (`choices`)

## Teknik analiz için

- `result.techniques`: efektin kullandığı görüntü işleme tekniklerinin Türkçe listesi
- `analysis.displacement_heatmap(result.dx, result.dy)`: hangi piksellerin ne kadar kaydığı
- `analysis.draw_displacement_vectors(image, result.dx, result.dy)`: kayma okları
- `analysis.compare_interpolation_methods(image, result.dx, result.dy)`: nearest / bilinear / bicubic karşılaştırması
- `analysis.summarize_effect(result)`: kısa metin özeti

## Dışa aktarma

```python
ok, png = cv2.imencode(".png", result.output)   # png.tobytes() indirilebilir
```

## Hız

Çalışma çözünürlüğünde (800 px) otomatik tespit yaklaşık 0.1 sn, her efekt 0.05 sn'nin altında sürer; sürgüler canlı önizleme için uygundur. Otomatik tespiti her sürgü değişiminde değil, yalnızca görüntü yüklendiğinde çalıştırın.

## Çalışma düzeni

- Arayüz çalışması `ui` dalında yapılır; bitince `main`'e pull request açılır.
- `main` dalına doğrudan push yapılamaz; değişiklikler yalnızca pull request ile girer.
- Her pull request'te ve `main`/`ui` dallarına her push'ta GitHub Actions tüm testleri (`pytest`) otomatik çalıştırır (`.github/workflows/tests.yml`). **Testler geçmeden pull request `main`'e birleştirilemez.**
- Pull request açmadan önce testleri yerelde de çalıştırın (`pytest`); arayüz için yeni testler eklenirse onlar da otomatik çalışır.
- `src/` altındaki çekirdek kodda değişiklik gerekiyorsa önce ekiple konuşun.
- Kod içinde yorum ve docstring kullanılmıyor (ekip kararı); açıklamalar bu tür belgelere yazılıyor.
