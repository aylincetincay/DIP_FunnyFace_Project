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
- `src/` altındaki çekirdek kodda değişiklik gerekiyorsa önce ekiple konuşun.
- Pull request öncesi `pytest` çalıştırın.
- Kod içinde yorum ve docstring kullanılmıyor (ekip kararı); açıklamalar bu tür belgelere yazılıyor.
