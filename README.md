# Funny Face — Yüz Dönüştürme Yarışması

CS4007 Dijital Görüntü İşleme, Güz 2026 — Challenge 3.

Portre fotoğraflarının yüz bölgelerine klasik görüntü işleme yöntemleriyle (geometrik dönüşüm, interpolasyon, maskeler, harmanlama) komik dönüşümler uygulayan bir fotoğraf kabini.

**Efektler:** Zürafa, Sıkışmış Yüz, Kurbağa, Cilveli Yüz

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Geliştirme

- Görüntü işleme çekirdeği: `src/`
- Arayüz: `ui/` (geliştiriliyor) — bkz. [docs/UI_ENTEGRASYON.md](docs/UI_ENTEGRASYON.md)
