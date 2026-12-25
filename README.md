# DocuRAG AI — Kurumsal Doküman & Şartname RAG Asistanı

Birden fazla kurumsal talimat, sözleşme ve şartname (.pdf, .docx, .xlsx, .pptx, .csv, .md, .txt) üzerinde anlamsal arama yaparak yalnızca belgelere dayanan, dosya adı, sayfa/slayt ve madde kaynaklı yanıtlar üreten RAG (Retrieval-Augmented Generation) web uygulaması.

![DocuRAG AI Arayüzü](arayuz_ornek.png)

## Öne Çıkan Özellikler
- **Çoklu Kurumsal Format Desteği:** PDF, Word (.docx), Excel (.xlsx), PowerPoint (.pptx), CSV, Markdown ve TXT dosyalarını sayfa/sekme/slayt bazlı okuma ve indeksleme.
- **Dinamik Referans Yönetimi:** Sol panelden sürükle-bırak belge yükleme, tek tıkla silme ve checkbox ile yalnızca seçili dokümanlarda anlık arama yapma.
- **Çapraz Doküman Birleştirme:** Kalite, satın alma, İSG ve depo dokümanlarındaki ilgili maddeleri tek yanıtta birleştirir.
- **Halüsinasyon Koruması:** Pydantic yapılandırılmış çıktı şeması ve katı sistem talimatlarıyla belgelerde olmayan konularda uydurma yapmaz.
- **Modern SaaS Arayüzü:** FastAPI arka yüzü ve Tailwind CSS (Google Stitch) ön yüzü; Top-K derinlik ayarı, benzerlik skoru barları ve Markdown (.md) rapor dışa aktarma.

## Mimari Akış
1. **Okuma & Parçalama (indeksle.py):** 7 farklı formattaki belgeler sayfa/slayt numarası korunarak örtüşmeli (800 karakter / 150 overlap) parçalara ayrılır ve gemini-embedding-001 ile ChromaDB veritabanına kaydedilir.
2. **Sorgulama & Kaynaklı Üretim (sor.py):** Seçili doküman filtresiyle en yakın Top-K parça çekilir; gemini-3.5-flash-lite + Pydantic şemasıyla doğrulanmış yanıt üretilir.
3. **API & Arayüz (api.py + static/index.html):** FastAPI uç noktaları (/api/durum, /api/indeksle, /api/dokuman, /api/sor) üzerinden canlı arayüzü besler.

## Kurulum ve Çalıştırma

```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Proje kök dizininde .env dosyası oluşturup Gemini API anahtarınızı ekleyin:

```env
GEMINI_API_KEY=your_api_key_here
```

Örnek dokümanları indeksleyip uygulamayı başlatın:

```bash
.\.venv\Scripts\python.exe indeksle.py
.\.venv\Scripts\uvicorn.exe api:app --reload
```

Tarayıcıda http://127.0.0.1:8000 adresine gidin.
