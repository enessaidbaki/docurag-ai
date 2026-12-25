import csv
import os
from pathlib import Path

import chromadb
from docx import Document
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader

load_dotenv()

DOKUMAN_KLASORU = Path("dokumanlar")
CHROMA_KLASORU = "chroma_db"
KOLEKSIYON_ADI = "kurumsal_dokumanlar"
EMBEDDING_MODELI = "gemini-embedding-001"
DESTEKLENEN_UZANTILAR = {".txt", ".md", ".pdf", ".docx", ".xlsx", ".csv", ".pptx"}


def belgeyi_oku(dosya: Path) -> list[tuple[int, str]]:
    """Dosyayı formatına göre (sayfa_veya_slayt_no, metin) listesi olarak okur."""
    uzanti = dosya.suffix.lower()

    if uzanti in {".txt", ".md"}:
        metin = dosya.read_text(encoding="utf-8", errors="replace").strip()
        return [(1, metin)] if metin else []

    if uzanti == ".pdf":
        okuyucu = PdfReader(dosya)
        sayfalar = []
        for sayfa_no, sayfa in enumerate(okuyucu.pages, 1):
            metin = (sayfa.extract_text() or "").strip()
            if metin:
                sayfalar.append((sayfa_no, metin))
        return sayfalar

    if uzanti == ".docx":
        doc = Document(dosya)
        satirlar = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for tablo in doc.tables:
            for satir in tablo.rows:
                hucreler = [h.text.strip().replace("\n", " ") for h in satir.cells]
                if any(hucreler):
                    satirlar.append(" | ".join(hucreler))
        metin = "\n".join(satirlar).strip()
        return [(1, metin)] if metin else []

    if uzanti == ".xlsx":
        wb = load_workbook(dosya, data_only=True, read_only=True)
        sayfalar = []
        for idx, ws in enumerate(wb.worksheets, 1):
            satirlar = [f"[SEKME: {ws.title}]"]
            for row in ws.iter_rows(values_only=True):
                hucreler = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if hucreler:
                    satirlar.append(" | ".join(hucreler))
            if len(satirlar) > 1:
                sayfalar.append((idx, "\n".join(satirlar)))
        wb.close()
        return sayfalar

    if uzanti == ".csv":
        with dosya.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            okuyucu = csv.reader(f)
            satirlar = [" | ".join(h.strip() for h in r if h.strip()) for r in okuyucu]
        metin = "\n".join(s for s in satirlar if s).strip()
        return [(1, metin)] if metin else []

    if uzanti == ".pptx":
        prs = Presentation(dosya)
        sayfalar = []
        for slayt_no, slayt in enumerate(prs.slides, 1):
            parcalar = []
            for sekil in slayt.shapes:
                if sekil.has_text_frame:
                    t = sekil.text_frame.text.strip()
                    if t:
                        parcalar.append(t)
                if sekil.has_table:
                    for satir in sekil.table.rows:
                        hucreler = [h.text.strip().replace("\n", " ") for h in satir.cells]
                        if any(hucreler):
                            parcalar.append(" | ".join(hucreler))
            if parcalar:
                sayfalar.append((slayt_no, "\n".join(parcalar)))
        return sayfalar

    return []


def parcala(metin: str, parca_boyutu: int = 800, ortusme: int = 150) -> list[str]:
    """Metni kelime ortasından bölmeden, örtüşmeli parçalara ayırır."""
    metin = metin.strip()
    if not metin:
        return []

    parcalar: list[str] = []
    baslangic = 0
    uzunluk = len(metin)

    while baslangic < uzunluk:
        bitis = min(baslangic + parca_boyutu, uzunluk)
        if bitis < uzunluk:
            kesim = metin.rfind("\n", baslangic + parca_boyutu // 2, bitis)
            if kesim == -1:
                kesim = metin.rfind(" ", baslangic + parca_boyutu // 2, bitis)
            if kesim != -1:
                bitis = kesim

        parca = metin[baslangic:bitis].strip()
        if parca:
            parcalar.append(parca)

        if bitis >= uzunluk:
            break
        baslangic = max(bitis - ortusme, baslangic + 1)

    return parcalar


def vektor_uret(client: genai.Client, metinler: list[str], gorev: str) -> list[list[float]]:
    """Metin listesini 20'şerli paketler halinde Gemini Embedding ile vektöre çevirir."""
    tum_vektorler: list[list[float]] = []
    for i in range(0, len(metinler), 20):
        paket = metinler[i : i + 20]
        yanit = client.models.embed_content(
            model=EMBEDDING_MODELI,
            contents=paket,
            config=types.EmbedContentConfig(task_type=gorev),
        )
        for emb in yanit.embeddings:
            tum_vektorler.append(list(emb.values))
    return tum_vektorler


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(".env dosyasında GEMINI_API_KEY bulunamadı!")

    dosyalar = sorted(
        p for p in DOKUMAN_KLASORU.iterdir()
        if p.is_file() and p.suffix.lower() in DESTEKLENEN_UZANTILAR
    )
    if not dosyalar:
        raise FileNotFoundError("'dokumanlar' klasöründe desteklenen doküman bulunamadı.")

    idler: list[str] = []
    metinler: list[str] = []
    ust_veriler: list[dict] = []

    print(f"=== {len(dosyalar)} Doküman Okunuyor ve Parçalanıyor ===")
    for dosya in dosyalar:
        sayfalar = belgeyi_oku(dosya)
        dosya_parca_sayisi = 0
        for sayfa_no, sayfa_metni in sayfalar:
            for parca_no, parca in enumerate(parcala(sayfa_metni), 1):
                parca_id = f"{dosya.stem}_s{sayfa_no}_p{parca_no}"
                idler.append(parca_id)
                metinler.append(parca)
                ust_veriler.append({
                    "dosya": dosya.name,
                    "sayfa": sayfa_no,
                    "parca": parca_no,
                })
                dosya_parca_sayisi += 1
        print(f"  + {dosya.name} -> {dosya_parca_sayisi} parça")

    print(f"\nToplam {len(metinler)} parça vektörleştiriliyor ({EMBEDDING_MODELI})...")
    client = genai.Client(api_key=api_key)
    vektorler = vektor_uret(client, metinler, gorev="RETRIEVAL_DOCUMENT")

    chroma = chromadb.PersistentClient(path=CHROMA_KLASORU)
    try:
        chroma.delete_collection(KOLEKSIYON_ADI)
    except Exception:
        pass

    koleksiyon = chroma.create_collection(
        name=KOLEKSIYON_ADI,
        metadata={"hnsw:space": "cosine"},
    )
    koleksiyon.add(
        ids=idler,
        documents=metinler,
        embeddings=vektorler,
        metadatas=ust_veriler,
    )
    print(f"TAMAMLANDI: {len(metinler)} parça '{CHROMA_KLASORU}' veritabanına kaydedildi.\n")


if __name__ == "__main__":
    main()