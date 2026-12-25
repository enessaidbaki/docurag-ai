import os
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from pydantic import BaseModel

from indeksle import (
    CHROMA_KLASORU,
    DESTEKLENEN_UZANTILAR,
    DOKUMAN_KLASORU,
    KOLEKSIYON_ADI,
    belgeyi_oku,
    parcala,
    vektor_uret,
)
from sor import LLM_MODELI, soru_sor

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError(".env dosyasında GEMINI_API_KEY bulunamadı!")

client = genai.Client(api_key=api_key)
chroma = chromadb.PersistentClient(path=CHROMA_KLASORU)

app = FastAPI(title="DocuRAG AI API")
app.mount("/static", StaticFiles(directory="static"), name="static")


class SoruIstegi(BaseModel):
    soru: str
    top_k: int = 4
    secili_dosyalar: list[str] | None = None


def koleksiyonu_getir():
    return chroma.get_or_create_collection(
        name=KOLEKSIYON_ADI,
        metadata={"hnsw:space": "cosine"},
    )


def mevcut_dokumanlari_listele() -> list[dict]:
    if not DOKUMAN_KLASORU.exists():
        return []
    dosyalar = sorted(
        p for p in DOKUMAN_KLASORU.iterdir()
        if p.is_file() and p.suffix.lower() in DESTEKLENEN_UZANTILAR
    )
    return [
        {"ad": p.name, "uzanti": p.suffix.upper().replace(".", "")}
        for p in dosyalar
    ]


def veritabanini_yeniden_indeksle() -> int:
    """dokumanlar klasöründeki tüm belgeleri ChromaDB'ye temiz şekilde yeniden indeksler."""
    DOKUMAN_KLASORU.mkdir(exist_ok=True)
    mevcutlar = sorted(
        p for p in DOKUMAN_KLASORU.iterdir()
        if p.is_file() and p.suffix.lower() in DESTEKLENEN_UZANTILAR
    )

    idler, metinler, ust_veriler = [], [], []
    for dosya in mevcutlar:
        for sayfa_no, sayfa_metni in belgeyi_oku(dosya):
            for parca_no, parca in enumerate(parcala(sayfa_metni), 1):
                idler.append(f"{dosya.stem}_s{sayfa_no}_p{parca_no}")
                metinler.append(parca)
                ust_veriler.append({
                    "dosya": dosya.name,
                    "sayfa": sayfa_no,
                    "parca": parca_no,
                })

    try:
        chroma.delete_collection(KOLEKSIYON_ADI)
    except Exception:
        pass

    koleksiyon = chroma.create_collection(
        name=KOLEKSIYON_ADI,
        metadata={"hnsw:space": "cosine"},
    )

    if metinler:
        vektorler = vektor_uret(client, metinler, gorev="RETRIEVAL_DOCUMENT")
        koleksiyon.add(
            ids=idler,
            documents=metinler,
            embeddings=vektorler,
            metadatas=ust_veriler,
        )

    return len(metinler)


@app.get("/")
def ana_sayfa():
    return FileResponse("static/index.html")


@app.get("/api/durum")
def durum():
    koleksiyon = koleksiyonu_getir()
    dokumanlar = mevcut_dokumanlari_listele()
    return {
        "dokumanlar": dokumanlar,
        "dokuman_sayisi": len(dokumanlar),
        "parca_sayisi": koleksiyon.count(),
        "model": LLM_MODELI,
    }


@app.post("/api/indeksle")
async def indeksle(dosyalar: list[UploadFile] = File(default=[])):
    DOKUMAN_KLASORU.mkdir(exist_ok=True)

    for yuklenen in dosyalar:
        if not yuklenen.filename:
            continue
        dosya_adi = Path(yuklenen.filename).name
        if Path(dosya_adi).suffix.lower() not in DESTEKLENEN_UZANTILAR:
            continue
        icerik = await yuklenen.read()
        (DOKUMAN_KLASORU / dosya_adi).write_bytes(icerik)

    parca_sayisi = veritabanini_yeniden_indeksle()
    dokumanlar = mevcut_dokumanlari_listele()
    return {
        "mesaj": f"{len(dokumanlar)} doküman ({parca_sayisi} parça) indekslendi.",
        "dokumanlar": dokumanlar,
        "dokuman_sayisi": len(dokumanlar),
        "parca_sayisi": parca_sayisi,
    }


@app.delete("/api/dokuman/{dosya_adi}")
def dokuman_sil(dosya_adi: str):
    guvenli_ad = Path(dosya_adi).name
    hedef = DOKUMAN_KLASORU / guvenli_ad
    if not hedef.exists() or not hedef.is_file():
        raise HTTPException(status_code=404, detail="Doküman bulunamadı.")

    hedef.unlink()
    parca_sayisi = veritabanini_yeniden_indeksle()
    dokumanlar = mevcut_dokumanlari_listele()
    return {
        "mesaj": f"'{guvenli_ad}' silindi ve veritabanı güncellendi.",
        "dokumanlar": dokumanlar,
        "dokuman_sayisi": len(dokumanlar),
        "parca_sayisi": parca_sayisi,
    }


@app.post("/api/sor")
def sor(istek: SoruIstegi):
    soru_metni = istek.soru.strip()
    if not soru_metni:
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    koleksiyon = koleksiyonu_getir()
    if koleksiyon.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Veritabanı boş. Önce sol menüden 'İndeksle / Güncelle' butonuna basın.",
        )

    if istek.secili_dosyalar is not None and len(istek.secili_dosyalar) == 0:
        raise HTTPException(
            status_code=400,
            detail="En az bir referans doküman seçmelisiniz.",
        )

    basla = time.perf_counter()
    yanit, bulunanlar = soru_sor(
        client,
        koleksiyon,
        soru_metni,
        top_k=istek.top_k,
        secili_dosyalar=istek.secili_dosyalar,
    )
    sure = round(time.perf_counter() - basla, 2)

    return {
        "belgelerde_var_mi": yanit.belgelerde_var_mi,
        "cevap": yanit.cevap,
        "kaynaklar": [k.model_dump() for k in yanit.kaynaklar],
        "bulunanlar": [
            {"dosya": d, "sayfa": s, "skor": round(float(sk), 1)}
            for d, s, sk in bulunanlar
        ],
        "sure": sure,
    }