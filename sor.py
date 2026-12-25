import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

CHROMA_KLASORU = "chroma_db"
KOLEKSIYON_ADI = "kurumsal_dokumanlar"
EMBEDDING_MODELI = "gemini-embedding-001"
LLM_MODELI = "gemini-3.5-flash-lite"


class Kaynak(BaseModel):
    dosya: str = Field(description="Bilginin alındığı dokümanın tam dosya adı")
    sayfa: int = Field(description="Bilginin bulunduğu sayfa numarası")
    ilgili_bolum: str = Field(description="İlgili madde başlığı veya kısa referans")


class RagYaniti(BaseModel):
    belgelerde_var_mi: bool = Field(
        description="Sorunun cevabı verilen bağlamda tamamen veya kısmen bulunuyorsa True, hiç yoksa False"
    )
    cevap: str = Field(
        description="Yalnızca verilen bağlama dayanan net, anlaşılır Türkçe cevap. Bilgi yoksa bunu açıkça belirt."
    )
    kaynaklar: list[Kaynak] = Field(
        default_factory=list,
        description="Cevapta kullanılan kaynakların listesi. Bilgi yoksa boş liste döndür.",
    )


SISTEM_TALIMATI = """
Sen bir kurumsal doküman ve şartname asistanısın.
Kurallar:
1. YALNIZCA sana verilen 'BAĞLAM PARÇALARI' içindeki bilgileri kullan. Kendi genel bilginle ekleme veya tahmin yapma.
2. Sorunun cevabı bağlamda hiç yoksa belgelerde_var_mi=False yap ve "Yüklü dokümanlarda bu bilgiye rastlanmadı." şeklinde yanıt ver.
3. Soru birden fazla konuyu kapsıyorsa (ör. hem gecikme cezası hem kalite kuralı), bağlamda bulunan her kısmı ayrı ayrı ve net yanıtla; bulunmayan kısım varsa onu ayrıca belirt.
4. Kullandığın her kaynak için dosya adını ve sayfa numarasını bağlam etiketlerindekiyle birebir aynı yaz.
5. Her kaynağın 'ilgili_bolum' alanını YALNIZCA o dosyaya ait bağlam parçasının içinden al. Başka bir dosyanın madde başlığını kesinlikle başka bir dosyaya yazma; parçada madde başlığı açıkça görünmüyorsa yalnızca kısa konu adı yaz (ör. "Kaplama kalınlığı kuralı").
"""


def soru_sor(
    client: genai.Client,
    koleksiyon,
    soru: str,
    top_k: int = 4,
    secili_dosyalar: list[str] | None = None,
) -> tuple[RagYaniti, list[tuple[str, int, float]]]:
    where_filtre = None
    mevcut_parca_sayisi = koleksiyon.count()

    if secili_dosyalar is not None:
        if not secili_dosyalar:
            return (
                RagYaniti(
                    belgelerde_var_mi=False,
                    cevap="Arama yapmak için sol menüden en az bir referans doküman seçmelisiniz.",
                    kaynaklar=[],
                ),
                [],
            )
        where_filtre = {"dosya": {"$in": secili_dosyalar}}
        mevcut_parca_sayisi = len(koleksiyon.get(where=where_filtre)["ids"])

    if mevcut_parca_sayisi == 0:
        return (
            RagYaniti(
                belgelerde_var_mi=False,
                cevap="Seçili dokümanlarda indekslenmiş içerik bulunamadı.",
                kaynaklar=[],
            ),
            [],
        )

    k_degeri = max(1, min(top_k, mevcut_parca_sayisi))

    # 1. Soruyu vektöre çevir
    emb_yanit = client.models.embed_content(
        model=EMBEDDING_MODELI,
        contents=[soru],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    soru_vektoru = list(emb_yanit.embeddings[0].values)

    # 2. En yakın parçaları ChromaDB'den çek (varsa seçili belge filtresiyle)
    sorgu_param = {"query_embeddings": [soru_vektoru], "n_results": k_degeri}
    if where_filtre:
        sorgu_param["where"] = where_filtre
    sonuc = koleksiyon.query(**sorgu_param)

    baglam_bloklari = []
    bulunan_ozet = []
    for i in range(len(sonuc["documents"][0])):
        metin = sonuc["documents"][0][i]
        meta = sonuc["metadatas"][0][i]
        benzerlik = (1 - sonuc["distances"][0][i]) * 100

        baglam_bloklari.append(
            f"[KAYNAK {i + 1}: {meta['dosya']} | Sayfa {meta['sayfa']}]\n{metin}"
        )
        bulunan_ozet.append((meta["dosya"], meta["sayfa"], benzerlik))

    baglam_metni = "\n\n---\n\n".join(baglam_bloklari)
    kullanici_istemi = f"BAĞLAM PARÇALARI:\n\n{baglam_metni}\n\nSORU: {soru}"

    # 3. Gemini ile yapılandırılmış (Pydantic) cevap üret
    yanit = client.models.generate_content(
        model=LLM_MODELI,
        contents=kullanici_istemi,
        config=types.GenerateContentConfig(
            system_instruction=SISTEM_TALIMATI,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=RagYaniti,
        ),
    )

    parsed = RagYaniti.model_validate_json(yanit.text)
    return parsed, bulunan_ozet


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(".env dosyasında GEMINI_API_KEY bulunamadı!")

    client = genai.Client(api_key=api_key)
    chroma = chromadb.PersistentClient(path=CHROMA_KLASORU)
    koleksiyon = chroma.get_collection(name=KOLEKSIYON_ADI)

    print("=== Kurumsal Doküman & Şartname RAG Asistanı ===")
    print("Çıkmak için 'q' yazıp Enter'a basın.\n")

    while True:
        soru = input("Soru > ").strip()
        if not soru:
            continue
        if soru.lower() in {"q", "exit", "cikis", "çıkış"}:
            print("Görüşmek üzere.")
            break

        yanit, bulunanlar = soru_sor(client, koleksiyon, soru)

        print("\n--- YANIT ---")
        print(yanit.cevap)

        if yanit.kaynaklar:
            print("\n--- KAYNAKLAR ---")
            for k in yanit.kaynaklar:
                print(f"  * {k.dosya} (Sayfa {k.sayfa}) -> {k.ilgili_bolum}")
        else:
            print("\n--- KAYNAKLAR ---")
            print("  * Eşleşen belge kaynağı yok.")

        print("\n[Arka Planda Çekilen En Yakın 4 Parça]")
        for dosya, sayfa, skor in bulunanlar:
            print(f"  - {dosya} (s.{sayfa}) | Benzerlik: %{skor:.1f}")
        print("\n" + "=" * 55 + "\n")


if __name__ == "__main__":
    main()