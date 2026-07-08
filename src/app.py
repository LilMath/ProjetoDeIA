from pathlib import Path
import json
import streamlit as st
import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_NAME = "google/flan-t5-base"
VS_DIR = Path("vectorstore")


def load_store():
    index_path = VS_DIR / "index.faiss"
    chunks_path = VS_DIR / "chunks.json"

    if not index_path.exists() or not chunks_path.exists():
        st.error("Vectorstore não encontrado. Rode: python src/indexar_pdfs.py")
        st.stop()

    index = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

    return index, chunks


def search(query: str, index, chunks, model, top_k=5, source_filter=None):
    q_emb = model.encode(
        [query],
        normalize_embeddings=True
    ).astype("float32")

    # Busca mais candidatos para depois filtrar
    quantidade_busca = min(
        max(top_k * 10, 50),
        index.ntotal
    )

    scores, idxs = index.search(
        q_emb,
        quantidade_busca
    )

    results = []
    textos_vistos = set()

    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0:
            continue

        c = chunks[int(idx)]

        # Filtra pelo PDF selecionado
        if source_filter and c["source"] != source_filter:
            continue

        # Remove resultados duplicados
        texto_normalizado = " ".join(
            c["text"].lower().split()
        )

        if texto_normalizado in textos_vistos:
            continue

        textos_vistos.add(texto_normalizado)

        results.append({
            "score": float(score),
            "source": c["source"],
            "text": c["text"]
        })

        if len(results) >= top_k:
            break

    return results




@st.cache_resource
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)

    llm_model = AutoModelForSeq2SeqLM.from_pretrained(
        LLM_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False,
        device_map=None
    )

    llm_model.to("cpu")
    llm_model.eval()

    return tokenizer, llm_model


def gerar_resposta(pergunta, results):
    melhores_resultados = results[:2]

    contexto = "\n\n".join(
        [r["text"] for r in melhores_resultados]
    )

    contexto = contexto[:2500]

    prompt = f"""
Contexto:
{contexto}

Pergunta:
{pergunta}

Com base somente no contexto, responda à pergunta em português
com uma frase curta e direta.

Resposta:
"""

    tokenizer, llm_model = load_llm()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    outputs = llm_model.generate(
        **inputs,
        max_new_tokens=80,
        num_beams=4,
        no_repeat_ngram_size=3,
        early_stopping=True
    )

    resposta = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return resposta.strip()


st.set_page_config(
    page_title="Assistente RAG Acadêmico",
    layout="wide"
)

st.title("Assistente Inteligente para Consulta de PDFs Acadêmicos com RAG")

st.markdown(
    """
Este sistema utiliza RAG para responder perguntas com base em documentos PDF.

**Etapas do sistema:** leitura dos PDFs, divisão em trechos, criação de embeddings,
busca vetorial com FAISS e geração de resposta com modelo Hugging Face.
"""
)

index, chunks = load_store()
embedding_model = SentenceTransformer(MODEL_NAME)

fontes = sorted(
    list(set(c["source"] for c in chunks))
)

documento_selecionado = st.selectbox(
    "Selecione o documento que deseja consultar:",
    fontes
)

query = st.text_input(
    "Pergunte algo sobre os PDFs:",
    placeholder="Ex.: O que é segurança da informação?"
)

top_k = st.slider(
    "Quantidade de trechos recuperados",
    3,
    10,
    5
)

if st.button("Buscar", type="primary") and query.strip():
    results = search(
        query,
        index,
        chunks,
        embedding_model,
        top_k=top_k,
        source_filter=documento_selecionado
    )

    st.subheader("Trechos mais relevantes encontrados")

    for r in results:
        st.write(f"**Fonte:** {r['source']} | **Score:** {r['score']:.3f}")
        st.write(r["text"])
        st.divider()

    st.subheader("Resposta gerada pela IA")

    with st.spinner("Gerando resposta com o modelo de linguagem..."):
        resposta = gerar_resposta(query, results)

    st.write(resposta)

    st.warning(
        "Limitação: a resposta depende dos trechos recuperados. "
        "Se o PDF não contiver a informação ou se a busca vetorial recuperar "
        "trechos incorretos, a resposta pode ficar incompleta ou imprecisa."
    )