import os
import shutil
from functools import lru_cache

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from kairo.config import DOCS_DIR, CHROMA_DIR

PDF_FOLDER = str(DOCS_DIR)
PERSIST_DIR = str(CHROMA_DIR)
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"


class E5Embeddings(HuggingFaceEmbeddings):
    """
    Los modelos E5 esperan prefijos: "passage: " para los textos
    indexados y "query: " para las consultas. Sin ellos, la calidad
    de la búsqueda baja.
    """

    def embed_documents(self, texts):
        return super().embed_documents(
            [f"passage: {t}" for t in texts]
        )

    def embed_query(self, text):
        return super().embed_query(f"query: {text}")


@lru_cache(maxsize=1)
def get_embeddings():
    # Se carga una sola vez por proceso (el modelo es pesado).
    return E5Embeddings(model_name=EMBEDDING_MODEL)


def build_index(rebuild: bool = False):
    """Lee los PDFs, los parte en chunks y los guarda en Chroma."""

    if os.path.exists(PERSIST_DIR):
        if not rebuild:
            print(f"Ya existe '{PERSIST_DIR}'. Usa rebuild=True para regenerarlo.")
            return
        shutil.rmtree(PERSIST_DIR)

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=150,
    )

    documents = []

    for filename in os.listdir(PDF_FOLDER):

        if filename.lower().endswith(".pdf"):

            filepath = os.path.join(PDF_FOLDER, filename)
            print(f"Cargando: {filepath}")

            documents.extend(PyPDFLoader(filepath).load())

    if not documents:
        print(f"No se encontraron PDFs en '{PDF_FOLDER}'.")
        return

    chunks = splitter.split_documents(documents)
    print(f"{len(chunks)} chunks generados. Creando índice...")

    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=PERSIST_DIR,
    )

    print("Índice listo.")


@lru_cache(maxsize=1)
def get_retriever():
    """Abre el índice ya creado (no reindexa)."""

    vector_db = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=get_embeddings(),
    )

    return vector_db.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": 5,
            "score_threshold": 0.78
            }
        )


if __name__ == "__main__":
    build_index(rebuild=True)
