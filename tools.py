import os

from langchain_core.tools import tool

from database import get_student
from rag import get_retriever, PERSIST_DIR


@tool
def consultar_estudiante(student_id: str) -> str:
    """Consulta la información del estudiante: nombre, alias,
    cursos inscritos y nivel de dominio en cada asignatura."""

    student = get_student(student_id)

    if not student:
        return "Estudiante no encontrado."

    return str(student)


@tool
def retrieval_rag(query: str) -> str:
    """Busca en el material de estudio (apuntes, libros, guías en PDF)
    los fragmentos más relevantes para la consulta. Úsala para responder
    dudas de contenido de las asignaturas."""

    if not os.path.exists(PERSIST_DIR):
        return (
            "El material de estudio aún no está indexado. "
            "Responde con tu conocimiento general e indícalo."
        )

    results = get_retriever().invoke(query)

    if not results:
        return "No encontré fragmentos relevantes en el material de estudio."

    fragments = []

    for doc in results:

        source = os.path.basename(doc.metadata.get("source", "desconocido"))
        page = doc.metadata.get("page")
        ref = f"{source}, p. {page + 1}" if isinstance(page, int) else source

        fragments.append(f"[{ref}]\n{doc.page_content}")

    return "\n\n".join(fragments)
