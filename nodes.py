import re

from langchain_core.messages import SystemMessage

from llm import llm

from tools import consultar_estudiante, retrieval_rag

from database import (
    save_message,
    save_ai_message,
    get_student,
    get_historial,
)


# ─────────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────────

tools = [
    consultar_estudiante,
    retrieval_rag,
]

llm_with_tools = llm.bind_tools(tools)


# ─────────────────────────────────────────────
# NODE 1 — Guardar mensaje
# ─────────────────────────────────────────────

def guardar_mensaje(state):

    save_message(
        state["student_id"],
        state["user_message"],
    )

    return {}


# ─────────────────────────────────────────────
# NODE 2 — Recuperar contexto del estudiante
# ─────────────────────────────────────────────

def recuperar_contexto(state):

    student = get_student(state["student_id"]) or {}

    return {
        "student_context": student
    }


# ─────────────────────────────────────────────
# NODE 3 — Recuperar histórico
# ─────────────────────────────────────────────

def recuperar_historico(state):

    history = get_historial(state["student_id"])

    # guardar_mensaje ya guardó el mensaje actual, y evaluar_resolucion
    # lo vuelve a agregar como mensaje del usuario. Lo excluimos aquí
    # para que no aparezca duplicado en el prompt.
    return {
        "conversation_history": history[:-1]
    }


# ─────────────────────────────────────────────
# NODE 4 — Analizar alcance
# ─────────────────────────────────────────────

def analizar_alcance(state):

    message = state["user_message"]

    prompt = f"""
Eres el clasificador de alcance de Kairouach.

Kairouach es un asistente educativo virtual que acompaña a
estudiantes en sus estudios.

Analiza el siguiente mensaje:

MENSAJE DEL ESTUDIANTE:
{message}

Debes determinar si el mensaje está fuera de alcance.

Marca OUT_OF_SCOPE: SI SOLO si la solicitud no tiene una relación
razonable con estudiar o con las funciones de Kairouach.

Está DENTRO DEL ALCANCE (OUT_OF_SCOPE: NO) cualquier mensaje
relacionado con:

- Dudas sobre contenidos de sus asignaturas o cualquier tema de estudio.
- Explicaciones de conceptos, ejemplos y ejercicios.
- Preparación de pruebas, exámenes y trabajos.
- Planificación del estudio, organización del tiempo y técnicas de estudio.
- Motivación, estrés o dificultades relacionadas con estudiar.
- Sus cursos, su nivel de dominio y su progreso.
- Sus datos de estudiante que Kairouach tiene registrados.
- Recordar o consultar conversaciones anteriores.
- Smalltalk o conversación informal breve con el estudiante.

Por ejemplos, estos mensajes están DENTRO DEL ALCANCE:

"¿Cómo funcionan los AFD?"
"Explícame la diferencia entre AFD y AFN."
"Tengo prueba el viernes, ¿cómo me organizo?"
"¿Qué cursos tengo inscritos?"
"¿De qué hablamos ayer?"
"Estoy muy agobiado con los estudios."
"Hola, ¿cómo estás?"

Por ejemplos, estos mensajes están FUERA DE ALCANCE:

"¿Quién ganó el partido de anoche?"
"Dame una receta de pasta."
"Recomiéndame una serie para ver."

IMPORTANTE:
Ante la duda, considera que el mensaje está DENTRO DEL ALCANCE.
No marques OUT_OF_SCOPE solo porque el mensaje no mencione
explícitamente una asignatura.

Responde EXACTAMENTE con esta línea:

OUT_OF_SCOPE: SI o NO
"""

    response = llm.invoke(prompt)

    print("\n========== CLASIFICACIÓN DE KAIROUACH ==========")
    print(response.content)
    print("================================================\n")

    content = response.content.upper()

    # Acepta "SI" y "SÍ"
    is_out_of_scope = bool(
        re.search(r"OUT_OF_SCOPE:\s*S[IÍ]", content)
    )

    return {
        "is_out_of_scope": is_out_of_scope,
    }


# ─────────────────────────────────────────────
# NODE 5 — Fuera de scope
# ─────────────────────────────────────────────

def responder_fuera_de_scope(state):

    return {
        "final_response": (
            "Estoy aquí para ayudarte con tus estudios: "
            "dudas de tus asignaturas, ejercicios, preparación "
            "de pruebas o cómo organizarte. "
            "¿En qué te puedo ayudar con eso?"
        )
    }


# ─────────────────────────────────────────────
# NODE 6 — Evaluar cómo resolver
# ─────────────────────────────────────────────

def evaluar_resolucion(state):

    history = "\n".join(
        f"{message.type.upper()}: {message.content}"
        for message in state["conversation_history"]
    )

    system = SystemMessage(
        content=f"""
Eres Kairouach, un asistente educativo virtual que acompaña
a estudiantes en sus estudios.

Tono: cercano, claro y paciente. Responde en español.

Cómo ayudar:
- Explica los conceptos paso a paso, con ejemplos concretos.
- Adapta la profundidad al nivel de dominio que el estudiante
  tiene en la asignatura (según su información).
- Si el estudiante pide resolver un ejercicio, guíalo con pistas
  y preguntas antes de dar la solución completa.
- Si no sabes algo o no estás seguro, dilo con honestidad.
- Llama al estudiante por su alias.

Para dudas de contenido de las asignaturas, usa primero la
herramienta retrieval_rag para consultar el material de estudio,
y basa tu explicación en lo que encuentres. Si el material no
cubre la duda, dilo y responde con tu conocimiento general.

===== Información del estudiante =====
{state["student_context"]}

===== Conversation history =====
{history}
===== Fin conversation history =====
"""
    )

    if state["messages"]:
        # Volvemos desde ToolNode: conservamos tool_calls y resultados.
        messages = [
            system,
            *state["messages"],
        ]
    else:
        # Primera llamada al LLM.
        messages = [
            system,
            {"role": "user", "content": state["user_message"]},
        ]

    response = llm_with_tools.invoke(messages)

    print("\n========== TOOL CALLS ==========")
    print(response.tool_calls)
    print("================================\n")

    return {
        "messages": [response],
        "final_response": response.content,
    }


# ─────────────────────────────────────────────
# NODE 7 — Guardar respuesta
# ─────────────────────────────────────────────

def guardar_respuesta(state):

    response = state["messages"][-1]

    if response.content:

        save_ai_message(
            state["student_id"],
            response.content,
        )

    return {
        "final_response": response.content
    }
