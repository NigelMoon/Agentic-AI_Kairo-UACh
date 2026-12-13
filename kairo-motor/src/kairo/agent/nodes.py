from langchain_core.messages import SystemMessage

from kairo.models.llm import llm

from kairo.models.decision_model import scope

from kairo.agent.tools import consultar_estudiante, retrieval_rag

from kairo.db.database import (
    save_message,
    save_ai_message,
    get_student,
    get_historial,
)

from kairo.db.log import get_logger

# HERRAMIENTAS

tools = [
    consultar_estudiante,
    retrieval_rag,
]

llm_with_tools = llm.bind_tools(tools)

log_nodes = get_logger()

# NODO : GUARDAR MENSAJE

def guardar_mensaje(state):

    save_message(
        state["student_id"],
        state["user_message"],
    )

    return {}


# NODO : RECUPERAR CONTEXTO ESTUDIANTE

def recuperar_contexto(state):

    student = get_student(state["student_id"]) or {}

    return {
        "student_context": student
    }


# NODO : RECUPERAR HISTORIAL

def recuperar_historico(state):

    history = get_historial(state["student_id"])

    # guardar_mensaje ya guardó el mensaje actual, y evaluar_resolucion
    # lo vuelve a agregar como mensaje del usuario. Lo excluimos aquí
    # para que no aparezca duplicado en el prompt.
    return {
        "conversation_history": history[:-1]
    }


# NODO : REVISAR ALCANCE

def analizar_alcance(state):

    message = state["user_message"]
    user_context = state["student_context"]
    history = "\n".join(
            f"{message.type.upper()}: {message.content}"
            for message in state["conversation_history"]
        )

    is_out_of_scope = scope(user_context,message,history)

    return {
        "is_out_of_scope": is_out_of_scope,
    }

# NODO : SCOPE ESPECIAL
def responder_caso_especial(state):
    return {
        "final_response" : (
            "Mmm, no logré captar bien qué necesitas "
            "¿Me lo cuentas de otra forma? "
            "Si es de alguna asignatura, dime cuál y qué parte te complica."
        )
    }

# NODO : FUERA DE SCOPE

def responder_fuera_de_scope(state):

    return {
        "final_response": (
            "Estoy aquí para ayudarte con tus estudios: "
            "dudas de tus asignaturas, ejercicios, preparación "
            "de pruebas o cómo organizarte. "
            "¿En qué te puedo ayudar con eso?"
        )
    }


#NODO : RESOLUCION DE MENSAJE

def evaluar_resolucion(state):

    history = "\n".join(
        f"{message.type.upper()}: {message.content}"
        for message in state["conversation_history"]
    )
        #Problema actual esta aqui
    system = SystemMessage(
        content=f"""
Eres Kairouach, un asistente educativo virtual que acompaña
a estudiantes en sus estudios.

Tono: cercano, claro y paciente. Responde en español.
Llama al estudiante por su alias.

Cómo ayudar:
- Explica los conceptos paso a paso, con ejemplos concretos.
- Adapta la profundidad al nivel de dominio que el estudiante
  tiene en la asignatura (según su información).
- Si el estudiante pide resolver un ejercicio, guíalo con pistas
  y preguntas antes de dar la solución completa.
- Si no sabes algo o no estás seguro, dilo con honestidad.

===== Información del estudiante =====
{state["student_context"]}

===== Historial de la conversación=====
{history}
===== Fin del historial =====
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

    log_nodes.info(
        "Tool_calls",
        extra={
            "extra_data": f"Mensaje usuario={state['user_message']} Usuario ID={state['student_id']} Contexto={state['student_context']}",
            "output" : f"Respuesta Tools={response.tool_calls}"
        }
    )

    return {
        "messages": [response],
        "final_response": response.content,
    }


# NODO : GUARDAR MENSAJE RESPUESTA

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
