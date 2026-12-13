from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from langgraph.prebuilt import ToolNode

from kairo.agent.state import KairoState

from kairo.agent.nodes import (
    guardar_mensaje,
    recuperar_contexto,
    recuperar_historico,
    analizar_alcance,
    responder_fuera_de_scope,
    responder_caso_especial,
    evaluar_resolucion,
    guardar_respuesta,
)

from kairo.agent.routing import (
    route_security,
    route_after_llm,
)

from kairo.agent.tools import consultar_estudiante, retrieval_rag


# ─────────────────────────────────────────────
# Tools
# ─────────────────────────────────────────────

tools_node = ToolNode([
    consultar_estudiante,
    retrieval_rag,
])


# ─────────────────────────────────────────────
# Graph
# ─────────────────────────────────────────────

builder = StateGraph(KairoState)


# Nodes

builder.add_node("guardar_mensaje", guardar_mensaje)
builder.add_node("recuperar_contexto", recuperar_contexto)
builder.add_node("recuperar_historico", recuperar_historico)
builder.add_node("analizar_alcance", analizar_alcance)
builder.add_node("caso_gris",responder_caso_especial)
builder.add_node("fuera_de_scope", responder_fuera_de_scope)
builder.add_node("evaluar_resolucion", evaluar_resolucion)
builder.add_node("guardar_respuesta", guardar_respuesta)
builder.add_node("tools", tools_node)


# ─────────────────────────────────────────────
# Edges
# ─────────────────────────────────────────────

builder.add_edge(START, "guardar_mensaje")
builder.add_edge("guardar_mensaje", "recuperar_contexto")
builder.add_edge("recuperar_contexto", "recuperar_historico")
builder.add_edge("recuperar_historico", "analizar_alcance")


# Scope routing

builder.add_conditional_edges(
    "analizar_alcance",
    route_security,
    {
        "out_of_scope": "fuera_de_scope",
        "normal": "evaluar_resolucion",
        "extra_case": "caso_gris",
    }
)

builder.add_edge("fuera_de_scope", END)
builder.add_edge("caso_gris", END)


# Tool loop

builder.add_conditional_edges(
    "evaluar_resolucion",
    route_after_llm,
    {
        "tools": "tools",
        "response": "guardar_respuesta",
    }
)

builder.add_edge("tools", "evaluar_resolucion")
builder.add_edge("guardar_respuesta", END)


graph = builder.compile()
