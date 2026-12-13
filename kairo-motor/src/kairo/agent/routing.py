from langgraph.graph import END

def route_security(state):

    if state["is_out_of_scope"] is None:
        return "extra_case"

    if state["is_out_of_scope"]:
        return "out_of_scope"

    return "normal"

def route_after_llm(state):

    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"

    return "response"
