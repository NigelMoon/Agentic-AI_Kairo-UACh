from langgraph.graph import MessagesState
from typing import List, TypedDict, Optional

# Intento solucion 1

class InteractionItem(TypedDict):
    turn : int  
    user_message : str
    response : str
    chunk_id : list[str]

class QuestionItems(TypedDict):
    id: int
    question : str
    interactions : list[InteractionItem]
    state_question : str

# ------------------------------------------

class KairoState(MessagesState):
    student_id: str
    student_name: str

    user_message: str
    student_context: dict
    conversation_history: list

    is_out_of_scope: bool

    retrieved_context: List[str]

    final_response: str
