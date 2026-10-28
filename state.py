from langgraph.graph import MessagesState
from typing import List

class KairoState(MessagesState):
    student_id: str
    student_name: str

    user_message: str
    student_context: dict
    conversation_history: list

    is_out_of_scope: bool

    retrieved_context: List[str]

    final_response: str