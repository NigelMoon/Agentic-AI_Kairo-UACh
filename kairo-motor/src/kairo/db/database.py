from langchain_core.messages import HumanMessage, AIMessage

students = {
    "stud1":{
        "name":"Martin",
        "alias":"Martin", # Editable
        "email":"martin@correo.com",
        "courses":{
            "id1" : {
                "name":"Teoria de automatas",
                "level":"Simple", # Nivel de dominio de la asignatura
            },
        },
    }  
}

conversation_history = {
    "stud1":[
        HumanMessage(content="Como funcionan los AFD?")
    ]
}

"""
{
    id
    tema
    descripcion

    {
        mensaje usuario
        respuesta

    }
}

"""


# Funciones temporales


def save_message(student_id:str, message:str):
    if (student_id not in conversation_history):
        conversation_history[student_id] = []

    conversation_history[student_id].append(
        HumanMessage(content=message)
    )


def save_ai_message(student_id:str, message:str):
    if (student_id not in conversation_history):
            conversation_history[student_id] = []
    
    conversation_history[student_id].append(
        AIMessage(content=message)
    )

def get_student(student_id:str):
    return students.get(student_id)

def get_historial(student_id:str):
    return conversation_history.get(student_id, [])