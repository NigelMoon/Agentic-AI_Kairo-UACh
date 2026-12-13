from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Kairo API",
    description="API del motor",
    version="0.0.1b",
)

class MessageRequest(BaseModel):
    phone: str
    content: str

@app.post("/v1/messages")
def receive_message(message: MessageRequest):
    # Por ahora solo mostramos los datos recibidos en la terminal.
    print(f"Teléfono: {message.phone}")
    print(f"Mensaje: {message.content}")

    return {
        "status": "received",
        "phone": message.phone,
        "content": message.content,
    }
