from kairo.agent.graph import graph


STUDENT_ID = "stud1"
STUDENT_NAME = "Martin"


def main():

    print("=" * 60)
    print("              KAIROUACH")
    print("      Asistente Educativo Virtual")
    print("=" * 60)

    print()
    print(f"✓ Estudiante: {STUDENT_NAME}")
    print(f"✓ ID estudiante: {STUDENT_ID}")

    print("\nEscribe 'salir' para terminar.")
    print("-" * 60)

    while True:

        user_input = input("\nTú: ")

        if user_input.lower() in [
            "salir",
            "exit",
            "quit"
        ]:
            break

        if not user_input.strip():
            continue

        initial_state = {
            "student_id": STUDENT_ID,
            "student_name": STUDENT_NAME,
            "user_message": user_input,
        }

        try:

            result = graph.invoke(
                initial_state
            )

            print(
                "\nKairo:",
                result["final_response"]
            )

        except Exception as e:

            print(
                f"\n[ERROR] {e}"
            )


if __name__ == "__main__":
    main()