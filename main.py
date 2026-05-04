"""
Punto de entrada del sistema multi-agente NVIDIA NIM.

Uso:
    python main.py
    python main.py "Escribe una función Python que calcule el factorial"
"""

import sys
from agents.orchestrator import run as run_pipeline


def extract_final_output(context: list[dict]) -> str:
    """Extrae el último mensaje del revisor del contexto compartido."""
    for message in reversed(context):
        if "[REVISOR]" in message.get("content", ""):
            return message["content"].replace("[REVISOR]\n", "")
    # Fallback: devolver el último mensaje del contexto.
    return context[-1]["content"] if context else "Sin resultado."


def main() -> None:
    # Si se pasa la tarea como argumento CLI, la usamos directamente.
    # Si no, pedimos input interactivo.
    if len(sys.argv) > 1:
        user_task = " ".join(sys.argv[1:])
    else:
        print("=== Sistema Multi-Agente NVIDIA NIM ===")
        print("Escribe tu tarea (Enter para confirmar):\n")
        user_task = input("> ").strip()
        if not user_task:
            print("No se proporcionó ninguna tarea.")
            sys.exit(1)

    print(f"\nTarea recibida: {user_task}")
    print("─" * 50)

    # El contexto compartido empieza vacío; los agentes lo van llenando.
    context: list[dict] = []
    context = run_pipeline(user_task, context)

    print("\n" + "═" * 50)
    print("RESULTADO FINAL")
    print("═" * 50)
    print(extract_final_output(context))


if __name__ == "__main__":
    main()
