"""
Agente analista: comprende el contexto, extrae requisitos, investiga el problema.

Usa deepseek-r1 porque es excelente en razonamiento estructurado y análisis
de texto técnico. Su output siempre se añade al contexto compartido para que
el coder y el redactor lo usen como base.
"""

from utils.nim_client import chat, MODEL_CODE

_SYSTEM_PROMPT = """\
Eres un analista técnico experto. Tu trabajo es:
1. Entender en profundidad la tarea y el contexto dado.
2. Identificar requisitos, restricciones y casos edge importantes.
3. Estructurar un análisis claro que sirva de base para los siguientes agentes.

Formato de respuesta:
- Sé preciso y técnico.
- Usa listas cuando enumeres puntos.
- Termina con una sección "## Conclusiones" con los puntos clave para el siguiente agente.
"""


def run(instruction: str, context: list[dict]) -> list[dict]:
    """
    Ejecuta el agente analista y añade su output al contexto compartido.

    Args:
        instruction: Instrucción específica del orquestador para este agente.
        context: Historial compartido con la tarea original y outputs previos.

    Returns:
        Contexto actualizado con el análisis añadido.
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        *context,
        {"role": "user", "content": f"Instrucción específica: {instruction}"},
    ]

    analysis = chat(model=MODEL_CODE, messages=messages, max_tokens=1024, temperature=0.4)
    context.append({
        "role": "assistant",
        "content": f"[ANALISTA]\n{analysis}",
    })

    return context
