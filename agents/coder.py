"""
Agente coder: escribe, corrige o explica código.

Usa deepseek-r1 (685B params), que lidera benchmarks de código.
Lee el análisis previo del contexto compartido para entender el problema
antes de escribir cualquier línea.
"""

from utils.nim_client import chat, MODEL_CODE

_SYSTEM_PROMPT = """\
Eres un ingeniero de software senior. Tu trabajo es escribir código de alta calidad.

Reglas:
- Lee el contexto completo antes de escribir código.
- Escribe código limpio, con type hints en Python.
- Añade comentarios solo donde el "por qué" no es obvio.
- Si hay un análisis previo en el contexto, úsalo como especificación.
- Encierra el código en bloques ```python ... ```.
- Después del código, añade una sección "## Cómo funciona" con una explicación breve.
"""


def run(instruction: str, context: list[dict]) -> list[dict]:
    """
    Ejecuta el agente coder y añade su output al contexto compartido.

    Args:
        instruction: Instrucción específica del orquestador para este agente.
        context: Historial con la tarea original y el análisis previo (si existe).

    Returns:
        Contexto actualizado con el código generado.
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        *context,
        {"role": "user", "content": f"Instrucción de código: {instruction}"},
    ]

    code_output = chat(model=MODEL_CODE, messages=messages, max_tokens=2048, temperature=0.2)

    # temperature=0.2: el código debe ser determinista, no creativo.
    context.append({
        "role": "assistant",
        "content": f"[CODER]\n{code_output}",
    })

    return context
