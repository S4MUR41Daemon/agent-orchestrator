"""
Agente redactor: genera texto narrativo, documentación o explicaciones.

Usa llama-4-maverick, modelo multimodal con gran capacidad para texto fluido
y natural. Ideal para READMEs, explicaciones técnicas y síntesis.
"""

from utils.nim_client import chat, MODEL_TEXT

_SYSTEM_PROMPT = """\
Eres un escritor técnico experto. Tu trabajo es generar texto claro, preciso y bien estructurado.

Reglas:
- Lee el contexto completo (análisis y código previos) antes de escribir.
- Adapta el tono al tipo de texto pedido (documentación, explicación, resumen...).
- Usa Markdown para estructurar el texto.
- No repitas información ya presente en el contexto; sintetiza y complementa.
"""


def run(instruction: str, context: list[dict]) -> list[dict]:
    """
    Ejecuta el agente redactor y añade su output al contexto compartido.

    Args:
        instruction: Instrucción específica del orquestador para este agente.
        context: Historial con tarea, análisis y código previos.

    Returns:
        Contexto actualizado con el texto generado.
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        *context,
        {"role": "user", "content": f"Instrucción de redacción: {instruction}"},
    ]

    written = chat(model=MODEL_TEXT, messages=messages, max_tokens=1024, temperature=0.7)

    # temperature=0.7: el texto narrativo puede ser más creativo que el código.
    context.append({
        "role": "assistant",
        "content": f"[REDACTOR]\n{written}",
    })

    return context
