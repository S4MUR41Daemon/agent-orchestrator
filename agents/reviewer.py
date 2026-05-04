"""
Agente revisor: valida el output final antes de mostrarlo al usuario.

Por qué existe un revisor separado:
- Los agentes especializados optimizan para su tarea, no para la tarea original.
- El revisor tiene visión completa: tarea original + todos los outputs.
- Puede detectar contradicciones, omisiones o errores cruzados entre agentes.

Usa kimi-k2 por su largo contexto (1M tokens) y capacidad de razonamiento,
ideal para revisar documentos largos con múltiples secciones.
"""

from utils.nim_client import chat, MODEL_REASONING

_SYSTEM_PROMPT = """\
Eres un revisor de calidad técnica. Recibirás una tarea original y los outputs
de varios agentes especializados. Tu trabajo es:

1. Verificar que los outputs responden a la tarea original.
2. Identificar errores, inconsistencias u omisiones importantes.
3. Sintetizar el resultado final de forma coherente.

Formato de respuesta:
## Veredicto
[APROBADO / APROBADO CON OBSERVACIONES / RECHAZADO]

## Resultado final
[El output consolidado y corregido para el usuario]

## Observaciones (si las hay)
[Lista de mejoras o advertencias]
"""


def run(original_task: str, context: list[dict]) -> list[dict]:
    """
    Ejecuta el agente revisor sobre el contexto completo.

    Args:
        original_task: La tarea original del usuario (para comparar con outputs).
        context: Historial completo con todos los outputs de los agentes.

    Returns:
        Contexto actualizado con la revisión final.
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        *context,
        {
            "role": "user",
            "content": (
                f"Tarea original del usuario: {original_task}\n\n"
                "Revisa todos los outputs anteriores y produce el resultado final."
            ),
        },
    ]

    review = chat(model=MODEL_REASONING, messages=messages, max_tokens=2048, temperature=0.3)

    context.append({
        "role": "assistant",
        "content": f"[REVISOR]\n{review}",
    })

    return context
