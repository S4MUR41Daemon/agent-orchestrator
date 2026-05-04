"""
Agente orquestador: punto de entrada del sistema multi-agente.

Responsabilidades:
1. Analizar la tarea del usuario y decidir qué agentes necesita.
2. Ejecutar los agentes en orden, pasando el contexto compartido.
3. Devolver el resultado final validado por el revisor.

Por qué un orquestador en vez de ejecutar agentes en paralelo:
- Los agentes dependen unos de otros (el coder necesita el análisis previo).
- La ejecución secuencial hace el flujo predecible y fácil de depurar.
- Si en el futuro quieres paralelizar pasos independientes, el cambio es local aquí.
"""

import json
from utils.nim_client import chat, MODEL_REASONING


# El system prompt define la "personalidad" y las reglas del orquestador.
# Pedimos JSON estructurado para poder parsear el plan de forma fiable.
_SYSTEM_PROMPT = """\
Eres un orquestador de agentes de IA. Tu trabajo es analizar tareas y crear un plan.

Dado un input del usuario, responde SIEMPRE con un JSON válido con esta estructura:
{
  "summary": "descripción breve de la tarea en una frase",
  "needs_analysis": true | false,
  "needs_code": true | false,
  "needs_writing": true | false,
  "subtasks": {
    "analysis": "instrucción específica para el agente analista (o null)",
    "code": "instrucción específica para el agente coder (o null)",
    "writing": "instrucción específica para el agente redactor (o null)"
  }
}

Reglas:
- needs_analysis = true si la tarea requiere procesar datos, entender contexto o investigar.
- needs_code = true si la tarea requiere escribir, revisar o explicar código.
- needs_writing = true si la tarea requiere generar texto narrativo, documentación o explicaciones largas.
- El revisor SIEMPRE valida el output final (no necesitas incluirlo en el plan).
- Responde SOLO con el JSON, sin texto antes ni después.
"""


def plan_task(user_task: str) -> dict:
    """
    Llama al orquestador para descomponer la tarea en un plan estructurado.

    Args:
        user_task: La tarea en lenguaje natural que escribió el usuario.

    Returns:
        Diccionario con el plan (parsed del JSON del modelo).

    Raises:
        ValueError: Si el modelo no devuelve JSON válido.
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_task},
    ]

    raw = chat(model=MODEL_REASONING, messages=messages, max_tokens=512, temperature=0.3)

    # temperature=0.3: queremos respuestas consistentes y parseable, no creativas.
    # Un JSON malformado aquí rompe todo el pipeline, por eso lo capturamos explícito.
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"El orquestador no devolvió JSON válido.\n"
            f"Respuesta recibida:\n{raw}\n"
            f"Error: {e}"
        )

    return plan


def run(user_task: str, context: list[dict]) -> list[dict]:
    """
    Punto de entrada del orquestador. Coordina el pipeline completo.

    El `context` es la memoria compartida entre agentes: una lista de dicts
    en formato OpenAI messages. Cada agente lee el contexto y añade su output.

    Args:
        user_task: Tarea original del usuario.
        context: Historial de mensajes compartido (se modifica in-place).

    Returns:
        El contexto actualizado con los outputs de todos los agentes.
    """
    # Importamos aquí (no al inicio del módulo) para evitar imports circulares.
    # Los agentes importan nim_client, no al orquestador, así que no hay ciclo real,
    # pero mantener imports tardíos en el orquestador deja la puerta abierta
    # a refactors sin tocar los agentes.
    from agents.analyst import run as run_analyst
    from agents.coder import run as run_coder
    from agents.writer import run as run_writer
    from agents.reviewer import run as run_reviewer

    print("\n[Orquestador] Analizando tarea...")
    plan = plan_task(user_task)

    print(f"[Orquestador] Plan: {plan['summary']}")
    print(f"  → Análisis: {plan['needs_analysis']} | Código: {plan['needs_code']} | Redacción: {plan['needs_writing']}")

    # Añadimos la tarea del usuario al contexto compartido como primer mensaje.
    context.append({"role": "user", "content": user_task})

    # ── Pipeline de agentes ───────────────────────────────────────────────────
    # El orden importa: análisis → código → redacción → revisión.
    # Cada agente recibe el contexto completo (con todos los outputs anteriores).

    if plan["needs_analysis"] and plan["subtasks"].get("analysis"):
        print("\n[Analista] Procesando...")
        context = run_analyst(plan["subtasks"]["analysis"], context)

    if plan["needs_code"] and plan["subtasks"].get("code"):
        print("\n[Coder] Escribiendo código...")
        context = run_coder(plan["subtasks"]["code"], context)

    if plan["needs_writing"] and plan["subtasks"].get("writing"):
        print("\n[Redactor] Generando texto...")
        context = run_writer(plan["subtasks"]["writing"], context)

    # El revisor siempre se ejecuta al final para validar el resultado completo.
    print("\n[Revisor] Validando resultado...")
    context = run_reviewer(user_task, context)

    return context
