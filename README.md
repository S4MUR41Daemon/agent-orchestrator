# nvidia-multi-agent

Sistema multi-agente educativo usando [NVIDIA NIM API](https://build.nvidia.com) — compatible con OpenAI SDK.

## ¿Qué hace?

El usuario escribe una tarea en lenguaje natural. El sistema la descompone y la reparte entre agentes especializados, cada uno usando un modelo distinto de NVIDIA NIM.

```
Usuario → Orquestador → [Analista] → [Coder] → [Redactor] → Revisor → Resultado
```

## Agentes y modelos

| Agente | Modelo | Especialidad |
|--------|--------|--------------|
| Orquestador | `kimi-k2-instruct` | Planificación y coordinación |
| Analista | `deepseek-r1` | Análisis técnico y requisitos |
| Coder | `deepseek-r1` | Escritura de código |
| Redactor | `llama-4-maverick` | Texto narrativo y documentación |
| Revisor | `kimi-k2-instruct` | Validación del resultado final |

## Instalación

```bash
# 1. Clona el repositorio
git clone <url>
cd nvidia-multi-agent

# 2. Crea un entorno virtual
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. Instala dependencias
pip install -r requirements.txt

# 4. Configura tu API key
cp .env.example .env
# Edita .env y añade tu NVIDIA_API_KEY (gratis en build.nvidia.com)
```

## Uso

```bash
# Modo interactivo
python main.py

# Modo directo (argumento CLI)
python main.py "Escribe una función Python que ordene una lista por frecuencia"
```

## Arquitectura

### Contexto compartido

Los agentes se comunican a través de una lista de mensajes en formato OpenAI (`list[dict]`). Cada agente lee el historial completo y añade su output. Esto simula una memoria compartida sin necesidad de una base de datos.

### `utils/nim_client.py`

Cliente centralizado para NIM. Gestiona:
- Singleton del cliente OpenAI apuntando a `integrate.api.nvidia.com`
- Reintentos con backoff exponencial ante rate limits y timeouts
- Carga de la API key exclusivamente desde variables de entorno

### `agents/orchestrator.py`

Llama a `kimi-k2` con un prompt que pide JSON estructurado. El JSON indica qué agentes son necesarios y qué instrucción específica recibe cada uno. Esto evita ejecutar agentes innecesarios (ej: si la tarea no requiere código, el coder no se ejecuta).

## Seguridad

- La API key **nunca** va en el código. Siempre desde `.env` (ignorado por git).
- `.env.local` también está en `.gitignore`.
