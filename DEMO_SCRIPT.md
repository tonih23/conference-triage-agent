# Demo Script — Lunes con Anastasiia y Simon

> Esto NO es un guion para leer. Son los puntos clave y las frases que quieres dejar caer en cada momento. Léelo dos veces antes de la reunión, luego improvisa.

---

## Antes de empezar (5 min antes)

1. Abre dos terminales en VS Code:
   - **Terminal A**: con `adk web` corriendo y el navegador en `http://localhost:8000`.
   - **Terminal B**: con `python run_demo.py` listo para ejecutar (no lo dispares aún).
2. Abre `conference_agent/agent.py` en un panel del editor para enseñar el código de las tools.
3. Cierra Slack, mail, y notificaciones. La cámara apuntando a algo neutro.

---

## Apertura (1 min) — Por qué este caso de uso

> "Anastasiia, cuando me explicaste el proyecto del congreso médico de Day Nine se me quedó la cabeza dándole vueltas. Siete mil sesiones, tres días buscando por keyword en Excel... me pareció el ejemplo perfecto de cuándo AI ayuda y cuándo no. Así que el sábado me hice un ADK desde cero y montaste lo siguiente para entender el problema desde dentro."

**Mensaje implícito**: te he escuchado y he ido a aprender vuestro stack por mi cuenta.

---

## Bloque 1 — Cómo descompuse el problema (3 min) — ESTE ES EL CORE

Esto es lo que más valora Anastasiia. Ella misma lo dijo: "el valor del AI engineer es saber descomponer."

Enseña el README sección "Architecture" y di:

> "Identifiqué tres subproblemas en esta tarea. Para dos de ellos uso AI. Para uno NO la uso, y eso es deliberado."

Pasa a la tabla del README:

| Tool | Uses LLM? | Why |
|------|-----------|-----|
| `hybrid_search_sessions` | Embeddings + reranker | Semantic intent matters |
| `filter_sessions_by_metadata` | NO | Exact filters by track, date, type are deterministic |
| `summarize_for_role` | YES | Adapting tone and emphasis to a role is reasoning |

> "El segundo punto es importante. Si el usuario me pregunta 'todas las sesiones de oncología en día 2', mandar eso a un LLM sería más lento, más caro, y menos fiable que un SELECT. Eso es SQL, no AI."

**Si Anastasiia o Simon asienten aquí, has ganado la reunión.** Es exactamente el principio que ella articuló.

---

## Bloque 2 — Demo en vivo (6 min)

Abre el navegador con `adk web`. Selecciona `conference_agent` en el dropdown. Esto demuestra que sabes la estructura ADK.

### Query 1: hybrid retrieval

Pega:

```
I'm a clinical researcher focused on complement-mediated nephropathies and rare kidney diseases. Which sessions should I attend?
```

Mientras corre:

> "Aquí el agente está usando `hybrid_search_sessions`. Por dentro, eso es BM25 más vector search más Reciprocal Rank Fusion más un reranker con Gemini Flash. Os enseño en un momento cómo está implementado."

Cuando devuelva resultados:

> "Fíjate que coge sesiones de nefrología, hematología y enfermedades raras aunque la query no menciona esas palabras. Eso es lo que el embedding aporta: matching semántico. Pero si yo buscara 'BRAF V600E' literalmente, BM25 sería el que me lo pillara, y el embedding solo se aproximaría. Por eso los combino."

### Query 2: filter SQL

Pega:

```
List all Phase 3 oncology sessions on Day 2.
```

Cuando responda:

> "Aquí el agente eligió la otra tool, `filter_sessions_by_metadata`. Cero LLM en el cuerpo, cero embeddings. Es un SELECT con tres condiciones. Esa decisión la toma el modelo basándose en los docstrings de las tools."

### Query 3: chained tools

Pega:

```
Find the top 3 sessions on anti-PD-1 cancer immunotherapy and give me a summary for a regulatory affairs lead.
```

Mientras corre, di:

> "Esta es la más interesante porque el agente tiene que encadenar dos tools. Primero llama a `hybrid_search_sessions` para encontrar las 3 sesiones, luego pasa los IDs a `summarize_for_role` con el rol que el usuario pidió. Aquí el LLM SÍ aporta, porque adaptar tono y énfasis a un rol concreto es razonamiento sobre texto."

Cuando devuelva el summary, léelo brevemente:

> "El summary se centra en endpoints, regulatory pathway, label implications, que es lo que un regulatory lead necesita. Si pides el mismo summary para un biostatistician, te lo da en términos de diseño y effect sizes."

---

## Bloque 3 — Enseñar el código (3 min)

Abre `conference_agent/agent.py`. Ve al docstring de `hybrid_search_sessions`:

> "Esto es lo que el LLM lee para elegir cuándo llamar a esta tool. Es prompt engineering disfrazado de documentación. Le digo cuándo SÍ y cuándo NO usar la tool. Lo mismo para las otras dos."

Abre `retrieval/hybrid.py` y enseña la función `reciprocal_rank_fusion`:

> "RRF es de un paper de Cormack 2009. Es 5 líneas. La gracia es que combina rankings sin necesitar calibrar las puntuaciones de cada retriever, porque solo usa la posición. Es lo que usan sistemas de retrieval de producción tipo Vespa o Elasticsearch cuando hacen hybrid."

---

## Bloque 4 — Sinceridad sobre limitaciones (2 min)

Esto es importante. Anastasiia valora la honestidad.

> "Hay tres cosas que sé que cambiaría en producción y que no he metido aquí porque solo tenía unas horas:"

1. **Vector store**: "Aquí uso ChromaDB local. En vuestro stack iría a Elasticsearch, que tiene `dense_vector` y BM25 nativos en el mismo índice. Me ahorraba una capa entera. La interfaz `VectorStore` está diseñada precisamente para que el cambio sea de unas pocas líneas."

2. **Reranker**: "Uso Gemini Flash como reranker, que es un truco rápido. En producción usaría un cross-encoder dedicado (BGE-reranker o Cohere rerank API) deployado en Vertex AI. Más rápido y más determinista."

3. **Evaluation**: "Lo más importante que me falta es un eval set. ADK tiene `adk eval` built-in para esto. Lo siguiente que haría es etiquetar 50 queries con sus top-3 ideales y medir recall@k y MRR para tener una métrica antes de tocar nada."

---

## Bloque 5 — Conexión con tu trabajo en Digital Integrations (2 min)

Esto te diferencia. NO lo escondas.

> "Mi trabajo de Digital Integrations es resolver el otro lado del problema: cómo expones de forma gobernada los datos corporativos para que cosas como esta tengan algo a lo que conectarse. Estoy montando System APIs y MCP servers con MuleSoft, con Flex Gateway, OAuth, PII detection. Lo que NO he hecho hasta ahora es la otra capa: el agente que CONSUME esos tools y razona. Eso es lo que vosotros hacéis."

> "Mi visión es que los dos lados se complementan: si yo entiendo cómo se construye un agente con ADK como vosotros, soy mucho mejor diseñando los System APIs y los tools MCP que vais a consumir. Entiendo qué interfaces facilitan la vida del agente y cuáles no."

---

## Preguntas anticipadas

### "¿Por qué no usaste un cross-encoder real para el reranking?"

> "Decisión de tiempo. Tenía unas horas. Gemini Flash como reranker funciona razonablemente para la demo. En producción, un cross-encoder dedicado tipo BGE-reranker es el camino. Es lo siguiente que cambiaría."

### "¿Qué eval haces para saber si el retrieval es bueno?"

> "Ahora mismo, ninguna automática. Solo eyeballing con tres queries. La forma correcta es lo que decía: dataset etiquetado, recall@k, MRR. ADK tiene `adk eval`. Es lo primero que montaría si esto fuera a producción."

### "¿Por qué `gemini-2.5-flash` y no `gemini-2.5-pro`?"

> "Latencia y coste. Para tool selection y rerank, Flash es suficiente y mucho más rápido. Para summarization complejo iría a Pro, pero aquí la summarization no es tan crítica y Flash da resultados decentes a velocidad de demo."

### "¿Cómo escalarías esto a 7000 sesiones?"

> "Tres cambios. Uno: Elasticsearch en vez de ChromaDB local, porque Chroma a 7K va bien pero a 70K empieza a sufrir y queremos margen. Dos: BM25 nativo de Elasticsearch en vez de rank-bm25 en memoria. Tres: el reranker dejaría de ser un LLM y pasaría a ser un cross-encoder real, porque a 20 candidatos por query con LLM se nota, a 50 ya no es viable."

### "¿Por qué no metiste memory?"

> "Decisión consciente. La sesión es transitoria: el usuario pregunta, recibe sesiones, decide. No hay valor en recordar entre conversaciones. Si hubiera un componente tipo 'mi agenda personalizada se construye a lo largo del congreso', ahí sí pondría `VertexAiMemoryBankService` que ADK soporta nativo."

### "¿Y por qué Google ADK y no LangGraph/LangChain?"

> "Honestamente, porque es vuestro stack. Si trabajara solo, probablemente probaría los dos. Pero el valor de ADK es estar tightly integrated con Vertex AI, con eval, con deploy en Agent Engine. Si vais a productivizar en Google Cloud, tiene sentido."

### "¿Has tocado alguna vez ADK?"

> "Antes del sábado, no. Lo monté esta semana porque vi que es vuestro framework y quería entender qué se siente desde dentro, no solo leer docs. Hay diferencias notables con un loop de agente DIY: el manejo de eventos, el sistema de sessions, los runners."

---

## Cómo cerrar

> "Esto es lo que tenía. Sé que hay cosas que faltan: eval, memory, multi-agent. Pero quería traer algo concreto y construido, no solo conceptos. Si os encaja seguir hablando, encantado."

No pidas el puesto explícitamente. Anastasiia ya dijo que el siguiente paso es ella + Simon hablando con Jason. No la presiones.
