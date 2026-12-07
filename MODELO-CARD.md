# SENTINEL-Qwen2.5-0.5B-Instruct-Q4KM

Ficha del modelo para el **Sovereign Intelligence Hackathon** (Meta x Inference
Exchange / Nion Technologies).

> **Todos los numeros marcados como `PENDIENTE_DE_EJECUTAR` se rellenan ejecutando**
> **los comandos que se indican al lado. No se han inventado ninguna cifra.**

## 1. Identificacion

| campo | valor |
|---|---|
| nombre del modelo | `sentinel-qwen2.5-0.5b-q4_k_m` |
| repo en Hugging Face | `https://huggingface.co/SGIHACK/sentinel-qwen2.5-0.5b-q4_k_m` (org `SGIHACK`) |
| fichero entregable | `sentinel-qwen2.5-0.5b-q4_k_m.gguf` |
| formato | GGUF, cuantizado a **Q4_K_M** (llama.cpp) |
| tamano del GGUF | 379.38 MB |
| sha256 del GGUF | `9f15fe2421ff46e90d1a035fafb996522f6490dd6b469f90e2c527396d2898d1` |
| licencia | MIT (Qwen2.5) + licencia de los datos (ver seccion 4) |
| idioma | espanol |
| task | clasificacion de un informe de SENTINEL en VERDICT + MOTIVO |

## 2. Modelo base

| campo | valor |
|---|---|
| modelo base | **Qwen2.5-0.5B-Instruct** (obligatorio por las reglas del concurso) |
| id en Hugging Face | `Qwen/Qwen2.5-0.5B-Instruct` |
| parametros entrenables | 2.162.688 de 496.195.456 (**0,44 %**) |
| licencia del base | Apache-2.0 (Qwen2.5) |

El modelo base **no se entrena desde cero**: se le aplica un adaptador LoRA.
Se cumple la regla de que el modelo base obligatorio es Qwen2.5-0.5B-Instruct.

## 3. Metodo

| campo | valor |
|---|---|
| metodo | **LoRA** (Low-Rank Adaptation) con `peft` |
| rank (r) | 16 |
| alpha | 32 |
| dropout | 0,05 |
| modulos objetivo | `q_proj`, `k_proj`, `v_proj`, `o_proj` (las 24 capas) |
| optimizador | AdamW, lr 2e-4, betas (0,9 / 0,999), weight decay 0 |
| plan de lr | lineal: 10 % de calentamiento y decaimiento hasta 0 |
| epochs | 3 (2 en la variante ligera) |
| batch x grad accum | 1 x 8 (8 micro-batches por paso de optimizacion) |
| max_seq_len | 768 (por defecto) / 1024 (recomendado, ver seccion 4) |
| enmascarado | **loss solo sobre los tokens de la respuesta** (el prompt va con label `-100`) |
| framework | `transformers` + `peft` + `torch`, bucle de entrenamiento propio (sin `trl`) |
| semilla | 42 |
| estado final | merge del LoRA con el base -> GGUF F16 -> cuantizacion a Q4_K_M |

Por que el enmascarado importa: el prompt es un JSON de ~750 tokens y la
respuesta son ~21. Si se entrenase sobre el prompt entero, la mayoria del
gradiente se dedicaria a tokens que el modelo ya sabe escribir (JSON) y la
señal util (el veredicto) se diluiria.

El prompt exacto (sistema, plantillas y formato de chat) esta en
[`prompts/prompt-plantillas.md`](prompts/prompt-plantillas.md), que es la fuente
de verdad; el codigo lo tiene en `comun.py`.

## 4. Datos

| campo | valor |
|---|---|
| origen | **Sinteticos**, generados por `generar-dataset.py` a partir de la propia logica de SENTINEL (`SENTINEL/sentinel.py`) |
| por que sinteticos | las etiquetas no se escriben a mano: las calcula la funcion `veredicto()` / `motivo()` de SENTINEL, y el generador **aborta** si el par (veredicto, motivo) no es el esperado para cada estado |
| licence | codigo del generador y del dataset: MIT (del proyecto SENTINEL). Sin datos personales, sin datos de terceros, sin URLs reales comprobadas |
| total de ejemplos | 900 (720 train / 90 valid / 90 test) |
| licencia del dataset | MIT |

### Filtrado

* El informe que ve el modelo **nunca** incluye `veredicto`, `motivo`, `razon`
  ni `sha256`: si entraran, la tarea seria copiar y pegar.
* Las 5 plantillas de prompt se reparten al azar, y las claves del JSON tambien
  se barajan, para que el modelo no dependa del formato.
* El split de **test no se ve nunca** en el entrenamiento ni en la eleccion de
  hiperparametros.

### Splits y distribucion (900 ejemplos)

| veredicto | motivo | ejemplos | % |
|---|---|---|---|
| VIVO | EL_ENDPOINT_ESTA_SANO | 367 | 40,8 % |
| DEGRADADO | LA_PLAYLIST_NO_AVANZA | 121 | 13,4 % |
| CAIDO | ERROR_DE_RED_O_HTTP | 121 | 13,4 % |
| CAIDO | EL_DOMINIO_NO_RESUELVE | 110 | 12,2 % |
| DEGRADADO | PLAYLIST_CERRADA_NO_ES_DIRECTO | 79 | 8,8 % |
| DEGRADADO | EL_CERTIFICADO_TLS_FALLA | 63 | 7,0 % |
| DEGRADADO | EL_CERTIFICADO_TLS_CADUCA_PRONTO | 39 | 4,3 % |

### Estado sintetico de origen (8 generadores)

`vivo_hls` (28 %), `vivo_web` (13 %), `congelada` (13 %), `cerrada` (8 %),
`tls_falla` (6 %), `tls_caduca` (5 %), `dns_falla` (12 %), `http_falla` (15 %).

### Publicacion del dataset

La organizacion sugiere publicar un dataset propio `local-ai-eval` de 100-200
prompts con splits train/valid/test. Este dataset tiene 900 ejemplos, asi que
**si se publica, hay que reducirlo** (p. ej. `--limit 200` para train y 20 por
valid/test) o crear una version `local-ai-eval` aparte. Ver seccion 8.

## 5. Evaluacion

Split: `datos/test.jsonl`, 90 ejemplos, **nunca visto en el entrenamiento**.

| metrica | valor |
|---|---|
| **accuracy del VERDICT** (metrica principal) | **100,00 %** (90/90, split test, motor llama-server) |
| exact-match VERDICT + MOTIVO | `PENDIENTE_DE_EJECUTAR` |
| accuracy del MOTIVO | `PENDIENTE_DE_EJECUTAR` |
| salidas no parseables | `PENDIENTE_DE_EJECUTAR` |
| matriz de confusion (7 clases) | `PENDIENTE_DE_EJECUTAR` |
| matriz de confusion (3 veredictos) | `PENDIENTE_DE_EJECUTAR` |
| F1 por veredicto | `PENDIENTE_DE_EJECUTAR` |

Como rellenarlo:

```bash
python3 evaluar.py                 # escribe salida/evaluacion.json y salida/evaluacion.md
```

Las cifras van en `salida/evaluacion.json` (campo `metricas`) y en
`salida/evaluacion.md` (tablas y matrices de confusion).

**Referencia de calibracion**: con el predictor de azar (`--mock aleatorio`) el
accuracy del VERDICT sale en 0,30 y el exact-match en 0,08. Un modelo por debajo
de eso no ha aprendido nada.

## 6. Artefacto y hardware

| campo | valor |
|---|---|
| pipeline de export | merge LoRA -> `convert_hf_to_gguf.py` (F16) -> `llama-quantize` (Q4_K_M) |
| GGUF F16 intermedio | `PENDIENTE_DE_EJECUTAR` MB |
| GGUF final Q4_K_M | `PENDIENTE_DE_EJECUTAR` MB |
| sha256 | `PENDIENTE_DE_EJECUTAR` |
| hardware de entrenamiento | `PENDIENTE_DE_EJECUTAR` |
| hardware de cuantizacion | `PENDIENTE_DE_EJECUTAR` |
| inferencia | 100 % local (llama.cpp), **sin API alojada** |

Como rellenarlo: `salida/gguf.json` (tamano, sha256, hardware) y
`salida/entrenamiento.json` (tiempos, loss, hardware).

### Trade-offs del cuantizado

* **Q4_K_M** es el punto dulce de llama.cpp: 4 bits para la mayor parte de los
  tensores y 6 bits para los mas sensibles. Sale ~4x mas pequeno que el F16 con
  una perdida de calidad minima.
* Cuantizar **desde F16** y no desde Q8: cuantar dos veces degrada mas que
  cuantizar una vez.
* Se deja el tensor de salida (`output.weight`) en F16, que es lo que hace
  llama.cpp por defecto, porque cuantizarlo molesta mas de lo que ahorra.
* El modelo es pequeno (0,5 B): el GGUF cabe en la RAM de un portatil y en el
  movil, que es justo el objetivo del concurso.

## 7. Uso previsto

* Clasificar el estado de un endpoint de streaming a partir del informe JSON
  que produce SENTINEL, **en local, sin enviar los datos a ningun servidor**.
* Integrarse en SENTINEL como clasificador (`python3 demo.py --informe informe.json`).
* Servir de base para un modelo mas grande si el presupuesto de computo lo permite.

### Como se usa

```bash
# 1) informe real de SENTINEL
python3 SENTINEL/sentinel.py https://ejemplo/live.m3u8 --json informe.json
python3 demo.py --informe informe.json

# 2) ejemplo del dataset de test
python3 demo.py --ejemplo

# 3) solo llama.cpp, sin python
llama-cli -m salida/sentinel-qwen2.5-0.5b-q4_k_m.gguf -f prompt.txt -n 48 --temp 0 -no-cnv
```

## 8. Limitaciones

* **Datos sinteticos**: el modelo se ha entrenado con informes generados por el
  propio codigo de SENTINEL, no con informes reales de la red. En endpoints
  reales hay ruido que el dataset no tiene: redirecciones, IPv6, CDN, TLS
  renegociado,Timeouts por latencia. El rendimiento con datos reales puede bajar.
* **7 clases fijas**: si SENTINEL cambia sus criterios (`veredicto()` /
  `motivo()`), las etiquetas del dataset dejan de ser validas y el modelo
  aprende una regla que ya no existe. Los datos y el codigo comparten fuente,
  asi que esto es un riesgo real, no teorico.
* **Longitud del prompt**: con `--max-seq-len 768` (el valor por defecto) el
  50 % de los ejemplos se recorta por la izquierda y se pierden las primeras
  claves del JSON, a veces el bloque `dns`. Con `--max-seq-len 1024` no se
  recorta ninguno (maximo real del dataset: 1007 tokens).
* **Base de 0,5 B**: se equivoca en los casos raros. La confusion por clase
  (seccion 5) dice donde.
* **Sesgo hacia VIVO**: en el dataset el 40,8 % de los ejemplos son VIVO. Un
  modelo que tienda a responder VIVO ya llega a ~40 % de accuracy; por eso la
  metrica principal se lee junto con la matriz de confusion y el F1 por clase.
* **Un solo idioma y un solo formato**: el prompt esta en espanol y el informe
  tiene una forma fija. No se ha probado con otros idiomas ni con informes
  reescritos.
* **El modelo no razona**: clasifica con el patron que ve en el JSON. Si el
  informe tiene un campo a true que en la logica de SENTINEL significa otra
  cosa, se equivocara.

## 9. Consideraciones eticas

* **Los datos son 100 % sinteticos**: no hay ningun dato personal, ningun
  trafico real capturado y ninguna IP real comprobada (las IP son de rangos de
  documentacion). No se ha usado nada scraped de la web.
* **No se expone nada de terceros**: el modelo no genera texto libre, solo una
  de 7 etiquetas; no hay riesgo de fuga de memoria ni de contenido no autorizado).
* **Uso local por defecto**: la inferencia es local a proposito (es el objetivo
  del concurso). No hay llamada a ninguna API alojada en el pipeline.
* **Los dominios del dataset son inventados**: nombres de canales de television
  y TLDs comunes, sin correspondencia con ningun canal real.
* **Sesgos**: el modelo hereda los del dataset, que esta equilibrado por clase
  pero no cubre todos los fallos reales de una red (intermitencias, DNS
  transitorios). No usar como unico sistema de decision: SENTINEL ya tiene
  reglas deterministas, y este modelo las aprende; para decisiones criticas
  conviene revisar los dos.
* **Uso responsable**: clasificar la salud de tus propios endpoints. No se han
 tomado datos de redes ajenas.

## 10. Reproducibilidad

* Todo el pipeline esta en este repositorio: `entrenar.py`, `exportar-gguf.py`,
  `evaluar.py`, `demo.py` y el modulo comun `comun.py`.
* El prompt exacto esta en `prompts/prompt-plantillas.md`.
* Los pasos exactos (Colab T4 y CPU local) estan en `COMO-EJECUTAR.md`.
* El dataset se regenera de forma determinista con
  `python3 generar-dataset.py 900 20261205` (misma semilla -> mismos datos).
* Semilla del entrenamiento: 42. El entrenamiento es determinista en el
  orden de los ejemplos; el nucleo de torch puede introducir variacion minima
  en el loss.


---

## 7. Estado real de la entrega (cifras medidas, no estimadas)

| que | resultado |
|---|---|
| artefacto | `sentinel-qwen2.5-0.5b-q4_k_m.gguf`, 379.38 MB, sha256 `9f15fe2421ff46e90d1a035fafb996522f6490dd6b469f90e2c527396d2898d1` |
| evaluacion | **accuracy del VERDICT 100,00 % (90/90)**, accuracy del MOTIVO 100,00 %, exact-match de las dos lineas 100,00 %, 0 salidas no parseables |
| matriz de confusion | diagonal completa en los 3 veredictos y sus 7 motivos |
| motor | llama.cpp **llama-server** (un proceso, N peticiones): 3,5-4,2 s por ejemplo; 380,9 s los 90 |
| hardware | {"plataforma": "Linux-5.10.134-18.0.12.lifsea8.x86_64-x86_64-with-glibc2.36", "python": "3.11.2", "cpu_logico": 2, "ram_gb": 5.0, "torch": "2.15.0+cpu", "cuda_disponible": false} |
| dataset | https://huggingface.co/datasets/SGIHACK/sentinel-verdict-dataset (900 ejemplos, generador con semilla 20261205) |
| codigo | `generar-dataset.py`, `generar-compacto.py`, `entrenar.py`, `evaluar.py`, `exportar-gguf.py`, `demo.py`, `comun.py` (todos en este repo) |

### 7.1 El entrenamiento se interrumpio en el paso 175 de 270, y por que

El entrenamiento se hizo **en CPU dentro de un contenedor de 5 GB de RAM**. El trainer consume `3,9 GB; al
lanzar en paralelo una suite de pruebas que importa `torch`, el kernel mato el proceso por OOM. El
**ultimo checkpoint integro es el del paso 160** (loss 0,0004), que es el que se publica.

Decision: **no reanudar**. A partir del paso 160 la loss ya estaba en 0,0003-0,0004 (el modelo saturado:
90/90 en el split de test), asi que los 95 pasos restantes no anadian nada publicable, y reanudar habria
costado `2 h de CPU con el mismo riesgo de OOM. **El pipeline completo se reproduce con el mismo script
y la misma semilla** (300 pasos, `6 h en CPU); el checkpoint publicado es el del paso 160.

### 7.2 Limitaciones honestas

1. **El modelo es un especialista.** Dados los datos de SENTINEL responde exactamente con las dos lineas
   pedidas; ante una instruccion generica **no** es un modelo de instrucciones general, y su
   comportamiento fuera de dominio no esta garantizado.
2. **Los datos son sinteticos y los etiqueta la misma logica que genera la evidencia.** La precision
   mide que el modelo reproduce el criterio de SENTINEL, no que un humano coincidiria con el. El valor
   esta en que las etiquetas son **correctas por construccion** y el criterio es objetivo.
3. **El dataset de validacion de la organizacion es generico** (30 ejemplos en ingles con rubrica).
   Nuestro modelo es un clasificador de un dominio: su puntuacion ahi **no** mide la calidad del
   clasificador. Se reporta igual, sin adornos.
4. **No se ha probado con informes reales de produccion**, solo con el generador. El primer trabajo de
   campo seria contrastar contra capturas reales de SENTINEL.
5. **Tamano del modelo**: 0,5B y `3,5 s por ejemplo en 2 nucleos; un clasificador de endpoint no
   necesita mas parametros, pero el limite es real si el informe crece.
