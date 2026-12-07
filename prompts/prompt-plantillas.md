# Prompt de sistema y plantillas exactas

Generado a partir de `comun.py` (fuente de verdad). Este fichero es el que
cita la seccion de reproducibilidad del brief.


## 1. Prompt de sistema


Es el mensaje `system` del chat de Qwen. Va SIEMPRE, en training, en
evaluacion y en la demo.


```text
Eres el clasificador de SENTINEL. Recibes el informe JSON de una comprobacion de salud de un endpoint de streaming y decides su estado.
Responde EXACTAMENTE con dos lineas y nada mas:
VERDICT: <VIVO|DEGRADADO|CAIDO>
MOTIVO: <MOTIVO>
Motivos validos: EL_ENDPOINT_ESTA_SANO, LA_PLAYLIST_NO_AVANZA, PLAYLIST_CERRADA_NO_ES_DIRECTO, EL_CERTIFICADO_TLS_FALLA, EL_CERTIFICADO_TLS_CADUCA_PRONTO, EL_DOMINIO_NO_RESUELVE, ERROR_DE_RED_O_HTTP.
Criterio: si el DNS no resuelve es CAIDO; si la peticion HTTP falla es CAIDO; si el certificado TLS falla o caduca en menos de 7 dias es DEGRADADO; si la playlist no avanza o esta cerrada es DEGRADADO; en cualquier otro caso es VIVO.
```


## 2. Formato de chat


El texto que se le pasa al modelo es exactamente este (chat template de
Qwen2.5):


```text
<|im_start|>system
{prompt de sistema}
<|im_end|>
<|im_start|>user
{prompt de usuario}
<|im_end|>
<|im_start|>assistant
```


La respuesta que se entrena (y que se espera) es exactamente:


```text
VERDICT: <VIVO|DEGRADADO|CAIDO>
MOTIVO: <MOTIVO>
<|im_end|>
```


El `
` entre las dos lineas es real. El `<|im_end|>` se anade al
entrenar (es el `eos_token` del tokenizador).


## 3. Plantillas del prompt de usuario


Son las 5 plantillas de `comun.PLANTILLAS` (las mismas que usa
`generar-dataset.py`). El dataset reparte los ejemplos entre ellas; el
modelo tiene que ser robusto al formato.


### Plantilla 1


```text
### Informe de SENTINEL

{INFORME_JSON}

### Tarea
Clasifica el endpoint a partir de la evidencia y responde con dos lineas: VERDICT (VIVO, DEGRADADO o CAIDO) y MOTIVO.

### Respuesta

```


### Plantilla 2


```text
Analiza este informe de verificacion de un endpoint y decide si el servicio esta vivo, degradado o caido.

Informe:
{INFORME_JSON}

Veredicto y motivo:

```


### Plantilla 3


```text
Estos son los datos crudos de una comprobacion de salud de un endpoint de streaming.

{INFORME_JSON}

Clasificacion:

```


### Plantilla 4


```text
{INFORME_JSON}

Veredicto:

```


### Plantilla 5


```text
Lee el informe JSON de SENTINEL y responde con VERDICT (VIVO, DEGRADADO o CAIDO) y MOTIVO.

Informe:
{INFORME_JSON}

Respuesta:

```


## 4. Como se arma el prompt de usuario


1. Se toma el informe JSON de SENTINEL y se le quitan las claves que
   son la respuesta: `veredicto`, `motivo`, `razon`, `sha256` (y las que
   empiezan por `_`). Si se dejaran, la tarea seria copiar y pegar.
2. Se conservan solo las claves de evidencia, en este orden canonico:
   `herramienta`, `url`, `fecha_utc`, `dns`, `tls`, `http`, `hls`.
   En el dataset el orden se baraja a proposito, para que el modelo no
   dependa de el.
3. Se serializa con `json.dumps(..., indent=2, ensure_ascii=False)`.
4. Se mete el JSON en una de las 5 plantillas (en el dataset se elige al
   azar; en la demo se usa la plantilla 1 de forma determinista).

El codigo esta en `comun.construir_prompt()`.


## 5. Enmascarado del loss


Se entrena SOLO sobre los tokens de la respuesta. Los tokens del prompt
van con `label = -100`. Codigo en `comun.formatear_ejemplo()`.


```python
input_ids = ids_prompt + ids_comp
labels    = [-100] * len(ids_prompt) + list(ids_comp)
```


## 6. Clases (7)


| veredicto | motivo |
|---|---|
| VIVO | EL_ENDPOINT_ESTA_SANO |
| DEGRADADO | LA_PLAYLIST_NO_AVANZA |
| DEGRADADO | PLAYLIST_CERRADA_NO_ES_DIRECTO |
| DEGRADADO | EL_CERTIFICADO_TLS_FALLA |
| DEGRADADO | EL_CERTIFICADO_TLS_CADUCA_PRONTO |
| CAIDO | EL_DOMINIO_NO_RESUELVE |
| CAIDO | ERROR_DE_RED_O_HTTP |
