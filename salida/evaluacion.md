# Evaluacion del modelo SENTINEL (Qwen2.5-0.5B-Instruct + LoRA)

**Modo:** `real` -- Cifras reales del modelo sobre el split de test

| campo | valor |
|---|---|
| split | `test` |
| fichero | `/run/csi/mount-root/nas/eab0d61a99b6696edb3d2aff87b585e8/output/cripto/hackathon-sgihack/datos/compacto/test.jsonl` |
| modelo | `salida/sentinel-qwen2.5-0.5b-q4_k_m.gguf` |
| motor | `llama-server` |
| ejemplos | 90 |
| tiempo total | 380.9 s |
| hardware | Linux-5.10.134-18.0.12.lifsea8.x86_64-x86_64-with-glibc2.36 |

## Cifras

| metrica | valor |
|---|---|
| **accuracy del VERDICT** (principal) | **100.00%** (90/90) |
| exact-match VERDICT + MOTIVO | 100.00% |
| accuracy del MOTIVO | 100.00% |
| salidas no parseables | 0 |

## Matriz de confusion (3 veredictos)

| real / pred | VIVO | DEGRADADO | CAIDO | SIN_PARCER |
|---|---|---|---|---|
| **VIVO** | 32 | 0 | 0 | 0 |
| **DEGRADADO** | 0 | 35 | 0 | 0 |
| **CAIDO** | 0 | 0 | 23 | 0 |
| **SIN_PARCER** | 0 | 0 | 0 | 0 |

## Matriz de confusion (7 clases veredicto/motivo)

| real / pred | VIVO/EL_ENDPOINT_ESTA_SANO | DEGRADADO/LA_PLAYLIST_NO_AVANZA | DEGRADADO/PLAYLIST_CERRADA_NO_ES_DIRECTO | DEGRADADO/EL_CERTIFICADO_TLS_FALLA | DEGRADADO/EL_CERTIFICADO_TLS_CADUCA_PRONTO | CAIDO/EL_DOMINIO_NO_RESUELVE | CAIDO/ERROR_DE_RED_O_HTTP | SIN_PARCER/SIN_PARCER |
|---|---|---|---|---|---|---|---|---|
| **VIVO/EL_ENDPOINT_ESTA_SANO** | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **DEGRADADO/LA_PLAYLIST_NO_AVANZA** | 0 | 15 | 0 | 0 | 0 | 0 | 0 | 0 |
| **DEGRADADO/PLAYLIST_CERRADA_NO_ES_DIRECTO** | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| **DEGRADADO/EL_CERTIFICADO_TLS_FALLA** | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 0 |
| **DEGRADADO/EL_CERTIFICADO_TLS_CADUCA_PRONTO** | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 |
| **CAIDO/EL_DOMINIO_NO_RESUELVE** | 0 | 0 | 0 | 0 | 0 | 12 | 0 | 0 |
| **CAIDO/ERROR_DE_RED_O_HTTP** | 0 | 0 | 0 | 0 | 0 | 0 | 11 | 0 |
| **SIN_PARCER/SIN_PARCER** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Precision / recall / F1 por veredicto

| clase | precision | recall | F1 | support |
|---|---|---|---|---|
| VIVO | 1.000 | 1.000 | 1.000 | 32 |
| DEGRADADO | 1.000 | 1.000 | 1.000 | 35 |
| CAIDO | 1.000 | 1.000 | 1.000 | 23 |

## Precision / recall / F1 por clase (veredicto/motivo)

| clase | precision | recall | F1 | support |
|---|---|---|---|---|
| VIVO/EL_ENDPOINT_ESTA_SANO | 1.000 | 1.000 | 1.000 | 32 |
| DEGRADADO/LA_PLAYLIST_NO_AVANZA | 1.000 | 1.000 | 1.000 | 15 |
| DEGRADADO/PLAYLIST_CERRADA_NO_ES_DIRECTO | 1.000 | 1.000 | 1.000 | 4 |
| DEGRADADO/EL_CERTIFICADO_TLS_FALLA | 1.000 | 1.000 | 1.000 | 12 |
| DEGRADADO/EL_CERTIFICADO_TLS_CADUCA_PRONTO | 1.000 | 1.000 | 1.000 | 4 |
| CAIDO/EL_DOMINIO_NO_RESUELVE | 1.000 | 1.000 | 1.000 | 12 |
| CAIDO/ERROR_DE_RED_O_HTTP | 1.000 | 1.000 | 1.000 | 11 |

## Muestras de salida

### Ejemplo 1

- esperado: `VERDICT: DEGRADADO / MOTIVO: EL_CERTIFICADO_TLS_FALLA`
- generado:

~~~
VERDICT: DEGRADADO
MOTIVO: EL_CERTIFICADO_TLS_FALLA
~~~
### Ejemplo 2

- esperado: `VERDICT: DEGRADADO / MOTIVO: LA_PLAYLIST_NO_AVANZA`
- generado:

~~~
VERDICT: DEGRADADO
MOTIVO: LA_PLAYLIST_NO_AVANZA
~~~
### Ejemplo 3

- esperado: `VERDICT: VIVO / MOTIVO: EL_ENDPOINT_ESTA_SANO`
- generado:

~~~
VERDICT: VIVO
MOTIVO: EL_ENDPOINT_ESTA_SANO
~~~
### Ejemplo 4

- esperado: `VERDICT: VIVO / MOTIVO: EL_ENDPOINT_ESTA_SANO`
- generado:

~~~
VERDICT: VIVO
MOTIVO: EL_ENDPOINT_ESTA_SANO
~~~
### Ejemplo 5

- esperado: `VERDICT: CAIDO / MOTIVO: ERROR_DE_RED_O_HTTP`
- generado:

~~~
VERDICT: CAIDO
MOTIVO: ERROR_DE_RED_O_HTTP
~~~
