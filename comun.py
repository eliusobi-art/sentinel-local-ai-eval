#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modulo comun del pipeline del Sovereign Intelligence Hackathon (SGIHACK).

Este modulo es la UNICA fuente de verdad para:
  * las 7 clases (veredicto, motivo),
  * el prompt de sistema,
  * las plantillas de prompt (las mismas que usa generar-dataset.py),
  * el armado del texto de chat para Qwen,
  * el enmascarado (loss solo sobre la respuesta),
  * el parseo de la salida del modelo.

IMPORTANTE: entrenamiento, evaluacion y demo usan TODOS este modulo. Si el
prompt se armara de dos maneras distintas, las cifras de la evaluacion no
servirian de nada.

Solo depende de la biblioteca estandar. El tokenizer se pasa como argumento
para que este modulo se pueda importar sin transformers instalado.
"""

from __future__ import annotations

import json
import os
import random
import re

# ------------------------------------------------------------------ rutas
AQUI = os.path.dirname(os.path.abspath(__file__))
DIR_DATOS = os.path.join(AQUI, "datos")
DIR_SALIDA = os.path.join(AQUI, "salida")

MODELO_BASE = "Qwen/Qwen2.5-0.5B-Instruct"

# ----------------------------------------------------------- clases / etiquetas
VERDICTOS = ("VIVO", "DEGRADADO", "CAIDO")

MOTIVOS = (
    "EL_ENDPOINT_ESTA_SANO",
    "LA_PLAYLIST_NO_AVANZA",
    "PLAYLIST_CERRADA_NO_ES_DIRECTO",
    "EL_CERTIFICADO_TLS_FALLA",
    "EL_CERTIFICADO_TLS_CADUCA_PRONTO",
    "EL_DOMINIO_NO_RESUELVE",
    "ERROR_DE_RED_O_HTTP",
)

# Las 7 clases del problema, en el orden en que se muestran en la confusion.
CLASES = (
    ("VIVO", "EL_ENDPOINT_ESTA_SANO"),
    ("DEGRADADO", "LA_PLAYLIST_NO_AVANZA"),
    ("DEGRADADO", "PLAYLIST_CERRADA_NO_ES_DIRECTO"),
    ("DEGRADADO", "EL_CERTIFICADO_TLS_FALLA"),
    ("DEGRADADO", "EL_CERTIFICADO_TLS_CADUCA_PRONTO"),
    ("CAIDO", "EL_DOMINIO_NO_RESUELVE"),
    ("CAIDO", "ERROR_DE_RED_O_HTTP"),
)

# Claves del informe de SENTINEL que NUNCA se pasan al modelo: si entraran,
# la tarea seria copiar y pegar en vez de clasificar.
CLAVES_SOLEADAS = ("veredicto", "motivo", "razon", "sha256")
CLAVES_INFORME = ("herramienta", "url", "fecha_utc", "dns", "tls", "http", "hls")

# --------------------------------------------------------------- prompt sistema
SISTEMA = (
    "Eres el clasificador de SENTINEL. Recibes el informe JSON de una comprobacion "
    "de salud de un endpoint de streaming y decides su estado.\n"
    "Responde EXACTAMENTE con dos lineas y nada mas:\n"
    "VERDICT: <VIVO|DEGRADADO|CAIDO>\n"
    "MOTIVO: <MOTIVO>\n"
    "Motivos validos: EL_ENDPOINT_ESTA_SANO, LA_PLAYLIST_NO_AVANZA, "
    "PLAYLIST_CERRADA_NO_ES_DIRECTO, EL_CERTIFICADO_TLS_FALLA, "
    "EL_CERTIFICADO_TLS_CADUCA_PRONTO, EL_DOMINIO_NO_RESUELVE, ERROR_DE_RED_O_HTTP.\n"
    "Criterio: si el DNS no resuelve es CAIDO; si la peticion HTTP falla es CAIDO; "
    "si el certificado TLS falla o caduca en menos de 7 dias es DEGRADADO; si la "
    "playlist no avanza o esta cerrada es DEGRADADO; en cualquier otro caso es VIVO."
)

# --------------------------------------------------- plantillas de prompt (5)
# Las mismas que generar-dataset.py: el modelo debe ser robusto al formato.
PLANTILLAS = (
    "### Informe de SENTINEL\n\n{json}\n\n### Tarea\n"
    "Clasifica el endpoint a partir de la evidencia y responde con dos lineas: "
    "VERDICT (VIVO, DEGRADADO o CAIDO) y MOTIVO.\n\n### Respuesta\n",

    "Analiza este informe de verificacion de un endpoint y decide si el servicio esta "
    "vivo, degradado o caido.\n\nInforme:\n{json}\n\nVeredicto y motivo:\n",

    "Estos son los datos crudos de una comprobacion de salud de un endpoint de "
    "streaming.\n\n{json}\n\nClasificacion:\n",

    "{json}\n\nVeredicto:\n",

    "Lee el informe JSON de SENTINEL y responde con VERDICT (VIVO, DEGRADADO o CAIDO) "
    "y MOTIVO.\n\nInforme:\n{json}\n\nRespuesta:\n",
)


# ------------------------------------------------------------------ dataset
def cargar_jsonl(ruta):
    """Lee un .jsonl y devuelve la lista de filas."""
    filas = []
    with open(ruta, "r", encoding="utf-8") as f:
        for num, linea in enumerate(f, 1):
            linea = linea.strip()
            if not linea:
                continue
            try:
                filas.append(json.loads(linea))
            except json.JSONDecodeError as exc:
                raise ValueError("%s linea %d: JSON invalido (%s)" % (ruta, num, exc))
    return filas


def cargar_split(nombre="test", dir_datos=DIR_DATOS):
    """Carga train/val/test desde el directorio de datos."""
    ruta = os.path.join(dir_datos, nombre + ".jsonl")
    if not os.path.exists(ruta):
        raise FileNotFoundError("no existe el split %s (%s)" % (nombre, ruta))
    return cargar_jsonl(ruta)


def distribucion(filas):
    """Cuenta (veredicto, motivo) -> n. Ignora las filas sin etiqueta."""
    from collections import Counter
    c = Counter()
    for fila in filas:
        v = fila.get("veredicto")
        m = fila.get("motivo")
        if v and m:
            c[(v, m)] += 1
    return c


# ------------------------------------------------------------------ informes
def limpiar_informe(informe):
    """Quita del informe las claves que son la respuesta (veredicto, motivo...).

    Tambien quita '_cuerpo', que SENTINEL usa internamente para pasar la
    playlist descargada y no forma parte del informe JSON.
    """
    limpio = {}
    for k, v in informe.items():
        if k in CLAVES_SOLEADAS or k.startswith("_"):
            continue
        limpio[k] = v
    return limpio


def construir_prompt(informe, plantilla=None, rng=None):
    """Arma el prompt de usuario a partir de un informe de SENTINEL.

    Reproduce exactamente lo que hace generar-dataset.py:
      * se queda con las claves de evidencia,
      * las baraja (el modelo no debe depender del orden),
      * serializa con indent=2 y ensure_ascii=False,
      * mete el JSON en una de las 5 plantillas.

    rng=None -> orden canonico y primera plantilla (determinista, para la demo).
    """
    ev = {k: informe[k] for k in CLAVES_INFORME if k in informe}
    items = list(ev.items())
    if rng is not None:
        rng.shuffle(items)
    cuerpo = json.dumps(dict(items), indent=2, ensure_ascii=False)
    if plantilla is None:
        plantilla = rng.choice(PLANTILLAS) if rng is not None else PLANTILLAS[0]
    return plantilla.format(json=cuerpo)


def extraer_informe(prompt):
    """Saca el informe JSON de dentro de un prompt ya armado.

    Se usa para los ejemplos de la demo: el dataset guarda el prompt, no el
    informe suelto, asi que hay que recuperarlo.
    """
    inicio = prompt.find("{")
    if inicio < 0:
        raise ValueError("el prompt no contiene un bloque JSON")
    profundidad = 0
    en_cadena = False
    escapes = False
    for i in range(inicio, len(prompt)):
        c = prompt[i]
        if en_cadena:
            if escapes:
                escapes = False
            elif c == "\\":
                escapes = True
            elif c == '"':
                en_cadena = False
            continue
        if c == '"':
            en_cadena = True
        elif c == "{":
            profundidad += 1
        elif c == "}":
            profundidad -= 1
            if profundidad == 0:
                return json.loads(prompt[inicio:i + 1])
    raise ValueError("el bloque JSON del prompt no esta balanceado")


# --------------------------------------------------------------- chat / tokens
def texto_prompt(tokenizer, prompt, sistema=SISTEMA):
    """Texto del chat hasta el punto donde el modelo debe empezar a responder."""
    mensajes = [
        {"role": "system", "content": sistema},
        {"role": "user", "content": prompt},
    ]
    return tokenizer.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True)


def formatear_ejemplo(tokenizer, prompt, completion, sistema=SISTEMA, max_seq_len=None):
    """Devuelve (input_ids, labels, n_truncado).

    LOSS SOLO SOBRE LA RESPUESTA: los tokens del prompt van con label -100.
    Es lo que hace que el modelo aprenda a responder y no a memorizar el
    informe; si se entrena sobre el prompt entero, el gradiente se diluye mucho
    (la mayoria de los tokens son JSON que ya sabe escribir).
    """
    prompt_txt = texto_prompt(tokenizer, prompt, sistema)
    ids_prompt = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
    ids_comp = tokenizer(completion + tokenizer.eos_token, add_special_tokens=False)["input_ids"]

    truncado = 0
    if max_seq_len and (len(ids_prompt) + len(ids_comp)) > max_seq_len:
        # Recortamos por la IZQUIERDA del prompt: lo que se pierde es contexto
        # del informe, pero la respuesta (lo que se entrena) se conserva entera.
        # OJO: lo que se pierde es el PRINCIPIO del JSON, y ahi esta a veces el
        # bloque 'dns' (senal de CAIDO). Por eso se avisa en entrenar.py y se
        # recomienda --max-seq-len 1024, que con estos datos no recorta nada.
        exceso = (len(ids_prompt) + len(ids_comp)) - max_seq_len
        ids_prompt = ids_prompt[exceso:]
        truncado = 1
        if len(ids_comp) > max_seq_len:
            # Caso limite: la respuesta sola no cabe. Se recorta por la izquierda
            # (se pierde el "VERDICT:" antes que el motivo).
            ids_comp = ids_comp[-max_seq_len:]
            truncado = 2

    input_ids = ids_prompt + ids_comp
    labels = [-100] * len(ids_prompt) + list(ids_comp)
    return input_ids, labels, truncado


# ------------------------------------------------------------------- salida
_RE_VERDICT = re.compile(r"VERDICT\s*:\s*(VIVO|DEGRADADO|CAIDO)", re.IGNORECASE)
_RE_MOTIVO = re.compile(r"MOTIVO\s*:\s*([A-Z0-9_]+)", re.IGNORECASE)


def parsear_salida(texto):
    """Extrae (veredicto, motivo) de lo que genera el modelo.

    Devuelve (veredicto, motivo, texto_limpio) con None en lo que no se entienda.
    """
    if texto is None:
        return None, None, ""
    m_ver = _RE_VERDICT.search(texto)
    m_mot = _RE_MOTIVO.search(texto)
    veredicto = m_ver.group(1).upper() if m_ver else None
    motivo = m_mot.group(1).upper() if m_mot else None
    if motivo is not None and motivo not in MOTIVOS:
        motivo = None
    return veredicto, motivo, texto


def limpiar_salida(texto):
    """Se queda solo con las dos lineas de la respuesta (para guardar/repetir)."""
    veredicto, motivo, _ = parsear_salida(texto)
    if veredicto is None and motivo is None:
        return (texto or "").strip()
    partes = []
    if veredicto:
        partes.append("VERDICT: %s" % veredicto)
    if motivo:
        partes.append("MOTIVO: %s" % motivo)
    return "\n".join(partes)


def clase_de(veredicto, motivo):
    """Devuelve la etiqueta de clase (v, m) o None si no es valida."""
    if veredicto in VERDICTOS and motivo in MOTIVOS:
        return (veredicto, motivo)
    return None


# ------------------------------------------------------------------ utilidades
def sha256_fichero(ruta, bloque=1 << 20):
    """sha256 de un fichero, en hexadecimal."""
    import hashlib
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while True:
            datos = f.read(bloque)
            if not datos:
                break
            h.update(datos)
    return h.hexdigest()


def tamano_mb(ruta):
    """Tamano del fichero en MB (MB decimal, como usa el brief)."""
    return os.path.getsize(ruta) / (1024.0 * 1024.0)


def hardware():
    """Descripcion del hardware donde se esta corriendo."""
    import platform
    info = {
        "plataforma": platform.platform(),
        "python": platform.python_version(),
        "cpu_logico": os.cpu_count(),
    }
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for linea in f:
                if linea.startswith("MemTotal"):
                    kb = int(linea.split()[1])
                    info["ram_gb"] = round(kb / 1024.0 / 1024.0, 2)
                    break
    except OSError:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_disponible"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memoria_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    except Exception:
        info["torch"] = None
        info["cuda_disponible"] = False
    return info


def asegurar_dir(ruta):
    if ruta and not os.path.isdir(ruta):
        os.makedirs(ruta, exist_ok=True)
    return ruta
