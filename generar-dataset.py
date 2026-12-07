#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generador del dataset para el Sovereign Intelligence Hackathon.

TAREA
    Dada la evidencia cruda que recoge SENTINEL de un endpoint (DNS, TLS, HTTP, HLS),
    clasificar el endpoint en VIVO / DEGRADADO / CAIDO y decir el motivo.

POR QUE LAS ETIQUETAS SON CORRECTAS POR CONSTRUCCION
    No se escriben a mano: se generan los informes y la etiqueta la calcula la PROPIA
    funcion veredicto() y motivo() de SENTINEL/sentinel.py. Si el criterio de la
    herramienta cambia, el dataset cambia con ella. Ademas el generador comprueba
    que el par (veredicto, motivo) que produce la herramienta es el esperado para
    cada estado sintetico, y aborta si no cuadra.

LO QUE NO VA EN EL ENTRENAMIENTO
    El informe que ve el modelo no incluye 'veredicto', 'motivo', 'razon' ni 'sha256':
    si fueran, la tarea seria copiar y pegar.
"""
import json
import os
import random
import sys
from datetime import datetime, timedelta, timezone

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(RAIZ, "SENTINEL"))

from sentinel import veredicto, motivo          # noqa: E402  (una sola fuente de verdad)

# --------------------------------------------------------------------- vocab
CANALES = [
    "canal9", "eltitular", "noticias24", "deportesur", "culturaviva", "animeplay",
    "classicatv", "hdlatino", "canalfutbol", "misterios", "vintagefilms", "kidsnetwork",
    "cinepremium", "documental", "musicauniversal", "radioestereo", "eluniversal",
    "telemundo", "visionmexico", "ruralmax", "telemedieval", "tiroalcentro",
    "boxeoazteca", "chambasport", "cookmaster", "historiasxv", "viajestv", "arcadia",
    "cosmosnet", "primerahora", "segundaedition", "paisaje", "humortv", "elbarrio",
    "tradiciontv", "modavision", "sportline", "natureview", "chefcentral", "indomable",
]
TLD = [".com.ar", ".mx", ".tv", ".live", ".net", ".io", ".co", ".cl", ".pe", ".ve"]
RUTAS_M3U8 = ["/live/index.m3u8", "/hls/{c}/master.m3u8", "/playlist.m3u8",
              "/stream.m3u8", "/hls/{c}/index.m3u8", "/v/{c}/master.m3u8"]
RUTAS_HTML = ["/", "/index.html", "/sala/{c}", "/home", "/player/{c}"]
RUTAS_JSON = ["/api/v1/status", "/api/health", "/status.json", "/api/playlist/{c}"]
AGENTES = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Mobile Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
]
IP_PUBLICOS = [
    "181.30.55.%d", "200.123.%d.%d", "190.2.14.%d", "189.44.10.%d", "170.231.%d.%d",
    "45.77.%d.%d", "104.21.%d.%d", "151.101.%d.%d",
]

# Fecha base FIJA: el dataset tiene que ser reproducible bit a bit, asi que
# nada puede depender de la hora en que se genera.
BASE_FECHA = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)

PLANTILLAS = [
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
]


def _ip(rnd):
    m = rnd.choice(IP_PUBLICOS)
    return m % tuple(rnd.randint(2, 250) for _ in range(m.count("%d")))


def _fecha(rnd):
    base = datetime(2026, 11, 1, tzinfo=timezone.utc)
    return (base + timedelta(seconds=rnd.randint(0, 30 * 86400))).isoformat().replace("+00:00", "Z")


def _http_ok(rnd, estado, tipo, url, final=None, ms=None):
    largo = str(rnd.randint(180, 900000)) if rnd.random() < 0.6 else None
    return {
        "ok": True,
        "estado": estado,
        "detalle": "HTTP %s, %s bytes" % (estado, largo or rnd.randint(180, 900000)),
        "ms_primer_byte": ms if ms is not None else rnd.randint(28, 2400),
        "tipo": tipo,
        "longitud": largo,
        "final": final or url,
    }


def _http_falla(rnd, url):
    modo = rnd.random()
    if modo < 0.45:
        estado = rnd.choice([400, 401, 403, 404, 410, 429, 500, 502, 503])
        return {
            "ok": False, "estado": estado,
            "detalle": "HTTP %s: %s" % (estado, rnd.choice(
                ["Forbidden", "Not Found", "Bad Gateway", "Service Unavailable",
                 "Unauthorized", "Gone", "Too Many Requests", "Internal Server Error"])),
            "ms_primer_byte": rnd.randint(30, 1800), "tipo": None,
            "longitud": None, "final": url,
        }
    return {
        "ok": False, "estado": None,
        "detalle": "fallo de red: %s" % rnd.choice([
            "timed out", "Connection reset by peer", "temporary failure in name resolution",
            "SSL: certificate verify failed", "Network is unreachable"]),
        "ms_primer_byte": rnd.randint(3000, 20000), "tipo": None,
        "longitud": None, "final": url,
    }


def _tls(rnd, esquema, modo):
    if esquema != "https":
        return {"ok": False, "detalle": "no aplica (no es https)",
                "expira": None, "dias_restantes": None}
    if modo == "falla":
        return {"ok": False,
                "detalle": "fallo TLS: %s" % rnd.choice([
                    "certificate verify failed: self signed certificate",
                    "certificate has expired", "SSLV3_ALERT_HANDSHAKE_FAILURE"]),
                "expira": None, "dias_restantes": None}
    dias = rnd.choice([3, 5, 6, 12, 40, 90, 120, 200, 365, 400])
    exp = (BASE_FECHA + timedelta(days=dias)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"ok": True, "detalle": "handshake ok, TLSv1.%d" % rnd.choice([2, 3]),
            "expira": exp, "dias_restantes": dias}


def _tls_sano(rnd, esquema, tls):
    """Fuerza un certificado en vigor (muchos dias) para que el unico fallo del
    ejemplo sea el que queremos clasificar."""
    if esquema != "https":
        return tls
    dias = rnd.choice([40, 90, 120, 200, 365, 400])
    tls = dict(tls)
    tls["dias_restantes"] = dias
    tls["expira"] = (BASE_FECHA + timedelta(days=dias)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return tls


def _hls(rnd, url, variante, estado):
    """estado: avanza | congelada | cerrada"""
    base = {
        "ok": False, "es_m3u8": True, "detalle": "", "variante": variante,
        "segmentos": 0, "avanza": None, "duracion": None, "target": None,
        "media_sequence": None, "ultimo_segmento": None,
        "ventana_antigua": None, "ventana_nueva": None, "espera_s": None,
        "primer_segmento": None, "edad_ultimo_segmento_s": None,
    }
    seg = rnd.randint(3, 9)
    target = rnd.choice([2, 4, 6, 8, 10])
    seq = rnd.randint(1000, 900000)
    if estado == "cerrada":
        base["segmentos"] = seg
        base["duracion"] = round(target * rnd.uniform(0.9, 1.0), 1)
        base["target"] = target
        base["media_sequence"] = seq
        base["detalle"] = "playlist cerrada (VOD, no es directo)"
        return base
    nombres = ["seg%d.ts" % (seq + i) for i in range(seg)]
    if variante:
        nombres = [n for n in nombres]
    ventana = nombres[-3:]
    if estado == "congelada":
        base["ventana_antigua"] = list(ventana)
        base["ventana_nueva"] = list(ventana)
        base["avanza"] = False
        base["detalle"] = ("la playlist NO avanza en %.0f s (secuencia %s, ultimo segmento %s sin cambios)"
                           % (float(target), seq, ventana[-1]))
        base["ok"] = False
    else:
        otros = ["seg%d.ts" % (seq + seg + i) for i in range(3)]
        base["ventana_antigua"] = list(ventana)
        base["ventana_nueva"] = list(otros)
        base["avanza"] = True
        base["detalle"] = ("la playlist avanza (secuencia %s -> %s, ultimo segmento %s -> %s)"
                           % (seq, seq + seg, ventana[-1], otros[-1]))
        base["ok"] = True
    base["segmentos"] = seg
    base["duracion"] = round(target * rnd.uniform(0.8, 1.0), 1)
    base["target"] = target
    base["media_sequence"] = seq
    base["ultimo_segmento"] = (variante or url).rsplit("/", 1)[0] + "/" + ventana[-1]
    base["espera_s"] = float(target)
    base["primer_segmento"] = {
        "url": base["ultimo_segmento"], "bytes": rnd.randint(2000, 900000),
        "etag": '"%x"' % rnd.getrandbits(32),
        "last_modified": _fecha(rnd),
        "content_length": str(rnd.randint(2000, 900000)),
        "ms": rnd.randint(10, 900),
    }
    return base


def generar_uno(rnd):
    """Devuelve (informe_completo, veredicto_esperado, motivo_esperado)."""
    estado = rnd.choices(
        ["vivo_hls", "vivo_web", "congelada", "cerrada", "tls_falla", "tls_caduca",
         "dns_falla", "http_falla"],
        weights=[28, 13, 13, 8, 6, 5, 12, 15])[0]

    esquema = rnd.choices(["https", "http"], weights=[88, 12])[0]
    if estado in ("tls_falla", "tls_caduca"):
        # el TLS solo existe en https: un http plano no puede tener un certificado caducado
        esquema = "https"
    canal = rnd.choice(CANALES)
    host = canal + rnd.choice(TLD)
    if rnd.random() < 0.12:
        host = "cdn%d.%s" % (rnd.randint(1, 99), rnd.choice(TLD))
    es_m3u8 = rnd.random() < 0.72
    ruta = rnd.choice(RUTAS_M3U8 if es_m3u8 else (RUTAS_HTML + RUTAS_JSON)).format(c=canal)
    url = "%s://%s%s" % (esquema, host, ruta)
    if rnd.random() < 0.08:
        url += "?token=%s" % "".join(rnd.choice("abcdef0123456789") for _ in range(16))

    dns_ok = estado != "dns_falla"
    dns = {"ok": dns_ok,
           "detalle": ("resuelve a %d direccion(es)" % rnd.randint(1, 4)) if dns_ok
                      else "no resuelve: %s" % rnd.choice(
                          ["[Errno -2] Name or service not known",
                           "[Errno -5] No address associated with hostname"]),
           "ip": sorted({_ip(rnd) for _ in range(rnd.randint(1, 3))}) if dns_ok else []}

    variante = None
    hls = {"ok": False, "es_m3u8": False, "detalle": "omitido"}
    if es_m3u8 and rnd.random() < 0.35:
        variante = "https://%s/hls/%s/720p.m3u8" % (host, canal)

    if estado == "dns_falla":
        http = _http_falla(rnd, url)
        tls = _tls(rnd, esquema, "falla")
        hls = {"ok": False, "es_m3u8": False, "detalle": "no se pudo descargar la playlist"}
    elif estado == "http_falla":
        http = _http_falla(rnd, url)
        tls = _tls(rnd, esquema, "falla")
        hls = {"ok": False, "es_m3u8": False, "detalle": "no se pudo descargar la playlist"}
    elif estado == "tls_falla":
        http = _http_ok(rnd, 200, "application/vnd.apple.mpegurl" if es_m3u8 else "text/html", url)
        tls = _tls(rnd, esquema, "falla")
        if es_m3u8:
            hls = _hls(rnd, url, variante, "avanza")
    elif estado == "tls_caduca":
        http = _http_ok(rnd, 200, "application/vnd.apple.mpegurl" if es_m3u8 else "text/html", url)
        tls = _tls(rnd, esquema, "ok")
        tls["dias_restantes"] = rnd.choice([1, 2, 3, 5, 6])
        if es_m3u8:
            hls = _hls(rnd, url, variante, "avanza")
    elif estado == "vivo_hls":
        http = _http_ok(rnd, 200, "application/vnd.apple.mpegurl", url)
        tls = _tls_sano(rnd, esquema, _tls(rnd, esquema, "ok"))
        hls = _hls(rnd, url, variante, "avanza")
    elif estado == "congelada":
        http = _http_ok(rnd, 200, "application/vnd.apple.mpegurl", url)
        tls = _tls_sano(rnd, esquema, _tls(rnd, esquema, "ok"))
        hls = _hls(rnd, url, variante, "congelada")
    elif estado == "cerrada":
        http = _http_ok(rnd, 200, "application/vnd.apple.mpegurl", url)
        tls = _tls_sano(rnd, esquema, _tls(rnd, esquema, "ok"))
        hls = _hls(rnd, url, variante, "cerrada")
    else:  # vivo_web
        http = _http_ok(rnd, 200,
                        rnd.choice(["text/html; charset=utf-8", "application/json",
                                    "text/html", "application/xml"]), url)
        tls = _tls_sano(rnd, esquema, _tls(rnd, esquema, "ok"))

    informe = {
        "herramienta": "SENTINEL/1.2",
        "url": url,
        "fecha_utc": _fecha(rnd),
        "dns": dns,
        "tls": tls,
        "http": http,
        "hls": hls,
    }
    v = veredicto(dns, tls, http, hls)
    m = motivo(dns, tls, http, hls)
    return informe, v[0], m, estado


ESPERADOS = {
    "vivo_hls": ("VIVO", "EL_ENDPOINT_ESTA_SANO"),
    "vivo_web": ("VIVO", "EL_ENDPOINT_ESTA_SANO"),
    "congelada": ("DEGRADADO", "LA_PLAYLIST_NO_AVANZA"),
    "cerrada": ("DEGRADADO", "PLAYLIST_CERRADA_NO_ES_DIRECTO"),
    "tls_falla": ("DEGRADADO", "EL_CERTIFICADO_TLS_FALLA"),
    "tls_caduca": ("DEGRADADO", "EL_CERTIFICADO_TLS_CADUCA_PRONTO"),
    "dns_falla": ("CAIDO", "EL_DOMINIO_NO_RESUELVE"),
    "http_falla": ("CAIDO", "ERROR_DE_RED_O_HTTP"),
}


def construir_prompt(rnd, informe):
    ev = {k: informe[k] for k in ("herramienta", "url", "fecha_utc", "dns", "tls", "http", "hls")}
    # el orden de las claves varia: el modelo no debe depender de el
    items = list(ev.items())
    rnd.shuffle(items)
    cuerpo = json.dumps(dict(items), indent=2, ensure_ascii=False)
    return rnd.choice(PLANTILLAS).format(json=cuerpo)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    semilla = int(sys.argv[2]) if len(sys.argv) > 2 else 20261205
    rnd = random.Random(semilla)
    destino = os.path.join(AQUI, "datos")
    os.makedirs(destino, exist_ok=True)

    filas = []
    while len(filas) < n:
        informe, v, m, estado = generar_uno(rnd)
        exp = ESPERADOS[estado]
        if (v, m) != exp:
            raise SystemExit(
                "INCONSISTENCIA: el estado sintetico '%s' produjo (%s, %s) y se esperaba %s"
                % (estado, v, m, exp))
        filas.append({
            "prompt": construir_prompt(rnd, informe),
            "completion": "VERDICT: %s\nMOTIVO: %s" % (v, m),
            "veredicto": v,
            "motivo": m,
            "estado": estado,
        })

    rnd.shuffle(filas)
    corte_tr = int(n * 0.80)
    corte_va = int(n * 0.90)
    partes = {
        "train.jsonl": filas[:corte_tr],
        "val.jsonl": filas[corte_tr:corte_va],
        "test.jsonl": filas[corte_va:],       # jamas se entrena
    }
    for nombre, datos in partes.items():
        with open(os.path.join(destino, nombre), "w", encoding="utf-8") as f:
            for fila in datos:
                f.write(json.dumps(fila, ensure_ascii=False) + "\n")

    from collections import Counter
    dist = Counter((f["veredicto"], f["motivo"]) for f in filas)
    print("Dataset generado en", destino)
    for nombre, datos in partes.items():
        print("  %-12s %4d ejemplos" % (nombre, len(datos)))
    print("\nDistribucion (total %d):" % len(filas))
    for (v, m), c in sorted(dist.items(), key=lambda kv: -kv[1]):
        print("  %-12s %-32s %4d  (%.1f%%)" % (v, m, c, 100.0 * c / len(filas)))
    with open(os.path.join(destino, "DISTRIBUCION.txt"), "w", encoding="utf-8") as f:
        for (v, m), c in sorted(dist.items(), key=lambda kv: -kv[1]):
            f.write("%s\t%s\t%d\n" % (v, m, c))


if __name__ == "__main__":
    main()
