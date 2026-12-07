#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluar.py -- evaluacion del modelo sobre datos/test.jsonl (nunca visto en
entrenamiento).

Metricas:
  * accuracy del VERDICT        (metrica principal del brief)
  * exact-match VERDICT + MOTIVO
  * accuracy del MOTIVO
  * matriz de confusion por clase (las 7) y por veredicto (las 3)
  * precision / recall / F1 por clase

Inferencia:
  * llama.cpp (llama-server o llama-cli) si hay un GGUF disponible;
  * transformers + LoRA si no;
  * --mock para validar el codigo de metricas sin modelo (oraculo o aleatorio).

El prompt se arma con comun.py, el MISMO modulo que usa el entrenamiento:
si no, las cifras no dirian nada.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import comun  # noqa: E402
import inferencia  # noqa: E402

# Chat template de Qwen2.5 como red de seguridad: si no hay transformers
# instalado, se arma el texto a mano (es el mismo que usa el tokenizer).
FALLBACK_CHAT = ("<|im_start|>system\n{sistema}<|im_end|>\n"
                 "<|im_start|>user\n{usuario}<|im_end|>\n"
                 "<|im_start|>assistant\n")

# Etiqueta para las salidas que no se han podido parsear.
SIN = ("SIN_PARCER", "SIN_PARCER")
SIN_V = "SIN_PARCER"


def log(msg):
    print("[evaluar] %s" % msg, flush=True)


def construir_textos(filas, tokenizer=None):
    """Devuelve la lista de textos de prompt (tal y como se entrenaron)."""
    textos = []
    for fila in filas:
        prompt = fila["prompt"]
        if tokenizer is not None:
            texto = comun.texto_prompt(tokenizer, prompt, comun.SISTEMA)
        else:
            texto = FALLBACK_CHAT.format(sistema=comun.SISTEMA, usuario=prompt)
        textos.append(texto)
    return textos


def cargar_tokenizer(modelo_base):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(modelo_base)
    except Exception as exc:
        log("no se pudo cargar el tokenizer (%s); se usa el chat template de respaldo"
            % exc)
        return None


# ------------------------------------------------------------- metricas
def clave_texto(clave):
    """Convierte una clave (veredicto, motivo) en texto 'VERDICT/MOTIVO'."""
    if isinstance(clave, (tuple, list)):
        return "/".join(str(x) for x in clave)
    return str(clave)


def json_limpio(obj):
    """Prepara el objeto para json.dump: las claves tupla no son validas en JSON."""
    if isinstance(obj, dict):
        return {clave_texto(k): json_limpio(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_limpio(v) for v in obj]
    return obj


def matriz_confusion(real, pred, etiquetas):
    """Matriz donde filas = real y columnas = predicho."""
    m = {e: {p: 0 for p in etiquetas} for e in etiquetas}
    for r, p in zip(real, pred):
        if r in m and p in m:
            m[r][p] += 1
    return m


def prf(real, pred, etiquetas):
    """Precision, recall y F1 por etiqueta."""
    filas = {}
    for e in etiquetas:
        tp = sum(1 for r, p in zip(real, pred) if r == e and p == e)
        fp = sum(1 for r, p in zip(real, pred) if r != e and p == e)
        fn = sum(1 for r, p in zip(real, pred) if r == e and p != e)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        filas[e] = {"precision": round(precision, 4), "recall": round(recall, 4),
                    "f1": round(f1, 4), "support": tp + fn}
    return filas


# --------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Evalua el modelo sobre el split de test",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--datos", default=comun.DIR_DATOS)
    p.add_argument("--salida", default=comun.DIR_SALIDA)
    p.add_argument("--split", default="test", help="split a evaluar")
    p.add_argument("--gguf", default=os.path.join(comun.DIR_SALIDA,
                                                  "sentinel-qwen2.5-0.5b-q4_k_m.gguf"),
                   help="GGUF cuantizado a evaluar")
    p.add_argument("--modelo", default=comun.MODELO_BASE, help="modelo base (fallback)")
    p.add_argument("--adapter", default=os.path.join(comun.DIR_SALIDA, "adapter"))
    p.add_argument("--motor", default="auto", help="auto|llama-server|llama-cli|transformers")
    p.add_argument("--limit", type=int, default=0, help="evaluar solo N ejemplos (0 = todos)")
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--puerto", type=int, default=8123)
    p.add_argument("--threads", type=int, default=0, help="0 = todos los nucleos")
    p.add_argument("--mock", choices=["oraculo", "aleatorio"], default=None,
                   help="evalua sin modelo (valida el codigo de metricas)")
    p.add_argument("--sufijo", default="", help="sufijo para los ficheros de salida")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    inicio = time.time()

    filas = comun.cargar_split(args.split, args.datos)
    if args.limit:
        filas = filas[:args.limit]
    log("evaluando %d ejemplos del split '%s'" % (len(filas), args.split))

    # ------------------------------------------------------------- motor
    motor = None
    tokenizer = None
    modo = "real"
    if args.mock == "oraculo":
        modo = "mock-oraculo"
        log("MODO MOCK (oraculo): las cifras NO son del modelo, solo validan el codigo")
    elif args.mock == "aleatorio":
        modo = "mock-aleatorio"
        log("MODO MOCK (aleatorio): las cifras NO son del modelo")
    else:
        tokenizer = cargar_tokenizer(args.modelo)
        disponibles = inferencia.motores_disponibles(args.gguf, args.modelo, args.adapter)
        log("motores disponibles: %s" % (", ".join(disponibles) or "ninguno"))
        motor = inferencia.crear_motor(
            motor=args.motor,
            gguf=args.gguf if os.path.exists(args.gguf) else None,
            modelo_base=args.modelo, adapter=args.adapter,
            max_tokens=args.max_tokens,
            n_threads=args.threads or None, puerto=args.puerto)
        log("motor: %s" % motor.nombre)

    textos = construir_textos(filas, tokenizer)

    # --------------------------------------------------------- predicciones
    rng = random.Random(1234)
    predicciones = []
    muestras = []
    n_parse_fallo = 0
    for i, (fila, texto) in enumerate(zip(filas, textos)):
        t0 = time.time()
        if args.mock == "oraculo":
            generado = "VERDICT: %s\nMOTIVO: %s" % (fila["veredicto"], fila["motivo"])
        elif args.mock == "aleatorio":
            generado = "VERDICT: %s\nMOTIVO: %s" % (
                rng.choice(comun.VERDICTOS), rng.choice(comun.MOTIVOS))
        else:
            generado = motor.generar(texto)
        dt = time.time() - t0
        v, m, _ = comun.parsear_salida(generado)
        if v is None or m is None:
            n_parse_fallo += 1
        predicciones.append((v, m))
        if i < 5:
            muestras.append({
                "esperado": "VERDICT: %s / MOTIVO: %s" % (fila["veredicto"], fila["motivo"]),
                "generado": generado.strip()[:400],
                "segundos": round(dt, 2),
            })
        if (i + 1) % 10 == 0:
            log("  %d/%d (%.1fs por ejemplo)" % (i + 1, len(filas), dt))

    # ------------------------------------------------------------ metricas
    reales_verdicto = [f["veredicto"] for f in filas]
    reales_clase = [(f["veredicto"], f["motivo"]) for f in filas]
    pred_verdicto = [(v if v else SIN_V) for v, _ in predicciones]
    pred_clase = [comun.clase_de(v, m) or SIN for v, m in predicciones]

    n = len(filas)
    aciertos_verdicto = sum(1 for r, p in zip(reales_verdicto, pred_verdicto) if r == p)
    aciertos_motivo = sum(1 for f, (v, m) in zip(filas, predicciones)
                           if m is not None and m == f["motivo"])
    aciertos_exactos = sum(1 for r, p in zip(reales_clase, pred_clase) if r == p)

    etiquetas_clase = list(comun.CLASES) + [SIN]
    etiquetas_verdicto = list(comun.VERDICTOS) + [SIN_V]
    mc_clase = matriz_confusion(reales_clase, pred_clase, etiquetas_clase)
    mc_verdicto = matriz_confusion(reales_verdicto, pred_verdicto, etiquetas_verdicto)

    metricas = {
        "n_ejemplos": n,
        "accuracy_verdict": round(aciertos_verdicto / n, 4) if n else None,
        "accuracy_motivo": round(aciertos_motivo / n, 4) if n else None,
        "exact_match_verdict_motivo": round(aciertos_exactos / n, 4) if n else None,
        "salidas_no_parseables": n_parse_fallo,
        "matriz_confusion_clase": {e: {p: mc_clase[e][p] for p in etiquetas_clase}
                                   for e in etiquetas_clase},
        "matriz_confusion_verdicto": {e: dict(mc_verdicto[e]) for e in etiquetas_verdicto},
        "prf_clase": prf(reales_clase, pred_clase, list(comun.CLASES)),
        "prf_verdicto": prf(reales_verdicto, pred_verdicto, list(comun.VERDICTOS)),
        "distribucion_real": {("%s/%s" % k): v for k, v in comun.distribucion(filas).items()},
    }

    informe = {
        "modo": modo,
        "aviso": ("MODO MOCK: estas cifras NO son del modelo, solo validan el codigo"
                  if modo.startswith("mock") else
                  "Cifras reales del modelo sobre el split de test"),
        "split": args.split,
        "fichero_datos": os.path.abspath(os.path.join(args.datos, args.split + ".jsonl")),
        "modelo": (args.gguf if (modo == "real" and os.path.exists(args.gguf))
                   else args.modelo),
        "motor": (motor.nombre if motor else modo),
        "metricas": metricas,
        "muestras": muestras,
        "tiempo_s": round(time.time() - inicio, 1),
        "hardware": comun.hardware(),
    }

    sufijo = args.sufijo or ("_mock" if modo.startswith("mock") else "")
    ruta_json = os.path.join(args.salida, "evaluacion%s.json" % sufijo)
    ruta_md = os.path.join(args.salida, "evaluacion%s.md" % sufijo)
    comun.asegurar_dir(args.salida)
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(json_limpio(informe), f, ensure_ascii=False, indent=2)

    md = construir_md(informe, metricas, mc_clase, mc_verdicto, etiquetas_clase,
                      etiquetas_verdicto)
    with open(ruta_md, "w", encoding="utf-8") as f:
        f.write(md)

    log("")
    log("accuracy VERDICT      : %.4f (%d/%d)"
        % (metricas["accuracy_verdict"], aciertos_verdicto, n))
    log("exact match V+M       : %.4f (%d/%d)"
        % (metricas["exact_match_verdict_motivo"], aciertos_exactos, n))
    log("no parseables         : %d" % n_parse_fallo)
    log("informes: %s y %s" % (ruta_json, ruta_md))
    return informe


def construir_md(informe, metricas, mc_clase, mc_verdicto, etiquetas_clase,
                  etiquetas_verdicto):
    m = metricas
    t = chr(96)
    lineas = []
    lineas.append("# Evaluacion del modelo SENTINEL (Qwen2.5-0.5B-Instruct + LoRA)")
    lineas.append("")
    lineas.append("**Modo:** %s%s%s -- %s" % (t, informe["modo"], t, informe["aviso"]))
    lineas.append("")
    lineas.append("| campo | valor |")
    lineas.append("|---|---|")
    lineas.append("| split | %s%s%s |" % (t, informe["split"], t))
    lineas.append("| fichero | %s%s%s |" % (t, informe["fichero_datos"], t))
    lineas.append("| modelo | %s%s%s |" % (t, informe["modelo"], t))
    lineas.append("| motor | %s%s%s |" % (t, informe["motor"], t))
    lineas.append("| ejemplos | %d |" % m["n_ejemplos"])
    lineas.append("| tiempo total | %.1f s |" % informe["tiempo_s"])
    hw = informe.get("hardware", {})
    lineas.append("| hardware | %s |" % hw.get("plataforma", "?"))
    if hw.get("gpu"):
        lineas.append("| GPU | %s |" % hw["gpu"])
    lineas.append("")
    lineas.append("## Cifras")
    lineas.append("")
    lineas.append("| metrica | valor |")
    lineas.append("|---|---|")
    lineas.append("| **accuracy del VERDICT** (principal) | **%.2f%%** (%d/%d) |"
                  % (100 * m["accuracy_verdict"],
                     round(m["accuracy_verdict"] * m["n_ejemplos"]), m["n_ejemplos"]))
    lineas.append("| exact-match VERDICT + MOTIVO | %.2f%% |"
                  % (100 * m["exact_match_verdict_motivo"]))
    lineas.append("| accuracy del MOTIVO | %.2f%% |" % (100 * m["accuracy_motivo"]))
    lineas.append("| salidas no parseables | %d |" % m["salidas_no_parseables"])
    lineas.append("")
    lineas.append("## Matriz de confusion (3 veredictos)")
    lineas.append("")
    lineas.append("| real / pred | " + " | ".join(etiquetas_verdicto) + " |")
    lineas.append("|" + "---|" * (len(etiquetas_verdicto) + 1))
    for e in etiquetas_verdicto:
        lineas.append("| **%s** | " % e
                      + " | ".join(str(mc_verdicto[e][p]) for p in etiquetas_verdicto) + " |")
    lineas.append("")
    lineas.append("## Matriz de confusion (7 clases veredicto/motivo)")
    lineas.append("")
    lineas.append("| real / pred | "
                  + " | ".join("%s/%s" % (e[0], e[1]) for e in etiquetas_clase) + " |")
    lineas.append("|" + "---|" * (len(etiquetas_clase) + 1))
    for e in etiquetas_clase:
        lineas.append("| **%s/%s** | " % (e[0], e[1])
                      + " | ".join(str(mc_clase[e][p]) for p in etiquetas_clase) + " |")
    lineas.append("")
    lineas.append("## Precision / recall / F1 por veredicto")
    lineas.append("")
    lineas.append("| clase | precision | recall | F1 | support |")
    lineas.append("|---|---|---|---|---|")
    for e in comun.VERDICTOS:
        f = m["prf_verdicto"][e]
        lineas.append("| %s | %.3f | %.3f | %.3f | %d |"
                      % (e, f["precision"], f["recall"], f["f1"], f["support"]))
    lineas.append("")
    lineas.append("## Precision / recall / F1 por clase (veredicto/motivo)")
    lineas.append("")
    lineas.append("| clase | precision | recall | F1 | support |")
    lineas.append("|---|---|---|---|---|")
    for e in comun.CLASES:
        f = m["prf_clase"][e]
        lineas.append("| %s/%s | %.3f | %.3f | %.3f | %d |"
                      % (e[0], e[1], f["precision"], f["recall"], f["f1"], f["support"]))
    if informe.get("muestras"):
        lineas.append("")
        lineas.append("## Muestras de salida")
        lineas.append("")
        for i, mu in enumerate(informe["muestras"], 1):
            lineas.append("### Ejemplo %d" % i)
            lineas.append("")
            lineas.append("- esperado: %s%s%s" % (t, mu["esperado"], t))
            lineas.append("- generado:")
            lineas.append("")
            lineas.append("~~~")
            lineas.append(mu["generado"])
            lineas.append("~~~")
    lineas.append("")
    return "\n".join(lineas)


if __name__ == "__main__":
    main()
