#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
demo.py -- demo offline: mete un informe JSON de SENTINEL al modelo local y
devuelve el VERDICT y el MOTIVO.

Uso tipico:
  * con un informe real de SENTINEL:
      python3 SENTINEL/sentinel.py https://ejemplo/live.m3u8 --json informe.json
      python3 demo.py --informe informe.json
  * por stdin:
      cat informe.json | python3 demo.py
  * con un ejemplo del dataset de test (no hace falta red):
      python3 demo.py --ejemplo
      python3 demo.py --ejemplo 7

El modelo corre en LOCAL (llama.cpp con el GGUF cuantizado; si no esta,
transformers + el adaptador LoRA). No se llama a ninguna API alojada.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import comun  # noqa: E402
import inferencia  # noqa: E402


def log(msg):
    print("[demo] %s" % msg, flush=True)


def leer_informe(ruta):
    """Lee el informe de SENTINEL de un fichero o de stdin."""
    if ruta and ruta != "-":
        with open(ruta, "r", encoding="utf-8") as f:
            datos = json.load(f)
    else:
        datos = json.load(sys.stdin)
    if not isinstance(datos, dict):
        raise SystemExit("el informe debe ser un objeto JSON")
    return datos


def ejemplo_del_dataset(indice=None, split="test", dir_datos=None):
    """Coge un ejemplo real del split de test y devuelve (informe, esperado)."""
    filas = comun.cargar_split(split, dir_datos or comun.DIR_DATOS)
    if indice is None:
        indice = 0
    if indice < 0 or indice >= len(filas):
        raise SystemExit("indice %s fuera de rango (el split tiene %d ejemplos)"
                         % (indice, len(filas)))
    fila = filas[indice]
    informe = comun.extraer_informe(fila["prompt"])
    esperado = "VERDICT: %s\nMOTIVO: %s" % (fila["veredicto"], fila["motivo"])
    return informe, esperado, indice


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Demo offline del clasificador de SENTINEL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--informe", default="-",
                   help="ruta del informe JSON de SENTINEL ('-' = stdin)")
    p.add_argument("--ejemplo", type=int, nargs="?", const=0, default=None,
                   help="usar el ejemplo N del split de test (sin parametro: el 0)")
    p.add_argument("--split", default="test")
    p.add_argument("--datos", default=comun.DIR_DATOS)
    p.add_argument("--gguf", default=os.path.join(comun.DIR_SALIDA,
                                                  "sentinel-qwen2.5-0.5b-q4_k_m.gguf"))
    p.add_argument("--modelo", default=comun.MODELO_BASE)
    p.add_argument("--adapter", default=os.path.join(comun.DIR_SALIDA, "adapter"))
    p.add_argument("--motor", default="auto", help="auto|llama-server|llama-cli|transformers")
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--puerto", type=int, default=8124)
    p.add_argument("--ver-prompt", action="store_true", help="enseñar el prompt enviado")
    p.add_argument("--salida", default="", help="guardar la respuesta en un JSON")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    esperado = None
    if args.ejemplo is not None:
        informe, esperado, indice = ejemplo_del_dataset(args.ejemplo, args.split, args.datos)
        log("ejemplo %d del split '%s'" % (indice, args.split))
    else:
        informe = leer_informe(args.informe)

    informe = comun.limpiar_informe(informe)
    prompt = comun.construir_prompt(informe)

    # ------------------------------------------------------- motor
    if os.path.exists(args.gguf):
        motor = inferencia.crear_motor(motor=args.motor, gguf=args.gguf,
                                        modelo_base=args.modelo, adapter=args.adapter,
                                        max_tokens=args.max_tokens, puerto=args.puerto)
    else:
        log("no hay GGUF en %s; se usa transformers + LoRA (mas lento)"
            % args.gguf)
        motor = inferencia.crear_motor(motor="transformers", gguf=None,
                                        modelo_base=args.modelo, adapter=args.adapter,
                                        max_tokens=args.max_tokens)
    log("motor: %s" % motor.nombre)

    tokenizer = None
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.modelo)
    except Exception as exc:
        log("sin tokenizer de transformers (%s): se usa el chat template de respaldo"
            % exc)

    if tokenizer is not None:
        texto = comun.texto_prompt(tokenizer, prompt, comun.SISTEMA)
    else:
        texto = ("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n"
                 "<|im_start|>assistant\n" % (comun.SISTEMA, prompt))

    if args.ver_prompt:
        print("---- PROMPT ----")
        print(texto)
        print("----------------")

    generado = motor.generar(texto)
    veredicto, motivo, _ = comun.parsear_salida(generado)

    print("")
    print("=" * 60)
    print("VERDICT: %s" % (veredicto or "(no se ha podido leer)"))
    print("MOTIVO : %s" % (motivo or "(no se ha podido leer)"))
    print("=" * 60)
    print("")
    print("--- salida cruda del modelo ---")
    print(generado.strip())
    if esperado:
        print("")
        print("--- esperado (etiqueta del dataset) ---")
        print(esperado)
        print("")
        print("acierto: %s" % ("VERDICT" if veredicto and veredicto in esperado else "no"))

    if args.salida:
        with open(args.salida, "w", encoding="utf-8") as f:
            json.dump({"informe": informe, "veredicto": veredicto, "motivo": motivo,
                       "generado": generado, "esperado": esperado},
                      f, ensure_ascii=False, indent=2)
        log("respuesta guardada en %s" % args.salida)

    motor.cerrar()
    return 0 if veredicto else 1


if __name__ == "__main__":
    sys.exit(main())
