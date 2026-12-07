#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exportar-gguf.py -- merge del LoRA con el modelo base, conversion a GGUF y
cuantizacion a Q4_K_M.

Ruta principal (la que funciona hoy):
  1) merge del adaptador LoRA con Qwen2.5-0.5B-Instruct  ->  salida/merged/
  2) convert_hf_to_gguf.py (llama.cpp)  --outtype f16      ->  salida/modelo-f16.gguf
  3) llama-quantize (llama.cpp)  Q4_K_M                    ->  salida/modelo-q4_k_m.gguf
  4) se imprime el tamano final en MB y el sha256 del GGUF.

Plan B (documentado, NO es la ruta principal): escribir el GGUF a mano con la
libreria 'gguf' (gguf-py). Es fragile porque hay que escribir a mano los tensores
y los metadatos del formato; se deja escrito en COMO-EJECUTAR.md.

Si falta llama.cpp, el script NO falla de forma cryptic: dice exactamente que
descargar y de donde.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import comun  # noqa: E402

URL_MASTER_ZIP = "https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.zip"
URL_CONVERT_RAW = ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/"
                   "convert_hf_to_gguf.py")
URL_RELEASES = "https://github.com/ggml-org/llama.cpp/releases"

# Donde se puede encontrar convert_hf_to_gguf.py y los binarios.
DIRS_LLAMA = (
    os.environ.get("LLAMA_CPP_DIR", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama-cpp"),
    "/workspace/llama-cpp",
    "/workspace/llama-cpp/llama-b13019",
    "/workspace/llama-cpp/llama.cpp-master",
    "/workspace/llama-cpp/build/bin",
    "/usr/local/bin",
)


def log(msg):
    print("[exportar] %s" % msg, flush=True)


# ------------------------------------------------------------- localizar cosas
def buscar_conversor():
    """Busca convert_hf_to_gguf.py en los sitios conocidos."""
    for base in DIRS_LLAMA:
        if not base:
            continue
        for sub in ("", "llama.cpp-master", "build/bin", "bin"):
            ruta = os.path.join(base, sub, "convert_hf_to_gguf.py") if sub \
                else os.path.join(base, "convert_hf_to_gguf.py")
            if os.path.isfile(ruta):
                return ruta
    return None


def buscar_quantize():
    """Busca el binario llama-quantize en los sitios conocidos."""
    if shutil.which("llama-quantize"):
        return shutil.which("llama-quantize")
    for base in DIRS_LLAMA:
        if not base:
            continue
        for sub in ("", "build/bin", "bin"):
            ruta = os.path.join(base, sub, "llama-quantize") if sub \
                else os.path.join(base, "llama-quantize")
            if os.path.isfile(ruta) and os.access(ruta, os.X_OK):
                return ruta
    return None


def instrucciones_llama():
    """Texto de ayuda cuando falta llama.cpp."""
    return (
        "FALTA llama.cpp. Pasos:\n"
        "  1) El conversor (convert_hf_to_gguf.py):\n"
        "     curl -L -o master.zip %s\n"
        "     unzip master.zip && mv llama.cpp-master/convert_hf_to_gguf.py .\n"
        "     (o el fichero suelto: curl -L -o convert_hf_to_gguf.py %s)\n"
        "  2) El binario llama-quantize (precompilado):\n"
        "     descarga el .tar.gz o .zip 'llama-bXXXX-bin-ubuntu-x64' de %s\n"
        "     y descomprimelo; dentro esta llama-quantize (en las versiones\n"
        "     recientes el binario va en la raiz del directorio descomprimido,\n"
        "     en las antiguas en build/bin/)\n"
        "  3) Si tu maquina no es x86-64 de Linux, compila llama.cpp:\n"
        "     git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp\n"
        "     cmake -B build && cmake --build build --config Release -j\n"
        "  4) Indica las rutas si no son las de por defecto:\n"
        "     python3 exportar-gguf.py --llama-cpp /ruta/al/llama.cpp --quantize /ruta/a/llama-quantize"
        % (URL_MASTER_ZIP, URL_CONVERT_RAW, URL_RELEASES)
    )


def descargar_conversor(destino):
    """Descarga convert_hf_to_gguf.py (master.zip y, si falla, el fichero suelto)."""
    os.makedirs(destino, exist_ok=True)
    zip_destino = os.path.join(destino, "master.zip")
    try:
        log("descargando %s ..." % URL_MASTER_ZIP)
        import urllib.request
        urllib.request.urlretrieve(URL_MASTER_ZIP, zip_destino)
        with zipfile.ZipFile(zip_destino) as z:
            miembro = [n for n in z.namelist() if n.endswith("convert_hf_to_gguf.py")]
            if not miembro:
                raise RuntimeError("el zip no contiene convert_hf_to_gguf.py")
            z.extract(miembro[0], destino)
            origen = os.path.join(destino, miembro[0])
        final = os.path.join(destino, "convert_hf_to_gguf.py")
        if os.path.abspath(origen) != os.path.abspath(final):
            shutil.move(origen, final)
        log("convert_hf_to_gguf.py descargado en %s" % final)
        return final
    except Exception as exc:
        log("fallo la descarga del master.zip (%s); se intenta el fichero suelto" % exc)
        import urllib.request
        final = os.path.join(destino, "convert_hf_to_gguf.py")
        urllib.request.urlretrieve(URL_CONVERT_RAW, final)
        log("convert_hf_to_gguf.py descargado en %s" % final)
        return final


# ------------------------------------------------------------------- merge
def mergear(modelo_base, dir_adapter, dir_merged):
    """Carga el base, le pega el LoRA y guarda el modelo combinado."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log("cargando el modelo base %s" % modelo_base)
    try:
        modelo = AutoModelForCausalLM.from_pretrained(modelo_base, dtype=torch.float32,
                                                       low_cpu_mem_usage=True)
    except TypeError:
        modelo = AutoModelForCausalLM.from_pretrained(modelo_base, torch_dtype=torch.float32,
                                                       low_cpu_mem_usage=True)

    log("cargando el adaptador LoRA de %s" % dir_adapter)
    modelo = PeftModel.from_pretrained(modelo, dir_adapter)
    log("mergeando...")
    modelo = modelo.merge_and_unload()

    comun.asegurar_dir(dir_merged)
    modelo.save_pretrained(dir_merged, safe_serialization=True)
    AutoTokenizer.from_pretrained(modelo_base).save_pretrained(dir_merged)
    log("modelo combinado guardado en %s" % dir_merged)
    return dir_merged


# -------------------------------------------------------------------- GGUF
def convertir_a_gguf(dir_merged, ruta_f16, conversor):
    """Convierte el modelo combinado a GGUF en float16 con llama.cpp."""
    cmd = [sys.executable, conversor, dir_merged, "--outfile", ruta_f16, "--outtype", "f16"]
    log("convirtiendo a GGUF F16: %s" % " ".join(cmd))
    entorno = dict(os.environ)
    # si hay un gguf-py junto al conversor, tiene prioridad (versionó matchada)
    raiz = os.path.dirname(conversor)
    gguf_py = os.path.join(raiz, "gguf-py")
    if os.path.isdir(gguf_py):
        entorno["PYTHONPATH"] = gguf_py + os.pathsep + entorno.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env=entorno)
    salida = proc.stdout.decode("utf-8", "replace")
    if proc.returncode != 0:
        log("FALLO la conversion a GGUF (codigo %d):\n%s" % (proc.returncode, salida[-3000:]))
        raise SystemExit(proc.returncode)
    log("GGUF F16 generado: %s (%.1f MB)" % (ruta_f16, comun.tamano_mb(ruta_f16)))
    return ruta_f16


def cuantizar(ruta_f16, ruta_salida, binario, tipo="Q4_K_M"):
    """Cuantiza con llama-quantize."""
    cmd = [binario, ruta_f16, ruta_salida, tipo]
    log("cuantizando a %s: %s" % (tipo, " ".join(cmd)))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    salida = proc.stdout.decode("utf-8", "replace")
    if proc.returncode != 0:
        log("FALLO la cuantizacion (codigo %d):\n%s" % (proc.returncode, salida[-3000:]))
        raise SystemExit(proc.returncode)
    return ruta_salida


# -------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Merge del LoRA + export a GGUF + cuantizacion a Q4_K_M",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--modelo", default=comun.MODELO_BASE, help="modelo base")
    p.add_argument("--adapter", default=os.path.join(comun.DIR_SALIDA, "adapter"),
                   help="directorio del adaptador LoRA")
    p.add_argument("--salida", default=comun.DIR_SALIDA, help="directorio de salida")
    p.add_argument("--nombre", default="sentinel-qwen2.5-0.5b-q4_k_m",
                   help="nombre del GGUF final (sin extension)")
    p.add_argument("--tipo", default="Q4_K_M", help="tipo de cuantizacion de llama.cpp")
    p.add_argument("--llama-cpp", default="", help="directorio con convert_hf_to_gguf.py")
    p.add_argument("--quantize", default="", help="ruta explicita a llama-quantize")
    p.add_argument("--sin-descargar", action="store_true",
                   help="no descargar convert_hf_to_gguf.py si falta")
    p.add_argument("--solo-gguf", action="store_true",
                   help="no volver a hacer merge: usar el --merged que ya exista")
    p.add_argument("--merged", default="", help="directorio del modelo ya combinado")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    inicio = time.time()
    comun.asegurar_dir(args.salida)

    dir_merged = args.merged or os.path.join(args.salida, "merged")
    ruta_f16 = os.path.join(args.salida, "%s-f16.gguf" % args.nombre)
    ruta_final = os.path.join(args.salida, "%s.gguf" % args.nombre)

    # 1) merge
    if not args.solo_gguf:
        if not os.path.isdir(args.adapter):
            raise SystemExit("no existe el adaptador LoRA en %s\n%s"
                             % (args.adapter, instrucciones_llama()))
        mergear(args.modelo, args.adapter, dir_merged)
    elif not os.path.isdir(dir_merged):
        raise SystemExit("no existe el modelo combinado en %s" % dir_merged)

    # 2) conversor
    conversor = args.llama_cpp and buscar_conversor() or None
    if args.llama_cpp and os.path.isfile(args.llama_cpp):
        conversor = args.llama_cpp
    if not conversor:
        conversor = buscar_conversor()
    if not conversor:
        if args.sin_descargar:
            log("falta convert_hf_to_gguf.py y --sin-descargar esta activo")
            log(instrucciones_llama())
            raise SystemExit(2)
        destino = args.llama_cpp or os.path.join(args.salida, "llama-cpp")
        conversor = descargar_conversor(destino)

    # 3) GGUF F16
    if not os.path.exists(ruta_f16):
        convertir_a_gguf(dir_merged, ruta_f16, conversor)
    else:
        log("ya existe el GGUF F16, se reutiliza: %s" % ruta_f16)

    # 4) cuantizacion
    binario = args.quantize or buscar_quantize()
    if not binario:
        log("falta el binario llama-quantize")
        log(instrucciones_llama())
        raise SystemExit(2)
    if os.path.exists(ruta_final):
        os.unlink(ruta_final)
    cuantizar(ruta_f16, ruta_final, binario, args.tipo)

    # 5) informe del artefacto
    tam = comun.tamano_mb(ruta_final)
    hash_ = comun.sha256_fichero(ruta_final)
    informe = {
        "artefacto": os.path.abspath(ruta_final),
        "nombre": os.path.basename(ruta_final),
        "cuantizacion": args.tipo,
        "tamano_mb": round(tam, 2),
        "sha256": hash_,
        "modelo_base": args.modelo,
        "adaptador": os.path.abspath(args.adapter),
        "modelo_combinado": os.path.abspath(dir_merged),
        "gguf_f16_intermedio": os.path.abspath(ruta_f16),
        "llama_quantize": binario,
        "convert_hf_to_gguf": conversor,
        "tiempo_s": round(time.time() - inicio, 1),
        "hardware": comun.hardware(),
    }
    ruta_json = os.path.join(args.salida, "gguf.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(informe, f, ensure_ascii=False, indent=2)

    log("")
    log("=== ARTEFACTO FINAL ===")
    log("fichero   : %s" % informe["artefacto"])
    log("tamano    : %.2f MB" % informe["tamano_mb"])
    log("sha256    : %s" % informe["sha256"])
    log("informe   : %s" % ruta_json)
    return informe


if __name__ == "__main__":
    main()
