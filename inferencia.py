#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inferencia.py -- motores de inferencia local para el SGIHACK.

Tres backends, en este orden de preferencia:
  1. llama-cli    (binario de llama.cpp, un proceso por prompt)
  2. llama-server (binario de llama.cpp, un proceso y N peticiones HTTP)
  3. transformers + LoRA (el mismo modelo sin cuantizar; lento en CPU, pero
     sirve para validar el pipeline cuando no hay llama.cpp)

IMPORTANTE: los tres reciben el MISMO texto de prompt, el que se arma con el
chat template de Qwen (comun.texto_prompt). No se le aplica el template otra
vez dentro de llama.cpp: se le pasa el texto ya crudo, con -no-cnv / endpoint
/completion, para que lo que se evalua sea EXACTAMENTE lo que se entreno.

Ninguna llamada sale a la red: es inferencia 100% local, que es lo que pide
el brief ("inferencia local sin API alojada").
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import comun  # noqa: E402  (el script esta a su lado; sys.path de arriba)

# Paradas: el modelo debe terminar tras la linea del motivo.
STOP = ["<|im_end|>", "<|endoftext|>", "\n###", "\n\n"]


# ------------------------------------------------------------- localizar binarios
RUTAS_BIN = (
    os.environ.get("LLAMA_CPP_BIN", ""),
    "/workspace/llama-cpp/llama-b13019",
    "/workspace/llama-cpp/build/bin",
    "/workspace/llama-cpp",
    "/usr/local/bin",
)


def buscar_binario(nombre):
    """Busca llama-cli / llama-server / llama-quantize en sitios conocidos."""
    if shutil.which(nombre):
        return shutil.which(nombre)
    for base in RUTAS_BIN:
        if not base:
            continue
        for sub in ("", "build/bin", "bin"):
            ruta = os.path.join(base, sub, nombre) if sub else os.path.join(base, nombre)
            if os.path.isfile(ruta) and os.access(ruta, os.X_OK):
                return ruta
    return None


# ------------------------------------------------------------------ backends
class MotorLlamaCli:
    """Un proceso de llama-cli por prompt. Simple y fiable."""

    nombre = "llama-cli"

    def __init__(self, gguf, n_threads=None, n_gpu_layers=0, max_tokens=48):
        self.binario = buscar_binario("llama-cli")
        if not self.binario:
            raise RuntimeError("no se encuentra el binario llama-cli")
        self.gguf = gguf
        self.n_threads = n_threads or (os.cpu_count() or 2)
        self.n_gpu_layers = n_gpu_layers
        self.max_tokens = max_tokens
        # el flag -no-cnv solo existe en algunas versiones de llama.cpp:
        # se comprueba con --help antes de usarlo
        self.soporta_no_cnv = "-no-cnv" in self.ayuda()

    def ayuda(self):
        """Salida de --help del binario (para detectar flags segun la version)."""
        try:
            proc = subprocess.run([self.binario, "--help"], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=60)
            return proc.stdout.decode("utf-8", "replace")
        except Exception:
            return ""

    def generar(self, texto_prompt):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                         encoding="utf-8") as f:
            f.write(texto_prompt)
            ruta = f.name
        try:
            cmd = [
                self.binario,
                "-m", self.gguf,
                "-f", ruta,
                "-n", str(self.max_tokens),
                "--temp", "0",
                "-s", "42",
                "-t", str(self.n_threads),
                "-ngl", str(self.n_gpu_layers),
                "--no-display-prompt",
            ]
            if self.soporta_no_cnv:
                cmd.append("-no-cnv")
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  timeout=600)
            salida = proc.stdout.decode("utf-8", "replace")
            if not salida.strip():
                # algunos builds escriben la generacion por stderr
                salida = proc.stderr.decode("utf-8", "replace")
            return salida.strip()
        finally:
            os.unlink(ruta)

    def cerrar(self):
        pass


class MotorLlamaServer:
    """Un llama-server en segundo plano y peticiones HTTP a /completion."""

    nombre = "llama-server"

    def __init__(self, gguf, puerto=8123, n_threads=None, n_gpu_layers=0, max_tokens=48,
                 espera=90):
        self.binario = buscar_binario("llama-server")
        if not self.binario:
            raise RuntimeError("no se encuentra el binario llama-server")
        self.gguf = gguf
        self.puerto = puerto
        self.n_threads = n_threads or (os.cpu_count() or 2)
        self.n_gpu_layers = n_gpu_layers
        self.max_tokens = max_tokens
        self.proc = None
        self.espera = espera

    def arrancar(self):
        cmd = [
            self.binario,
            "-m", self.gguf,
            "--port", str(self.puerto),
            "--host", "127.0.0.1",
            "-t", str(self.n_threads),
            "-ngl", str(self.n_gpu_layers),
            "-c", "2048",
            "-np", "1",
            "--no-webui",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        url = "http://127.0.0.1:%d/health" % self.puerto
        tope = time.time() + self.espera
        while time.time() < tope:
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server se ha terminado de forma inesperada")
            try:
                with urllib.request.urlopen(url, timeout=3) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(1.0)
        raise RuntimeError("llama-server no ha arrancado en %d s" % self.espera)

    def generar(self, texto_prompt):
        if self.proc is None:
            self.arrancar()
        cuerpo = json.dumps({
            "prompt": texto_prompt,
            "temperature": 0.0,
            "top_k": 1,
            "max_tokens": self.max_tokens,
            "stop": STOP,
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:%d/completion" % self.puerto,
            data=cuerpo, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            datos = json.loads(r.read().decode("utf-8"))
        return (datos.get("content") or "").strip()

    def cerrar(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
            self.proc = None


class MotorTransformers:
    """Fallback: transformers + el adaptador LoRA (sin cuantizar)."""

    nombre = "transformers+lora"

    def __init__(self, modelo_base, adapter=None, max_tokens=48, device="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(modelo_base)
        try:
            self.modelo = AutoModelForCausalLM.from_pretrained(modelo_base,
                                                               dtype=torch.float32)
        except TypeError:
            self.modelo = AutoModelForCausalLM.from_pretrained(modelo_base,
                                                               torch_dtype=torch.float32)
        if adapter and os.path.isdir(adapter):
            from peft import PeftModel
            self.modelo = PeftModel.from_pretrained(self.modelo, adapter)
        self.modelo.to(self.device)
        self.modelo.eval()
        self.max_tokens = max_tokens

    def generar(self, texto_prompt):
        torch = self.torch
        ids = self.tokenizer(texto_prompt, add_special_tokens=False,
                             return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            salida = self.modelo.generate(
                ids, max_new_tokens=self.max_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        nuevo = salida[0][ids.shape[1]:]
        return self.tokenizer.decode(nuevo, skip_special_tokens=True).strip()

    def cerrar(self):
        pass


# --------------------------------------------------------------------- fabrica
def crear_motor(motor="auto", gguf=None, modelo_base=None, adapter=None,
                max_tokens=48, n_threads=None, n_gpu_layers=None, device="auto",
                puerto=8123):
    """Devuelve el motor pedido o el mejor disponible."""
    if n_gpu_layers is None:
        n_gpu_layers = 0
    if motor == "auto":
        if gguf and os.path.exists(gguf) and buscar_binario("llama-server"):
            return MotorLlamaServer(gguf, puerto=puerto, n_threads=n_threads,
                                    n_gpu_layers=n_gpu_layers, max_tokens=max_tokens)
        if gguf and os.path.exists(gguf) and buscar_binario("llama-cli"):
            return MotorLlamaCli(gguf, n_threads=n_threads, n_gpu_layers=n_gpu_layers,
                                 max_tokens=max_tokens)
        if modelo_base:
            return MotorTransformers(modelo_base, adapter, max_tokens=max_tokens,
                                     device=device)
        raise RuntimeError("no hay ningun motor disponible: falta el GGUF o el modelo base")

    if motor == "llama-server":
        return MotorLlamaServer(gguf, puerto=puerto, n_threads=n_threads,
                                n_gpu_layers=n_gpu_layers, max_tokens=max_tokens)
    if motor == "llama-cli":
        return MotorLlamaCli(gguf, n_threads=n_threads, n_gpu_layers=n_gpu_layers,
                             max_tokens=max_tokens)
    if motor in ("transformers", "lora"):
        return MotorTransformers(modelo_base, adapter, max_tokens=max_tokens,
                                 device=device)
    raise ValueError("motor desconocido: %s" % motor)


def motores_disponibles(gguf=None, modelo_base=None, adapter=None):
    """Lista de motores que se pueden usar ahora mismo en esta maquina."""
    lista = []
    if gguf and os.path.exists(gguf):
        if buscar_binario("llama-server"):
            lista.append("llama-server")
        if buscar_binario("llama-cli"):
            lista.append("llama-cli")
    try:
        import transformers  # noqa: F401
        import peft          # noqa: F401
        if modelo_base:
            lista.append("transformers+lora")
    except ImportError:
        pass
    return lista
