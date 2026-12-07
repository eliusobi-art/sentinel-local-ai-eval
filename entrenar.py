#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
entrenar.py -- fine-tune LoRA de Qwen2.5-0.5B-Instruct para clasificar
informes de SENTINEL (VERDICT + MOTIVO).

Corre en CPU y en GPU con el MISMO codigo:
  * CPU (2 nucleos, 5 GB RAM):  python3 entrenar.py --limit 200 --epochs 2
  * GPU (Colab T4):             python3 entrenar.py
El modelo base se descarga de Hugging Face la primera vez (Qwen/Qwen2.5-0.5B-Instruct).

Lo importante del entrenamiento:
  * LOSS SOLO SOBRE LA RESPUESTA (ver comun.formatear_ejemplo). El prompt va
    con label -100. Si se entrena sobre el prompt entero el gradiente se diluye
    porque la mayoria de los tokens son JSON que el modelo ya sabe escribir.
  * El prompt se arma con el MISMO modulo que usan la evaluacion y la demo
    (comun.py), asi que las cifras son comparables.

Salidas:
  salida/adapter/           adaptador LoRA + tokenizador
  salida/adapter-paso-N/    checkpoints intermedios (--guardar-cada)
  salida/entrenamiento.json metricas del entrenamiento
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


# ------------------------------------------------------------------- argparse
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Fine-tune LoRA de Qwen2.5-0.5B-Instruct para el SGIHACK",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--modelo", default=comun.MODELO_BASE,
                   help="modelo base (id de Hugging Face o ruta local)")
    p.add_argument("--datos", default=comun.DIR_DATOS, help="directorio con train/val/test .jsonl")
    p.add_argument("--salida", default=comun.DIR_SALIDA, help="directorio de salida")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--grad-acum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    # 1024 es el default MEDIDO: con 768 se recortaba el 50 % de los ejemplos
    # (y se perdia el bloque 'dns', que es senal de CAIDO). El maximo real del
    # dataset con el chat template de Qwen es 1007 tokens.
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--r", type=int, default=16, help="rank de LoRA")
    p.add_argument("--alpha", type=int, default=32, help="alpha de LoRA")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--limit", type=int, default=0,
                   help="usar solo los N primeros ejemplos de train (0 = todos)")
    p.add_argument("--steps", type=int, default=0,
                   help="maximo de pasos de optimizacion (0 = todos)")
    p.add_argument("--val", type=int, default=20,
                   help="ejemplos de validacion para medir la loss (0 = no medir)")
    p.add_argument("--guardar-cada", type=int, default=0,
                   help="guardar un checkpoint cada N pasos (0 = solo al final)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto|cpu|cuda")
    p.add_argument("--log-cada", type=int, default=5, help="cada cuantos pasos se imprime la loss")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="recambiar activaciones por calculo (menos RAM, mas lento)")
    return p.parse_args(argv)


# --------------------------------------------------------------------- utils
def log(msg):
    print("[entrenar] %s" % msg, flush=True)


def elegir_dispositivo(deseado):
    import torch
    if deseado == "cpu":
        return torch.device("cpu")
    if deseado == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("se pidio --device cuda pero no hay GPU disponible")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cargar_modelo(ruta_base, dispositivo):
    """Carga el modelo base en float32 (estable en CPU y en GPU)."""
    import torch
    from transformers import AutoModelForCausalLM
    kwargs = {"low_cpu_mem_usage": True}
    try:                                    # transformers >= 5
        modelo = AutoModelForCausalLM.from_pretrained(ruta_base, dtype=torch.float32, **kwargs)
    except TypeError:                       # transformers 4.x
        modelo = AutoModelForCausalLM.from_pretrained(ruta_base, torch_dtype=torch.float32, **kwargs)
    modelo.to(dispositivo)
    return modelo


def construir_ejemplos(filas, tokenizer, max_seq_len):
    """Tokeniza (prompt, completion) -> (input_ids, labels) con la mascara puesta."""
    ejemplos = []
    truncados = 0
    largos = []
    for fila in filas:
        prompt = fila["prompt"]
        completion = fila["completion"]
        ids, labels, trunc = comun.formatear_ejemplo(
            tokenizer, prompt, completion, comun.SISTEMA, max_seq_len)
        truncados += trunc
        largos.append(len(ids))
        ejemplos.append((ids, labels))
    return ejemplos, truncados, largos


def collate(lote, pad_id):
    """Rellena a la derecha (labels -100 en el relleno) para poder usar batch > 1."""
    import torch
    maximo = max(len(ids) for ids, _ in lote)
    input_ids, labels, mascara = [], [], []
    for ids, lab in lote:
        relleno = maximo - len(ids)
        input_ids.append(ids + [pad_id] * relleno)
        labels.append(lab + [-100] * relleno)
        mascara.append([1] * len(ids) + [0] * relleno)
    return (torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(mascara, dtype=torch.long))


def calcular_loss(modelo, input_ids, labels, mascara):
    """Loss medio sobre los tokens de la respuesta.

    Truco de memoria (importante en CPU con 5 GB de RAM): la respuesta es
    SIEMPRE el final de la secuencia, asi que en vez de pedir los logits de
    todas las posiciones (1024 x 151936 x 4 B = 620 MB, mas su gradiente) se
    piden solo los de las ultimas posiciones con logits_to_keep. El vocabulario
    de Qwen2.5 tiene 151.936 entradas, que es de donde viene el pico de memoria.
    """
    import torch
    n_resp = (labels != -100).sum(dim=1)
    largo = int(n_resp.max().item()) if n_resp.numel() else 0
    sin_relleno = bool((mascara.sum(dim=1) == input_ids.shape[1]).all().item())
    if largo > 0 and sin_relleno:
        salida = modelo(input_ids=input_ids, attention_mask=mascara,
                        logits_to_keep=largo + 1)
        logits = salida.logits[:, :-1, :]
        objetivo = labels[:, -largo:]
    else:
        # con relleno (batch > 1) hace falta la logit completa
        salida = modelo(input_ids=input_ids, attention_mask=mascara)
        logits = salida.logits[:, :-1, :]
        objetivo = labels[:, 1:]
    mascara_loss = (objetivo != -100)
    if mascara_loss.sum() == 0:
        return None
    per_token = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        objetivo.reshape(-1),
        reduction="none",
    ).view(objetivo.shape)
    return (per_token * mascara_loss).sum() / mascara_loss.sum()


def loss_de_validacion(modelo, ejemplos, pad_id, dispositivo, lote=1):
    """Loss media (solo sobre los tokens de respuesta) de un conjunto de ejemplos."""
    import torch
    modelo.eval()
    total, tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ejemplos), lote):
            trozo = ejemplos[i:i + lote]
            input_ids, labels, mascara = collate(trozo, pad_id)
            input_ids = input_ids.to(dispositivo)
            labels = labels.to(dispositivo)
            mascara = mascara.to(dispositivo)
            loss = calcular_loss(modelo, input_ids, labels, mascara)
            if loss is None:
                continue
            n = int((labels != -100).sum().item())
            total += loss.item() * n
            tokens += n
    modelo.train()
    return total / tokens if tokens else float("nan")


def main(argv=None):
    args = parse_args(argv)
    inicio = time.time()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    dispositivo = elegir_dispositivo(args.device)
    log("dispositivo: %s" % dispositivo)
    log("modelo base: %s" % args.modelo)

    # ------------------------------------------------------------- datos
    filas_train = comun.cargar_split("train", args.datos)
    if args.limit and args.limit < len(filas_train):
        filas_train = filas_train[:args.limit]
        log("limitado a %d ejemplos de train" % len(filas_train))
    if args.val:
        filas_val = comun.cargar_split("val", args.datos)[:args.val]
    else:
        filas_val = []

    tokenizer = AutoTokenizer.from_pretrained(args.modelo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    log("tokenizando %d ejemplos de train..." % len(filas_train))
    ejemplos, truncados, largos = construir_ejemplos(filas_train, tokenizer, args.max_seq_len)
    log("tokens: media %.0f, maximo %d, truncados %d"
        % (sum(largos) / len(largos), max(largos), truncados))
    if largos and truncados > 0.2 * len(largos):
        log("AVISO: el %.0f%% de los ejemplos se ha recortado a %d tokens."
            % (100.0 * truncados / len(largos), args.max_seq_len))
        log("       Se pierden las primeras claves del JSON del informe (a veces el")
        log("       bloque 'dns', que es senal de CAIDO). Sube --max-seq-len: con")
        log("       1024 NO se recorta ninguno (maximo real medido: 1007 tokens).")

    ejemplos_val = []
    if filas_val:
        ejemplos_val, _, _ = construir_ejemplos(filas_val, tokenizer, args.max_seq_len)

    # ------------------------------------------------------------ modelo
    modelo = cargar_modelo(args.modelo, dispositivo)
    config_lora = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    modelo = get_peft_model(modelo, config_lora)
    modelo.print_trainable_parameters()

    if args.grad_checkpoint:
        # menos RAM a cambio de recalcular activaciones: util si la maquina
        # se queda sin memoria (CPU con 4-5 GB)
        modelo.enable_input_require_grads()
        modelo.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        log("gradient checkpointing activado (menos RAM, mas lento)")

    optimizador = torch.optim.AdamW(
        [p for p in modelo.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)

    # Programacion lineal: 10% de calentamiento y luego decaimiento hasta 0.
    ejemplos_por_paso = max(1, args.batch * args.grad_acum)
    pasos_por_epoch = max(1, len(ejemplos) // ejemplos_por_paso)
    pasos_totales = pasos_por_epoch * args.epochs
    if args.steps:
        pasos_totales = min(pasos_totales, args.steps)
    calentamiento = max(1, int(pasos_totales * 0.1))

    def factor(paso):
        if paso < calentamiento:
            return paso / float(max(1, calentamiento))
        restante = pasos_totales - calentamiento
        if restante <= 0:
            return 1.0
        return max(0.0, (pasos_totales - paso) / float(restante))

    planificador = torch.optim.lr_scheduler.LambdaLR(optimizador, factor)

    # ------------------------------------------------------------- train
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    log("entrenando: %d epochs, batch %d, acum %d, lr %g, %d pasos estimados"
        % (args.epochs, args.batch, args.grad_acum, args.lr, pasos_totales))

    loss_val_antes = loss_de_validacion(modelo, ejemplos_val, pad_id, dispositivo) if ejemplos_val else None

    modelo.train()
    paso = 0
    micro = 0
    losses = []
    paso_loss = 0.0
    paso_ejemplos = 0
    inicio_paso = time.time()
    inicio_entrenamiento = time.time()
    ultimo_log = time.time()

    for epoch in range(args.epochs):
        orden = list(range(len(ejemplos)))
        rng.shuffle(orden)
        for ini in range(0, len(orden), args.batch):
            lote = [ejemplos[i] for i in orden[ini:ini + args.batch]]
            input_ids, labels, mascara = collate(lote, pad_id)
            input_ids = input_ids.to(dispositivo)
            labels = labels.to(dispositivo)
            mascara = mascara.to(dispositivo)

            loss = calcular_loss(modelo, input_ids, labels, mascara)
            if loss is None:
                continue
            (loss / args.grad_acum).backward()

            paso_loss += loss.item()
            paso_ejemplos += 1
            micro += 1

            if micro % args.grad_acum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in modelo.parameters() if p.requires_grad], 1.0)
                optimizador.step()
                planificador.step()
                optimizador.zero_grad(set_to_none=True)
                paso += 1
                media = paso_loss / max(1, paso_ejemplos)
                losses.append({"paso": paso, "loss": media, "lr": planificador.get_last_lr()[0]})
                paso_loss = 0.0
                paso_ejemplos = 0

                if paso % args.log_cada == 0 or paso == 1:
                    ahora = time.time()
                    transcurrido = ahora - inicio_entrenamiento
                    restante = (pasos_totales - paso) * (ahora - inicio_paso)
                    log("paso %d/%d  loss %.4f  lr %.2e  %.1fs  ETA %.1f min"
                        % (paso, pasos_totales, media, planificador.get_last_lr()[0],
                           transcurrido, restante / 60.0))
                    ultimo_log = ahora

                if args.guardar_cada and paso % args.guardar_cada == 0:
                    ruta = os.path.join(args.salida, "adapter-paso-%d" % paso)
                    modelo.save_pretrained(ruta)
                    tokenizer.save_pretrained(ruta)
                    log("checkpoint guardado en %s" % ruta)

                if args.steps and paso >= args.steps:
                    break
        if args.steps and paso >= args.steps:
            break

    tiempo_entrenamiento = time.time() - inicio_entrenamiento

    # ------------------------------------------------------------ guardar
    comun.asegurar_dir(args.salida)
    dir_adapter = os.path.join(args.salida, "adapter")
    modelo.save_pretrained(dir_adapter)
    tokenizer.save_pretrained(dir_adapter)
    log("adaptador LoRA guardado en %s" % dir_adapter)

    loss_val_despues = loss_de_validacion(modelo, ejemplos_val, pad_id, dispositivo) if ejemplos_val else None

    # ------------------------------------------------- metricas del informe
    con_loss = [l["loss"] for l in losses]
    ventana = max(1, min(10, len(con_loss)))
    loss_inicial = sum(con_loss[:ventana]) / min(ventana, len(con_loss)) if con_loss else None
    loss_final = sum(con_loss[-ventana:]) / min(ventana, len(con_loss)) if con_loss else None

    informe = {
        "modelo_base": args.modelo,
        "metodo": "LoRA (peft) sobre Qwen2.5-0.5B-Instruct, sin cuantizar en el entrenamiento",
        "semilla": args.seed,
        "datos": {
            "directorio": os.path.abspath(args.datos),
            "ejemplos_train": len(ejemplos),
            "ejemplos_val": len(ejemplos_val),
            "truncados_por_max_seq_len": truncados,
            "tokens_media": round(sum(largos) / len(largos), 1) if largos else 0,
            "tokens_max": max(largos) if largos else 0,
        },
        "hiperparametros": {
            "epochs": args.epochs,
            "batch_size": args.batch,
            "grad_accum": args.grad_acum,
            "lr": args.lr,
            "max_seq_len": args.max_seq_len,
            "lora_r": args.r,
            "lora_alpha": args.alpha,
            "lora_dropout": args.dropout,
            "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "enmascarado": "loss solo sobre los tokens de la respuesta (prompt con label -100)",
        },
        "pasos": paso,
        "pasos_estimados": pasos_totales,
        "micro_batches": micro,
        "loss_inicial": round(loss_inicial, 6) if loss_inicial is not None else None,
        "loss_final": round(loss_final, 6) if loss_final is not None else None,
        "loss_primer_paso": round(con_loss[0], 6) if con_loss else None,
        "loss_ultimo_paso": round(con_loss[-1], 6) if con_loss else None,
        "loss_val_antes": round(loss_val_antes, 6) if loss_val_antes is not None else None,
        "loss_val_despues": round(loss_val_despues, 6) if loss_val_despues is not None else None,
        "curva_loss": losses,
        "tiempo": {
            "entrenamiento_s": round(tiempo_entrenamiento, 1),
            "entrenamiento_min": round(tiempo_entrenamiento / 60.0, 2),
            "total_s": round(time.time() - inicio, 1),
            "total_min": round((time.time() - inicio) / 60.0, 2),
            "s_por_paso": round(tiempo_entrenamiento / paso, 2) if paso else None,
        },
        "hardware": comun.hardware(),
        "adapter": os.path.abspath(dir_adapter),
    }
    ruta_json = os.path.join(args.salida, "entrenamiento.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(informe, f, ensure_ascii=False, indent=2)
    log("metricas guardadas en %s" % ruta_json)
    log("fin: %d pasos, loss %.4f -> %.4f, %.1f min"
        % (paso, loss_inicial or 0.0, loss_final or 0.0, tiempo_entrenamiento / 60.0))
    return informe


if __name__ == "__main__":
    main()
