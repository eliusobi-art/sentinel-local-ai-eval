#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generar-compacto.py -- variante COMPACTA del dataset.

Por que: el informe JSON completo ocupa ~690 tokens y el entrenamiento en CPU sale a
200 s por paso (15 h para el run entero). La evidencia que DECIDE el veredicto son solo
cinco datos, asi que el prompt compacto cabe en ~110 tokens y el entrenamiento baja a
~60 s por paso.

Lo importante: se COMPRUEBA que el prompt compacto sigue siendo SUFICIENTE, es decir, que
reconstruyendo el veredicto solo con los datos compactos se obtiene exactamente la misma
etiqueta que calculo la herramienta. Si algun ejemplo no cuadra, el script aborta.
"""
import json
import os
import random
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(RAIZ, 'SENTINEL'))
sys.path.insert(0, AQUI)

from comun import extraer_informe          # noqa: E402
from sentinel import veredicto, motivo    # noqa: E402

PLANTILLAS_COMPACTAS = (
    "### Evidencia de SENTINEL\n\n{resumen}\n\n### Tarea\nClasifica el endpoint y responde "
    "con dos lineas: VERDICT (VIVO, DEGRADADO o CAIDO) y MOTIVO.\n\n### Respuesta\n",
    "Estos son los datos de una comprobacion de salud de un endpoint de streaming.\n\n{resumen}"
    "\n\nClasificacion:\n",
    "{resumen}\n\nVeredicto:\n",
    "Lee la evidencia y responde con VERDICT (VIVO, DEGRADADO o CAIDO) y MOTIVO.\n\n"
    "Evidencia:\n{resumen}\n\nRespuesta:\n",
    "Comprobacion de salud de un endpoint:\n\n{resumen}\n\nEstado:\n",
)


def resumir(informe):
    dns = informe.get('dns') or {}
    tls = informe.get('tls') or {}
    http = informe.get('http') or {}
    hls = informe.get('hls') or {}
    det = (hls.get('detalle') or '')
    cerrada = 'cerrada' in det
    return {
        'dns': {'ok': bool(dns.get('ok')), 'ips': len(dns.get('ip') or []) or 0},
        'tls': {'ok': bool(tls.get('ok')), 'dias_para_caducar': tls.get('dias_restantes'),
                'falla': bool((not tls.get('ok')) and 'no aplica' not in (tls.get('detalle') or ''))},
        'http': {'ok': bool(http.get('ok')), 'estado': http.get('estado')},
        'hls': {'es_m3u8': bool(hls.get('es_m3u8')), 'avanza': hls.get('avanza'),
                'segmentos': hls.get('segmentos') or 0, 'cerrada': cerrada},
    }


def veredicto_desde_compacto(c):
    'Replica exacta del criterio de SENTINEL (veredicto + motivo) sobre los datos compactos.'
    dns, tls, http, hls = c['dns'], c['tls'], c['http'], c['hls']
    if not dns['ok']:
        return 'CAIDO', 'EL_DOMINIO_NO_RESUELVE'
    if not http['ok']:
        return 'CAIDO', 'ERROR_DE_RED_O_HTTP'
    if tls.get('falla'):
        return 'DEGRADADO', 'EL_CERTIFICADO_TLS_FALLA'
    d = tls.get('dias_para_caducar')
    if d is not None and d < 7:
        return 'DEGRADADO', 'EL_CERTIFICADO_TLS_CADUCA_PRONTO'
    if hls.get('es_m3u8'):
        if hls.get('cerrada'):
            return 'DEGRADADO', 'PLAYLIST_CERRADA_NO_ES_DIRECTO'
        if hls.get('avanza'):
            return 'VIVO', 'EL_ENDPOINT_ESTA_SANO'
        return 'DEGRADADO', 'LA_PLAYLIST_NO_AVANZA'
    return 'VIVO', 'EL_ENDPOINT_ESTA_SANO'


def linea(c):
    dns = c['dns']
    tls = c['tls']
    http = c['http']
    hls = c['hls']
    partes = []
    partes.append('DNS ' + ('ok (%d ips)' % dns['ips'] if dns['ok'] else 'NO RESUELVE'))
    if tls['ok']:
        d = tls.get('dias_para_caducar')
        partes.append('TLS ok' + ('' if d is None else ' (%d dias para caducar)' % d))
    elif tls.get('falla'):
        partes.append('TLS FALLA')
    else:
        partes.append('TLS no aplica (no es https)')
    if http['ok']:
        partes.append('HTTP ok (%s)' % http['estado'])
    else:
        partes.append('HTTP FALLO')
    if hls.get('es_m3u8'):
        if hls.get('cerrada'):
            partes.append('HLS m3u8 CERRADA (es VOD, no un directo)')
        elif hls.get('avanza'):
            partes.append('HLS m3u8 %d segmentos, la playlist AVANZA' % hls['segmentos'])
        else:
            partes.append('HLS m3u8 %d segmentos, la playlist NO AVANZA' % hls['segmentos'])
    else:
        partes.append('no es HLS')
    return ' | '.join(partes)


def main():
    rng = random.Random(20261205)
    salida_dir = os.path.join(AQUI, 'datos', 'compacto')
    os.makedirs(salida_dir, exist_ok=True)
    for split in ('train', 'val', 'test'):
        origen = os.path.join(AQUI, 'datos', split + '.jsonl')
        destino = os.path.join(salida_dir, split + '.jsonl')
        n = 0
        with open(origen, encoding='utf-8') as f_in, open(destino, 'w', encoding='utf-8') as f_out:
            for linea_in in f_in:
                fila = json.loads(linea_in)
                informe = extraer_informe(fila['prompt'])
                v_real, m_real = veredicto(informe.get('dns', {}), informe.get('tls', {}),
                                           informe.get('http', {}), informe.get('hls', {}))
                m_real = motivo(informe.get('dns', {}), informe.get('tls', {}),
                                informe.get('http', {}), informe.get('hls', {}))
                if (v_real, m_real) != (fila['veredicto'], fila['motivo']):
                    raise SystemExit('inconsistencia en el origen: %s' % fila['veredicto'])
                c = resumir(informe)
                v_c, m_c = veredicto_desde_compacto(c)
                if (v_c, m_c) != (fila['veredicto'], fila['motivo']):
                    raise SystemExit('el prompt compacto NO basta para el ejemplo %d: %s vs %s'
                                     % (n, (v_c, m_c), (fila['veredicto'], fila['motivo'])))
                cuerpo = linea(c)
                prompt = rng.choice(PLANTILLAS_COMPACTAS).format(resumen=cuerpo)
                f_out.write(json.dumps({'prompt': prompt, 'completion': fila['completion'],
                                         'veredicto': fila['veredicto'], 'motivo': fila['motivo']},
                                        ensure_ascii=False) + chr(10))
                n += 1
        print('%-6s %4d ejemplos' % (split, n))
    print('OK: el prompt compacto reproduce la etiqueta en el 100 % de los ejemplos')


if __name__ == '__main__':
    main()
