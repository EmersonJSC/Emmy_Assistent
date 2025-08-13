"""
modulos/speak.py

Uso principal:
    from modulos.speak import falar, shutdown_speech_worker

    # Síncrono (bloqueante):
    falar("Olá mundo", block=True)

    # Assíncrono (não bloqueante — enfileira tarefa):
    falar("Fala no background", block=False)

Ao finalizar o programa, opcionalmente chame shutdown_speech_worker()
para terminar a thread de worker com educação.
"""

import os
import threading
import queue
import tempfile
import time
import contextlib
import traceback

import soundfile as sf
import sounddevice as sd
import torch

from TTS.api import TTS

# ---------------- CONFIGURAÇÃO (ajuste conforme seu setup) -----------------
ARQUIVO_VOZ_REFERENCIA = "Emma.wav"        # arquivo de referência de voz (fallback)
ARQUIVO_SAIDA_PADRAO = "output_fala.wav"  # usado apenas como default, mas geramos arquivos temporários
TTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

# Se você tem GPU e torch detecta, usa GPU para o TTS (muito mais rápido).
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_FLAG = (DEVICE == "cuda")

# Parâmetros de controle
WORKER_QUEUE_MAXSIZE = 8   # quantas falas em fila (evite enfileirar milhões)
REMOVE_AUDIO_AFTER_PLAY = True
SUPPRESS_TTS_STDERR = True  # redireciona stderr do TTS para /dev/null durante a geração

# --------------- Estado global do módulo (inicializado abaixo) ------------
tts_model = None
CONDITIONING_LATENTS = None
OTIMIZACAO_ATIVA = False

# fila e thread worker
_speech_queue = queue.Queue(maxsize=WORKER_QUEUE_MAXSIZE)
_speech_worker_thread = None
_speech_worker_stop = threading.Event()


# ---------------------- Funções internas utilitárias -----------------------
def _safe_print(*args, **kwargs):
    """Print simples com prefixo do módulo."""
    print("[Módulo de Fala]", *args, **kwargs)


def _remove_file_quiet(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception as e:
        _safe_print("Erro ao remover arquivo", path, ":", e)


def _play_audio(file_path):
    """Toca o arquivo WAV (bloqueante)."""
    try:
        data, fs = sf.read(file_path, dtype="float32")
        sd.play(data, fs)
        sd.wait()
    except Exception as e:
        _safe_print("Erro no playback:", e)
        # não propaga — queremos que o worker continue


def _generate_audio_to_file(texto, file_path):
    """
    Gera o áudio usando o tts_model para file_path.
    Retorna True em sucesso, False caso falhe.
    """
    global tts_model, CONDITIONING_LATENTS, OTIMIZACAO_ATIVA

    if not tts_model:
        _safe_print("ERRO: tts_model não está inicializado.")
        return False

    try:
        # suprimir stderr do TTS (opcional)
        if SUPPRESS_TTS_STDERR:
            devnull = open(os.devnull, "w")
            stderr_ctx = contextlib.redirect_stderr(devnull)
        else:
            stderr_ctx = contextlib.nullcontext()

        with stderr_ctx:
            start = time.perf_counter()

            if OTIMIZACAO_ATIVA and CONDITIONING_LATENTS is not None:
                # tentar geração otimizada (quando disponível)
                try:
                    tts_model.tts_to_file(
                        text=texto,
                        gpt_cond_latents=CONDITIONING_LATENTS[0],
                        speaker_cond_latents=CONDITIONING_LATENTS[1],
                        language="pt",
                        file_path=file_path,
                    )
                except Exception as e:
                    _safe_print("Fallback: geração otimizada falhou:", e)
                    # tenta a geração padrão com speaker_wav
                    tts_model.tts_to_file(
                        text=texto,
                        speaker_wav=ARQUIVO_VOZ_REFERENCIA,
                        language="pt",
                        file_path=file_path,
                    )
            else:
                # geração padrão (mais lenta)
                tts_model.tts_to_file(
                    text=texto,
                    speaker_wav=ARQUIVO_VOZ_REFERENCIA,
                    language="pt",
                    file_path=file_path,
                )

            elapsed = time.perf_counter() - start
            _safe_print(f"Áudio gerado em {elapsed:.2f}s -> {file_path}")
            return True

    except Exception as e:
        _safe_print("Exceção durante geração de áudio:", e)
        _safe_print(traceback.format_exc())
        return False


# -------------------- Worker da fila (thread única) ------------------------
def _speech_worker():
    """Thread que consome a fila e processa gerações + playback."""
    _safe_print("Worker de fala iniciado (fila).")
    while not _speech_worker_stop.is_set():
        try:
            task = _speech_queue.get(timeout=0.2)  # espera curta para checar stop
        except queue.Empty:
            continue

        try:
            texto, remove_after = task
            # gera em arquivo temporário
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp_path = tmp.name

            success = _generate_audio_to_file(texto, tmp_path)
            if success:
                _play_audio(tmp_path)
            else:
                _safe_print("Não foi possível gerar áudio para:", texto)

            if remove_after:
                _remove_file_quiet(tmp_path)

        except Exception as e:
            _safe_print("Erro ao processar tarefa de fala:", e)
            _safe_print(traceback.format_exc())
        finally:
            _speech_queue.task_done()

    _safe_print("Worker de fala finalizando.")


def _start_speech_worker():
    global _speech_worker_thread
    if _speech_worker_thread is None or not _speech_worker_thread.is_alive():
        _speech_worker_stop.clear()
        _speech_worker_thread = threading.Thread(target=_speech_worker, daemon=True)
        _speech_worker_thread.start()


def shutdown_speech_worker(wait=True, timeout=None):
    """Chame no shutdown do programa para encerrar a thread de forma educada."""
    _safe_print("Solicitando desligamento do worker de fala...")
    _speech_worker_stop.set()
    if wait and _speech_worker_thread is not None:
        _speech_worker_thread.join(timeout=timeout)
        _safe_print("Worker de fala encerrado.")


# ------------------- API pública: falar (sync/async) -----------------------
def falar(texto, block=True, remove_after=REMOVE_AUDIO_AFTER_PLAY):
    """
    Gera e reproduz fala a partir do texto.
    - block=True  -> gera e toca na thread atual (bloqueante).
    - block=False -> enfileira e retorna imediatamente (background).

    Retorna:
      None (comportamento simples). Em caso de erro imprime no console.
    """
    if not isinstance(texto, str) or texto.strip() == "":
        return

    texto = texto.strip()

    if block:
        # gera arquivo temporário e toca (comportamento síncrono)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp_path = tmp.name

        success = _generate_audio_to_file(texto, tmp_path)
        if success:
            _play_audio(tmp_path)
        else:
            _safe_print("Geração síncrona falhou para texto:", texto)

        if remove_after:
            _remove_file_quiet(tmp_path)
        return
    else:
        # enfileira para processamento em background (não bloqueante)
        try:
            _start_speech_worker()
            _speech_queue.put_nowait((texto, remove_after))
        except queue.Full:
            _safe_print("Fila de fala cheia — descartando ou tente block=True")
        except Exception as e:
            _safe_print("Erro ao enfileirar fala:", e)


# ----------------- Inicialização do TTS (carregamento seguro) -------------
def _init_tts():
    global tts_model, CONDITIONING_LATENTS, OTIMIZACAO_ATIVA

    _safe_print(f"Carregando modelo TTS '{TTS_MODEL_NAME}' (gpu={GPU_FLAG})...")
    try:
        tts_model = TTS(TTS_MODEL_NAME, gpu=GPU_FLAG)
        _safe_print("Modelo TTS carregado com sucesso.")
    except Exception as e:
        tts_model = None
        _safe_print("Falha ao carregar modelo TTS:", e)
        _safe_print("Verifique se o modelo existe e dependências estão instaladas.")
        return

    # tenta extrair conditioning latents apenas uma vez (se suportado)
    if not os.path.exists(ARQUIVO_VOZ_REFERENCIA):
        _safe_print(f"AVISO: arquivo de referência '{ARQUIVO_VOZ_REFERENCIA}' não encontrado.")
        _safe_print("Continuando sem otimização (usar speaker_wav ao gerar).")
        OTIMIZACAO_ATIVA = False
        return

    try:
        _safe_print("Tentando pré-análise (conditioning latents) para acelerar geração...")
        # algumas versões do TTS expõem caminhos diferentes; tentamos com proteção
        synth = getattr(tts_model, "synthesizer", None)
        if synth and hasattr(synth, "tts") and hasattr(synth.tts, "get_conditioning_latents"):
            CONDITIONING_LATENTS = synth.tts.get_conditioning_latents(audio_path=ARQUIVO_VOZ_REFERENCIA)
            OTIMIZACAO_ATIVA = True
            _safe_print("Latents obtidos — otimização ativada.")
        else:
            # fallback: talvez o próprio objeto expose método direto
            if hasattr(tts_model, "get_conditioning_latents"):
                CONDITIONING_LATENTS = tts_model.get_conditioning_latents(ARQUIVO_VOZ_REFERENCIA)
                OTIMIZACAO_ATIVA = True
                _safe_print("Latents obtidos via fallback — otimização ativada.")
            else:
                _safe_print("Método de conditioning latents não disponível — otimização desativada.")
                OTIMIZACAO_ATIVA = False
    except Exception as e:
        OTIMIZACAO_ATIVA = False
        _safe_print("Falha ao obter conditioning latents — continuando sem otimização:", e)


# inicia o TTS na importação do módulo (único ponto)
_init_tts()
# não inicia worker automaticamente (será criado quando usar falar(block=False))
