# Arquivo: modulos/escuta.py (com Cronômetro)

import speech_recognition as sr
from faster_whisper import WhisperModel
import tempfile
import os
import time # <<< 1. IMPORTAMOS A BIBLIOTECA DE TEMPO

NOME_DO_MODELO = "small" # Mude aqui para "base", "small" ou "medium" para seus testes
TIPO_DE_COMPUTACAO = "int8"
DEVICE = "cpu"

print(f"[Faster Whisper] Carregando modelo '{NOME_DO_MODELO}'...")
modelo = WhisperModel(NOME_DO_MODELO, device=DEVICE, compute_type=TIPO_DE_COMPUTACAO)
print("[Faster Whisper] Modelo carregado.")

def ouvir_e_transcrever():
    # ... (código do reconhecedor e do microfone continua igual) ...
    reconhecedor = sr.Recognizer()
    reconhecedor.pause_threshold = 1.2
    reconhecedor.dynamic_energy_threshold = True

    with sr.Microphone() as source:
        print("Ajustando ruído ambiente...")
        reconhecedor.adjust_for_ambient_noise(source, duration=1)
        print("\n>>> Pode falar, estou ouvindo... <<<\n")
        try:
            audio = reconhecedor.listen(source, timeout=5, phrase_time_limit=20)
        except sr.WaitTimeoutError:
            print("Nenhuma fala detectada.")
            return ""

    try:
        print("Reconhecendo com Faster Whisper...")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_audio:
            tmp_audio.write(audio.get_wav_data())
            caminho_do_audio = tmp_audio.name

        # --- CRONÔMETRO INICIA AQUI ---
        start_time = time.perf_counter()

        segmentos, info = modelo.transcribe(caminho_do_audio, beam_size=1, language="pt")
        texto_completo = "".join(segment.text for segment in segmentos)

        end_time = time.perf_counter()
        # --- CRONÔMETRO TERMINA AQUI ---

        # 2. CALCULAMOS E IMPRIMIMOS O TEMPO DECORRIDO
        tempo_de_resposta = end_time - start_time
        print(f"\n[BENCHMARK] Tempo de transcrição (Whisper - {NOME_DO_MODELO}): {tempo_de_resposta:.4f} segundos\n")
        
        print(f"[DEBUG] Texto reconhecido: '{texto_completo.strip()}'")
        os.remove(caminho_do_audio)
        
        return texto_completo.strip().lower()
    
    except Exception as e:
        print(f"Ocorreu um erro na transcrição com Faster Whisper: {e}")
        if 'caminho_do_audio' in locals() and os.path.exists(caminho_do_audio):
            os.remove(caminho_do_audio)
        return ""