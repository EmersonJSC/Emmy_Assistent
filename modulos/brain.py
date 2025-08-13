# Arquivo refatorado final: modulos/brain.py
# Implementação simples e confiável usando a API REST do Generative Language
# Motivo: evita inconsistências entre versões de SDK e funciona com a chave que você já testou via curl.

import os
import time
import logging
import argparse
from typing import Optional

import requests

logger = logging.getLogger(__name__)
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)

# Configurações padrão (override via env)
API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
DEFAULT_MODEL = os.getenv("GENAI_MODEL", "gemini-2.0-flash")
API_BASE = os.getenv("GENAI_API_BASE", "https://generativelanguage.googleapis.com/v1beta")

# Timeouts / retries
HTTP_TIMEOUT = 15  # segundos para cada req
RETRY_DELAYS = [0, 1, 2]  # tentativas: imediata, depois 1s, depois 2s


def _call_generate_content_rest(prompt: str, model: str, api_key: str) -> str:
    url = f"{API_BASE}/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": api_key,
    }
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }

    for attempt, delay in enumerate(RETRY_DELAYS, start=1):
        if delay:
            time.sleep(delay)
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                text = _extract_text_from_response(data)
                if text:
                    return text
                raise RuntimeError("Resposta válida mas sem candidatos detectáveis.")

            first = candidates[0]
            content = first.get("content", {})
            parts = content.get("parts", [])
            if parts:
                return parts[0].get("text", "").strip()

            text = _extract_text_from_response(data)
            if text:
                return text

            raise RuntimeError("Não foi possível extrair texto da resposta da API.")

        except requests.HTTPError as e:
            status = getattr(e.response, "status_code", None)
            logger.warning(f"[Brain] HTTPError na tentativa {attempt}: {status} - {e}")
            if status in (401, 403, 404):
                raise
            last_exc = e
        except Exception as e:
            last_exc = e
            logger.warning(f"[Brain] Erro na tentativa {attempt} do REST generateContent: {e}")
            if attempt == len(RETRY_DELAYS):
                raise
    raise RuntimeError(f"Falha ao chamar generateContent: {last_exc}")


def _extract_text_from_response(data: dict) -> Optional[str]:
    try:
        out = data.get("output") or []
        if out and isinstance(out, list):
            c0 = out[0].get("content") or []
            if c0 and isinstance(c0, list):
                t = c0[0].get("text")
                if t:
                    return t.strip()
    except Exception:
        pass

    def walk(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == "text" and isinstance(v, str):
                    return v
                res = walk(v)
                if res:
                    return res
        elif isinstance(d, list):
            for item in d:
                res = walk(item)
                if res:
                    return res
        return None

    return walk(data)


def gerar_resposta(texto_do_usuario: str, *, model: Optional[str] = None, api_key: Optional[str] = None) -> str:
    model = model or DEFAULT_MODEL
    api_key = api_key or API_KEY

    if not api_key:
        return "Erro: nenhuma chave de API encontrada. Defina GOOGLE_API_KEY no ambiente ou em config.api_config."

    system_prompt = "Você é Emy, uma assistente virtual prestativa e amigável. Responda de forma concisa e direta."
    prompt = f"{system_prompt}\nUsuário: {texto_do_usuario}\nResposta:"

    try:
        text = _call_generate_content_rest(prompt, model, api_key)
        return text
    except requests.HTTPError as e:
        status = getattr(e.response, "status_code", None)
        body = e.response.text if hasattr(e.response, "text") else str(e)
        logger.exception(f"[Brain] HTTPError ao chamar API (status={status}): {body}")
        return f"Erro ao contatar a API do Google: {status} - {body}"
    except Exception as e:
        logger.exception(f"[Brain] Erro ao gerar resposta: {e}")
        return f"Erro ao contatar a API do Google: {e}"


def listar_modelos_rest(api_key: Optional[str] = None) -> dict:
    api_key = api_key or API_KEY
    if not api_key:
        raise RuntimeError("Nenhuma API key disponível. Defina GOOGLE_API_KEY no ambiente.")
    url = f"{API_BASE}/models"
    headers = {"X-goog-api-key": api_key}
    resp = requests.get(url, headers=headers, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def escolher_primeiro_modelo_valido_rest(api_key: Optional[str] = None) -> Optional[str]:
    try:
        data = listar_modelos_rest(api_key)
        models = data.get("models", [])
        for m in models:
            supported = m.get("supportedActions") or []
            if "generateContent" in supported:
                return m.get("name") or m.get("model")
    except Exception as e:
        logger.warning(f"Erro ao listar modelos via REST: {e}")
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ferramentas REST simples para modulos/brain.py")
    parser.add_argument("--list-models", action="store_true", help="Lista modelos disponíveis via REST")
    parser.add_argument("--choose", action="store_true", help="Mostra o primeiro modelo válido para generateContent via REST")
    args = parser.parse_args()

    if args.list_models:
        try:
            print("Listando modelos (REST)...")
            j = listar_modelos_rest()
            import json
            print(json.dumps(j, indent=2, ensure_ascii=False))
        except Exception as e:
            print("Falha ao listar modelos:", e)
    elif args.choose:
        m = escolher_primeiro_modelo_valido_rest()
        if m:
            print("Modelo válido encontrado:", m)
        else:
            print("Nenhum modelo válido identificado via REST. Verifique sua chave.")
    else:
        print("Use --list-models ou --choose para inspecionar modelos, ou invoque gerar_resposta() diretamente no seu app.")
