# Salve como scripts/list_models.py e rode: python scripts/list_models.py
import os
from google import genai   # SDK moderno

# opcional: passe a chave diretamente; por padrão o client pega GEMINI_API_KEY do env
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=api_key)  # ou genai.Client() se usar env var

print("Modelos que suportam generateContent:\n")
for m in client.models.list():         # iterator de modelos
    # m.supported_actions é uma lista; filtramos por generateContent
    if "generateContent" in getattr(m, "supported_actions", []):
        print("-", m.name)
