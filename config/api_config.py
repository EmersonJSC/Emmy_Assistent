# Arquivo: config/api_config.py

import os
from dotenv import load_dotenv

# Carrega as variáveis de ambiente de um arquivo .env na raiz do projeto
load_dotenv()

# Obtenha a chave da API do Google AI Studio das variáveis de ambiente
# Crie um arquivo .env na raiz do projeto e adicione a linha:
# GOOGLE_API_KEY="sua_chave_de_api_aqui"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")