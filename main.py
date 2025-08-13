# Arquivo: main.py (Versão Final e Limpa)

# Importar a configuração da API PRIMEIRO.
# Isso garante que a função load_dotenv() em api_config.py seja executada
# antes que qualquer outro módulo (como o 'brain') tente acessar as variáveis de ambiente.
from config import api_config
# As importações devem corresponder aos seus nomes de arquivo
#from modulos.heard import ouvir_e_transcrever
from modulos.speak import falar
from modulos.brain import gerar_resposta

def main():
    """
    Função principal que executa o loop da assistente.
    """
    # Uma saudação inicial para sabermos que o sistema está pronto
    falar("Sistema iniciado e pronto para começar.")

    while True:
        # --- OPÇÃO 1: Ouvir o comando (descomente a linha abaixo para usar) ---
        # texto_entrada = ouvir_e_transcrever()

        # --- OPÇÃO 2: Digitar o comando (padrão atual) ---
        # A função input() pausa o programa e espera o usuário digitar algo e apertar Enter.
        texto_entrada = input("Você: ")

        # 2. Processa o comando se algo foi digitado/ouvido
        if texto_entrada:
            # Comando para encerrar
            if "encerrar" in texto_entrada or "desligar" in texto_entrada:
                falar("Encerrando o sistema. Até logo!")
                break

            # 3. Gera uma resposta com a IA
            print(f"Processando: '{texto_entrada}'")
            resposta_ia = gerar_resposta(texto_entrada)
            print(f"Resposta da IA: {resposta_ia}")

            # 4. Fala a resposta
            falar(resposta_ia)

if __name__ == "__main__":
    main()