#Biblioteca para cálculos matemáticos
import numpy as np
#Biblioteca para visualização de dados e gráficos
import matplotlib.pyplot as plt
#Bibliotecas do Scikit-learn para divisão de dados, features e regularização
from sklearn.model_selection import train_test_split as divisao_treino_teste
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

# Formata a exibição do NumPy, aqui remove a notação científica e define a precisão
np.set_printoptions(suppress=True, precision=4)

############################################################################################################################
# --- DECLARAÇÃO DAS FUNÇÕES ---

#Função para calcular o Erro Quadrático Médio Raiz (ERMS)
def calcular_erms(predicoes, alvos):
    return np.sqrt(np.mean((predicoes - alvos) ** 2))

#Função geradora dos dados originais
def funcao_geradora(x):
    return 0.45 * np.tan(5.85 * np.pi * x) + 0.18 * np.exp(0.82 * x) + 0.35

############################################################################################################################

# --- Lógica Principal ---
# O loop a seguir irá executar todo o trabalho duas vezes: uma para N=21 e outra para N=200.
# Aqui, N representa o número de exemplares que serão gerados.
# O loop é usado para evitar repetição de código e facilitar a análise dos resultados para diferentes tamanhos de amostra.
for N in [21, 200]:
    
    print(f"### INICIANDO EXPERIMENTO COMPLETO PARA N = {N} EXEMPLARES ###")

    #Passo 1: Gerar os dados
    # Gerar N exemplares de x entre 0 e 1
    # O linspace calcula o incremento necessário para que de 0 a 1, retorne N exemplares.
    x_total = np.linspace(0, 1, N)
    y_total = funcao_geradora(x_total)
    print(f"Total de exemplares gerados (x): {len(x_total)}")
    print(f"Valores gerados(y):\n{y_total}\n")

    #Passo 2: Separação dos dados em treino e teste
    # Garante uma divisão aleatória e reproduzível dos dados em treino (2/3) e teste (1/3) fixando o estado aleatório em 42.
    xtr, xte, y_tr, y_te = divisao_treino_teste(x_total, y_total, test_size=1/3, random_state=42)
    print(f"Quantidade dos exemplares de Treinamento: {len(xtr)}")
    print(f"Valores (xtr): {xtr}\n")
    print(f"Quantidade dos exemplares de Teste: {len(xte)}")
    print(f"Valores (xte): {xte}\n")

    #Passo 3: Adicionar ruído gaussiano aos dados de entrada do treino
    # A função do numpy, gera números aleatórios, seguindo uma distribuição normal.
    # Aqui, o ruído é adicionado aos dados de entrada (xtr) para simular um cenário mais realista.
    N_treino = len(xtr)
    ruido = 0.0 + 0.05 * np.random.randn(N_treino)
    xtrp = xtr + ruido
    print(f"\nQuantidade dos exemplares de treinamento com ruído: {len(xtrp)}\n")
    print(f"Valores com ruído(xtrp): {xtrp}\n")

    #Passos 4 a 7: Simulação e Análise Polinomial (Sem Regularização)
    graus_polinomio = [1, 3, 5, 7, 9, 11]
    erms_treino_lista = []
    erms_teste_lista = []

    for M in graus_polinomio:
        W_estrela = np.polyfit(xtrp, y_tr, M)
        modelo_polinomial = np.poly1d(W_estrela)
        
        predicoes_treino = modelo_polinomial(xtrp)
        predicoes_teste = modelo_polinomial(xte)
        
        erms_treino = calcular_erms(predicoes_treino, y_tr)
        erms_teste = calcular_erms(predicoes_teste, y_te)
        erms_treino_lista.append(erms_treino)
        erms_teste_lista.append(erms_teste)
        

        plt.figure(figsize=(10, 6))
        x_curva = np.linspace(min(x_total) - 0.1, max(x_total) + 0.1, 200)
        y_curva = modelo_polinomial(x_curva)
        y_verdadeiro = funcao_geradora(x_curva)
        plt.scatter(xtrp, y_tr, color='blue', label='Dados de Treinamento')
        plt.scatter(xte, y_te, color='red', marker='x', s=100, label='Dados de Teste')
        plt.plot(x_curva, y_curva, 'g-', lw=2, label=f'Polinômio Ajustado (M={M})')
        plt.plot(x_curva, y_verdadeiro, 'k:', lw=2, label='Função Original', zorder=0)
        plt.title(f'Ajuste Polinomial para Grau M = {M} (N={N})')
        plt.legend()
        plt.ylim(-10, 10)
        plt.grid(True)
        plt.show()

    #Passo 8: Análise de ERMS vs. Complexidade (Sem Regularização)

    # Cria a figura e plota as linhas de erro
    plt.figure(figsize=(10, 6))
    plt.plot(graus_polinomio, erms_treino_lista, 'bo-', label='ERMS de Treinamento')
    plt.plot(graus_polinomio, erms_teste_lista, 'ro-', label='ERMS de Teste')

    # Adiciona os valores de ERMS como texto no gráfico
    # Loop para adicionar os valores da lista de treino (azul)
    for m, erms in zip(graus_polinomio, erms_treino_lista):
        # O texto será posicionado um pouco acima do ponto azul
        plt.text(m, erms + 0.1, f'{erms:.3f}', ha='center', va='bottom', color='blue', fontsize=10)

    # Loop para adicionar os valores da lista de teste (vermelho)
    for m, erms in zip(graus_polinomio, erms_teste_lista):
        # O texto será posicionado um pouco abaixo do ponto vermelho
        plt.text(m, erms - 0.1, f'{erms:.3f}', ha='center', va='top', color='red', fontsize=10)

    # Configurações do gráfico
    plt.title(f'ERMS vs. Complexidade do Modelo para N={N}')
    plt.xlabel('Grau do Polinômio (M)')
    plt.ylabel('ERMS')
    plt.xticks(graus_polinomio)
    plt.legend()
    plt.grid(True)
    plt.show()

    #Passo 10: Análise de Regularização
    # Aqui, vamos analisar o efeito da regularização usando Ridge Regression com diferentes valores de lambda.    
    lambdas = [0.0001, 0.1, 10.0]

    # Loop para gerar um gráfico de regularização para cada grau M
    for M_reg in graus_polinomio:
        print(f"\nAnalisando Efeito da Regularização para Polinômio de Grau M = {M_reg}")
        
        plt.figure(figsize=(12, 8))
        plt.scatter(xtrp, y_tr, color='blue', label='Dados de Treinamento (com ruído)')
        plt.scatter(xte, y_te, color='red', marker='x', s=100, label='Dados de Teste (Alvos)')
        
        x_curva_reg = np.linspace(min(x_total) - 0.1, max(x_total) + 0.1, 200)
        y_verdadeiro = funcao_geradora(x_curva_reg)
        plt.plot(x_curva_reg, y_verdadeiro, 'k:', lw=2, label='Função Original (Verdadeira)', zorder=0)

        # Loop que testa cada nível de rigidez (lambda)
        for l in lambdas:
            modelo_regularizado = make_pipeline(
                PolynomialFeatures(degree=M_reg),
                Ridge(alpha=l)
            )
            modelo_regularizado.fit(xtrp.reshape(-1, 1), y_tr)
            
            predicoes_teste_reg = modelo_regularizado.predict(xte.reshape(-1, 1))
            erms_teste_reg = calcular_erms(predicoes_teste_reg, y_te)
            
            y_curva_reg = modelo_regularizado.predict(x_curva_reg.reshape(-1, 1))
            plt.plot(x_curva_reg, y_curva_reg, lw=2, label=f'Modelo com $\\lambda$={l} (ERMS Teste={erms_teste_reg:.4f})')

        plt.title(f'Efeito da Regularização para Polinômio M={M_reg} (N={N})')
        plt.xlabel('Entrada x')
        plt.ylabel('Saída y')
        plt.legend()
        plt.ylim(-10, 10)
        plt.grid(True)
        plt.show()
