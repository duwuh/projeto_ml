# Detecção de Fraudes em Cartão de Crédito

Projeto da disciplina CIN0144 para detecção de anomalias em transações de cartão de crédito. O trabalho compara três abordagens treinadas apenas com transações legítimas:

- Local Outlier Factor (LOF)
- Isolation Forest
- Autoencoder

O conjunto utilizado é o [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), disponibilizado pelo Kaggle. O arquivo `creditcard.csv` **não** é versionado neste repositório.

## Organização

```
├── data/                 # Dados locais, ignorados pelo Git
├── notebooks/            # Roteiro para exploração e apresentação
├── results/              # Métricas, parâmetros e gráficos gerados
├── src/fraud_detection/  # Código reutilizável do projeto
├── run_experiment.py     # Ponto de entrada do experimento completo
└── requirements.txt
```

## Como executar

1. Crie e ative um ambiente virtual Python 3.10+.
2. Instale as dependências: `pip install -r requirements.txt`.
3. Baixe `creditcard.csv` pelo Kaggle e salve-o em `data/raw/creditcard.csv`.
4. Execute `python run_experiment.py --data data/raw/creditcard.csv`.

O comando gera em `results/` a seleção de atributos, as buscas de hiperparâmetros, as métricas no teste e os limiares definidos na validação. Para uma execução rápida, use `--quick`; para dispensar o Autoencoder, use `--skip-autoencoder`.

## Metodologia

O fluxo remove duplicatas, remove outliers extremos somente da classe legítima, cria `amount_to_mean_ratio`, divide os dados de forma estratificada (60/20/20), escala `Amount` e `Time` com `RobustScaler` ajustado no treino e seleciona atributos por correlação absoluta com a variável-alvo. Os modelos são ajustados somente em exemplos legítimos; a validação escolhe o limiar que maximiza F3, priorizando recall, e o teste fica reservado para a comparação final.

## Reprodutibilidade e ética

As sementes aleatórias estão fixadas em 42. Este projeto é acadêmico e não deve ser usado isoladamente para bloquear transações reais sem validação adicional, monitoramento de viés e avaliação de custos operacionais.
