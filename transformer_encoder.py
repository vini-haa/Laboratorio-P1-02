import numpy as np
import pandas as pd

# ==============================================================================
# PASSO 1: Preparação dos Dados
# ==============================================================================

# Hiperparâmetros do modelo (paper original usa d_model=512, aqui usamos 64 para CPU)
d_model = 64
batch_size = 1

# 1.1 — Vocabulário: mapeamento de palavras para IDs inteiros
vocabulario = {"o": 0, "banco": 1, "bloqueou": 2, "cartao": 3, "do": 4, "cliente": 5}
df_vocab = pd.DataFrame(
    list(vocabulario.items()),
    columns=["palavra", "id"]
)
print("=== Vocabulário ===")
print(df_vocab)
print()

vocab_size = len(vocabulario)

# 1.2 — Frase de entrada convertida em IDs
frase = "o banco bloqueou o cartao do cliente"
tokens = frase.split()
token_ids = [vocabulario[token] for token in tokens]
print(f"Frase: '{frase}'")
print(f"Token IDs: {token_ids}")
print()

seq_length = len(token_ids)

# 1.3 — Tabela de Embeddings simulada (vetores aleatórios para cada palavra)
np.random.seed(42)
tabela_embeddings = np.random.randn(vocab_size, d_model)

# Lookup: seleciona os embeddings correspondentes aos token IDs
embeddings = tabela_embeddings[token_ids]  # shape: (seq_length, d_model)

# 1.4 — Tensor de entrada X com formato 3D: (batch_size, seq_length, d_model)
X = embeddings[np.newaxis, :, :]  # adiciona dimensão do batch
print(f"Shape do tensor de entrada X: {X.shape}")
print(f"  -> (batch_size={batch_size}, seq_length={seq_length}, d_model={d_model})")
print()
