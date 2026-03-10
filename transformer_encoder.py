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

# ==============================================================================
# PASSO 2: O Motor Matemático
# ==============================================================================

# Hiperparâmetros da atenção
num_heads = 8
d_k = d_model // num_heads  # dimensão de cada cabeça (64 / 8 = 8)
d_v = d_k
d_ff = 4 * d_model  # dimensão interna do FFN (256)


# --- 2.1 Softmax manual ---
def softmax(x):
    """Softmax estável numericamente (subtrai o máximo para evitar overflow)."""
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


# --- 2.2 Scaled Dot-Product Attention ---
def scaled_dot_product_attention(Q, K, V):
    """
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
    Q, K, V shape: (batch, heads, seq_len, d_k)
    """
    # Produto escalar entre Q e K transposta
    scores = np.matmul(Q, K.transpose(0, 1, 2, 3).swapaxes(-2, -1))  # (..., seq, seq)

    # Scaling por sqrt(d_k)
    scores = scores / np.sqrt(d_k)

    # Softmax sobre o último eixo
    attention_weights = softmax(scores)

    # Multiplicação pelos valores V
    output = np.matmul(attention_weights, V)  # (..., seq, d_v)
    return output, attention_weights


# --- 2.3 Multi-Head Attention ---
def multi_head_attention(X, W_Q, W_K, W_V, W_O):
    """
    Multi-Head Attention: divide Q, K, V em múltiplas cabeças,
    aplica atenção em paralelo e concatena o resultado.
    X shape: (batch, seq, d_model)
    """
    batch, seq, _ = X.shape

    # Projeções lineares: X @ W -> (batch, seq, d_model)
    Q = np.matmul(X, W_Q)
    K = np.matmul(X, W_K)
    V = np.matmul(X, W_V)

    # Reshape para múltiplas cabeças: (batch, seq, d_model) -> (batch, heads, seq, d_k)
    Q = Q.reshape(batch, seq, num_heads, d_k).transpose(0, 2, 1, 3)
    K = K.reshape(batch, seq, num_heads, d_k).transpose(0, 2, 1, 3)
    V = V.reshape(batch, seq, num_heads, d_v).transpose(0, 2, 1, 3)

    # Scaled Dot-Product Attention em cada cabeça
    att_output, att_weights = scaled_dot_product_attention(Q, K, V)

    # Concatenar cabeças: (batch, heads, seq, d_k) -> (batch, seq, d_model)
    att_output = att_output.transpose(0, 2, 1, 3).reshape(batch, seq, d_model)

    # Projeção de saída
    output = np.matmul(att_output, W_O)
    return output


print("=== Passo 2.1: Scaled Dot-Product Attention implementada ===")
print(f"  num_heads={num_heads}, d_k={d_k}, d_ff={d_ff}")
print()


# --- 2.4 Layer Normalization ---
def layer_norm(x, gamma, beta, epsilon=1e-6):
    """
    LayerNorm: normaliza na dimensão dos features (último eixo).
    Output = LayerNorm(x + Sublayer(x))
    gamma e beta são parâmetros aprendíveis (scale e shift).
    """
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    x_norm = (x - mean) / np.sqrt(var + epsilon)
    return gamma * x_norm + beta


# --- 2.5 Conexão Residual + LayerNorm ---
def add_and_norm(x, sublayer_output, gamma, beta):
    """Add & Norm: soma residual seguida de Layer Normalization."""
    residual = x + sublayer_output
    return layer_norm(residual, gamma, beta)


print("=== Passo 2.2: Conexões Residuais e LayerNorm implementadas ===")
print()


# --- 2.6 Feed-Forward Network (FFN) ---
def feed_forward(x, W1, b1, W2, b2):
    """
    FFN(x) = max(0, x @ W1 + b1) @ W2 + b2
    Expande de d_model para d_ff, aplica ReLU, contrai de volta para d_model.
    """
    # Primeira transformação linear: (batch, seq, d_model) -> (batch, seq, d_ff)
    hidden = np.matmul(x, W1) + b1

    # ReLU: max(0, x)
    hidden = np.maximum(0, hidden)

    # Segunda transformação linear: (batch, seq, d_ff) -> (batch, seq, d_model)
    output = np.matmul(hidden, W2) + b2
    return output


print("=== Passo 2.3: Feed-Forward Network implementada ===")
print()
