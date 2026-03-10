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

# ==============================================================================
# PASSO 3: Empilhando N=6 Camadas do Encoder
# ==============================================================================

N = 6  # número de camadas do encoder

# Inicializar pesos aleatórios para cada uma das N camadas
# Cada camada tem seu próprio conjunto de pesos independentes
layers_params = []
for i in range(N):
    params = {
        # Pesos da Multi-Head Attention
        "W_Q": np.random.randn(d_model, d_model) * 0.1,
        "W_K": np.random.randn(d_model, d_model) * 0.1,
        "W_V": np.random.randn(d_model, d_model) * 0.1,
        "W_O": np.random.randn(d_model, d_model) * 0.1,
        # LayerNorm 1 (após atenção): gamma e beta
        "gamma1": np.ones((1, 1, d_model)),
        "beta1": np.zeros((1, 1, d_model)),
        # Pesos do FFN
        "W1": np.random.randn(d_model, d_ff) * 0.1,
        "b1": np.zeros((1, 1, d_ff)),
        "W2": np.random.randn(d_ff, d_model) * 0.1,
        "b2": np.zeros((1, 1, d_model)),
        # LayerNorm 2 (após FFN): gamma e beta
        "gamma2": np.ones((1, 1, d_model)),
        "beta2": np.zeros((1, 1, d_model)),
    }
    layers_params.append(params)

print(f"=== Passo 3: Executando Forward Pass com N={N} camadas ===")
print(f"Shape de entrada: {X.shape}")
print()

# Forward Pass através das N=6 camadas
Z = X.copy()  # cópia do tensor de entrada

for i in range(N):
    p = layers_params[i]

    # 1. Self-Attention
    X_att = multi_head_attention(Z, p["W_Q"], p["W_K"], p["W_V"], p["W_O"])

    # 2. Add & Norm (residual + LayerNorm após atenção)
    X_norm1 = add_and_norm(Z, X_att, p["gamma1"], p["beta1"])

    # 3. Feed-Forward Network
    X_ffn = feed_forward(X_norm1, p["W1"], p["b1"], p["W2"], p["b2"])

    # 4. Add & Norm (residual + LayerNorm após FFN)
    X_out = add_and_norm(X_norm1, X_ffn, p["gamma2"], p["beta2"])

    # 5. Output vira input da próxima camada
    Z = X_out

    print(f"  Camada {i+1}/{N} concluída — shape: {Z.shape}")

print()
print(f"=== Resultado Final ===")
print(f"Shape do vetor Z (saída do Encoder): {Z.shape}")
print(f"  -> (batch_size={Z.shape[0]}, seq_length={Z.shape[1]}, d_model={Z.shape[2]})")
print()
print("Validação de sanidade:")
print(f"  Shape entrada X: {X.shape}")
print(f"  Shape saída  Z: {Z.shape}")
print(f"  Dimensões preservadas: {X.shape == Z.shape}")
print()
print("Amostra dos primeiros 5 valores do token 0 na saída Z:")
print(f"  {Z[0, 0, :5]}")
print()
print("Forward Pass do Transformer Encoder concluído com sucesso!")
