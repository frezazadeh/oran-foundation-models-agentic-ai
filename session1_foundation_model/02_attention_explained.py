"""
Step 2 - Self-attention, the heart of every foundation model
============================================================

Before using PyTorch's ready-made Transformer, we compute self-attention
by hand on a very short KPI sequence, so every number can be inspected.

    For each time step (token) we compute three vectors:
        Query  q = x Wq   "what am I looking for?"
        Key    k = x Wk   "what do I contain?"
        Value  v = x Wv   "what do I pass on?"

    attention weights = softmax( Q K^T / sqrt(d) )     (who looks at whom)
    output            = attention weights @ V          (mix of values)

Run:  python 02_attention_explained.py
"""

import numpy as np

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)

# --- 1. A tiny input: 6 time steps of PRB utilisation and latency ----------
#        (step 3 is a congestion event: high load, high latency)
x = np.array([
    [0.2, 10.0],
    [0.3, 11.0],
    [0.3, 11.0],
    [0.9, 35.0],    # <- congestion
    [0.4, 12.0],
    [0.2, 10.0],
])
x = (x - x.mean(axis=0)) / x.std(axis=0)          # normalise each KPI
T, F = x.shape
d = 4                                             # size of q / k / v vectors

# --- 2. Projection matrices (learned during training; random here) --------
Wq, Wk, Wv = (rng.normal(size=(F, d)) for _ in range(3))
Q, K, V = x @ Wq, x @ Wk, x @ Wv


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)


# --- 3. Scaled dot-product attention --------------------------------------
scores = Q @ K.T / np.sqrt(d)            # (T, T) similarity of every pair
weights = softmax(scores)                # each row sums to 1
output = weights @ V                     # (T, d) new, context-aware tokens

print("Attention weights (row = time step looking, column = time step looked at)")
print("        " + "  ".join(f"t{j}  " for j in range(T)))
for i in range(T):
    print(f"  t{i}  ", weights[i])

print("\nEach row sums to 1:", weights.sum(axis=1))
print("\nOutput tokens (each one now carries information from the whole day):")
print(output)

# --- 4. Masking: what the foundation model does in pre-training ------------
print("\n--- Masked modelling ---")
print("Hide step 3. The model must guess it from the other steps, using the")
print("same attention mechanism. After training on thousands of days it")
print("learns daily rhythms, KPI correlations and what 'normal' looks like.")

print("""
Multi-head attention = run this several times in parallel with different
Wq/Wk/Wv (our model uses 4 heads), then concatenate the results.
A Transformer layer = multi-head attention + small feed-forward network
+ residual connections + layer normalisation. Stack 2 of them -> our FM.
""")
