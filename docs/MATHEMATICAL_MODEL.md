# Mathematical model

This document describes the corrected implementation. [The archived experiments](../results/RESULTS_REPORT.md) used the earlier training objective, hash function and metrics.

## 1. Embeddings and loop depth

For width $D$, the default embedding is $e_t=\operatorname{RMSNorm}(\sqrt D\,E[x_t])$. The causal smear adds $\sigma(w_s^\top e_{t,1:r}+b_s)e_{t-1}$, with $r=\min(12,D)$ and a zero predecessor at the start of an uncached sequence. The result is copied into each of $n$ streams. Without mHC there is one stream.

There are $L_{\rm pre}+L_{\rm core}+L_{\rm coda}$ physical layers. With $K$ core passes, there are $L_{\rm pre}+K L_{\rm core}+L_{\rm coda}$ logical visits. At each core entry the model adds the following vector to each stream.

```math
W_{\rm up}^{(p)}\operatorname{SiLU}
\left(W_{\rm down}^{(p)}\operatorname{RMSNorm}(\bar h)\right)+b_{\rm up}^{(p)}+e^{(p)}
```

The first summary is the current stream mean. Subsequent summaries are the preceding core outputs averaged over streams. The up projection, bias and pass embedding start at zero. Extra passes reuse the last trained gate. Every logical visit has its own KV and convolution history. A populated `PassCache` is tied to one schedule.

## 2. Birkhoff routing and its stability bound

At a single token write the state as $X\in\mathbb R^{n\times D}$. A fused linear map of $\operatorname{RMSNorm}(\operatorname{vec}(X))$ produces three sets of features $u,v,z$. Define

```math
a=\sigma(\alpha_a u+b_a),\qquad b=2\sigma(\alpha_b v+b_b),\qquad
w=\operatorname{softmax}(\alpha_z z+b_z).
```

In `bvn` mode, let $P_k$ enumerate every permutation matrix, starting at the identity. There are 24 for $n=4$. The identity bias is 0 and all other biases are −8. This favors the identity without making the initial routing exactly equal to it.

```math
M=\sum_{k=1}^{n!}w_kP_k,\qquad
M_{ij}=\sum_{k:\,P_{k,ij}=1}w_k.
```

The implementation sums the $(n-1)!$ relevant probabilities for each entry in FP32, even under autocast. The fused and reference stream writes keep the matrix in FP32 and return the stream dtype. A rounded output can still incur FP16 or BF16 error.

**Proof for the linear mixer.** In real arithmetic $M$ is entrywise nonnegative and both $M\mathbf1$ and $M^\top\mathbf1$ equal $\mathbf1$. For any $U$, permutation preserves Frobenius norm, hence

```math
\|MU\|_F\leq \sum_k w_k\|P_kU\|_F=\|U\|_F.
```

The spectral norm is exactly 1 because $M$ fixes the all-ones vector. Products of such matrices preserve nonnegativity and both unit marginals, and obey the same bound. These statements concern the realized linear mix. The normalized sublayer with input $a^\top X$ produces $y$, and the actual write is

```math
X'=M(X)X+b(X)y(X)^\top,\qquad
\|X'\|_F\leq \|X\|_F+2\sqrt n\,\|y\|_2.
```

For post-RMSNorm with gain $\gamma$ and positive epsilon, $\|y\|_2\leq\sqrt D\|\gamma\|_\infty$. This bounds an individual addition at fixed gains. Additions can accumulate, gains can change, and the differential includes $(dM)X$, $(db)y^\top$ and $b(dy)^\top$. There is no depth-independent activation or gradient bound from the mixer alone. In particular, identical all-ones streams with unit post-gates and an all-ones update double their norm.

### Finite Sinkhorn ablation

Start at the matrix of logits $Z$. Each iteration first normalizes columns, then rows.

```math
C_{ij}=Z_{ij}-\log\sum_r e^{Z_{rj}},\qquad
Z'_{ij}=C_{ij}-\log\sum_s e^{C_{is}}.
```

After the specified positive number of iterations, exponentiate and divide by the row sum floored at `eps`. At the default epsilon the row sums are near one. Columns can still have residual error, so the exact Birkhoff bound need not hold. For a log-normalization $u=x-\operatorname{LSE}(x)$ the reverse map sends $g$ to $g-\operatorname{softmax}(x)\sum_i g_i$. Eager Triton replays the finite PyTorch computation in backward, including final renormalization. It trades recomputation for the derivative of the actual iteration. The default BvN path never calls this solver.

## 3. Routing across depth

The first boundary records one completed block. At later boundaries the model attends over at most $W$ completed block outputs, including the newest one. Zero window means full history. For each token, stream and subspace head $h$ of width $d_h$, keys are obtained by normalizing each full-width source before splitting it into heads.

```math
p_j^{(h)}=\operatorname{softmax}_j\left(
\frac{\langle w^{(h)},K_j^{(h)}\rangle}{\sqrt{d_h}}-
\operatorname{softplus}(\rho_h)(m-j)\right),\qquad
Y^{(h)}=\sum_j p_j^{(h)}V_j^{(h)}.
```

Here $m$ indexes the newest source. Zero pseudo-queries give uniform weights only with decay disabled. The default $\rho_h=-4$ gives a small recency preference. New models allocate modules only for boundaries with at least two sources. Extra passes reuse the last available module. The window bounds the number of sources per depth attention operation. KV memory still grows with the number of logical visits.

## 4. Conditional n-gram memory

For each token the canonical map optionally merges normalized token surfaces. Each head reads a causal window from newest to oldest. In routing version 2 a missing token has ID −1, distinct from real ID 0. For ID $c$ and the head- and offset-specific multiplier $m$, compute $u=(c+1)m\bmod 2^{32}$. Set $v=((u\mathbin{\mathrm{xor}}(u\gg16))\cdot\mathtt{0x45D9F3B})\bmod 2^{32}$. The accumulator starts at zero and updates as

```math
A\leftarrow(1315423911A+(v\mathbin{\mathrm{xor}}(v\gg16)))\bmod S.
```

Head offsets select disjoint regions of the embedding table. Mixing before the reduction removes the automatic alias of $c$ and $c+S$ in the old linear hash. Finite tables still permit collisions. With fixed orders and heads the lookup cost per token is constant in sequence length. The complete module also uses projections and a depthwise convolution.

For concatenated lookup vector $z$, let $(k,v)=W_{kv}z$. The injected update is

```math
\alpha=\sigma\left(\langle\operatorname{RMSNorm}(h),\operatorname{RMSNorm}(k)\rangle/\sqrt D+b_g\right),\qquad
\Delta h=W_o\operatorname{SiLU}\left(\alpha v+\operatorname{Conv}_{\rm causal}(\alpha v)\right).
```

The zero output projection makes the initial injection zero. Checkpoints with no routing version load the original linear hash, padding convention and depth-module numbering. Changing the hash on a trained table would silently change its meaning.

## 5. Attention, clipping and experts

DIFF V2 runs causal grouped-query attention with twice as many query heads as output heads. Interleaved pairs share a KV group and combine as $A_{2h}-\sigma(\lambda_h(x))A_{2h+1}$ before the output projection. Optional Q/K RMSNorm runs before RoPE. The value residual mixes current projected values with the first visit's values via a learned per-KV-head sigmoid gate.

The clipping statistic uses post-RoPE norms. With $g(h)$ the KV group of query head $h$, compute

```math
B=\max_{b,h,t}\frac{\|q_{bht}\|_2\max_{s\leq t}\|k_{b,g(h),s}\|_2}{\sqrt{d_h}}.
```

Cauchy–Schwarz bounds the absolute causal logits by $B$. Each physical attention module accumulates its maximum across visits and microbatches. For threshold $\tau>0$ define $\eta=\tau/\max(\tau,B)$. After the optimizer update, scale Q and K normalization gains by $\eta^\alpha$ and $\eta^{1-\alpha}$ respectively. With QK normalization disabled, scale the corresponding projection rows. Values are untouched. For the same projections and inputs this rescales scores by $\eta$. The bound can be conservative and cannot guarantee a cap on future batches. Step-local statistics are cleared even on a skipped step.

The optional Derf transform is $\gamma\odot\operatorname{erf}(\alpha x+s)+\beta$. A sparse MoE selects the top $k$ entries of $\operatorname{softmax}(r)+b$ and applies a softmax over the selected original logits $r$. This avoids dividing by tiny global probability mass. After an accepted step the load bias shifts by a clipped sign update toward equal assignment counts.

## 6. Training objective

Let $I$ be the set of supervised tokens, $N=\max(1,|I|)$ and $C_i$ the final post-coda cross-entropy. The main loss is

```math
\frac1N\sum_{i\in I}\left[C_i+\lambda_z(\log Z_i)^2\right],
\qquad \frac{\partial L}{\partial z_{iv}}=
\frac{p_{iv}(1+2\lambda_z\log Z_i)-\mathbf1[v=y_i]}N,\quad i\in I.
```

Evaluation disables all training penalties. Chunking retains token losses while limiting the size of each vocabulary projection. MTP combines the current hidden state with a detached embedding of the next target and predicts the following target. Both targets must be supervised. MTP is averaged over its own valid pairs. Empty masks contribute zero.

For $K>1$, let $q_{pi}$ be the sigmoid hazard after intermediate pass $p$. Set $S_{1i}=1$, $p_{pi}=S_{pi}q_{pi}$ and $S_{p+1,i}=S_{pi}(1-q_{pi})$ for $p<K$. The last probability is $p_{Ki}=S_{Ki}$, so probabilities telescope to one. The early costs use the normalized core summaries and shared language head. The last cost is $C_i$, excluding the z-penalty. The additional loss is

```math
\frac1N\sum_{i\in I}\left[\lambda_e\sum_{p=1}^K p_{pi}C_{pi}
+\lambda_H\sum_{p=1}^K p_{pi}\log p_{pi}\right].
```

This preserves the token correspondence between hazards and costs. The entropy term encourages dispersion. There is no explicit charge per unit of compute. Inference defaults to full depth. Setting `exit_threshold` in $(0,1]$ selects each token's first intermediate prediction whose cumulative exit probability reaches the threshold, falling back to the coda. Uncached inference can stop when all tokens have exited. Cached generation computes every depth to populate the history needed by future tokens.

## 7. Optimizer and cost accounting

For a gradient matrix oriented so the shorter dimension comes first, set $X=G/(1.02\max(\|G\|_F,\epsilon))$, $R_0=XX^\top$, $Y_0=I$. The Gram iteration uses

```math
M_i=a_i I+b_iR_i+c_iR_i^2,\quad Y_{i+1}=M_iY_i,\quad R_{i+1}=M_iR_iM_i^\top.
```

By induction $R_i=(Y_iX)(Y_iX)^\top$. In exact arithmetic $Y_kX$ equals the corresponding direct polynomial update. The five-step polynomial approximates the polar factor. NorMuon divides each row by the square root of its running mean square plus epsilon, then rescales the matrix to the original Frobenius norm with numerical floors. Cautious weight decay uses the mask $\mathbf1[U\odot W\geq0]$. The WSD schedule reaches its minimum on the last cooldown update. SWA averages accepted snapshots as $\theta_k=\theta_{k-1}+(\theta^{(k)}-\theta_{k-1})/k$.

`forward_flops_per_token(T)` estimates two FLOPs per multiply-add. Each visited linear projection contributes twice its weight size. Routed expert terms count only $k$ experts. Causal score and value products add $2(T+1)d_q$ per visit for total query width $d_q$. The estimate includes stream mixing, depth scores, convolution, Engram projections, cross-loop messages, auxiliary heads and vocabulary products. With MTP and exit supervision active, the vocabulary term is $2DV[1+(T-1)/T+(K-1)]$. A dense model omits the last term. Weight tying saves parameters while leaving these products in place.

Training uses three times the forward estimate for forward plus two backward products. It excludes activation and chunk recomputation, optimizer work, padding, memory traffic, nonlinearities and most elementwise operations. This estimate cannot certify a hardware FLOP budget. Archived `flops_per_token` used six times visited layer parameters only.

## 8. Evaluation

* **Bits per byte** divides total token NLL by $\ln(2)$ times the raw UTF-8 byte count. Each nonempty sample starts with a context marker so its first token is scored too. Each window scores at most the model context length of targets. Very long samples have truncated context at window boundaries. Pass `start_token_id` for custom encoders. Otherwise the scorer tries the bound tokenizer's EOT, model BOS/EOS, then zero for synthetic encoders.
* **Multiple choice** scores every completion token and normalizes by completion bytes. The centered task score is $(a-c)/(1-c)$ where $a$ is normalized accuracy and $c$ is the mean reciprocal number of choices. The aggregate averages evaluated tasks. Compare aggregates only for identical task sets.
* **Tuned lens** learns one affine residual probe per visit and averages $D_{\rm KL}(p_{\rm final}\Vert p_{\rm probe})$ over tokens, in nats. The vocabulary axis is summed.
* **Paired comparison** requires matching tokenizers and sequence digests. The moving-block bootstrap reports a percentile interval for candidate minus baseline. With observed mean $d$, replicate means $d_b^*$ and $R$ draws, the approximate lower-tail test at null mean zero uses $(1+\#\{d_b^*-d\leq d\})/(R+1)$. The separate fraction of nonnegative draws is descriptive. These unadjusted estimates depend on block length, measure sequence variability for fixed checkpoints and exclude training-seed variation. A confidence interval containing zero establishes neither superiority nor equivalence.
