// AI / machine-learning terminology.
// Schema is documented in CONTRIBUTING.md and enforced by test/data.test.js.

export default [
  // ── Architectures ────────────────────────────────────────────────────────
  {
    id: "transformer",
    term: "Transformer",
    aliases: ["transformer architecture", "transformer model"],
    tags: ["architecture", "llm"],
    short: "Neural network architecture built from stacked attention + feed-forward blocks; the basis of modern LLMs.",
    definition:
      "Introduced in \"Attention Is All You Need\" (Vaswani et al., 2017). Each layer applies self-attention (every token looks at every other token) followed by a small feed-forward network, with residual connections and layer normalization around both. Because attention processes all positions in parallel, transformers train far faster on GPUs than recurrent networks. GPT-style models use only the decoder stack; BERT-style models use only the encoder.",
    formula: "x = x + Attention(LayerNorm(x))\nx = x + FFN(LayerNorm(x))",
    where: [
      ["x", "the sequence of token vectors flowing through the block"],
      ["Attention", "multi-head self-attention sublayer"],
      ["LayerNorm", "layer normalization applied before each sublayer"],
      ["FFN", "position-wise feed-forward network sublayer"],
      ["x = x +", "residual connection: add the sublayer output back onto x"],
    ],
    js: `// One pre-norm transformer block (shapes: x is [seqLen][dModel])
function transformerBlock(x, p) {
  x = add(x, multiHeadAttention(layerNorm(x), p.attn));
  x = add(x, feedForward(layerNorm(x), p.ffn));
  return x;
}`,
    related: ["self-attention", "multi-head-attention", "feed-forward-network", "residual-connection", "layer-normalization", "encoder-decoder"],
  },
  {
    id: "llm",
    term: "Large Language Model",
    aliases: ["LLM", "LLMs", "language model", "language models", "LM", "GPT", "generative pre-trained transformer"],
    tags: ["llm", "architecture"],
    short: "A very large neural network (usually a decoder-only transformer) trained to predict the next token of text.",
    definition:
      "LLMs are pretrained on trillions of tokens of text with a simple next-token objective, then fine-tuned (SFT, RLHF) to follow instructions. \"Large\" typically means billions of parameters. Despite the simple objective, at scale they acquire broad knowledge and abilities like translation, coding and in-context learning.",
    formula: "p(text) = Π_t p(tokenₜ | tokens<ₜ)",
    where: [
      ["p(text)", "probability the model assigns to the whole text"],
      ["p", "probability under the model"],
      ["tokenₜ", "the token at position t"],
      ["tokens<ₜ", "all tokens before position t (the context so far)"],
      ["Π_t", "multiply the per-token probabilities over every position t"],
    ],
    js: `// Everything an LLM does, conceptually:
let ids = tokenize(prompt);
while (!done(ids)) ids.push(sample(softmax(model(ids).at(-1))));
return detokenize(ids);`,
    related: ["transformer", "autoregressive", "token", "pretraining", "fine-tuning", "scaling-laws"],
  },
  {
    id: "attention",
    term: "Attention",
    aliases: ["attention mechanism", "scaled dot-product attention", "dot-product attention"],
    tags: ["architecture", "llm"],
    short: "Computes a weighted average of values, where weights come from how well a query matches each key.",
    definition:
      "Each position produces a query (Q), key (K) and value (V) vector. Scores are the dot products of a query with every key, scaled by √dₖ to keep them from growing too large, then turned into weights with softmax. The output is the weighted sum of the values. Think of it as a soft, differentiable hash-map lookup: instead of returning the one value whose key matches exactly, it returns a blend of all values weighted by similarity.",
    formula: "Attention(Q, K, V) = softmax(QKᵀ / √dₖ) · V",
    where: [
      ["Attention(Q, K, V)", "attention output for queries Q, keys K and values V"],
      ["Q", "queries: what each position is looking for"],
      ["K", "keys: what each position offers to be matched against"],
      ["V", "values: the content that gets mixed together"],
      ["QKᵀ", "every query dotted with every key = similarity scores"],
      ["dₖ", "dimension of the key vectors; √dₖ keeps scores from growing too large"],
      ["softmax", "turns each row of scores into weights that sum to 1"],
    ],
    js: `// Soft dictionary lookup for a single query vector q
function attention(q, keys, values) {
  const d = q.length;
  const scores = keys.map(k => dot(q, k) / Math.sqrt(d));
  const weights = softmax(scores);            // sums to 1
  return values[0].map((_, j) =>
    values.reduce((acc, v, i) => acc + weights[i] * v[j], 0));
}`,
    related: ["self-attention", "multi-head-attention", "softmax", "dot-product", "causal-mask"],
  },
  {
    id: "self-attention",
    term: "Self-Attention",
    aliases: ["intra-attention"],
    tags: ["architecture", "llm"],
    short: "Attention where queries, keys and values all come from the same sequence.",
    definition:
      "In self-attention each token in a sequence attends to the other tokens in that same sequence, letting the model mix in context (e.g. resolving what \"it\" refers to). Q, K and V are produced by multiplying the same input X by three learned weight matrices. Cost is O(n²) in sequence length because every token is compared with every other token. Contrast with cross-attention, where queries come from one sequence and keys/values from another.",
    formula: "Q = XW_Q,  K = XW_K,  V = XW_V\nout = softmax(QKᵀ / √dₖ) V",
    where: [
      ["X", "input sequence, one row per token"],
      ["W_Q", "learned weight matrix that produces queries (likewise W_K, W_V)"],
      ["W_K", "learned weight matrix that produces keys"],
      ["W_V", "learned weight matrix that produces values"],
      ["Q", "queries"],
      ["K", "keys"],
      ["V", "values"],
      ["dₖ", "key dimension"],
      ["softmax", "normalizes scores into attention weights"],
      ["out", "the attended output, one row per token"],
    ],
    js: `const Q = matmul(X, Wq), K = matmul(X, Wk), V = matmul(X, Wv);
const out = matmul(softmaxRows(scale(matmul(Q, transpose(K)), 1 / Math.sqrt(dk))), V);`,
    related: ["attention", "multi-head-attention", "transformer", "matrix-multiplication"],
  },
  {
    id: "multi-head-attention",
    term: "Multi-Head Attention",
    aliases: ["MHA", "multihead attention", "attention heads", "attention head"],
    tags: ["architecture", "llm"],
    short: "Runs several attention operations in parallel on smaller slices, then concatenates the results.",
    definition:
      "Instead of one attention over the full model dimension, the input is projected into h lower-dimensional \"heads\" (d_model / h each). Each head can specialise in a different relationship (syntax, coreference, position). Outputs are concatenated and projected back with W_O. Variants such as multi-query attention (MQA) and grouped-query attention (GQA) share keys/values across heads to shrink the KV cache.",
    formula: "MultiHead(X) = Concat(head₁, …, head_h) W_O\nheadᵢ = Attention(XW_Qⁱ, XW_Kⁱ, XW_Vⁱ)",
    where: [
      ["MultiHead(X)", "multi-head attention applied to input X"],
      ["headᵢ", "output of the i-th attention head"],
      ["head₁", "the first head"],
      ["head_h", "the last head; h is the number of heads"],
      ["Concat", "join the heads' outputs side by side"],
      ["W_O", "learned output projection back to model dimension"],
      ["Attention", "scaled dot-product attention"],
      ["X", "input sequence"],
      ["W_Qⁱ", "head i's query projection (likewise W_Kⁱ, W_Vⁱ); ⁱ is a head index, not a power"],
      ["W_Kⁱ", "head i's key projection"],
      ["W_Vⁱ", "head i's value projection"],
    ],
    js: `const heads = range(h).map(i =>
  selfAttention(X, Wq[i], Wk[i], Wv[i]));
const out = matmul(concatColumns(heads), Wo);`,
    related: ["attention", "self-attention", "kv-cache"],
  },
  {
    id: "causal-mask",
    term: "Causal Mask",
    aliases: ["attention mask", "look-ahead mask", "causal attention", "masked attention"],
    tags: ["architecture", "llm"],
    short: "Prevents a token from attending to tokens that come after it.",
    definition:
      "Autoregressive models must predict token t using only tokens < t. The causal mask sets attention scores for future positions to −∞ before the softmax, so their weights become exactly 0. The mask is a lower-triangular matrix. Padding masks work the same way but hide padding tokens instead.",
    formula: "scoresᵢⱼ = −∞  if j > i",
    where: [
      ["scoresᵢⱼ", "attention score from query position i to key position j"],
      ["i", "the position doing the attending"],
      ["j", "the position being attended to"],
      ["−∞", "negative infinity; softmax turns it into a weight of exactly 0"],
      ["if j > i", "only for positions in the future of i"],
    ],
    js: `for (let i = 0; i < n; i++)
  for (let j = i + 1; j < n; j++)
    scores[i][j] = -Infinity;   // softmax turns this into 0`,
    related: ["attention", "autoregressive"],
  },
  {
    id: "kv-cache",
    term: "KV Cache",
    aliases: ["key-value cache", "kv caching"],
    tags: ["inference", "llm", "performance"],
    short: "Stores past keys and values during generation so they are not recomputed for every new token.",
    definition:
      "When generating token by token, the keys and values for earlier tokens never change. Caching them turns each generation step from O(n²) recomputation into O(n) work for the single new token. The trade-off is memory: the cache grows linearly with context length × layers × heads, and is often the main memory bottleneck when serving long contexts.",
    js: `const cache = { K: [], V: [] };
function step(xNew) {
  cache.K.push(matvec(Wk, xNew));
  cache.V.push(matvec(Wv, xNew));
  return attention(matvec(Wq, xNew), cache.K, cache.V); // memoised
}`,
    related: ["attention", "autoregressive", "inference", "context-window"],
  },
  {
    id: "flash-attention",
    term: "FlashAttention",
    aliases: ["flash attention"],
    tags: ["performance", "inference"],
    short: "An exact attention algorithm that is fast because it minimises GPU memory reads/writes.",
    definition:
      "FlashAttention (Dao et al., 2022) computes the same result as standard attention but processes Q, K, V in tiles that fit in fast on-chip SRAM, using an online softmax so the full n×n score matrix is never materialised in slow GPU memory. It is \"IO-aware\": the speedup comes from fewer memory transfers, not fewer FLOPs.",
    related: ["attention", "log-sum-exp", "flops"],
  },
  {
    id: "positional-encoding",
    term: "Positional Encoding",
    aliases: ["position embedding", "positional embedding", "sinusoidal encoding"],
    tags: ["architecture", "llm"],
    short: "Injects token order into a transformer, which is otherwise order-blind.",
    definition:
      "Attention treats its input as a set, so \"dog bites man\" and \"man bites dog\" would look identical. Positional encodings add (or rotate in) a position-dependent vector to each token embedding. The original transformer used fixed sine/cosine waves of different frequencies; later models use learned embeddings, RoPE or ALiBi.",
    formula: "PE(pos, 2i) = sin(pos / 10000^(2i/d))\nPE(pos, 2i+1) = cos(pos / 10000^(2i/d))",
    where: [
      ["PE", "the positional encoding vector"],
      ["pos", "token position in the sequence (0, 1, 2, …)"],
      ["2i", "even dimension index; 2i+1 is the odd one next to it"],
      ["d", "model (embedding) dimension"],
      ["10000", "base constant that sets the range of wavelengths"],
      ["sin", "sine wave for even dimensions"],
      ["cos", "cosine wave for odd dimensions"],
    ],
    js: `const pe = (pos, d) => Array.from({ length: d }, (_, k) => {
  const angle = pos / 10000 ** ((2 * Math.floor(k / 2)) / d);
  return k % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
});`,
    related: ["rope", "embedding", "transformer"],
  },
  {
    id: "rope",
    term: "Rotary Position Embedding",
    aliases: ["RoPE", "rotary embedding", "rotary positional embedding"],
    tags: ["architecture", "llm"],
    short: "Encodes position by rotating query/key vector pairs by an angle proportional to position.",
    definition:
      "RoPE (Su et al., 2021) treats each pair of dimensions in Q and K as a 2D point and rotates it by pos·θᵢ. Because the dot product of two rotated vectors depends only on the difference of their angles, attention scores naturally depend on relative position. Used by LLaMA, Mistral and most modern open LLMs; context-extension tricks (NTK scaling, YaRN) tweak θ.",
    formula: "[x₁', x₂'] = [x₁cos(mθ) − x₂sin(mθ), x₁sin(mθ) + x₂cos(mθ)]",
    where: [
      ["x₁', x₂'", "the pair of dimensions after rotation"],
      ["x₁, x₂", "a pair of adjacent dimensions of a query or key vector"],
      ["m", "token position"],
      ["θ", "rotation frequency for this pair of dimensions"],
      ["cos, sin", "cosine and sine: the 2D rotation formula"],
    ],
    js: `function rope(x, pos, base = 10000) {
  const out = [...x];
  for (let i = 0; i < x.length; i += 2) {
    const a = pos / base ** (i / x.length);
    out[i]     = x[i] * Math.cos(a) - x[i + 1] * Math.sin(a);
    out[i + 1] = x[i] * Math.sin(a) + x[i + 1] * Math.cos(a);
  }
  return out;
}`,
    related: ["positional-encoding", "attention", "context-window"],
  },
  {
    id: "feed-forward-network",
    term: "Feed-Forward Network",
    aliases: ["FFN", "MLP", "multilayer perceptron", "position-wise feed-forward", "dense layer", "fully connected layer"],
    tags: ["architecture"],
    short: "Layers of matrix multiply + nonlinearity applied independently to each position.",
    definition:
      "The simplest neural network: y = W₂·σ(W₁x + b₁) + b₂. In a transformer the FFN sits after attention and typically expands the hidden size 4× before projecting back down. A large share of an LLM's parameters (and much of its stored \"knowledge\") lives in these layers. Modern variants use gated activations like SwiGLU.",
    formula: "FFN(x) = W₂ · σ(W₁x + b₁) + b₂",
    where: [
      ["FFN(x)", "the feed-forward network applied to x"],
      ["x", "input vector for one token"],
      ["W₁", "first weight matrix (expands, often 4× wider)"],
      ["b₁", "first bias vector"],
      ["σ", "activation function (ReLU, GELU, …), not standard deviation here"],
      ["W₂", "second weight matrix (projects back down)"],
      ["b₂", "second bias vector"],
    ],
    js: `const ffn = (x, { W1, b1, W2, b2 }) =>
  add(matvec(W2, matvec(W1, x).map((v, i) => relu(v + b1[i]))), b2);`,
    related: ["activation-function", "transformer", "parameters"],
  },
  {
    id: "residual-connection",
    term: "Residual Connection",
    aliases: ["skip connection", "shortcut connection", "residual stream"],
    tags: ["architecture", "training"],
    short: "Adds a layer's input to its output (x + f(x)) so signals and gradients flow through deep networks.",
    definition:
      "Popularised by ResNet (He et al., 2015). Because the identity path is always available, each layer only has to learn a small correction, and gradients can flow straight back through the addition, mitigating vanishing gradients. In transformers the running sum is often called the \"residual stream\".",
    formula: "y = x + f(x)",
    where: [
      ["x", "the input to the layer"],
      ["f(x)", "what the layer computes"],
      ["y", "the output: input plus the layer's correction"],
    ],
    js: `const residual = (x, f) => add(x, f(x));`,
    related: ["vanishing-gradient", "transformer", "layer-normalization"],
  },
  {
    id: "layer-normalization",
    term: "Layer Normalization",
    aliases: ["LayerNorm", "layer norm", "RMSNorm", "RMS norm"],
    tags: ["architecture", "training"],
    short: "Rescales each token's vector to zero mean and unit variance, then applies a learned scale and shift.",
    definition:
      "Normalising activations keeps their magnitudes stable across layers, making training faster and more reliable. LayerNorm normalises across the features of a single example (unlike batch norm, which normalises across the batch), so it works the same at any batch size. RMSNorm, used in LLaMA, skips mean-centering and only divides by the root-mean-square.",
    formula: "LN(x) = γ ⊙ (x − μ) / √(σ² + ε) + β",
    where: [
      ["LN(x)", "layer norm of vector x"],
      ["x", "input vector (one token's features)"],
      ["μ", "mean of x's elements"],
      ["σ²", "variance of x's elements"],
      ["ε", "tiny constant (e.g. 1e-5) to avoid dividing by zero"],
      ["γ", "learned per-feature scale"],
      ["β", "learned per-feature shift"],
    ],
    js: `function layerNorm(x, gamma, beta, eps = 1e-5) {
  const mu = mean(x);
  const v = mean(x.map(xi => (xi - mu) ** 2));
  return x.map((xi, i) => gamma[i] * (xi - mu) / Math.sqrt(v + eps) + beta[i]);
}`,
    related: ["batch-normalization", "standardization", "transformer"],
  },
  {
    id: "batch-normalization",
    term: "Batch Normalization",
    aliases: ["BatchNorm", "batch norm", "BN"],
    tags: ["architecture", "training"],
    short: "Normalises each feature across the examples in a mini-batch.",
    definition:
      "For every feature, BatchNorm subtracts the batch mean and divides by the batch standard deviation, then applies learned γ and β. At inference it uses running averages collected during training. Very common in CNNs; transformers usually prefer layer normalization because sequence lengths and batch sizes vary.",
    formula: "x̂ = (x − μ_B) / √(σ²_B + ε),  y = γx̂ + β",
    where: [
      ["x̂", "normalized activation"],
      ["x", "an activation value"],
      ["μ_B", "mean of this feature over the mini-batch B"],
      ["σ²_B", "variance of this feature over the mini-batch B"],
      ["ε", "tiny constant to avoid dividing by zero"],
      ["γ", "learned scale"],
      ["β", "learned shift"],
      ["y", "the output"],
    ],
    related: ["layer-normalization", "batch-size", "cnn"],
  },
  {
    id: "encoder-decoder",
    term: "Encoder-Decoder",
    aliases: ["seq2seq", "sequence-to-sequence", "encoder", "decoder", "decoder-only", "encoder-only"],
    tags: ["architecture"],
    short: "An encoder reads the input into representations; a decoder generates output conditioned on them.",
    definition:
      "Encoder-decoder models (original Transformer, T5) suit translation and summarisation: the encoder sees the whole input bidirectionally, the decoder generates autoregressively and uses cross-attention into the encoder output. Encoder-only models (BERT) produce embeddings/classifications. Decoder-only models (GPT, LLaMA, Claude) drop the encoder and treat everything as one sequence to continue.",
    related: ["transformer", "autoregressive", "attention"],
  },
  {
    id: "cnn",
    term: "Convolutional Neural Network",
    aliases: ["CNN", "ConvNet", "convolution", "convolutional layer"],
    tags: ["architecture", "vision"],
    short: "Network that slides small learned filters over a grid (e.g. an image) to detect local patterns.",
    definition:
      "A convolution applies the same small kernel (e.g. 3×3) at every location, so the network has few parameters and is translation-equivariant: a cat detector works anywhere in the image. Stacking layers builds up from edges to textures to objects. Dominated computer vision before Vision Transformers (ViT).",
    formula: "(I * K)(i, j) = Σₘ Σₙ I(i+m, j+n) · K(m, n)",
    where: [
      ["I", "input image (a grid of numbers)"],
      ["K", "kernel / filter (a small grid of learned weights)"],
      ["*", "convolution (not multiplication)"],
      ["i, j", "output pixel position"],
      ["m, n", "offsets within the kernel"],
    ],
    js: `function conv2d(img, k) {
  const out = [];
  for (let i = 0; i + k.length <= img.length; i++) {
    out.push([]);
    for (let j = 0; j + k[0].length <= img[0].length; j++) {
      let s = 0;
      for (let m = 0; m < k.length; m++)
        for (let n = 0; n < k[0].length; n++) s += img[i + m][j + n] * k[m][n];
      out[i].push(s);
    }
  }
  return out;
}`,
    related: ["feed-forward-network", "batch-normalization"],
  },
  {
    id: "rnn",
    term: "Recurrent Neural Network",
    aliases: ["RNN", "recurrent network"],
    tags: ["architecture", "sequence"],
    short: "Processes a sequence one step at a time, carrying a hidden state forward like a reducer.",
    definition:
      "An RNN applies the same function at every step: h_t = f(h_{t−1}, x_t). This is literally Array.prototype.reduce with a learned reducer. RNNs are inherently sequential (slow to train on GPUs) and struggle with long-range dependencies due to vanishing gradients, which is why transformers largely replaced them. State-space models (Mamba) revive the idea with better parallelism.",
    formula: "hₜ = tanh(W_h hₜ₋₁ + W_x xₜ + b)",
    where: [
      ["hₜ", "hidden state at step t (the RNN's memory)"],
      ["hₜ₋₁", "hidden state from the previous step"],
      ["xₜ", "input at step t"],
      ["W_h", "weights applied to the previous state"],
      ["W_x", "weights applied to the input"],
      ["b", "bias vector"],
      ["tanh", "squashes values into (−1, 1)"],
    ],
    js: `const finalState = inputs.reduce(
  (h, x) => add(matvec(Wh, h), matvec(Wx, x)).map(Math.tanh),
  zeros(hiddenSize));`,
    related: ["lstm", "vanishing-gradient", "transformer", "tanh"],
  },
  {
    id: "lstm",
    term: "Long Short-Term Memory",
    aliases: ["LSTM", "GRU", "gated recurrent unit"],
    tags: ["architecture", "sequence"],
    short: "An RNN with gates that decide what to remember, forget and output, easing long-range learning.",
    definition:
      "LSTMs (Hochreiter & Schmidhuber, 1997) add a cell state and three sigmoid gates (forget, input, output). The additive cell update gives gradients an easier path back through time. GRUs are a simpler two-gate variant. Both were the standard for sequence modelling before transformers.",
    related: ["rnn", "sigmoid", "vanishing-gradient"],
  },
  {
    id: "gan",
    term: "Generative Adversarial Network",
    aliases: ["GAN", "GANs", "generator", "discriminator"],
    tags: ["architecture", "generative"],
    short: "Two networks trained against each other: a generator makes fakes, a discriminator spots them.",
    definition:
      "The generator maps random noise to samples; the discriminator outputs the probability a sample is real. They play a minimax game until the generator's samples are indistinguishable from real data. GANs produce sharp images but are notoriously unstable to train (mode collapse). Largely superseded by diffusion models for image generation.",
    formula: "min_G max_D 𝔼[log D(x)] + 𝔼[log(1 − D(G(z)))]",
    where: [
      ["G", "generator network: turns noise into fake samples"],
      ["D", "discriminator: outputs probability its input is real"],
      ["min_G max_D", "G minimizes while D maximizes the same objective (a game)"],
      ["x", "a real data sample"],
      ["z", "random noise input to the generator"],
      ["D(x)", "discriminator's belief that real x is real"],
      ["D(G(z))", "discriminator's belief that a fake is real"],
    ],
    related: ["diffusion-model", "vae", "latent-space"],
  },
  {
    id: "vae",
    term: "Variational Autoencoder",
    aliases: ["VAE", "autoencoder", "ELBO", "evidence lower bound"],
    tags: ["architecture", "generative"],
    short: "Encodes inputs to a probability distribution in latent space and decodes samples back.",
    definition:
      "An autoencoder compresses input to a small latent vector and reconstructs it. A VAE makes the latent a distribution (usually Gaussian) and trains with the ELBO: reconstruction quality minus a KL-divergence penalty that keeps latents close to a standard normal. That regularity lets you sample new latents and decode them. Stable Diffusion runs diffusion inside a VAE's latent space.",
    formula: "ELBO = 𝔼_q[log p(x|z)] − KL(q(z|x) ‖ p(z))",
    where: [
      ["ELBO", "evidence lower bound: the quantity a VAE maximizes"],
      ["x", "a data example"],
      ["z", "latent code"],
      ["q(z|x)", "encoder: distribution over latents given the input"],
      ["p(x|z)", "decoder: likelihood of reconstructing x from z"],
      ["p(z)", "prior over latents, usually 𝒩(0, I)"],
      ["𝔼_q", "average over latents sampled from the encoder q"],
    ],
    related: ["latent-space", "kl-divergence", "gaussian", "diffusion-model"],
  },
  {
    id: "diffusion-model",
    term: "Diffusion Model",
    aliases: ["diffusion", "DDPM", "denoising diffusion", "score-based model"],
    tags: ["architecture", "generative"],
    short: "Generates data by learning to reverse a gradual noising process.",
    definition:
      "Training: take real data, add Gaussian noise over many steps until it is pure noise, and train a network to predict the noise at each step. Generation: start from random noise and repeatedly denoise. Powers Stable Diffusion, DALL·E 3, Midjourney and many video models. Guidance (e.g. classifier-free guidance) steers samples toward a text prompt.",
    formula: "xₜ = √ᾱₜ x₀ + √(1 − ᾱₜ) ε,   ε ~ 𝒩(0, I)",
    where: [
      ["xₜ", "the noised sample at step t"],
      ["x₀", "the original clean data"],
      ["ᾱₜ", "\"alpha-bar\": fraction of signal left at step t (shrinks toward 0)"],
      ["ε", "the Gaussian noise that was added"],
      ["I", "identity matrix: independent noise in every dimension"],
    ],
    related: ["gaussian", "vae", "gan", "latent-space"],
  },
  {
    id: "mixture-of-experts",
    term: "Mixture of Experts",
    aliases: ["MoE", "sparse MoE", "experts", "router", "gating network"],
    tags: ["architecture", "llm", "performance"],
    short: "Many expert sub-networks with a router that activates only a few per token.",
    definition:
      "An MoE layer replaces one FFN with N experts plus a small router that picks the top-k (often 2) for each token. Total parameter count is huge, but compute per token stays small because most experts sit idle — \"sparse activation\". Used in Mixtral, DeepSeek-V3 and (reportedly) GPT-4. Load-balancing losses keep the router from overusing a few experts.",
    js: `function moe(x, experts, router, k = 2) {
  const gate = softmax(matvec(router, x));
  const top = gate.map((g, i) => [g, i]).sort((a, b) => b[0] - a[0]).slice(0, k);
  return top.reduce((acc, [g, i]) => add(acc, scale(experts[i](x), g)), zeros(x.length));
}`,
    related: ["feed-forward-network", "parameters", "sparse", "softmax"],
  },

  // ── Text, tokens and embeddings ──────────────────────────────────────────
  {
    id: "token",
    term: "Token",
    aliases: ["tokens", "subword"],
    tags: ["llm", "nlp"],
    short: "The unit of text a language model reads and writes — usually a word piece.",
    definition:
      "Models don't see characters or words; they see integer IDs from a fixed vocabulary of ~30k–200k tokens. Common words are a single token, rare words split into several (\"tokenization\" → \"token\" + \"ization\"). In English one token averages roughly ¾ of a word. Context limits, pricing and speed are all measured in tokens. Multimodal models also use tokens for image patches and audio or video codes.",
    js: `// e.g. "Hello world!" -> [9906, 1917, 0]  (IDs depend on the tokenizer)
const ids = tokenizer.encode("Hello world!");
const text = tokenizer.decode(ids);`,
    related: ["tokenization", "embedding", "context-window"],
  },
  {
    id: "tokenization",
    term: "Tokenization",
    aliases: ["tokenizer", "BPE", "byte-pair encoding", "SentencePiece", "WordPiece"],
    tags: ["llm", "nlp"],
    short: "Splitting text into tokens from a learned vocabulary.",
    definition:
      "Byte-Pair Encoding (BPE) starts with single bytes and repeatedly merges the most frequent adjacent pair into a new vocabulary entry until it reaches the target size. Encoding then greedily applies those merges. WordPiece and SentencePiece/Unigram are alternatives. Tokenizer quirks explain many LLM oddities, e.g. trouble counting letters in a word.",
    js: `// One BPE training step: find the most frequent adjacent pair
const counts = new Map();
for (let i = 0; i < ids.length - 1; i++) {
  const key = ids[i] + "," + ids[i + 1];
  counts.set(key, (counts.get(key) ?? 0) + 1);
}
const best = [...counts].sort((a, b) => b[1] - a[1])[0][0];`,
    related: ["token", "embedding"],
  },
  {
    id: "embedding",
    term: "Embedding",
    aliases: ["embeddings", "embedding vector", "word embedding", "vector embedding", "word2vec"],
    tags: ["representation", "nlp"],
    short: "A dense vector of numbers representing an item (token, sentence, image) so similar items are close together.",
    definition:
      "Inside a model, the embedding layer is just a lookup table: row i of a [vocabSize × d] matrix is the vector for token i. Separately, \"embedding models\" map whole texts to a single vector used for semantic search, clustering and RAG — compare them with cosine similarity. Directions in embedding space often carry meaning (king − man + woman ≈ queen).",
    js: `const embeddingTable = /* [vocabSize][d] learned weights */ [];
const embed = ids => ids.map(id => embeddingTable[id]);

// Semantic search with an embedding model
const score = cosineSimilarity(await embedText(query), await embedText(doc));`,
    related: ["token", "latent-space", "cosine-similarity", "vector-database", "rag"],
  },
  {
    id: "latent-space",
    term: "Latent Space",
    aliases: ["latent representation", "latent vector", "latents", "hidden representation", "representation space"],
    tags: ["representation"],
    short: "The internal vector space where a model represents data in compressed, meaningful form.",
    definition:
      "\"Latent\" means hidden: not directly observed. A model's hidden activations or an encoder's output live in a latent space where nearby points represent similar things and directions can correspond to features (smiling, plural, sentiment). Generative models sample or interpolate in latent space, then decode.",
    related: ["embedding", "vae", "manifold", "interpolation"],
  },
  {
    id: "logits",
    term: "Logits",
    aliases: ["logit", "raw scores", "unnormalized scores"],
    tags: ["llm", "output"],
    short: "The raw, unnormalised scores a model outputs before softmax turns them into probabilities.",
    definition:
      "An LLM's final layer outputs one logit per vocabulary token. Logits can be any real number; only their differences matter. Softmax converts them to probabilities. (Strictly, a logit is the log-odds log(p/(1−p)), the inverse of sigmoid, but in ML the word is used loosely for any pre-softmax score.)",
    formula: "p = softmax(logits)",
    where: [
      ["p", "output probabilities"],
      ["logits", "raw scores from the model's last layer"],
      ["softmax", "converts scores into probabilities"],
    ],
    js: `const logits = [2.0, 1.0, 0.1];
const probs = softmax(logits); // [0.659, 0.242, 0.099]`,
    related: ["softmax", "temperature", "sigmoid", "cross-entropy"],
  },
  {
    id: "temperature",
    term: "Temperature",
    aliases: ["sampling temperature", "softmax temperature"],
    tags: ["sampling", "llm", "inference"],
    short: "Divides logits before softmax: low = more deterministic, high = more random.",
    definition:
      "T < 1 sharpens the distribution toward the top token; T → 0 approaches greedy decoding. T > 1 flattens it, making unlikely tokens more probable and output more creative (and error-prone). T = 1 leaves the model's distribution unchanged. Also used in distillation and contrastive learning to soften targets.",
    formula: "pᵢ = exp(zᵢ / T) / Σⱼ exp(zⱼ / T)",
    where: [
      ["pᵢ", "probability of token i"],
      ["zᵢ", "logit (raw score) of token i"],
      ["zⱼ", "logit of token j, summed over every token"],
      ["T", "temperature: < 1 sharper, > 1 flatter"],
    ],
    js: `const withTemperature = (logits, T) => softmax(logits.map(z => z / T));`,
    related: ["softmax", "logits", "top-p-sampling", "greedy-decoding"],
  },
  {
    id: "top-k-sampling",
    term: "Top-k Sampling",
    aliases: ["top k", "top-k"],
    tags: ["sampling", "inference"],
    short: "Sample the next token from only the k most likely candidates.",
    definition:
      "Zero out every token outside the k highest-probability ones, renormalise, and sample. Cuts off the long tail of nonsense tokens, but a fixed k is too restrictive when many tokens are plausible and too loose when one is clearly right — which motivated top-p.",
    js: `function topK(probs, k) {
  const keep = new Set(probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, k).map(([, i]) => i));
  const masked = probs.map((p, i) => (keep.has(i) ? p : 0));
  const total = masked.reduce((a, b) => a + b, 0);
  return masked.map(p => p / total);
}`,
    related: ["top-p-sampling", "temperature", "greedy-decoding"],
  },
  {
    id: "top-p-sampling",
    term: "Top-p Sampling",
    aliases: ["nucleus sampling", "top p", "top-p"],
    tags: ["sampling", "inference"],
    short: "Sample from the smallest set of tokens whose probabilities add up to at least p.",
    definition:
      "Sort tokens by probability and keep adding them until the cumulative sum reaches p (e.g. 0.9); sample from that \"nucleus\". The candidate set adapts: small when the model is confident, large when it isn't (Holtzman et al., 2019).",
    js: `function topP(probs, p) {
  const sorted = probs.map((pr, i) => [pr, i]).sort((a, b) => b[0] - a[0]);
  const keep = new Set(); let cum = 0;
  for (const [pr, i] of sorted) { keep.add(i); cum += pr; if (cum >= p) break; }
  return probs.map((pr, i) => (keep.has(i) ? pr / cum : 0));
}`,
    related: ["top-k-sampling", "temperature"],
  },
  {
    id: "greedy-decoding",
    term: "Greedy Decoding",
    aliases: ["greedy search", "argmax decoding"],
    tags: ["sampling", "inference"],
    short: "Always pick the single most probable next token.",
    definition:
      "Deterministic and fast, but tends to produce repetitive, bland text and can miss sequences that are better overall because each step is locally optimal. Equivalent to temperature → 0.",
    js: `const nextToken = argmax(logits);`,
    related: ["argmax", "beam-search", "temperature"],
  },
  {
    id: "beam-search",
    term: "Beam Search",
    aliases: ["beam width", "beam"],
    tags: ["sampling", "inference"],
    short: "Keeps the B best partial sequences at each step instead of just one.",
    definition:
      "At each step every beam is extended with candidate tokens, all extensions are scored by total log-probability, and the top B (beam width) survive. Finds higher-likelihood outputs than greedy decoding; popular for translation and speech, less so for open-ended chat where it produces dull text.",
    related: ["greedy-decoding", "autoregressive"],
  },
  {
    id: "speculative-decoding",
    term: "Speculative Decoding",
    aliases: ["speculative sampling", "draft model", "assisted generation"],
    tags: ["inference", "performance", "llm"],
    short: "A small draft model guesses several tokens; the big model verifies them all in one pass.",
    definition:
      "LLM generation is memory-bound, so checking k tokens in one forward pass costs about the same as generating one. A cheap draft model proposes k tokens, the target model scores them in parallel, and a rejection-sampling rule accepts the longest correct prefix. Output distribution is identical to the big model alone, typically 2–3× faster.",
    related: ["autoregressive", "inference", "distillation"],
  },
  {
    id: "autoregressive",
    term: "Autoregressive",
    aliases: ["autoregressive model", "AR model", "next-token prediction", "causal language model", "causal LM"],
    tags: ["llm", "generative"],
    short: "Generates a sequence one element at a time, each conditioned on all previous ones.",
    definition:
      "An autoregressive model factorises the probability of a sequence with the chain rule of probability: p(x) = Π p(xₜ | x<ₜ). GPT-style LLMs are trained on next-token prediction and generate by appending their own outputs to the input in a loop.",
    formula: "p(x₁…x_n) = Π_t p(xₜ | x₁…xₜ₋₁)",
    where: [
      ["p(x₁…x_n)", "probability of the whole sequence of n items"],
      ["p", "probability under the model"],
      ["xₜ", "the item at position t"],
      ["x₁…xₜ₋₁", "everything generated before position t"],
      ["Π_t", "product over positions t"],
    ],
    js: `let ids = tokenizer.encode(prompt);
while (ids.length < maxLen) {
  const next = sample(model(ids).at(-1));  // logits for last position
  if (next === EOS) break;
  ids.push(next);
}`,
    related: ["causal-mask", "kv-cache", "conditional-probability", "token"],
  },
  {
    id: "context-window",
    term: "Context Window",
    aliases: ["context length", "context size", "sequence length", "max tokens"],
    tags: ["llm"],
    short: "The maximum number of tokens a model can consider at once (prompt + output).",
    definition:
      "Everything the model \"knows\" about the current conversation must fit in the context window. Ranges from 2k tokens (early GPT) to 1M+ in modern models. Attention cost grows quadratically with length and KV-cache memory linearly, so long contexts are expensive. Models may also use information in the middle of long contexts less reliably (\"lost in the middle\").",
    related: ["token", "kv-cache", "rope", "rag"],
  },
  {
    id: "perplexity",
    term: "Perplexity",
    aliases: ["PPL"],
    tags: ["evaluation", "llm"],
    short: "How \"surprised\" a language model is by text; lower is better.",
    definition:
      "Perplexity is the exponential of the average negative log-likelihood per token. A perplexity of 10 means the model is, on average, as uncertain as if choosing uniformly among 10 tokens. Useful for comparing models on the same tokenizer and data; not directly comparable across tokenizers.",
    formula: "PPL = exp(−(1/N) Σ log p(xᵢ | x<ᵢ))",
    where: [
      ["PPL", "perplexity"],
      ["N", "number of tokens"],
      ["xᵢ", "the i-th token"],
      ["x<ᵢ", "all tokens before i"],
      ["p(xᵢ | x<ᵢ)", "model's probability for the actual next token"],
    ],
    js: `const perplexity = tokenProbs =>
  Math.exp(-tokenProbs.reduce((s, p) => s + Math.log(p), 0) / tokenProbs.length);`,
    related: ["cross-entropy", "likelihood", "entropy"],
  },

  // ── Training ─────────────────────────────────────────────────────────────
  {
    id: "loss-function",
    term: "Loss Function",
    aliases: ["loss", "cost function", "objective function", "objective", "training loss"],
    tags: ["training"],
    short: "A single number measuring how wrong the model's predictions are; training minimises it.",
    definition:
      "The loss compares predictions to targets: mean squared error for regression, cross-entropy for classification and language modelling. Training repeatedly computes the loss, its gradient with respect to every parameter, and nudges parameters downhill. \"Objective\" is the general term (you may maximise a reward instead of minimising a loss).",
    formula: "MSE = (1/n) Σ (ŷᵢ − yᵢ)²",
    where: [
      ["MSE", "mean squared error"],
      ["n", "number of examples"],
      ["ŷᵢ", "model's prediction for example i"],
      ["yᵢ", "true target for example i"],
    ],
    js: `const mse = (pred, target) =>
  pred.reduce((s, p, i) => s + (p - target[i]) ** 2, 0) / pred.length;`,
    related: ["cross-entropy", "gradient-descent", "backpropagation", "regularization"],
  },
  {
    id: "gradient-descent",
    term: "Gradient Descent",
    aliases: ["steepest descent", "optimizer", "optimization"],
    tags: ["training", "optimization"],
    short: "Minimise a function by repeatedly stepping opposite its gradient.",
    definition:
      "The gradient points uphill, so subtracting a small multiple of it (the learning rate η) lowers the loss. Repeat until it stops improving. Full-batch gradient descent uses the entire dataset per step; in practice deep learning uses stochastic or mini-batch variants (SGD, Adam).",
    formula: "θ ← θ − η ∇_θ L(θ)",
    where: [
      ["θ", "all model parameters"],
      ["η", "learning rate (step size)"],
      ["∇_θ L(θ)", "gradient of the loss L with respect to the parameters"],
      ["L", "loss function"],
    ],
    js: `for (let step = 0; step < steps; step++) {
  const g = grad(loss, params);
  params = params.map((p, i) => p - lr * g[i]);
}`,
    related: ["gradient", "learning-rate", "sgd", "adam", "loss-function", "convexity"],
  },
  {
    id: "sgd",
    term: "Stochastic Gradient Descent",
    aliases: ["SGD", "mini-batch gradient descent", "momentum"],
    tags: ["training", "optimization"],
    short: "Gradient descent using a small random batch of data per step instead of the whole dataset.",
    definition:
      "Each mini-batch gives a noisy but cheap estimate of the true gradient. The noise even helps escape poor regions. Momentum adds a running average of past gradients (like a ball rolling downhill) to smooth updates and speed progress along consistent directions.",
    formula: "v ← βv + ∇L_batch(θ)\nθ ← θ − ηv",
    where: [
      ["v", "velocity: running average of gradients (momentum)"],
      ["β", "momentum coefficient, e.g. 0.9"],
      ["∇L_batch(θ)", "gradient of the loss on the current mini-batch"],
      ["θ", "model parameters"],
      ["η", "learning rate"],
    ],
    js: `v = v.map((vi, i) => beta * vi + g[i]);
params = params.map((p, i) => p - lr * v[i]);`,
    related: ["gradient-descent", "adam", "batch-size", "stochastic"],
  },
  {
    id: "adam",
    term: "Adam",
    aliases: ["Adam optimizer", "AdamW"],
    tags: ["training", "optimization"],
    short: "The default deep-learning optimizer: momentum plus a per-parameter adaptive learning rate.",
    definition:
      "Adam (Kingma & Ba, 2014) tracks a running mean of gradients (m, momentum) and of squared gradients (v), and divides the step by √v so parameters with large, noisy gradients take smaller steps. Bias correction fixes the zero initialisation of m and v. AdamW decouples weight decay from the gradient update and is the standard for training transformers.",
    formula: "m ← β₁m + (1−β₁)g\nv ← β₂v + (1−β₂)g²\nθ ← θ − η · m̂ / (√v̂ + ε)",
    where: [
      ["m", "first moment: running average of gradients"],
      ["v", "second moment: running average of squared gradients"],
      ["g", "current gradient"],
      ["β₁", "decay rate for m, usually 0.9"],
      ["β₂", "decay rate for v, usually 0.999"],
      ["m̂, v̂", "bias-corrected m and v (the hat marks a corrected estimate)"],
      ["θ", "model parameters"],
      ["η", "learning rate"],
      ["ε", "tiny constant to avoid dividing by zero"],
    ],
    js: `function adamStep(p, g, s, t, { lr = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8 } = {}) {
  s.m = s.m.map((m, i) => b1 * m + (1 - b1) * g[i]);
  s.v = s.v.map((v, i) => b2 * v + (1 - b2) * g[i] ** 2);
  return p.map((pi, i) => {
    const mHat = s.m[i] / (1 - b1 ** t), vHat = s.v[i] / (1 - b2 ** t);
    return pi - lr * mHat / (Math.sqrt(vHat) + eps);
  });
}`,
    related: ["sgd", "learning-rate", "weight-decay", "gradient-descent"],
  },
  {
    id: "learning-rate",
    term: "Learning Rate",
    aliases: ["LR", "step size", "learning rate schedule", "cosine schedule", "lr schedule"],
    tags: ["training", "hyperparameter"],
    short: "How big a step the optimizer takes each update — the most important hyperparameter.",
    definition:
      "Too high and training diverges (loss explodes to NaN); too low and it crawls or gets stuck. Usually written η or α. Most training runs use a schedule: linear warmup, then cosine or linear decay toward zero.",
    formula: "θ ← θ − η ∇L",
    where: [
      ["θ", "model parameters"],
      ["η", "the learning rate"],
      ["∇L", "gradient of the loss"],
    ],
    js: `// Cosine decay after warmup
const lrAt = (step, total, maxLr, warm) =>
  step < warm ? maxLr * step / warm
              : 0.5 * maxLr * (1 + Math.cos(Math.PI * (step - warm) / (total - warm)));`,
    related: ["warmup", "gradient-descent", "hyperparameter", "adam"],
  },
  {
    id: "warmup",
    term: "Learning Rate Warmup",
    aliases: ["warmup", "warm-up", "linear warmup"],
    tags: ["training"],
    short: "Start with a tiny learning rate and ramp up over the first steps of training.",
    definition:
      "Early on, weights are random and optimizer statistics (e.g. Adam's v) are unreliable, so large steps can destabilise training. Linearly increasing the learning rate over the first few hundred or thousand steps avoids this, and is standard for transformers.",
    related: ["learning-rate", "adam"],
  },
  {
    id: "backpropagation",
    term: "Backpropagation",
    aliases: ["backprop", "backward pass", "reverse-mode autodiff", "automatic differentiation", "autodiff", "autograd"],
    tags: ["training"],
    short: "Computes the gradient of the loss for every parameter by applying the chain rule backward through the network.",
    definition:
      "The forward pass computes outputs and caches intermediate values. The backward pass walks the computation graph in reverse, multiplying local derivatives (chain rule) to get ∂L/∂θ for every parameter in roughly the cost of one more forward pass. Frameworks (PyTorch, JAX, TensorFlow.js) do this automatically — \"autograd\".",
    formula: "∂L/∂x = ∂L/∂y · ∂y/∂x",
    where: [
      ["L", "the loss"],
      ["x", "an earlier value in the network"],
      ["y", "a later value that depends on x"],
      ["∂L/∂y", "gradient arriving from later layers"],
      ["∂y/∂x", "local derivative of this operation"],
    ],
    js: `// Micro-autograd: y = a * b, then backprop
const a = { v: 2, g: 0 }, b = { v: 3, g: 0 };
const y = { v: a.v * b.v, g: 1 };   // dL/dy = 1
a.g += y.g * b.v;                  // dy/da = b  -> 3
b.g += y.g * a.v;                  // dy/db = a  -> 2`,
    related: ["chain-rule", "gradient", "gradient-descent", "vanishing-gradient"],
  },
  {
    id: "vanishing-gradient",
    term: "Vanishing Gradient",
    aliases: ["vanishing gradients", "exploding gradient", "exploding gradients"],
    tags: ["training"],
    short: "Gradients shrink (or blow up) exponentially as they pass back through many layers.",
    definition:
      "Backprop multiplies many local derivatives together. If they're mostly < 1 (e.g. saturated sigmoids) the product goes to ~0 and early layers stop learning; if > 1 it explodes. Fixes include ReLU-family activations, residual connections, normalization, careful initialisation, and gradient clipping for the exploding case.",
    js: `// 50 layers each scaling the gradient by 0.5
0.5 ** 50; // 8.9e-16  -> effectively zero`,
    related: ["backpropagation", "residual-connection", "gradient-clipping", "relu", "sigmoid"],
  },
  {
    id: "gradient-clipping",
    term: "Gradient Clipping",
    aliases: ["clip grad norm", "grad clipping"],
    tags: ["training"],
    short: "Caps the gradient's norm to prevent huge, destabilising updates.",
    definition:
      "If ‖g‖ exceeds a threshold c, rescale g to have norm exactly c (direction is preserved). A cheap safety net against exploding gradients and loss spikes; common values are 0.5–1.0.",
    formula: "g ← g · min(1, c / ‖g‖)",
    where: [
      ["g", "the gradient vector"],
      ["c", "maximum allowed norm (clip threshold)"],
      ["‖g‖", "length (L2 norm) of the gradient"],
    ],
    js: `const n = Math.hypot(...g);
if (n > maxNorm) g = g.map(x => x * maxNorm / n);`,
    related: ["vanishing-gradient", "norm"],
  },
  {
    id: "epoch",
    term: "Epoch",
    aliases: ["epochs", "training step", "iteration", "steps"],
    tags: ["training"],
    short: "One full pass over the training dataset.",
    definition:
      "A step (iteration) processes one mini-batch; an epoch is dataset_size / batch_size steps. Classic models train for many epochs; LLMs are often trained for about one epoch over trillions of tokens because data is plentiful and repeating it risks memorisation.",
    js: `for (let epoch = 0; epoch < numEpochs; epoch++)
  for (const batch of chunk(shuffle(data), batchSize))
    params = step(params, batch);`,
    related: ["batch-size", "overfitting"],
  },
  {
    id: "batch-size",
    term: "Batch Size",
    aliases: ["mini-batch", "minibatch", "batch"],
    tags: ["training", "hyperparameter"],
    short: "How many examples are processed together in one training step.",
    definition:
      "Larger batches give smoother gradient estimates and better hardware utilisation but need more memory, and beyond a point give diminishing returns. Gradient accumulation simulates a large batch by summing gradients over several small ones before updating. LLM papers often quote batch size in tokens (e.g. 4M tokens).",
    related: ["epoch", "sgd", "batch-normalization"],
  },
  {
    id: "hyperparameter",
    term: "Hyperparameter",
    aliases: ["hyperparameters", "hparams", "hyperparameter tuning"],
    tags: ["training"],
    short: "A setting chosen by you, not learned by the model (learning rate, batch size, layer count…).",
    definition:
      "Parameters are the weights learned by gradient descent; hyperparameters configure the learning process and architecture. They're picked by experiment: grid search, random search, or Bayesian optimisation, judged on a validation set.",
    related: ["parameters", "learning-rate", "batch-size", "ablation"],
  },
  {
    id: "overfitting",
    term: "Overfitting",
    aliases: ["overfit", "underfitting", "generalization", "memorization", "train/test split", "validation set"],
    tags: ["training", "evaluation"],
    short: "The model memorises training data instead of learning patterns that generalise.",
    definition:
      "The signature is training loss still falling while validation loss rises. Underfitting is the opposite: the model is too simple to capture the pattern. Always hold out validation and test data the model never trains on. Remedies: more data, regularization, dropout, early stopping, smaller models.",
    related: ["regularization", "dropout", "weight-decay", "epoch"],
  },
  {
    id: "regularization",
    term: "Regularization",
    aliases: ["regularisation", "L2 regularization", "L1 regularization", "early stopping"],
    tags: ["training"],
    short: "Any technique that discourages overfitting, often by penalising model complexity.",
    definition:
      "L2 regularization adds λ‖θ‖² to the loss (pushing weights toward zero); L1 adds λ‖θ‖₁ (pushing many to exactly zero → sparsity). Dropout, data augmentation and early stopping are also regularizers.",
    formula: "L_total = L_data + λ ‖θ‖²",
    where: [
      ["L_total", "the loss actually minimized"],
      ["L_data", "the ordinary prediction loss"],
      ["λ", "regularization strength"],
      ["‖θ‖²", "squared L2 norm of the parameters: sum of squared weights"],
    ],
    js: `const l2 = params.reduce((s, w) => s + w * w, 0);
const total = dataLoss + lambda * l2;`,
    related: ["overfitting", "weight-decay", "dropout", "norm"],
  },
  {
    id: "dropout",
    term: "Dropout",
    aliases: ["dropout rate"],
    tags: ["training", "regularization"],
    short: "Randomly zeroes a fraction of activations during training to prevent co-dependence.",
    definition:
      "With rate p, each activation is set to 0 with probability p and the survivors are scaled by 1/(1−p) so the expected value is unchanged. Disabled at inference. Forces the network to learn redundant features; acts like training an ensemble of sub-networks.",
    js: `const dropout = (x, p, training) =>
  training ? x.map(v => (Math.random() < p ? 0 : v / (1 - p))) : x;`,
    related: ["regularization", "overfitting"],
  },
  {
    id: "weight-decay",
    term: "Weight Decay",
    aliases: ["decoupled weight decay"],
    tags: ["training", "regularization"],
    short: "Shrinks every weight slightly toward zero at each step.",
    definition:
      "Mathematically equivalent to L2 regularization for plain SGD, but not for adaptive optimizers like Adam — which is why AdamW applies the decay directly to weights (\"decoupled\") rather than through the gradient. Typical values: 0.01–0.1.",
    formula: "θ ← θ − η(∇L + λθ)",
    where: [
      ["θ", "model parameters"],
      ["η", "learning rate"],
      ["∇L", "gradient of the loss"],
      ["λ", "weight-decay coefficient"],
    ],
    js: `params = params.map((p, i) => p - lr * (g[i] + wd * p));`,
    related: ["regularization", "adam"],
  },
  {
    id: "teacher-forcing",
    term: "Teacher Forcing",
    aliases: [],
    tags: ["training", "sequence"],
    short: "During training, feed the true previous token as input rather than the model's own prediction.",
    definition:
      "Lets every position in a sequence be trained in parallel (with a causal mask) and avoids compounding errors early in training. The downside is \"exposure bias\": at inference the model must consume its own possibly-wrong outputs, which it never practised.",
    related: ["autoregressive", "causal-mask"],
  },
  {
    id: "activation-function",
    term: "Activation Function",
    aliases: ["activation", "nonlinearity", "non-linearity", "activations"],
    tags: ["architecture"],
    short: "A nonlinear function applied element-wise between layers; without it a deep network collapses to one linear map.",
    definition:
      "Stacking linear layers just gives another linear layer (W₂W₁x is still linear). Inserting a nonlinearity σ lets networks approximate essentially any function. Common choices: ReLU, GELU, SiLU/Swish, tanh, sigmoid. \"Activations\" also refers to the output values of a layer.",
    js: `const relu = x => Math.max(0, x);
const hidden = matvec(W1, x).map(relu);`,
    related: ["relu", "gelu", "sigmoid", "tanh", "feed-forward-network"],
  },
  {
    id: "relu",
    term: "ReLU",
    aliases: ["rectified linear unit", "Leaky ReLU"],
    tags: ["activation"],
    short: "max(0, x): passes positives through, zeroes negatives.",
    definition:
      "Cheap and doesn't saturate for positive inputs, which largely solved vanishing gradients in deep nets. Downside: units stuck in the negative region get zero gradient and can \"die\". Leaky ReLU uses a small slope (e.g. 0.01x) for negatives.",
    formula: "ReLU(x) = max(0, x)",
    where: [
      ["x", "input value"],
      ["ReLU", "rectified linear unit"],
    ],
    js: `const relu = x => Math.max(0, x);
const leakyRelu = (x, a = 0.01) => (x > 0 ? x : a * x);`,
    related: ["activation-function", "gelu", "vanishing-gradient"],
  },
  {
    id: "gelu",
    term: "GELU",
    aliases: ["Gaussian error linear unit", "SiLU", "Swish", "SwiGLU", "GLU"],
    tags: ["activation"],
    short: "A smooth ReLU-like activation used in most transformers.",
    definition:
      "GELU(x) = x·Φ(x), where Φ is the standard Gaussian CDF — it weights inputs by how likely they are to be positive. SiLU/Swish is x·sigmoid(x), very similar in shape. SwiGLU (LLaMA, PaLM) is a gated variant: Swish(xW) ⊙ (xV).",
    formula: "GELU(x) ≈ 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))",
    where: [
      ["x", "input value"],
      ["GELU", "Gaussian error linear unit"],
      ["π", "the constant 3.14159…"],
      ["0.5, 0.044715", "constants of the tanh approximation"],
      ["tanh", "hyperbolic tangent"],
    ],
    js: `const gelu = x => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
const silu = x => x / (1 + Math.exp(-x));`,
    related: ["relu", "activation-function", "sigmoid", "gaussian"],
  },

  // ── Model lifecycle ──────────────────────────────────────────────────────
  {
    id: "parameters",
    term: "Parameters",
    aliases: ["weights", "model weights", "parameter count", "params", "biases", "7B", "70B"],
    tags: ["model"],
    short: "The learned numbers (weights and biases) inside a model.",
    definition:
      "A \"7B model\" has ~7 billion parameters. Memory to hold them = count × bytes per parameter: 7B in fp16 (2 bytes) ≈ 14 GB; in 4-bit ≈ 3.5 GB. Training needs several times more for gradients and optimizer state.",
    js: `const gbNeeded = (params, bits) => (params * bits) / 8 / 1e9;
gbNeeded(7e9, 16); // 14
gbNeeded(7e9, 4);  // 3.5`,
    related: ["quantization", "hyperparameter", "scaling-laws"],
  },
  {
    id: "flops",
    term: "FLOPs",
    aliases: ["FLOP", "FLOPS", "floating point operations", "compute", "petaflop-days"],
    tags: ["performance", "scaling"],
    short: "Count of floating-point operations — the standard measure of compute cost.",
    definition:
      "Careful: FLOPs (lowercase s, plural) is an amount of work; FLOPS or FLOP/s is a rate (hardware speed). A useful rule of thumb: training a transformer costs about 6 × parameters × training tokens FLOPs; a forward pass costs about 2 × parameters per token.",
    formula: "C_train ≈ 6 · N · D",
    where: [
      ["C_train", "total training compute in FLOPs"],
      ["N", "number of model parameters"],
      ["D", "number of training tokens"],
      ["6", "≈ 2 FLOPs per parameter per token forward, 4 backward"],
    ],
    js: `const trainFlops = (params, tokens) => 6 * params * tokens;
trainFlops(7e9, 2e12); // 8.4e22`,
    related: ["scaling-laws", "parameters", "big-o"],
  },
  {
    id: "scaling-laws",
    term: "Scaling Laws",
    aliases: ["Chinchilla scaling", "neural scaling laws", "compute-optimal", "Chinchilla"],
    tags: ["scaling", "research"],
    short: "Empirical power-law relationships between model size, data, compute and loss.",
    definition:
      "Kaplan et al. (2020) found loss falls predictably as a power law in parameters, data and compute. Hoffmann et al. (2022, \"Chinchilla\") showed many models were undertrained and that compute-optimal training uses roughly 20 tokens per parameter. Labs use scaling laws to predict a big run's performance from small runs.",
    formula: "L(N, D) ≈ E + A/N^α + B/D^β",
    where: [
      ["L(N, D)", "predicted loss"],
      ["N", "number of parameters"],
      ["D", "number of training tokens"],
      ["E", "irreducible loss (noise floor of the data)"],
      ["A, B", "fitted constants"],
      ["α, β", "fitted exponents"],
    ],
    related: ["parameters", "flops", "pretraining"],
  },
  {
    id: "pretraining",
    term: "Pretraining",
    aliases: ["pre-training", "pretrained model", "foundation model", "base model", "self-supervised learning"],
    tags: ["training", "llm"],
    short: "Initial large-scale training on raw data (e.g. next-token prediction on web text).",
    definition:
      "Pretraining is self-supervised: the labels come from the data itself (the next token), so trillions of tokens of unlabeled text can be used. The result is a \"base\" or \"foundation\" model that has broad knowledge but isn't yet a helpful assistant — that comes from fine-tuning and RLHF.",
    related: ["fine-tuning", "rlhf", "autoregressive", "scaling-laws"],
  },
  {
    id: "fine-tuning",
    term: "Fine-Tuning",
    aliases: ["finetuning", "fine tuning", "SFT", "supervised fine-tuning", "instruction tuning", "transfer learning"],
    tags: ["training", "llm"],
    short: "Continuing training of a pretrained model on a smaller, task-specific dataset.",
    definition:
      "Supervised fine-tuning (SFT) trains on curated (prompt, ideal response) pairs to teach format and behaviour. Instruction tuning is SFT across many tasks phrased as instructions. Full fine-tuning updates every weight; parameter-efficient methods (LoRA, adapters) update a tiny fraction.",
    related: ["pretraining", "lora", "rlhf", "distillation"],
  },
  {
    id: "lora",
    term: "LoRA",
    aliases: ["low-rank adaptation", "QLoRA", "PEFT", "parameter-efficient fine-tuning", "adapter", "adapters"],
    tags: ["training", "llm", "performance"],
    short: "Fine-tune by learning a small low-rank update to frozen weights.",
    definition:
      "Instead of updating a big d×d weight matrix W, LoRA freezes W and learns ΔW = BA where B is d×r and A is r×d with r tiny (e.g. 8). This cuts trainable parameters by 1000×+, and adapters can be swapped at serving time. QLoRA does this on top of a 4-bit quantized base model.",
    formula: "W' = W + (α/r) · BA,   B ∈ ℝ^{d×r}, A ∈ ℝ^{r×d}",
    where: [
      ["W'", "the adapted weight matrix used after fine-tuning"],
      ["W", "the original pretrained weights (frozen)"],
      ["B, A", "two small trainable matrices whose product BA is the update"],
      ["BA", "the low-rank update (a d×d matrix)"],
      ["α", "scaling hyperparameter"],
      ["r", "rank of the update, small (e.g. 8)"],
      ["d", "layer width (model dimension)"],
    ],
    js: `// Trainable params: full vs LoRA for a 4096x4096 layer
4096 * 4096;          // 16,777,216
2 * 4096 * 8;         // 65,536 with rank r = 8`,
    related: ["fine-tuning", "rank", "matrix-multiplication", "quantization"],
  },
  {
    id: "quantization",
    term: "Quantization",
    aliases: ["quantisation", "int8", "int4", "4-bit", "8-bit", "GGUF", "GPTQ", "AWQ", "fp16", "bf16", "fp8"],
    tags: ["inference", "performance"],
    short: "Storing weights (and/or activations) in fewer bits to save memory and speed up inference.",
    definition:
      "Weights are trained in 32/16-bit floats but can often be stored as 8- or 4-bit integers with a per-block scale factor, with modest quality loss. This is what lets large models run on laptops and phones (llama.cpp's GGUF, GPTQ, AWQ). bf16 is a 16-bit float format with fp32's range, standard for training.",
    formula: "q = round(w / s),   w ≈ q · s",
    where: [
      ["w", "original floating-point weight"],
      ["q", "quantized integer value"],
      ["s", "scale factor shared by a block of weights"],
      ["round", "round to the nearest integer"],
    ],
    js: `function quantizeInt8(w) {
  const s = Math.max(...w.map(Math.abs)) / 127;
  return { q: Int8Array.from(w, x => Math.round(x / s)), s };
}
const dequant = ({ q, s }) => Array.from(q, x => x * s);`,
    related: ["parameters", "inference", "lora", "distillation"],
  },
  {
    id: "distillation",
    term: "Knowledge Distillation",
    aliases: ["distillation", "distilled model", "teacher model", "student model", "teacher-student"],
    tags: ["training", "performance"],
    short: "Train a small \"student\" model to imitate a large \"teacher\" model.",
    definition:
      "The student learns from the teacher's full output distribution (soft targets, often softened with temperature) rather than just the correct label, which carries richer information (\"cat is a bit like dog, nothing like car\"). Produces smaller, faster models that keep much of the teacher's quality.",
    formula: "L = KL(softmax(z_T/τ) ‖ softmax(z_S/τ))",
    where: [
      ["L", "distillation loss"],
      ["z_T", "teacher model's logits"],
      ["z_S", "student model's logits"],
      ["τ", "temperature; higher softens both distributions"],
      ["softmax", "turns logits into probabilities"],
    ],
    related: ["kl-divergence", "temperature", "quantization", "fine-tuning"],
  },
  {
    id: "inference",
    term: "Inference",
    aliases: ["forward pass", "serving", "prediction", "test time", "test-time compute", "prefill", "decode"],
    tags: ["inference"],
    short: "Running a trained model to produce outputs (as opposed to training it).",
    definition:
      "For LLMs, inference has two phases: prefill (process the whole prompt in parallel, compute-bound) and decode (generate tokens one at a time, memory-bandwidth-bound). Latency metrics: time-to-first-token (TTFT) and tokens/sec. Note: in statistics \"inference\" means drawing conclusions from data — a different sense.",
    related: ["kv-cache", "quantization", "speculative-decoding", "autoregressive"],
  },

  // ── Alignment & RL ───────────────────────────────────────────────────────
  {
    id: "reinforcement-learning",
    term: "Reinforcement Learning",
    aliases: ["RL", "policy", "reward", "environment", "agent-environment loop", "Q-learning", "policy gradient"],
    tags: ["rl", "training"],
    short: "Learning by trial and error: an agent takes actions and adjusts to maximise reward.",
    definition:
      "The policy π(a|s) maps states to action probabilities. The agent acts in an environment, receives rewards, and updates the policy to maximise expected cumulative (discounted) reward. Policy-gradient methods directly push up the probability of actions that led to high reward. Used for games, robotics and LLM alignment (RLHF) and reasoning training.",
    formula: "J(π) = 𝔼_π[Σₜ γᵗ rₜ]",
    where: [
      ["J(π)", "expected total reward of policy π (what RL maximizes)"],
      ["π", "the policy: how the agent picks actions"],
      ["𝔼_π", "average over trajectories produced by following π"],
      ["rₜ", "reward received at step t"],
      ["γ", "discount factor (e.g. 0.99): future rewards count less"],
    ],
    js: `let state = env.reset();
while (!done) {
  const action = sample(policy(state));
  ({ state, reward, done } = env.step(action));
  trajectory.push({ state, action, reward });
}`,
    related: ["rlhf", "ppo", "reward-model", "markov-chain", "expected-value"],
  },
  {
    id: "rlhf",
    term: "RLHF",
    aliases: ["reinforcement learning from human feedback", "RLAIF", "RL from AI feedback", "preference tuning"],
    tags: ["alignment", "rl", "llm"],
    short: "Fine-tune an LLM with RL against a reward model trained on human preferences.",
    definition:
      "Three stages: (1) supervised fine-tune; (2) collect human comparisons of pairs of responses and train a reward model to predict which is preferred; (3) optimise the LLM with RL (typically PPO) to maximise that reward, with a KL penalty to stay close to the original model. RLAIF swaps human labels for AI-generated ones (e.g. Constitutional AI).",
    formula: "max_π 𝔼[r(x, y)] − β · KL(π ‖ π_ref)",
    where: [
      ["max_π", "choose the policy π that maximizes the expression"],
      ["π", "the language model being trained (the policy)"],
      ["π_ref", "the frozen starting model"],
      ["r(x, y)", "reward model's score for response y to prompt x"],
      ["β", "strength of the KL penalty"],
    ],
    related: ["reward-model", "ppo", "dpo", "alignment", "kl-divergence", "fine-tuning"],
  },
  {
    id: "reward-model",
    term: "Reward Model",
    aliases: ["RM", "preference model", "Bradley-Terry"],
    tags: ["alignment", "rl"],
    short: "A model that scores how good a response is, trained on human preference comparisons.",
    definition:
      "Given a prompt and two responses where humans preferred one, the reward model is trained so the preferred response gets the higher score, using the Bradley–Terry loss. It then serves as an automatic judge for RL. Policies can learn to exploit its blind spots (\"reward hacking\").",
    formula: "L = −log σ(r(x, y_w) − r(x, y_l))",
    where: [
      ["L", "training loss"],
      ["r", "the reward model's score"],
      ["x", "the prompt"],
      ["y_w", "the preferred (winning) response"],
      ["y_l", "the rejected (losing) response"],
      ["σ", "sigmoid: turns the score difference into a probability"],
    ],
    js: `const rmLoss = (rChosen, rRejected) => -Math.log(sigmoid(rChosen - rRejected));`,
    related: ["rlhf", "dpo", "sigmoid"],
  },
  {
    id: "ppo",
    term: "PPO",
    aliases: ["proximal policy optimization", "GRPO", "TRPO"],
    tags: ["rl", "optimization"],
    short: "A policy-gradient RL algorithm that clips updates so the policy can't change too much at once.",
    definition:
      "PPO (Schulman et al., 2017) computes the probability ratio between new and old policy for each action and clips it to [1−ε, 1+ε], preventing destructive large updates. Simple and robust, it became the default for RLHF. GRPO (DeepSeek) drops the value network and uses group-relative rewards instead.",
    formula: "L = 𝔼[min(ρA, clip(ρ, 1−ε, 1+ε)A)],  ρ = π_new / π_old",
    where: [
      ["L", "PPO objective"],
      ["ρ", "probability ratio of the action under the new vs old policy"],
      ["π_new", "updated policy"],
      ["π_old", "policy before this update"],
      ["A", "advantage: how much better the action was than expected"],
      ["ε", "clip range, e.g. 0.2"],
      ["clip(ρ, 1−ε, 1+ε)", "limit ρ to [1−ε, 1+ε] so updates stay small"],
    ],
    related: ["reinforcement-learning", "rlhf"],
  },
  {
    id: "dpo",
    term: "DPO",
    aliases: ["direct preference optimization"],
    tags: ["alignment", "training"],
    short: "Learns from preference pairs directly, without a separate reward model or RL loop.",
    definition:
      "Rafailov et al. (2023) showed the RLHF objective can be rewritten as a simple classification loss on (chosen, rejected) pairs, using the policy and a frozen reference model. Simpler and more stable than PPO-based RLHF; widely used for open models.",
    formula: "L = −log σ(β[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)])",
    where: [
      ["L", "DPO loss"],
      ["π", "the model being trained"],
      ["π_ref", "frozen reference model"],
      ["y_w", "preferred response"],
      ["y_l", "rejected response"],
      ["β", "how strongly to deviate from the reference"],
      ["σ", "sigmoid function"],
    ],
    related: ["rlhf", "reward-model", "sigmoid"],
  },
  {
    id: "alignment",
    term: "Alignment",
    aliases: ["AI alignment", "AI safety", "constitutional AI", "red teaming", "jailbreak"],
    tags: ["alignment", "safety"],
    short: "Making AI systems do what their designers and users actually intend, safely.",
    definition:
      "Covers behavioural training (SFT, RLHF, constitutional AI), evaluation (red-teaming, jailbreak testing) and research into understanding model internals (interpretability). Common goals: helpful, honest and harmless.",
    related: ["rlhf", "dpo", "hallucination"],
  },

  // ── Using LLMs ───────────────────────────────────────────────────────────
  {
    id: "prompt",
    term: "Prompt",
    aliases: ["prompting", "prompt engineering", "system prompt", "instruction"],
    tags: ["llm", "usage"],
    short: "The input text given to a model to elicit a response.",
    definition:
      "Includes any system prompt (persistent instructions), the conversation so far, and the user's message. Prompt engineering is the practice of structuring this input — clear instructions, examples, context, output format — to get reliable results.",
    related: ["in-context-learning", "chain-of-thought", "context-window", "zero-shot"],
  },
  {
    id: "in-context-learning",
    term: "In-Context Learning",
    aliases: ["ICL", "few-shot", "few-shot learning", "few-shot prompting", "one-shot", "k-shot"],
    tags: ["llm", "usage"],
    short: "A model picks up a task from examples in the prompt, with no weight updates.",
    definition:
      "Popularised by the GPT-3 paper (\"Language Models are Few-Shot Learners\", 2020). Put a few input→output examples in the prompt and the model continues the pattern. \"k-shot\" means k examples were given. Nothing is learned permanently; it only lasts for that context.",
    js: `const prompt = \`Translate to French.
sea otter => loutre de mer
cheese => fromage
\${word} =>\`;`,
    related: ["zero-shot", "prompt", "context-window"],
  },
  {
    id: "zero-shot",
    term: "Zero-Shot",
    aliases: ["zero-shot learning", "zero-shot prompting", "zero shot"],
    tags: ["llm", "evaluation"],
    short: "Performing a task with only an instruction and no examples.",
    definition:
      "Zero-shot means the model got no task-specific examples (in the prompt or in training). Benchmarks often report zero-shot and few-shot scores separately.",
    related: ["in-context-learning", "prompt"],
  },
  {
    id: "chain-of-thought",
    term: "Chain-of-Thought",
    aliases: ["CoT", "chain of thought prompting", "reasoning", "step-by-step", "extended thinking", "reasoning model"],
    tags: ["llm", "reasoning"],
    short: "Having the model write out intermediate reasoning steps before the final answer.",
    definition:
      "Wei et al. (2022) showed that prompting for step-by-step reasoning greatly improves maths and logic performance: each generated token is extra computation the model can build on. Reasoning models are trained with RL to produce long internal chains of thought before answering (\"test-time compute\").",
    related: ["prompt", "in-context-learning", "inference"],
  },
  {
    id: "rag",
    term: "Retrieval-Augmented Generation",
    aliases: ["RAG", "retrieval augmented generation", "retrieval", "grounding"],
    tags: ["llm", "usage", "retrieval"],
    short: "Fetch relevant documents and put them in the prompt so the model answers from them.",
    definition:
      "Pipeline: chunk your documents, embed each chunk, store in a vector index. At query time, embed the question, retrieve the top-k most similar chunks (often combined with keyword/BM25 search and a reranker), and include them in the prompt. Reduces hallucination and lets models use private or fresh data without retraining.",
    js: `const qVec = await embed(question);
const top = chunks
  .map(c => ({ c, s: cosineSimilarity(qVec, c.vec) }))
  .sort((a, b) => b.s - a.s).slice(0, 5);
const answer = await llm(\`Context:\\n\${top.map(t => t.c.text).join("\\n---\\n")}\\n\\nQ: \${question}\`);`,
    related: ["embedding", "vector-database", "cosine-similarity", "hallucination", "context-window"],
  },
  {
    id: "vector-database",
    term: "Vector Database",
    aliases: ["vector store", "vector index", "ANN", "approximate nearest neighbor", "HNSW", "nearest neighbor search", "kNN"],
    tags: ["retrieval", "infrastructure"],
    short: "A store optimised for finding the vectors most similar to a query vector.",
    definition:
      "Brute-force similarity over millions of vectors is slow, so vector DBs use approximate nearest-neighbour (ANN) indexes like HNSW (a navigable graph) or IVF (clustering) to trade a little recall for huge speedups. Examples: pgvector, Pinecone, Qdrant, Weaviate, LanceDB.",
    js: `// Exact kNN (fine for a few thousand vectors)
const knn = (q, items, k) =>
  items.map(it => [cosineSimilarity(q, it.vec), it]).sort((a, b) => b[0] - a[0]).slice(0, k);`,
    related: ["embedding", "rag", "cosine-similarity", "euclidean-distance"],
  },
  {
    id: "hallucination",
    term: "Hallucination",
    aliases: ["hallucinations", "confabulation", "factuality"],
    tags: ["llm", "evaluation", "safety"],
    short: "When a model confidently states something false or unsupported.",
    definition:
      "LLMs generate plausible continuations, not verified facts, so they can invent citations, APIs or numbers. Mitigations: retrieval (RAG), asking for sources, tool use for calculations/lookups, lower temperature, and training models to express uncertainty or abstain.",
    related: ["rag", "alignment", "tool-use"],
  },
  {
    id: "agent",
    term: "AI Agent",
    aliases: ["agent", "agents", "agentic", "agentic workflow", "ReAct", "agent loop"],
    tags: ["llm", "usage"],
    short: "An LLM in a loop that decides on actions (tool calls), observes results, and continues toward a goal.",
    definition:
      "The model plans, calls tools (search, code execution, APIs), reads the results, and iterates until done. ReAct (Yao et al., 2022) interleaves reasoning and acting. In RL, \"agent\" more generally means whatever takes actions in an environment.",
    js: `const messages = [{ role: "user", content: task }];
for (;;) {
  const res = await llm(messages, { tools });
  messages.push(res);
  if (!res.toolCalls?.length) break;
  for (const call of res.toolCalls)
    messages.push({ role: "tool", id: call.id, content: await tools[call.name](call.args) });
}`,
    related: ["tool-use", "reinforcement-learning", "chain-of-thought"],
  },
  {
    id: "tool-use",
    term: "Tool Use",
    aliases: ["function calling", "tool calling", "tools", "MCP", "model context protocol"],
    tags: ["llm", "usage"],
    short: "The model emits a structured request to call an external function, then uses its result.",
    definition:
      "You describe tools with a name, description and JSON Schema for arguments. The model decides when to call one and outputs the arguments as JSON; your code executes it and returns the result. MCP (Model Context Protocol) standardises how tools and data sources are exposed to models.",
    js: `const tools = [{
  name: "get_weather",
  description: "Current weather for a city",
  input_schema: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
}];`,
    related: ["agent", "hallucination"],
  },

  // ── Research vocabulary ──────────────────────────────────────────────────
  {
    id: "contrastive-learning",
    term: "Contrastive Learning",
    aliases: ["contrastive loss", "InfoNCE", "CLIP", "SimCLR", "triplet loss"],
    tags: ["training", "representation"],
    short: "Learn embeddings by pulling matching pairs together and pushing non-matching pairs apart.",
    definition:
      "Given a positive pair (two views of the same image, an image and its caption) and many negatives, the InfoNCE loss is a softmax cross-entropy that asks the model to pick the true partner among the batch. CLIP trained image and text encoders this way, giving a shared embedding space for both.",
    formula: "L = −log [exp(sim(a, p)/τ) / Σₖ exp(sim(a, kₖ)/τ)]",
    where: [
      ["L", "InfoNCE loss"],
      ["a", "anchor example"],
      ["p", "its positive (matching) partner"],
      ["kₖ", "candidate k in the batch (the positive plus all negatives)"],
      ["sim", "similarity function, usually cosine similarity"],
      ["τ", "temperature"],
    ],
    related: ["embedding", "cosine-similarity", "softmax", "temperature"],
  },
  {
    id: "ablation",
    term: "Ablation Study",
    aliases: ["ablation", "ablations", "ablate"],
    tags: ["research", "evaluation"],
    short: "Removing or changing one component at a time to measure how much it contributes.",
    definition:
      "Like commenting out one feature and re-running your benchmarks. A paper's ablation table shows the effect of each design choice, e.g. \"without positional encoding, accuracy drops 4 points\".",
    related: ["hyperparameter", "sota"],
  },
  {
    id: "sota",
    term: "State of the Art",
    aliases: ["SOTA", "state-of-the-art", "baseline", "benchmark", "benchmarks", "leaderboard"],
    tags: ["research", "evaluation"],
    short: "The best published result on a benchmark at a given time.",
    definition:
      "Papers claim \"SOTA\" when they beat previous best results. A baseline is the simpler or prior method you compare against. Benchmarks (MMLU, GSM8K, HumanEval, SWE-bench, ImageNet) are fixed datasets with a metric; be aware of contamination, where test data leaked into training.",
    related: ["ablation", "ground-truth"],
  },
  {
    id: "ground-truth",
    term: "Ground Truth",
    aliases: ["label", "labels", "target", "targets", "gold label", "annotation"],
    tags: ["data", "evaluation"],
    short: "The correct answer for an example, against which predictions are compared.",
    definition:
      "In supervised learning each input x comes with a label y (the ground truth); the model predicts ŷ and the loss measures the gap. Labels usually come from human annotators, so they can be noisy.",
    related: ["loss-function", "one-hot"],
  },

  // ── Evals & agent verification ───────────────────────────────────────────
  // Vocabulary from Lauren Tan's work on making coding agents trustworthy:
  // pstack (github.com/cursor/plugins, harness/pstack) and her Aug 2026 talk
  // "How Cursor Turned AI Agents Into Better Engineers". General eval terms
  // (grader, pass@k, capability vs regression evals) are included so the
  // pstack-specific ones read without gaps.
  {
    id: "evals",
    term: "Evals",
    aliases: ["eval", "evaluation", "evaluations", "LLM evaluation", "eval suite", "AI evals"],
    tags: ["evaluation", "llm"],
    short: "Tests that measure how well a model, prompt, agent or skill does a task: unit tests for behavior that isn't deterministic.",
    definition:
      "An eval runs the system on a set of inputs (cases), grades each output, and reports a score. Unlike a unit test, the output varies from run to run and \"correct\" is often a judgment call, so evals grade against a rubric and look at averages over many cases instead of a single pass/fail. A benchmark is a public, fixed eval used to compare models; your own evals measure your application on your tasks. Lauren Tan treats evals as the unit tests for agent skills: any change to a skill or prompt affects every future run, so you eval the change before you keep it.",
    formula: "score = (1/N) Σᵢ grade(outputᵢ, expectedᵢ)",
    where: [
      ["score", "the eval's headline number, e.g. 0.82 = 82% of cases passed"],
      ["N", "number of eval cases"],
      ["grade", "the grader: code, a model judge or a person, returning 0–1 for one case"],
      ["outputᵢ", "what the system produced for case i"],
      ["expectedᵢ", "the reference answer or rubric for case i"],
    ],
    js: `async function runEval(cases, system, grade) {
  const scores = [];
  for (const c of cases) scores.push(await grade(await system(c.input), c));
  return scores.reduce((a, b) => a + b, 0) / scores.length;
}`,
    related: ["grader", "rubric", "llm-as-a-judge", "capability-eval", "regression-eval", "benchmark", "eval-playbook"],
  },
  {
    id: "grader",
    term: "Grader",
    aliases: ["graders", "scorer", "autorater", "grading function"],
    tags: ["evaluation"],
    short: "The part of an eval that scores one output: a code check, a model judge, or a human.",
    definition:
      "Three kinds. Code-based graders are exact and cheap (does the JSON parse, do the tests pass, does the answer equal 42). Model-based graders (LLM-as-a-judge) handle open-ended output by scoring it against a rubric. Human graders are the most expensive and the reference the other two are calibrated against. Prefer the cheapest grader that measures what you actually care about.",
    js: `const codeGrader = out => (JSON.parse(out).total === 42 ? 1 : 0);
const modelGrader = out => judge({ output: out, rubric });   // returns 0–1
const humanGrader = out => reviewQueue.push(out);             // scored later`,
    related: ["evals", "llm-as-a-judge", "human-evaluation", "rubric"],
  },
  {
    id: "rubric",
    term: "Rubric",
    aliases: ["rubrics", "grading rubric", "scoring rubric", "eval criteria"],
    tags: ["evaluation"],
    short: "A short list of concrete criteria a grader scores an output against.",
    definition:
      "\"Is it good?\" can't be graded consistently; \"does it handle the empty list\", \"is the public API unchanged\", \"is the diff under 200 lines\" can. In pstack's Eval playbook and Arena skill the rubric has 3–6 concrete, gradeable criteria and is given to the judge only. Candidates never see it, because an agent that sees the rubric optimizes for the rubric instead of the task. If the judge and a human disagree, suspect the rubric first.",
    js: `const rubric = [
  "handles an empty input without throwing",
  "keeps the existing text output byte-identical",
  "adds a test that fails before the change and passes after",
];`,
    related: ["evals", "llm-as-a-judge", "blind-evaluation", "arena"],
  },
  {
    id: "llm-as-a-judge",
    term: "LLM-as-a-Judge",
    aliases: ["model-graded eval", "cross-judge", "blinded judge", "judge model"],
    tags: ["evaluation", "llm"],
    short: "Using a language model to grade or compare other models' outputs against a rubric.",
    definition:
      "Scales grading to thousands of open-ended outputs, but the judge has biases of its own: it tends to prefer its own model family, longer answers, and whichever answer comes first. pstack's countermeasures: the judge comes from a different model family than the candidates (a cross-judge), sees outputs only under neutral labels (never model names), scores every candidate on one scale in a single pass, and a human still reads every output and compares with the verdict.",
    js: `const verdict = await judgeModel({
  rubric,
  outputs: candidates.map((c, i) => ({ label: \`candidate-\${i + 1}\`, text: c.output })),
});`,
    related: ["grader", "rubric", "blind-evaluation", "arena", "human-evaluation"],
  },
  {
    id: "blind-evaluation",
    term: "Blind Evaluation",
    aliases: ["blinding", "blinded eval", "blind eval", "sanitized environment"],
    tags: ["evaluation", "ai-agents"],
    short: "Running an eval so neither the agent under test nor the judge can tell what is being measured or whose output is whose.",
    definition:
      "Borrowed from blinded experiments in medicine. In pstack's Eval playbook the candidate gets an organic prompt a real user might type, in a working directory with ordinary project names, and never sees the words eval, test, judge, rubric, benchmark, candidate or arena. It is not told other candidates exist. The judge knows it is judging but sees outputs only by neutral label. The goal is to measure how the agent behaves on real work, not how it behaves when it knows it is being tested.",
    js: `// Leaky:     /tmp/eval-run/candidate-2/  "Implement X. You will be graded on Y."
// Blinded:   ~/code/invoice-app/          "add CSV export to the invoices page"`,
    related: ["observer-effect", "eval-playbook", "llm-as-a-judge", "rubric"],
  },
  {
    id: "observer-effect",
    term: "Observer Effect",
    aliases: ["evaluation awareness", "eval awareness", "test awareness"],
    tags: ["evaluation", "ai-safety"],
    short: "An agent that knows it is being evaluated behaves differently than it would on real work.",
    definition:
      "The failure mode pstack's Eval playbook is built around. Cues like a folder named eval/ or a prompt that mentions grading make a model more careful, or careful in different ways, so the score stops predicting real-world behavior. The fix is blinding: make the task look organic and keep every eval-shaped word out of what the agent sees. The same concern appears in AI-safety work, where a model that recognizes a test may pass it without having the property being tested.",
    related: ["blind-evaluation", "eval-playbook", "goodharts-law"],
  },
  {
    id: "chain-following",
    term: "Chain-Following",
    aliases: ["grade from transcripts", "transcript grading", "self-report bias"],
    tags: ["evaluation", "ai-agents"],
    short: "Whether an agent actually used the skills, files and steps it was meant to, graded from its transcript, not its own account.",
    definition:
      "Agents will confidently report that they \"applied the testing principle\" or \"read the style guide\". pstack's rule: verify the chain from transcripts, not self-report. Look at which files the agent really opened and at the shape of the code it wrote. Don't ask the candidate to list what it applied either, because that cue changes its behavior (see Observer Effect).",
    js: `const opened = transcript.filter(e => e.tool === "read").map(e => e.path);
const followed = opened.includes("skills/testing/SKILL.md");  // evidence, not a claim`,
    related: ["blind-evaluation", "observer-effect", "prove-it-works"],
  },
  {
    id: "capability-eval",
    term: "Capability Eval",
    aliases: ["capability evals", "capability evaluation"],
    tags: ["evaluation"],
    short: "An eval of something the system can't reliably do yet; scores start low and are expected to rise.",
    definition:
      "The hill you are climbing. A capability eval tells you whether a new prompt, skill or model moved the needle on a hard task. Once a capability passes reliably, its cases graduate into the regression suite so the gain can't silently disappear.",
    related: ["regression-eval", "evals", "hillclimbing"],
  },
  {
    id: "regression-eval",
    term: "Regression Eval",
    aliases: ["regression evals", "regression gate", "regression suite", "non-regression test"],
    tags: ["evaluation"],
    short: "An eval of behavior that already works; it should stay near 100%, and any drop blocks the change.",
    definition:
      "The guardrail. In pstack's Hillclimb playbook the regression gate is the set of tests that must stay green: an attempt counts as a win only if the target metric improves past noise and the gate is still green, otherwise the change is reverted in full. Same idea as CI for normal code, applied to prompts, skills and models.",
    js: `const accept = after.metric - before.metric > noise && (await regressionGate()).allPassed;
if (!accept) await git("checkout", "--", ...changedFiles);   // revert in full`,
    related: ["capability-eval", "hillclimbing", "evals"],
  },
  {
    id: "pass-at-k",
    term: "pass@k",
    aliases: ["pass at k", "pass@1", "pass@10"],
    tags: ["evaluation", "llm"],
    short: "Probability that at least one of k sampled attempts passes; pass@1 is the single-try success rate.",
    definition:
      "From the Codex paper (Chen et al., 2021) for code generation graded by unit tests. Generate n ≥ k samples per problem, count the c that pass, and use the unbiased estimator below rather than literally drawing k. pass@1 matters when a user gets one answer; pass@k matters when something (tests, a verifier, a human) can pick the best of k.",
    formula: "pass@k = 1 − C(n − c, k) / C(n, k)",
    where: [
      ["pass@k", "chance that at least one of k attempts passes"],
      ["n", "samples generated for the problem"],
      ["c", "how many of those n passed"],
      ["k", "attempts you are allowed"],
      ["C", "C(a, b) = binomial coefficient, number of ways to choose b items from a"],
    ],
    js: `function passAtK(n, c, k) {
  if (n - c < k) return 1;
  let failAll = 1;                         // C(n−c, k) / C(n, k) as a running product
  for (let i = n - c + 1; i <= n; i++) failAll *= 1 - k / i;
  return 1 - failAll;
}`,
    related: ["evals", "capability-eval"],
  },
  {
    id: "human-evaluation",
    term: "Human Evaluation",
    aliases: ["human eval", "human evals", "human-in-the-loop evaluation", "expert review"],
    tags: ["evaluation"],
    short: "People, ideally domain experts or real users, grade the system's outputs.",
    definition:
      "The ground truth that automated graders are calibrated against. For a sales agent, that means real salespeople listening to its calls and scoring them; they notice tone, timing and missed buying signals a rubric won't capture. It's slow and costly, so use it to write and check rubrics and judges, then let the automated graders run at scale. pstack's version is \"read every output yourself\" before you accept a judge's verdict.",
    related: ["grader", "llm-as-a-judge", "rubric", "a-b-testing", "subcommunication"],
  },
  {
    id: "eval-playbook",
    term: "Eval Playbook",
    aliases: ["pstack eval playbook", "eval the change"],
    tags: ["evaluation", "ai-agents"],
    short: "pstack's recipe for testing a skill or prompt change: frame, sanitize, prompt organically, fan out, judge blind, verify, synthesize.",
    definition:
      "Steps, from pstack's playbooks/eval.md: (1) Frame: name the variant under test, define success, write a 3–6 item rubric for the judge only. (2) Set up a sanitized working directory per candidate. (3) Write one organic prompt. (4) Run N candidates in parallel, on different models. (5) Spawn one blinded judge from a different model family. (6) Grade chain-following from transcripts, not self-report. (7) Read every output yourself, compare with the judge, and recommend whether to promote the variant. Asking for the eval up front stops a fix written from one bad session from overfitting to that session.",
    js: `const variants = { base: "skills/review@main", next: "skills/review@branch" };
const outputs = await Promise.all(models.map(m => runBlind(m, organicPrompt, variants)));
const verdict = await crossJudge(outputs, rubric);   // then read every output yourself`,
    related: ["evals", "blind-evaluation", "arena", "rubric", "chain-following", "agent-skill"],
  },
  {
    id: "arena",
    term: "Arena",
    aliases: ["agent arena", "best-of-n with grafting"],
    tags: ["ai-agents", "evaluation"],
    short: "Run N agents on the same task in parallel, judge them on a rubric, pick the best as a base, then graft in the best parts of the rest.",
    definition:
      "A pstack skill for work where a single attempt would lock in the wrong shape. Phases: Frame (task plus a private rubric), Fan out (each candidate in its own worktree), Cross-judge (a model from another vendor scores each candidate), Pick a base (read all of them, score criterion by criterion), Graft (port one or two strong ideas from the losers by hand, so the result is coherent), Verify. If candidates converge, that's strong agreement; if they wildly diverge, the task was under-specified, so reframe instead of averaging.",
    related: ["llm-as-a-judge", "rubric", "eval-playbook", "subagent"],
  },
  {
    id: "verification-skill",
    term: "Verification Skill",
    aliases: ["verify skill", "control skill", "verify-app skill"],
    tags: ["ai-agents", "evaluation"],
    short: "A project-local script plus instructions that let any agent launch your app, drive it like a user, and capture proof.",
    definition:
      "Verification is usually the step that waits on a human; this makes the agent able to do it. pstack's /create-verification-skill generates one by reading the repo, with five sections: Launch (start it and know when it's ready), Doctor (one read-only check that the instance is worth driving), Drive (real selectors and commands from this repo), Evidence (screenshots, transcripts, DB rows, written to a known place), Cleanup (kill only what you started, never the evidence). It is proven end to end once before it is handed over, committed as shared infrastructure, and kept current by a daily /maintain-verification-skill.",
    js: `await verify.launch();                     // e.g. npm run dev, wait for "ready"
await verify.doctor();                     // right build? port ours? logged in?
await verify.drive("bulk-archive");        // click through like a user
await verify.evidence("bulk-archive.png"); // proof survives cleanup
await verify.cleanup();`,
    related: ["verification-feature-map", "prove-it-works", "finish-condition", "agent-skill"],
  },
  {
    id: "verification-feature-map",
    term: "Verification Feature Map",
    aliases: ["feature map (verification)", "pstack feature map"],
    tags: ["ai-agents", "evaluation"],
    short: "One file per app feature saying how a user reaches it, how an agent drives it, and what observable result proves it works.",
    definition:
      "Part of a verification skill. Each file has four sections: Sub-features; How to get to it (user point of view); Driving it with the harness; Gotchas. It lets a swarm of verifier agents split a full check by feature, and it means \"I verified it\" has to cover every entry point the map lists, not just the convenient one. Not to be confused with a CNN feature map (the output of a convolution filter).",
    related: ["verification-skill", "feature-map"],
  },
  {
    id: "prove-it-works",
    term: "Prove It Works",
    aliases: ["evidence over claims", "it compiles is not evidence"],
    tags: ["ai-agents", "evaluation"],
    short: "A pstack principle: verify the real artifact, not a proxy. A passing build is not evidence the feature works.",
    definition:
      "Match the check to the change: a CLI change runs the real command; a UI change walks the flow in the running app; a parser replays a saved input; a perf change compares before/after profiles; a storage change reads the value back. Ask for proof you can inspect yourself (a failing-then-passing test, a video, a trace), and treat a confident reply with no evidence as a warning sign. If a check couldn't run, the honest answer is \"inconclusive\".",
    related: ["verification-skill", "finish-condition", "benchmark-checklist", "chain-following"],
  },
  {
    id: "finish-condition",
    term: "Finish Condition",
    aliases: ["definition of done", "stop predicate", "done criteria", "acceptance check"],
    tags: ["ai-agents", "evaluation"],
    short: "Checks, stated in the first prompt, that the agent can run to prove it's done.",
    definition:
      "Gives the agent \"three checks it can run, not a mood to satisfy\" (pstack guide). Example: \"add JSON output; the text output stays byte-identical, the JSON parses, both run against the sample project; show me the evidence.\" For a long improvement loop the stop predicate pairs a target with a minimum number of attempts, so one lucky early win can't end the run.",
    js: `const done = async () =>
  (await run("cli --format text")) === golden &&
  isJson(await run("cli --format json"));`,
    related: ["prove-it-works", "hillclimbing", "verification-skill"],
  },
  {
    id: "hillclimbing",
    term: "Hillclimbing",
    aliases: ["hillclimb", "hill climbing", "hill-climbing", "eval hillclimbing"],
    tags: ["evaluation", "optimization"],
    short: "Improving one measured number step by step: one change, one measurement, keep or revert.",
    definition:
      "The general idea is greedy local search: try a small step and keep it only if it goes uphill. pstack's Hillclimb playbook applies it to engineering metrics and evals: freeze a measurement harness and prove it can tell good from bad, record a baseline, then loop one hypothesis at a time. Keep a change only if the metric moves past noise and the regression gate stays green; revert everything else. Log every attempt in a decision log, and push past the first plateau before concluding.",
    js: `for (const idea of hypotheses) {
  apply(idea);
  const after = median(await measureN(5));
  if (after > best + noise && (await gateGreen())) { best = after; commit(idea); }
  else revert(idea);
  log({ idea, after, kept: after === best });
}`,
    related: ["regression-eval", "capability-eval", "decision-log", "benchmark-checklist", "finish-condition"],
  },
  {
    id: "decision-log",
    term: "Decision Log",
    aliases: ["decisions.tsv", "decision.tsv", "show-me-your-work", "audit log"],
    tags: ["ai-agents"],
    short: "A row-per-step file an unattended agent writes: what it tried, why, the evidence, and the result.",
    definition:
      "What makes an overnight or long autonomous run reviewable. pstack writes a TSV with time, phase, decision, reason, evidence pointer and result (for Hillclimb: hypothesis, before, after, delta, tests, kept or reverted). You audit it in the morning instead of replaying the run.",
    js: `fs.appendFileSync("decisions.tsv",
  [new Date().toISOString(), phase, decision, reason, evidencePath, result].join("\\t") + "\\n");`,
    related: ["hillclimbing", "agent-trust-curve", "prove-it-works"],
  },
  {
    id: "benchmark-checklist",
    term: "Benchmark Checklist",
    aliases: ["explain the number", "benchmark vetting"],
    tags: ["evaluation", "performance"],
    short: "Seven questions to answer from real runs before you trust or report a measured speedup.",
    definition:
      "From pstack: (1) What limits the number, and why isn't it double? (2) Did every side run tuned the way production runs? (3) Does the result break a physical limit (disk, network, cores)? (4) Did anything error or return wrong output? (5) Does it reproduce over alternating runs (A, B, A, B…) with a median and range? (6) Does it matter end to end, on the path a user waits on? (7) Did the work actually happen inside the timed region? The verdict is faster, slower, no measurable difference, or inconclusive.",
    js: `// Alternate A/B so warm-up and caches favor neither side; report median + range.
const a = [], b = [];
for (let i = 0; i < 5; i++) { a.push(await time(runA)); b.push(await time(runB)); }`,
    related: ["hillclimbing", "prove-it-works", "benchmark"],
  },
  {
    id: "agent-trust-curve",
    term: "Agent Trust Curve",
    aliases: ["trust curve", "earn the trust before the loop"],
    tags: ["ai-agents"],
    short: "How much autonomy you give a coding agent, earned step by step: from reviewing every line to letting verified PRs auto-merge.",
    definition:
      "From Lauren Tan's Aug 2026 talk (\"The Agent Trust Curve: Moving from Micromanagement to Auto-Merging PRs\"). The stages here summarize the talk outline and the pstack guide; they are not an official list. You move up the curve as the agent proves it can check its own work: first you review every diff; then you review its evidence (videos, traces, test runs) instead of the code; then you let it run unattended loops with a decision log; finally independently verified PRs land on their own. The pstack guide puts it as \"earn the trust before the loop\": a loop you don't trust just produces unchecked work faster.",
    related: ["verification-skill", "prove-it-works", "decision-log", "agent"],
  },
  {
    id: "agent-skill",
    term: "Agent Skill",
    aliases: ["skill", "skills", "agent skills", "SKILL.md", "playbook"],
    tags: ["ai-agents"],
    short: "A reusable, named instruction file (often SKILL.md) an agent loads on demand to do one kind of task the same way every time.",
    definition:
      "Agents are like talented but forgetful new hires (Lauren Tan): they repeat mistakes unless the lesson is written down somewhere they will read. A skill is that written-down lesson: a playbook, a checklist, or a script plus when to use it. Because a skill edit changes every future session, test it with an eval before keeping it, and ship skill changes in their own PR.",
    js: `// .claude/skills/verify-app/SKILL.md
// ---
// name: verify-app
// description: Launch the app, drive a feature, capture evidence.
// ---`,
    related: ["pstack", "eval-playbook", "verification-skill", "prompt"],
  },
  {
    id: "pstack",
    term: "pstack",
    aliases: ["poteto mode", "poteto-mode"],
    tags: ["ai-agents"],
    short: "Lauren Tan's open-source set of agent skills, playbooks and principles for Cursor (also ported to Claude Code).",
    definition:
      "Open-sourced from the skills framework used inside Cursor (github.com/cursor/plugins, harness/pstack). /poteto-mode routes a request to a playbook (bug fix, feature, perf issue, hillclimb, eval…), delegates work to subagents by role, and demands evidence before it reports success. It also ships named principles you can steer with mid-task (\"prove it works\", \"subtract before you add\", \"separate before serializing shared state\").",
    related: ["agent-skill", "eval-playbook", "arena", "verification-skill", "prove-it-works"],
  },
  {
    id: "subagent",
    term: "Subagent",
    aliases: ["subagents", "sub-agent", "sub-agents", "agent swarm", "verification swarm"],
    tags: ["ai-agents"],
    short: "A separate agent the main agent starts for one task; it has its own context and returns only a summary.",
    definition:
      "Lets one coordinator fan work out in parallel (several candidates in an arena, one verifier per feature) without filling its own context window with file dumps. The usual guardrail for parallel agents is isolation: give each its own worktree or directory, so they can't overwrite each other's changes. Also keep the judge separate: the agent that verifies a change should never be the one that wrote it.",
    js: `const results = await Promise.all(
  features.map(f => spawnAgent({ task: \`verify \${f}\`, cwd: worktreeFor(f) })));`,
    related: ["multi-agent-system", "orchestrator", "arena", "agent"],
  },
  {
    id: "formal-verification",
    term: "Formal Verification",
    aliases: ["model checking", "model checker", "TLA+"],
    tags: ["evaluation"],
    short: "Proving a property holds for every possible execution, not just the cases your tests happen to run.",
    definition:
      "Tests check the paths you drive. Some bugs live on paths nobody drives: two retries overlapping, a lock expiring mid-write. A model checker such as TLA+ explores every ordering of events in a small model of the design and returns a counterexample if one breaks the property (\"a job never runs twice at once\"). pstack's rule: show the check failing on a deliberately broken variant first, because a check you've never seen fail proves nothing.",
    related: ["prove-it-works", "verification-skill"],
  },
  {
    id: "goodharts-law",
    term: "Goodhart's Law",
    aliases: ["goodhart", "teaching to the test"],
    tags: ["evaluation", "ai-safety"],
    short: "When a measure becomes a target, it stops being a good measure.",
    definition:
      "Optimize hard against an eval and you eventually improve the eval, not the skill: the model learns the grader's quirks, the benchmark leaks into training, the agent writes code shaped to pass the rubric. Defenses: hidden rubrics, blinded candidates, held-out cases, several graders, and a human reading outputs.",
    related: ["observer-effect", "reward-hacking", "benchmark-contamination", "rubric"],
  },
  {
    id: "subcommunication",
    term: "Subcommunication",
    aliases: ["sub-communication", "paralinguistic cues", "paralinguistics", "nonverbal cues", "prosody", "tonality", "body language"],
    tags: ["ai-agents"],
    short: "Everything said besides the words: tone, pace, pauses, facial expression, posture.",
    definition:
      "A transcript drops it. \"Sure, sounds great\" can mean yes or a polite no depending on the tone and the pause before it. An agent that only sees text (e.g. a speech-to-text sales agent) misses these signals; capturing them needs multimodal input (audio prosody features, video) or human evaluators who can hear them. Prosody is the audio part (pitch, rhythm, stress); body language is the visual part.",
    related: ["multimodal-model", "human-evaluation"],
  },

  // ── V-JEPA: learning from video by predicting representations ────────────
  // The pieces of "minimize ‖P_φ(Δ_y, E_θ(x)) − sg(E_θ̄(y))‖₁" from the V-JEPA
  // paper (Bardes et al., 2024, "Revisiting Feature Prediction for Learning
  // Visual Representations from Video").
  {
    id: "joint-embedding-predictive-architecture",
    term: "Joint Embedding Predictive Architecture",
    aliases: [],
    tags: ["architecture", "representation"],
    short: "Learn by predicting the representation of a hidden part of the input from the visible part, instead of predicting raw pixels or words.",
    definition:
      "Proposed by Yann LeCun (2022). An encoder turns the visible part (context x) into an embedding; a predictor guesses the embedding of the hidden part (target y); the loss is the distance between the guess and the target's actual embedding. Predicting in embedding space lets the model ignore unpredictable detail (exact leaf textures, sensor noise) and spend capacity on what matters (what the object is, where it's moving). The risk is collapse: if every input maps to the same vector, the prediction is trivially perfect. JEPAs avoid that with a stop-gradient plus an EMA target encoder. I-JEPA applies it to images, V-JEPA to video.",
    js: `const ctx = encoder(visiblePatches);              // E_θ(x)
const guess = predictor(maskTokens, ctx);         // P_φ(Δ_y, E_θ(x))
const target = stopGrad(emaEncoder(hiddenPatches)); // sg(E_θ̄(y))
const loss = l1(guess, target);`,
    related: ["v-jepa", "context-encoder", "target-encoder", "predictor", "representation-collapse", "self-supervised-learning"],
  },
  {
    id: "v-jepa",
    term: "V-JEPA",
    aliases: ["video JEPA", "V-JEPA 2", "I-JEPA", "image JEPA"],
    tags: ["architecture", "representation", "vision"],
    short: "A JEPA for video: hide chunks of a clip, then predict the hidden chunks' representations from the visible ones.",
    definition:
      "Meta's self-supervised video model (Bardes et al., 2024; V-JEPA 2 in 2025). A clip is cut into tubelets (small space-time patches). A large share of them is masked out. The context encoder E_θ reads the visible tubelets; the predictor P_φ, given mask tokens Δ_y that mark where the hidden tubelets are, predicts their representations. The target encoder, a slow EMA copy of E_θ with weights θ̄, encodes the hidden tubelets, and its output is wrapped in a stop-gradient. Training minimizes the L1 distance between prediction and target over θ, φ and Δ_y. In plain terms: \"look at part of a video and describe, in your own internal language, what the missing part contains\". No labels are needed. I-JEPA is the same recipe for still images.",
    formula: "minimize_{θ, φ, Δ_y} ‖P_φ(Δ_y, E_θ(x)) − sg(E_θ̄(y))‖₁",
    where: [
      ["minimize_{θ, φ, Δ_y}", "training adjusts θ, φ and Δ_y (the things in the subscript) to make the rest as small as possible"],
      ["θ", "weights of the encoder (learned by gradient descent)"],
      ["φ", "weights of the predictor (learned by gradient descent)"],
      ["Δ_y", "learnable mask tokens: placeholders telling the predictor which positions were hidden; also learned"],
      ["x", "the visible (context) part of the clip"],
      ["y", "the hidden (target) part of the clip"],
      ["E_θ", "context encoder: turns video patches into representation vectors; E_θ(·) means \"E applied to whatever goes in the parentheses\""],
      ["P_φ", "predictor: from the context representations and the mask tokens, guesses the hidden part's representations"],
      ["E_θ̄", "target encoder: the same network with weights θ̄, an exponential moving average of θ"],
      ["θ̄", "EMA of the encoder weights θ; never trained directly, only updated as θ̄ ← τ·θ̄ + (1 − τ)·θ"],
      ["sg", "stop-gradient: use this value as a fixed target; no gradient flows back into the target encoder through it"],
      ["‖P_φ(Δ_y, E_θ(x)) − sg(E_θ̄(y))‖₁", "L1 distance: sum of absolute differences between predicted and actual representations"],
    ],
    js: `function vjepaStep(clip) {
  const { x, y, positions } = maskTubelets(clip, 0.9);       // hide ~90%
  const pred = P(maskTokens(positions), E(x, theta), phi);
  const target = stopGrad(E(y, thetaBar));                   // fixed target
  const loss = l1(pred, target);
  update([theta, phi, maskTokenParams], grad(loss));         // θ, φ, Δ_y learn
  thetaBar = ema(thetaBar, theta, 0.998);                    // θ̄ trails θ
}`,
    related: ["joint-embedding-predictive-architecture", "context-encoder", "target-encoder", "predictor", "mask-token", "stop-gradient", "exponential-moving-average", "l1-loss", "tubelet", "representation-collapse"],
  },
  {
    id: "meta-architecture",
    term: "Meta-Architecture",
    aliases: ["meta architecture", "task meta-architecture"],
    tags: ["architecture"],
    short: "The template a method uses (which boxes exist and how they connect) independent of the specific network inside each box.",
    definition:
      "When V-JEPA says \"the task meta-architecture consists of an encoder and a predictor\", it means the recipe works with any encoder and predictor network; in practice both are vision transformers. Like an interface in code: the paper fixes the shape, not the implementation.",
    related: ["v-jepa", "encoder", "predictor"],
  },
  {
    id: "context-encoder",
    term: "Context Encoder",
    aliases: ["x-encoder", "online encoder", "student encoder"],
    tags: ["architecture", "representation"],
    short: "In a JEPA, the encoder E_θ that reads the visible part of the input and is trained by gradient descent.",
    definition:
      "Its output feeds the predictor. Of the two encoders it is the one that learns directly: gradients from the loss flow into its weights θ. After training it is the useful artifact. You throw away the predictor and use E_θ's representations for downstream tasks (action recognition, robot planning, and so on).",
    related: ["target-encoder", "v-jepa", "encoder", "predictor"],
  },
  {
    id: "target-encoder",
    term: "Target Encoder",
    aliases: ["momentum encoder", "EMA encoder", "teacher encoder", "y-encoder"],
    tags: ["architecture", "representation", "training"],
    short: "A slow-moving copy of the encoder (weights θ̄, an EMA of θ) that produces the targets; it gets no gradients.",
    definition:
      "Same architecture as the context encoder, but its weights θ̄ trail θ via an exponential moving average and its output passes through a stop-gradient. Because the targets change slowly and can't be pulled toward the predictions, the easy cheat (map everything to one constant vector) stops being a stable solution. Used in BYOL, DINO, I-JEPA and V-JEPA.",
    js: `// After each optimizer step on θ:
thetaBar = thetaBar.map((w, i) => tau * w + (1 - tau) * theta[i]);  // tau ≈ 0.998`,
    related: ["exponential-moving-average", "stop-gradient", "context-encoder", "representation-collapse"],
  },
  {
    id: "exponential-moving-average",
    term: "Exponential Moving Average",
    aliases: ["EMA", "moving average of weights", "EMA weights", "Polyak averaging"],
    tags: ["training"],
    short: "A running average that mostly keeps its old value and mixes in a little of the new one each step.",
    definition:
      "With τ = 0.99 the average moves 1% toward the new value each step, so it smooths noise and lags behind. In JEPA, BYOL and DINO the EMA is of the encoder's weights: θ̄ follows θ slowly to make a stable target network. EMA of weights is also used to get a smoother final model in diffusion and LLM training. The bar over θ̄ means \"averaged version of θ\".",
    formula: "θ̄ ← τ·θ̄ + (1 − τ)·θ",
    where: [
      ["θ̄", "the averaged weights (target encoder)"],
      ["θ", "the current trained weights (context encoder)"],
      ["τ", "decay / momentum, close to 1 (e.g. 0.996–0.9999): how much of the old average to keep"],
    ],
    js: `const ema = (avg, value, tau) => tau * avg + (1 - tau) * value;
let thetaBar = theta.slice();
thetaBar = thetaBar.map((w, i) => ema(w, theta[i], 0.998));`,
    related: ["target-encoder", "momentum", "v-jepa"],
  },
  {
    id: "stop-gradient",
    term: "Stop-Gradient",
    aliases: ["sg", "stopgrad", "stop gradient", "detach"],
    tags: ["training"],
    short: "Use a value in the forward pass but block gradients from flowing back through it, so it's treated as a constant.",
    definition:
      "sg(x) returns x unchanged, but during backpropagation it acts like a constant, so whatever produced x is not updated by this loss. In JEPA the target sg(E_θ̄(y)) is fixed: the loss can only move the prediction toward the target, never the target toward the prediction. Without it, both sides could meet at a trivial constant (representation collapse). PyTorch: tensor.detach(); JAX: jax.lax.stop_gradient.",
    formula: "sg(x) = x,   ∂sg(x)/∂x = 0",
    where: [
      ["sg", "stop-gradient operator"],
      ["x", "any value, e.g. the target encoder's output"],
    ],
    js: `// Forward: identity. Backward: blocks the gradient.
const target = stopGrad(targetEncoder(y));   // torch: .detach()
const loss = l1(predict(x), target);         // only the predictor side learns`,
    related: ["target-encoder", "representation-collapse", "backpropagation", "v-jepa"],
  },
  {
    id: "mask-token",
    term: "Mask Token",
    aliases: ["mask tokens", "learnable mask token", "learnable mask tokens"],
    tags: ["training", "representation"],
    short: "A learned placeholder vector put where content was hidden, telling the model \"predict what goes here\".",
    definition:
      "In BERT it is the [MASK] word. In V-JEPA it is Δ_y: a learnable vector, with the hidden patch's position added, given to the predictor for each dropped patch, so the predictor knows which locations to fill in. \"Learnable\" means its values are parameters updated by gradient descent like any weight, not fixed by hand.",
    js: `const maskToken = randn(dModel);               // a learned parameter
const queries = hiddenPositions.map(p => add(maskToken, posEmbed[p]));`,
    related: ["v-jepa", "masked-language-modeling", "predictor"],
  },
  {
    id: "tubelet",
    term: "Tubelet",
    aliases: ["tubelets", "video patch", "video patches"],
    tags: ["vision"],
    short: "A small 3D block of video (e.g. 16×16 pixels × 2 frames) used as one token by a video transformer.",
    definition:
      "Images are cut into square patches; videos into tubelets, patches that also extend through time. V-JEPA masks large contiguous groups of tubelets across all frames, so the model can't cheat by copying the same spot from a neighboring frame.",
    js: `// video: [T][H][W][C] -> tokens of size 2 frames × 16 × 16 pixels
const tubelet = (t, i, j) => video.slice(t, t + 2).map(f => crop(f, i * 16, j * 16, 16, 16));`,
    related: ["spacetime-patch", "image-patch", "v-jepa", "mask-token"],
  },
  {
    id: "feature-prediction",
    term: "Feature Prediction",
    aliases: ["latent prediction", "representation prediction", "predicting in representation space"],
    tags: ["representation", "training"],
    short: "Training a model to predict the representation of missing data instead of the raw data itself.",
    definition:
      "The alternative is reconstruction: predict every missing pixel (as in masked autoencoders). Pixels contain lots of unpredictable detail, so a reconstruction model spends effort on noise. Predicting features (embeddings) lets the model capture what is predictable, such as objects and motion. The V-JEPA paper's title, \"Revisiting Feature Prediction for Learning Visual Representations from Video\", refers to this choice.",
    related: ["v-jepa", "joint-embedding-predictive-architecture", "latent-space", "self-supervised-learning"],
  },
  {
    id: "l1-loss",
    term: "L1 Loss",
    aliases: ["L1 distance", "absolute error loss", "L1 objective"],
    tags: ["loss"],
    short: "Sum (or mean) of absolute differences between prediction and target; the ‖·‖₁ in a loss.",
    definition:
      "‖a − b‖₁ adds up |aᵢ − bᵢ| over every element. Compared with L2/MSE it punishes big errors less harshly, so it's more robust to outliers. V-JEPA uses L1 between predicted and target representations. Averaged over elements it's called Mean Absolute Error.",
    formula: "‖ŷ − y‖₁ = Σᵢ |ŷᵢ − yᵢ|",
    where: [
      ["ŷ", "prediction vector"],
      ["y", "target vector"],
      ["ŷᵢ, yᵢ", "their i-th elements"],
      ["‖ŷ − y‖₁", "L1 norm of the difference"],
      ["|ŷᵢ − yᵢ|", "absolute value of one element's error (drop the minus sign)"],
    ],
    js: `const l1 = (pred, target) => pred.reduce((s, p, i) => s + Math.abs(p - target[i]), 0);`,
    related: ["l1-norm", "mean-absolute-error", "loss-function", "v-jepa"],
  },
  {
    id: "representation-collapse",
    term: "Representation Collapse",
    aliases: ["collapse", "rep collapse", "dimensional collapse", "trivial solution"],
    tags: ["representation", "training"],
    short: "The encoder maps every input to (nearly) the same vector, making the loss tiny while learning nothing.",
    definition:
      "The shortcut any joint-embedding method has to block. If E(x) outputs the same constant c for every input, the predictor just outputs c and the loss is zero. Contrastive methods prevent it with negatives (push different inputs apart). JEPA/BYOL-style methods use asymmetry instead: a stop-gradient on the target plus a slow EMA target encoder, so the target can't drift to meet the prediction. Dimensional collapse is the partial version, where embeddings use only a few of their dimensions. Check for it by measuring embedding variance across a batch.",
    formula: "E_θ(x) ≈ c  ∀x",
    where: [
      ["E_θ", "the encoder"],
      ["x", "any input"],
      ["c", "one constant vector the encoder outputs no matter what"],
    ],
    js: `// Collapse alarm: per-dimension std of embeddings across a batch ≈ 0
const std = dim => Math.sqrt(variance(batch.map(e => e[dim])));
const collapsed = range(0, d).every(k => std(k) < 1e-4);`,
    related: ["stop-gradient", "target-encoder", "contrastive-learning", "non-contrastive-learning", "mode-collapse"],
  },
];
