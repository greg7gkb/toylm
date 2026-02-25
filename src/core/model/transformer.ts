import { Tensor } from '../math/tensor';
import { matmul, add } from '../math/ops';
import { PipelineStep, snapshotTensor } from '../types';
import { ModelConfig } from './config';
import { TokenEmbedding, PositionalEncoding } from './embedding';
import { MultiHeadAttention } from './attention';
import { FeedForward } from './feedforward';
import { LayerNorm } from './layernorm';

/**
 * A single transformer block using pre-LN (pre-normalization) architecture.
 *
 * x = x + attention(ln1(x))
 * x = x + ffn(ln2(x))
 */
export class TransformerBlock {
  readonly ln1: LayerNorm;
  readonly attention: MultiHeadAttention;
  readonly ln2: LayerNorm;
  readonly ffn: FeedForward;

  constructor(embeddingDim: number, numHeads: number, ffnHiddenDim: number) {
    this.ln1 = new LayerNorm(embeddingDim);
    this.attention = new MultiHeadAttention(embeddingDim, numHeads);
    this.ln2 = new LayerNorm(embeddingDim);
    this.ffn = new FeedForward(embeddingDim, ffnHiddenDim);
  }

  /**
   * Forward pass through the transformer block.
   * @param x Input tensor of shape [seqLen, embeddingDim]
   * @param steps Optional array to push pipeline step traces into
   * @param layer Optional layer index for trace labeling
   * @returns Output tensor of shape [seqLen, embeddingDim]
   */
  forward(x: Tensor, steps?: PipelineStep[], layer?: number): Tensor {
    // Pre-LN: normalize first, then apply sub-layer, then residual add
    // x = x + attention(ln1(x))
    const normed1 = this.ln1.forward(x, steps, layer, 'pre-attention');
    const attnOut = this.attention.forward(normed1, steps, layer);
    x = add(x, attnOut);

    // x = x + ffn(ln2(x))
    const normed2 = this.ln2.forward(x, steps, layer, 'pre-ffn');
    const ffnOut = this.ffn.forward(normed2, steps, layer);
    x = add(x, ffnOut);

    return x;
  }

  /** Collects all trainable parameters from sub-layers. */
  getParams(): { name: string; tensor: Tensor }[] {
    const params: { name: string; tensor: Tensor }[] = [];

    for (const p of this.ln1.getParams()) {
      params.push({ name: `ln1.${p.name}`, tensor: p.tensor });
    }
    for (const p of this.attention.getParams()) {
      params.push({ name: `attention.${p.name}`, tensor: p.tensor });
    }
    for (const p of this.ln2.getParams()) {
      params.push({ name: `ln2.${p.name}`, tensor: p.tensor });
    }
    for (const p of this.ffn.getParams()) {
      params.push({ name: `ffn.${p.name}`, tensor: p.tensor });
    }

    return params;
  }
}

/**
 * Complete transformer language model.
 *
 * Architecture:
 * 1. Token embedding + positional encoding
 * 2. N transformer blocks (pre-LN)
 * 3. Final layer normalization
 * 4. Output projection to vocabulary logits
 */
export class TransformerModel {
  readonly tokenEmbedding: TokenEmbedding;
  readonly positionalEncoding: PositionalEncoding;
  readonly layers: TransformerBlock[];
  readonly finalNorm: LayerNorm;
  readonly outputProjection: Tensor;
  private readonly config: ModelConfig;

  constructor(config: ModelConfig) {
    this.config = config;

    this.tokenEmbedding = new TokenEmbedding(config.vocabSize, config.embeddingDim);
    this.positionalEncoding = new PositionalEncoding(config.seqLength, config.embeddingDim);

    this.layers = [];
    for (let i = 0; i < config.numLayers; i++) {
      this.layers.push(
        new TransformerBlock(config.embeddingDim, config.numHeads, config.ffnHiddenDim)
      );
    }

    this.finalNorm = new LayerNorm(config.embeddingDim);
    this.outputProjection = Tensor.randn(config.embeddingDim, config.vocabSize, 0.02);
  }

  /**
   * Forward pass through the full transformer model.
   * @param tokenIds Array of integer token IDs
   * @param trace If true, collect pipeline steps for visualization
   * @returns Object with logits tensor [seqLen, vocabSize] and optional steps array
   */
  forward(
    tokenIds: number[],
    trace: boolean = false
  ): { logits: Tensor; steps?: PipelineStep[] } {
    const steps: PipelineStep[] | undefined = trace ? [] : undefined;

    // 1. Token embedding
    const tokenEmb = this.tokenEmbedding.forward(tokenIds);

    // 2. Positional encoding
    const posEnc = this.positionalEncoding.forward(tokenIds.length);

    // 3. Combine embeddings
    let x = add(tokenEmb, posEnc);

    // Capture embedding step if tracing
    if (steps !== undefined) {
      steps.push({
        type: 'embedding',
        tokenEmbeddings: snapshotTensor(tokenEmb, 'tokenEmbeddings'),
        positionalEncoding: snapshotTensor(posEnc, 'positionalEncoding'),
        combined: snapshotTensor(x, 'combined'),
      });
    }

    // 4. Pass through each transformer block
    for (let i = 0; i < this.layers.length; i++) {
      x = this.layers[i].forward(x, steps, i);
    }

    // 5. Final layer normalization
    x = this.finalNorm.forward(x, steps, this.layers.length, 'pre-attention');

    // 6. Project to vocabulary logits: [seqLen, vocabSize]
    const logits = matmul(x, this.outputProjection);

    // Capture logits step if tracing
    if (steps !== undefined) {
      steps.push({
        type: 'logits',
        logits: snapshotTensor(logits, 'logits'),
        topTokens: [], // populated downstream by sampling logic
      });
    }

    return { logits, steps };
  }

  /**
   * Returns a flattened list of all trainable parameters with hierarchical names.
   * Example names: "embedding.weights", "layer0.attention.Wq", "layer0.ffn.W1"
   */
  getParams(): { name: string; tensor: Tensor }[] {
    const params: { name: string; tensor: Tensor }[] = [];

    // Token embedding params
    for (const p of this.tokenEmbedding.getParams()) {
      params.push({ name: `embedding.${p.name}`, tensor: p.tensor });
    }

    // Positional encoding params (empty, but included for completeness)
    for (const p of this.positionalEncoding.getParams()) {
      params.push({ name: `positional.${p.name}`, tensor: p.tensor });
    }

    // Transformer block params
    for (let i = 0; i < this.layers.length; i++) {
      for (const p of this.layers[i].getParams()) {
        params.push({ name: `layer${i}.${p.name}`, tensor: p.tensor });
      }
    }

    // Final layer norm params
    for (const p of this.finalNorm.getParams()) {
      params.push({ name: `finalNorm.${p.name}`, tensor: p.tensor });
    }

    // Output projection
    params.push({ name: 'outputProjection', tensor: this.outputProjection });

    return params;
  }

  /** Returns the model configuration. */
  getConfig(): ModelConfig {
    return this.config;
  }
}
