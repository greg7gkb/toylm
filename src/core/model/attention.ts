import { Tensor } from '../math/tensor';
import { matmul, add, scale, transpose } from '../math/ops';
import { softmax } from '../math/activations';
import { PipelineStep, snapshotTensor } from '../types';

/**
 * Multi-head self-attention with causal masking.
 *
 * Uses full weight matrices [embeddingDim, embeddingDim] and splits the
 * projected results into per-head chunks along the last dimension.
 */
export class MultiHeadAttention {
  readonly Wq: Tensor;
  readonly Wk: Tensor;
  readonly Wv: Tensor;
  readonly Wo: Tensor;
  readonly numHeads: number;
  readonly headDim: number;
  readonly embeddingDim: number;

  constructor(embeddingDim: number, numHeads: number) {
    if (embeddingDim % numHeads !== 0) {
      throw new Error(
        `embeddingDim (${embeddingDim}) must be divisible by numHeads (${numHeads})`
      );
    }

    this.embeddingDim = embeddingDim;
    this.numHeads = numHeads;
    this.headDim = embeddingDim / numHeads;

    // Weight matrices [embeddingDim, embeddingDim]
    this.Wq = Tensor.randn(embeddingDim, embeddingDim, 0.02);
    this.Wk = Tensor.randn(embeddingDim, embeddingDim, 0.02);
    this.Wv = Tensor.randn(embeddingDim, embeddingDim, 0.02);
    this.Wo = Tensor.randn(embeddingDim, embeddingDim, 0.02);
  }

  /**
   * Forward pass through multi-head self-attention.
   * @param x Input tensor of shape [seqLen, embeddingDim]
   * @param steps Optional array to push AttentionStep traces into
   * @param layer Optional layer index for trace labeling
   * @returns Output tensor of shape [seqLen, embeddingDim]
   */
  forward(x: Tensor, steps?: PipelineStep[], layer?: number): Tensor {
    const seqLen = x.rows;
    const { numHeads, headDim, embeddingDim } = this;

    // Project through full weight matrices: [seqLen, embeddingDim]
    const fullQ = matmul(x, this.Wq);
    const fullK = matmul(x, this.Wk);
    const fullV = matmul(x, this.Wv);

    // Collect per-head outputs: each is [seqLen, headDim]
    const headOutputs: Tensor[] = [];

    for (let h = 0; h < numHeads; h++) {
      // Extract the h-th head slice from the full projections
      const Q = this.extractHead(fullQ, h);
      const K = this.extractHead(fullK, h);
      const V = this.extractHead(fullV, h);

      // Attention scores: Q @ K^T / sqrt(headDim)  -> [seqLen, seqLen]
      const Kt = transpose(K);
      const rawScores = matmul(Q, Kt);
      const scores = scale(rawScores, 1.0 / Math.sqrt(headDim));

      // Apply causal mask: set future positions to -1e9
      const maskedScores = scores.map((val, row, col) =>
        col > row ? -1e9 : val
      );

      // Softmax over the key dimension (row-wise)
      const weights = softmax(maskedScores);

      // Weighted sum of values: [seqLen, headDim]
      const headOut = matmul(weights, V);

      headOutputs.push(headOut);

      // Capture trace if requested
      if (steps !== undefined) {
        steps.push({
          type: 'attention',
          layer: layer ?? 0,
          head: h,
          Q: snapshotTensor(Q, `layer${layer ?? 0}.head${h}.Q`),
          K: snapshotTensor(K, `layer${layer ?? 0}.head${h}.K`),
          V: snapshotTensor(V, `layer${layer ?? 0}.head${h}.V`),
          scores: snapshotTensor(maskedScores, `layer${layer ?? 0}.head${h}.scores`),
          weights: snapshotTensor(weights, `layer${layer ?? 0}.head${h}.weights`),
          output: snapshotTensor(headOut, `layer${layer ?? 0}.head${h}.output`),
        });
      }
    }

    // Concatenate heads along last dimension -> [seqLen, embeddingDim]
    const concatenated = this.concatHeads(headOutputs);

    // Output projection: [seqLen, embeddingDim]
    const output = matmul(concatenated, this.Wo);
    return output;
  }

  /**
   * Extracts the h-th head from a full projection tensor.
   * @param full Tensor of shape [seqLen, embeddingDim]
   * @param h Head index
   * @returns Tensor of shape [seqLen, headDim]
   */
  private extractHead(full: Tensor, h: number): Tensor {
    const seqLen = full.rows;
    const { headDim } = this;
    const colStart = h * headDim;
    const data = new Float32Array(seqLen * headDim);

    for (let r = 0; r < seqLen; r++) {
      const srcOffset = r * full.cols + colStart;
      const dstOffset = r * headDim;
      for (let c = 0; c < headDim; c++) {
        data[dstOffset + c] = full.data[srcOffset + c];
      }
    }

    return new Tensor(seqLen, headDim, data);
  }

  /**
   * Concatenates per-head outputs along the last dimension.
   * @param heads Array of tensors, each [seqLen, headDim]
   * @returns Tensor of shape [seqLen, embeddingDim]
   */
  private concatHeads(heads: Tensor[]): Tensor {
    const seqLen = heads[0].rows;
    const { headDim, embeddingDim } = this;
    const data = new Float32Array(seqLen * embeddingDim);

    for (let h = 0; h < heads.length; h++) {
      const head = heads[h];
      const colStart = h * headDim;
      for (let r = 0; r < seqLen; r++) {
        const srcOffset = r * headDim;
        const dstOffset = r * embeddingDim + colStart;
        for (let c = 0; c < headDim; c++) {
          data[dstOffset + c] = head.data[srcOffset + c];
        }
      }
    }

    return new Tensor(seqLen, embeddingDim, data);
  }

  /** Returns trainable parameters with names. */
  getParams(): { name: string; tensor: Tensor }[] {
    return [
      { name: 'Wq', tensor: this.Wq },
      { name: 'Wk', tensor: this.Wk },
      { name: 'Wv', tensor: this.Wv },
      { name: 'Wo', tensor: this.Wo },
    ];
  }
}
