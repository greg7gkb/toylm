import { Tensor } from '../math/tensor';
import { matmul, add } from '../math/ops';
import { gelu } from '../math/activations';
import { PipelineStep, snapshotTensor } from '../types';

/**
 * Two-layer feed-forward network (MLP) with GELU activation.
 *
 * hidden = gelu(x @ W1 + b1)
 * output = hidden @ W2 + b2
 */
export class FeedForward {
  readonly W1: Tensor;
  readonly b1: Tensor;
  readonly W2: Tensor;
  readonly b2: Tensor;

  /**
   * @param embeddingDim Input and output dimensionality
   * @param ffnHiddenDim Hidden layer dimensionality
   */
  constructor(embeddingDim: number, ffnHiddenDim: number) {
    this.W1 = Tensor.randn(embeddingDim, ffnHiddenDim, 0.02);
    this.b1 = Tensor.zeros(1, ffnHiddenDim);
    this.W2 = Tensor.randn(ffnHiddenDim, embeddingDim, 0.02);
    this.b2 = Tensor.zeros(1, embeddingDim);
  }

  /**
   * Forward pass through the feed-forward network.
   * @param x Input tensor of shape [seqLen, embeddingDim]
   * @param steps Optional array to push FeedForwardStep traces into
   * @param layer Optional layer index for trace labeling
   * @returns Output tensor of shape [seqLen, embeddingDim]
   */
  forward(x: Tensor, steps?: PipelineStep[], layer?: number): Tensor {
    // hidden = gelu(x @ W1 + b1)
    const linear1 = add(matmul(x, this.W1), this.b1);
    const hidden = gelu(linear1);

    // output = hidden @ W2 + b2
    const output = add(matmul(hidden, this.W2), this.b2);

    // Capture trace if requested
    if (steps !== undefined) {
      steps.push({
        type: 'feedforward',
        layer: layer ?? 0,
        input: snapshotTensor(x, `layer${layer ?? 0}.ffn.input`),
        hidden: snapshotTensor(hidden, `layer${layer ?? 0}.ffn.hidden`),
        output: snapshotTensor(output, `layer${layer ?? 0}.ffn.output`),
      });
    }

    return output;
  }

  /** Returns trainable parameters with names. */
  getParams(): { name: string; tensor: Tensor }[] {
    return [
      { name: 'W1', tensor: this.W1 },
      { name: 'b1', tensor: this.b1 },
      { name: 'W2', tensor: this.W2 },
      { name: 'b2', tensor: this.b2 },
    ];
  }
}
