import { Tensor } from '../math/tensor';
import { layerNorm } from '../math/activations';
import { PipelineStep, snapshotTensor } from '../types';

/**
 * Layer normalization wrapper with trainable scale (gamma) and shift (beta).
 */
export class LayerNorm {
  readonly gamma: Tensor;
  readonly beta: Tensor;
  private readonly dim: number;

  /**
   * @param dim The normalization dimension (number of features per row)
   */
  constructor(dim: number) {
    this.dim = dim;
    this.gamma = Tensor.ones(1, dim);
    this.beta = Tensor.zeros(1, dim);
  }

  /**
   * Forward pass through layer normalization.
   * @param x Input tensor of shape [seqLen, dim]
   * @param steps Optional array to push LayerNormStep traces into
   * @param layer Optional layer index for trace labeling
   * @param position Optional position label for trace
   * @returns Normalized tensor of shape [seqLen, dim]
   */
  forward(
    x: Tensor,
    steps?: PipelineStep[],
    layer?: number,
    position?: 'pre-attention' | 'pre-ffn'
  ): Tensor {
    const output = layerNorm(x, this.gamma, this.beta);

    // Capture trace if requested
    if (steps !== undefined) {
      steps.push({
        type: 'layernorm',
        layer: layer ?? 0,
        position: position ?? 'pre-attention',
        input: snapshotTensor(x, `layer${layer ?? 0}.ln.${position ?? 'pre-attention'}.input`),
        output: snapshotTensor(output, `layer${layer ?? 0}.ln.${position ?? 'pre-attention'}.output`),
      });
    }

    return output;
  }

  /** Returns trainable parameters with names. */
  getParams(): { name: string; tensor: Tensor }[] {
    return [
      { name: 'gamma', tensor: this.gamma },
      { name: 'beta', tensor: this.beta },
    ];
  }
}
