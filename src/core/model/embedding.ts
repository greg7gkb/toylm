import { Tensor } from '../math/tensor';

/**
 * Token embedding layer: maps integer token IDs to dense vectors.
 */
export class TokenEmbedding {
  readonly weights: Tensor;

  /**
   * @param vocabSize Number of tokens in the vocabulary
   * @param embeddingDim Dimensionality of each embedding vector
   */
  constructor(vocabSize: number, embeddingDim: number) {
    // Initialize with small Gaussian noise (std=0.02)
    this.weights = Tensor.randn(vocabSize, embeddingDim, 0.02);
  }

  /**
   * Looks up embeddings for the given token IDs.
   * @param tokenIds Array of integer token IDs
   * @returns Tensor of shape [seqLen, embeddingDim]
   */
  forward(tokenIds: number[]): Tensor {
    const seqLen = tokenIds.length;
    const embeddingDim = this.weights.cols;
    const result = new Float32Array(seqLen * embeddingDim);

    for (let i = 0; i < seqLen; i++) {
      const tokenId = tokenIds[i];
      const srcOffset = tokenId * embeddingDim;
      const dstOffset = i * embeddingDim;
      for (let j = 0; j < embeddingDim; j++) {
        result[dstOffset + j] = this.weights.data[srcOffset + j];
      }
    }

    return new Tensor(seqLen, embeddingDim, result);
  }

  /** Returns trainable parameters with names. */
  getParams(): { name: string; tensor: Tensor }[] {
    return [{ name: 'weights', tensor: this.weights }];
  }
}

/**
 * Sinusoidal positional encoding (not trainable).
 * PE(pos, 2i)   = sin(pos / 10000^(2i/d))
 * PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
 */
export class PositionalEncoding {
  readonly encoding: Tensor;

  /**
   * Precomputes the full positional encoding matrix.
   * @param maxSeqLen Maximum sequence length
   * @param embeddingDim Dimensionality of the encoding
   */
  constructor(maxSeqLen: number, embeddingDim: number) {
    const data = new Float32Array(maxSeqLen * embeddingDim);

    for (let pos = 0; pos < maxSeqLen; pos++) {
      for (let i = 0; i < embeddingDim; i++) {
        const dimIndex = Math.floor(i / 2);
        const angle = pos / Math.pow(10000, (2 * dimIndex) / embeddingDim);
        if (i % 2 === 0) {
          data[pos * embeddingDim + i] = Math.sin(angle);
        } else {
          data[pos * embeddingDim + i] = Math.cos(angle);
        }
      }
    }

    this.encoding = new Tensor(maxSeqLen, embeddingDim, data);
  }

  /**
   * Returns positional encoding for the first seqLen positions.
   * @param seqLen Number of positions to return
   * @returns Tensor of shape [seqLen, embeddingDim]
   */
  forward(seqLen: number): Tensor {
    return this.encoding.slice(0, seqLen);
  }

  /** Positional encoding has no trainable parameters. */
  getParams(): { name: string; tensor: Tensor }[] {
    return [];
  }
}
