import { Tensor } from '../math/tensor';
import { softmax } from '../math/activations';

/**
 * Computes cross-entropy loss between logits and target token IDs.
 *
 * @param logits Tensor of shape [seqLen, vocabSize] - raw (unnormalized) scores
 * @param targets Array of target token IDs, length = seqLen
 * @returns Scalar loss value: -1/N * sum(log(softmax(logits)[i][targets[i]]))
 */
export function crossEntropyLoss(logits: Tensor, targets: number[]): number {
  const seqLen = logits.rows;
  const probs = softmax(logits);

  let totalLoss = 0;
  for (let i = 0; i < seqLen; i++) {
    const targetId = targets[i];
    const p = probs.get(i, targetId);
    // Clamp to avoid log(0)
    const clamped = Math.max(p, 1e-10);
    totalLoss += -Math.log(clamped);
  }

  return totalLoss / seqLen;
}

/**
 * Computes the gradient of cross-entropy loss w.r.t. logits.
 *
 * For each position i and class j:
 *   dLogits[i][j] = softmax(logits)[i][j] - (j === targets[i] ? 1 : 0)
 * Then divide by N (number of positions).
 *
 * @param logits Tensor of shape [seqLen, vocabSize]
 * @param targets Array of target token IDs, length = seqLen
 * @returns Gradient tensor of same shape as logits
 */
export function crossEntropyGradient(logits: Tensor, targets: number[]): Tensor {
  const seqLen = logits.rows;
  const vocabSize = logits.cols;
  const probs = softmax(logits);

  const gradData = new Float32Array(seqLen * vocabSize);

  for (let i = 0; i < seqLen; i++) {
    const rowOffset = i * vocabSize;
    const targetId = targets[i];
    for (let j = 0; j < vocabSize; j++) {
      gradData[rowOffset + j] = probs.data[rowOffset + j] / seqLen;
    }
    // Subtract 1/N for the target class
    gradData[rowOffset + targetId] -= 1.0 / seqLen;
  }

  return new Tensor(seqLen, vocabSize, gradData);
}
