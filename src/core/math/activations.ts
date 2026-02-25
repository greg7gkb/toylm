import { Tensor } from './tensor';

/**
 * Row-wise softmax: each row is independently softmaxed.
 * Uses the max-subtraction trick for numerical stability.
 */
export function softmax(t: Tensor): Tensor {
  const result = new Float32Array(t.rows * t.cols);

  for (let r = 0; r < t.rows; r++) {
    const rowOffset = r * t.cols;

    // Find row max for numerical stability
    let max = -Infinity;
    for (let c = 0; c < t.cols; c++) {
      const val = t.data[rowOffset + c];
      if (val > max) max = val;
    }

    // Compute exp(x - max) and sum
    let sum = 0;
    for (let c = 0; c < t.cols; c++) {
      const expVal = Math.exp(t.data[rowOffset + c] - max);
      result[rowOffset + c] = expVal;
      sum += expVal;
    }

    // Normalize
    for (let c = 0; c < t.cols; c++) {
      result[rowOffset + c] /= sum;
    }
  }

  return new Tensor(t.rows, t.cols, result);
}

/**
 * GELU activation (Gaussian Error Linear Unit) approximation.
 * gelu(x) = x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 */
export function gelu(t: Tensor): Tensor {
  const SQRT_2_OVER_PI = Math.sqrt(2.0 / Math.PI); // ~0.7978845608

  const result = new Float32Array(t.rows * t.cols);
  const size = t.rows * t.cols;

  for (let i = 0; i < size; i++) {
    const x = t.data[i];
    const inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    result[i] = 0.5 * x * (1.0 + Math.tanh(inner));
  }

  return new Tensor(t.rows, t.cols, result);
}

/**
 * Row-wise layer normalization.
 * For each row, normalizes to zero mean and unit variance, then applies
 * affine transform with gamma (scale) and beta (shift).
 *
 * @param t Input tensor of shape [rows, cols]
 * @param gamma Scale parameter of shape [1, cols]
 * @param beta Shift parameter of shape [1, cols]
 * @param eps Small constant for numerical stability (default 1e-5)
 */
export function layerNorm(
  t: Tensor,
  gamma: Tensor,
  beta: Tensor,
  eps: number = 1e-5
): Tensor {
  if (gamma.rows !== 1 || gamma.cols !== t.cols) {
    throw new Error(
      `layerNorm gamma shape mismatch: expected [1,${t.cols}], got [${gamma.rows},${gamma.cols}]`
    );
  }
  if (beta.rows !== 1 || beta.cols !== t.cols) {
    throw new Error(
      `layerNorm beta shape mismatch: expected [1,${t.cols}], got [${beta.rows},${beta.cols}]`
    );
  }

  const result = new Float32Array(t.rows * t.cols);

  for (let r = 0; r < t.rows; r++) {
    const rowOffset = r * t.cols;

    // Compute mean of row
    let mean = 0;
    for (let c = 0; c < t.cols; c++) {
      mean += t.data[rowOffset + c];
    }
    mean /= t.cols;

    // Compute variance of row
    let variance = 0;
    for (let c = 0; c < t.cols; c++) {
      const diff = t.data[rowOffset + c] - mean;
      variance += diff * diff;
    }
    variance /= t.cols;

    // Normalize and apply affine transform
    const invStd = 1.0 / Math.sqrt(variance + eps);
    for (let c = 0; c < t.cols; c++) {
      const normalized = (t.data[rowOffset + c] - mean) * invStd;
      result[rowOffset + c] = normalized * gamma.data[c] + beta.data[c];
    }
  }

  return new Tensor(t.rows, t.cols, result);
}
