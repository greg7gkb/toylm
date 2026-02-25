import { Tensor } from './tensor';

/**
 * Standard matrix multiplication: C = A * B.
 * A is [m, k], B is [k, n], result is [m, n].
 */
export function matmul(a: Tensor, b: Tensor): Tensor {
  if (a.cols !== b.rows) {
    throw new Error(
      `matmul dimension mismatch: [${a.rows},${a.cols}] x [${b.rows},${b.cols}]`
    );
  }
  const m = a.rows;
  const k = a.cols;
  const n = b.cols;
  const result = new Float32Array(m * n);

  for (let i = 0; i < m; i++) {
    const aRowOffset = i * k;
    const rRowOffset = i * n;
    for (let p = 0; p < k; p++) {
      const aVal = a.data[aRowOffset + p];
      const bRowOffset = p * n;
      for (let j = 0; j < n; j++) {
        result[rRowOffset + j] += aVal * b.data[bRowOffset + j];
      }
    }
  }

  return new Tensor(m, n, result);
}

/**
 * Element-wise addition of two tensors.
 * Supports broadcasting when b has shape [1, cols] and a has shape [rows, cols].
 */
export function add(a: Tensor, b: Tensor): Tensor {
  // Broadcasting: b is [1, cols], a is [rows, cols]
  if (b.rows === 1 && b.cols === a.cols) {
    const result = new Float32Array(a.rows * a.cols);
    for (let r = 0; r < a.rows; r++) {
      const rowOffset = r * a.cols;
      for (let c = 0; c < a.cols; c++) {
        result[rowOffset + c] = a.data[rowOffset + c] + b.data[c];
      }
    }
    return new Tensor(a.rows, a.cols, result);
  }

  // Standard element-wise addition (same shapes)
  if (a.rows !== b.rows || a.cols !== b.cols) {
    throw new Error(
      `add shape mismatch: [${a.rows},${a.cols}] vs [${b.rows},${b.cols}]`
    );
  }

  const size = a.rows * a.cols;
  const result = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    result[i] = a.data[i] + b.data[i];
  }
  return new Tensor(a.rows, a.cols, result);
}

/**
 * Scalar multiplication: returns a new tensor with every element multiplied by s.
 */
export function scale(a: Tensor, s: number): Tensor {
  const size = a.rows * a.cols;
  const result = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    result[i] = a.data[i] * s;
  }
  return new Tensor(a.rows, a.cols, result);
}

/**
 * Transpose: swaps rows and columns.
 * A [m, n] becomes [n, m].
 */
export function transpose(a: Tensor): Tensor {
  const result = new Float32Array(a.cols * a.rows);
  for (let r = 0; r < a.rows; r++) {
    for (let c = 0; c < a.cols; c++) {
      result[c * a.rows + r] = a.data[r * a.cols + c];
    }
  }
  return new Tensor(a.cols, a.rows, result);
}

/**
 * In-place addition for gradient accumulation: a += b.
 * Supports broadcasting when b has shape [1, cols] and a has shape [rows, cols].
 */
export function addInPlace(a: Tensor, b: Tensor): void {
  // Broadcasting: b is [1, cols], a is [rows, cols]
  if (b.rows === 1 && b.cols === a.cols) {
    for (let r = 0; r < a.rows; r++) {
      const rowOffset = r * a.cols;
      for (let c = 0; c < a.cols; c++) {
        a.data[rowOffset + c] += b.data[c];
      }
    }
    return;
  }

  if (a.rows !== b.rows || a.cols !== b.cols) {
    throw new Error(
      `addInPlace shape mismatch: [${a.rows},${a.cols}] vs [${b.rows},${b.cols}]`
    );
  }

  const size = a.rows * a.cols;
  for (let i = 0; i < size; i++) {
    a.data[i] += b.data[i];
  }
}

/**
 * In-place scalar multiplication: a *= s.
 */
export function scaleInPlace(a: Tensor, s: number): void {
  const size = a.rows * a.cols;
  for (let i = 0; i < size; i++) {
    a.data[i] *= s;
  }
}
