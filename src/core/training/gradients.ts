import { Tensor } from '../math/tensor';
import { matmul, transpose, scale } from '../math/ops';
import { softmax } from '../math/activations';

/**
 * Backward pass through a linear layer: Y = X @ W + b
 *
 * @param dOut Upstream gradient of shape [seqLen, outDim]
 * @param X    Input that was used in forward pass, shape [seqLen, inDim]
 * @param W    Weight matrix, shape [inDim, outDim]
 * @returns Gradients w.r.t. X, W, and b
 */
export function linearBackward(
  dOut: Tensor,
  X: Tensor,
  W: Tensor
): { dX: Tensor; dW: Tensor; dB: Tensor } {
  // dW = X^T @ dOut   [inDim, outDim]
  const Xt = transpose(X);
  const dW = matmul(Xt, dOut);

  // dX = dOut @ W^T   [seqLen, inDim]
  const Wt = transpose(W);
  const dX = matmul(dOut, Wt);

  // dB = sum(dOut, axis=0) -> [1, outDim]
  const outDim = dOut.cols;
  const dBData = new Float32Array(outDim);
  for (let r = 0; r < dOut.rows; r++) {
    const rowOffset = r * outDim;
    for (let c = 0; c < outDim; c++) {
      dBData[c] += dOut.data[rowOffset + c];
    }
  }
  const dB = new Tensor(1, outDim, dBData);

  return { dX, dW, dB };
}

/**
 * Backward pass through the GELU activation (approximation).
 *
 * GELU(x) = x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 *
 * The derivative is computed analytically using the chain rule.
 *
 * @param dOut Upstream gradient, same shape as x
 * @param x    Input that was used in the forward pass
 * @returns Gradient w.r.t. x
 */
export function geluBackward(dOut: Tensor, x: Tensor): Tensor {
  const SQRT_2_OVER_PI = Math.sqrt(2.0 / Math.PI);
  const size = x.rows * x.cols;
  const result = new Float32Array(size);

  for (let i = 0; i < size; i++) {
    const xv = x.data[i];
    const x3 = xv * xv * xv;
    const inner = SQRT_2_OVER_PI * (xv + 0.044715 * x3);
    const tanhInner = Math.tanh(inner);

    // d(tanh(u))/dx = (1 - tanh^2(u)) * du/dx
    // du/dx = SQRT_2_OVER_PI * (1 + 3 * 0.044715 * x^2)
    const sech2 = 1.0 - tanhInner * tanhInner;
    const dInner = SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * xv * xv);

    // GELU = 0.5 * x * (1 + tanh(inner))
    // dGELU/dx = 0.5 * (1 + tanh(inner)) + 0.5 * x * sech^2(inner) * dInner
    const dGelu = 0.5 * (1.0 + tanhInner) + 0.5 * xv * sech2 * dInner;

    result[i] = dOut.data[i] * dGelu;
  }

  return new Tensor(x.rows, x.cols, result);
}

/**
 * Backward pass through layer normalization.
 *
 * LayerNorm: y = gamma * (x - mean) / sqrt(var + eps) + beta
 *
 * @param dOut   Upstream gradient of shape [seqLen, dim]
 * @param x      Pre-normalization input of shape [seqLen, dim]
 * @param gamma  Scale parameter of shape [1, dim]
 * @param eps    Small constant for numerical stability
 * @returns Gradients w.r.t. x, gamma, and beta
 */
export function layerNormBackward(
  dOut: Tensor,
  x: Tensor,
  gamma: Tensor,
  eps: number = 1e-5
): { dX: Tensor; dGamma: Tensor; dBeta: Tensor } {
  const seqLen = x.rows;
  const dim = x.cols;

  const dXData = new Float32Array(seqLen * dim);
  const dGammaData = new Float32Array(dim);
  const dBetaData = new Float32Array(dim);

  for (let r = 0; r < seqLen; r++) {
    const rowOffset = r * dim;

    // Recompute forward intermediates for this row
    let mean = 0;
    for (let c = 0; c < dim; c++) {
      mean += x.data[rowOffset + c];
    }
    mean /= dim;

    let variance = 0;
    for (let c = 0; c < dim; c++) {
      const diff = x.data[rowOffset + c] - mean;
      variance += diff * diff;
    }
    variance /= dim;

    const invStd = 1.0 / Math.sqrt(variance + eps);

    // Compute normalized values (x_hat) for this row
    const xHat = new Float32Array(dim);
    for (let c = 0; c < dim; c++) {
      xHat[c] = (x.data[rowOffset + c] - mean) * invStd;
    }

    // dBeta += dOut[r] (sum over rows)
    // dGamma += dOut[r] * xHat[r] (sum over rows)
    for (let c = 0; c < dim; c++) {
      dBetaData[c] += dOut.data[rowOffset + c];
      dGammaData[c] += dOut.data[rowOffset + c] * xHat[c];
    }

    // dX for this row:
    // dy_dx for layer norm is:
    // dxhat = dOut * gamma
    // dvar = sum(dxhat * (x - mean) * -0.5 * (var + eps)^(-3/2)) / dim ... but simpler form:
    //
    // Using the standard formula:
    // dX[i] = (1/N) * invStd * (N * dxhat[i] - sum(dxhat) - xhat[i] * sum(dxhat * xhat))
    // where dxhat = dOut * gamma

    const dxhat = new Float32Array(dim);
    let sumDxhat = 0;
    let sumDxhatXhat = 0;

    for (let c = 0; c < dim; c++) {
      dxhat[c] = dOut.data[rowOffset + c] * gamma.data[c];
      sumDxhat += dxhat[c];
      sumDxhatXhat += dxhat[c] * xHat[c];
    }

    for (let c = 0; c < dim; c++) {
      dXData[rowOffset + c] =
        invStd * (dxhat[c] - sumDxhat / dim - xHat[c] * sumDxhatXhat / dim);
    }
  }

  const dX = new Tensor(seqLen, dim, dXData);
  const dGamma = new Tensor(1, dim, dGammaData);
  const dBeta = new Tensor(1, dim, dBetaData);

  return { dX, dGamma, dBeta };
}

/**
 * Backward pass through multi-head self-attention.
 *
 * The forward computation is:
 *   fullQ = x @ Wq, fullK = x @ Wk, fullV = x @ Wv
 *   For each head h:
 *     Q_h, K_h, V_h = extractHead(fullQ/K/V, h)
 *     scores_h = Q_h @ K_h^T / sqrt(headDim), with causal mask
 *     weights_h = softmax(scores_h)
 *     headOut_h = weights_h @ V_h
 *   concat = concat all headOuts
 *   output = concat @ Wo
 *
 * @param dOut        Upstream gradient of shape [seqLen, embeddingDim]
 * @param x           Input to attention of shape [seqLen, embeddingDim]
 * @param Wq, Wk, Wv, Wo  Weight matrices, each [embeddingDim, embeddingDim]
 * @param numHeads    Number of attention heads
 * @returns Gradients w.r.t. x, Wq, Wk, Wv, Wo
 */
export function attentionBackward(
  dOut: Tensor,
  x: Tensor,
  Wq: Tensor,
  Wk: Tensor,
  Wv: Tensor,
  Wo: Tensor,
  numHeads: number
): { dX: Tensor; dWq: Tensor; dWk: Tensor; dWv: Tensor; dWo: Tensor } {
  const seqLen = x.rows;
  const embeddingDim = x.cols;
  const headDim = embeddingDim / numHeads;
  const scaleFactor = 1.0 / Math.sqrt(headDim);

  // ---- Redo forward pass to get intermediates ----
  const fullQ = matmul(x, Wq);
  const fullK = matmul(x, Wk);
  const fullV = matmul(x, Wv);

  // Per-head intermediates
  const headQ: Tensor[] = [];
  const headK: Tensor[] = [];
  const headV: Tensor[] = [];
  const headWeights: Tensor[] = [];
  const headOutputs: Tensor[] = [];

  for (let h = 0; h < numHeads; h++) {
    const Q = extractHead(fullQ, h, headDim);
    const K = extractHead(fullK, h, headDim);
    const V = extractHead(fullV, h, headDim);

    const Kt = transpose(K);
    const rawScores = matmul(Q, Kt);
    const scores = scale(rawScores, scaleFactor);

    // Apply causal mask
    const maskedScores = scores.map((val, row, col) =>
      col > row ? -1e9 : val
    );

    const weights = softmax(maskedScores);
    const headOut = matmul(weights, V);

    headQ.push(Q);
    headK.push(K);
    headV.push(V);
    headWeights.push(weights);
    headOutputs.push(headOut);
  }

  // Concatenate head outputs
  const concatenated = concatHeads(headOutputs, embeddingDim, headDim);

  // ---- Backward pass ----

  // 1. Backward through output projection: output = concat @ Wo
  //    dConcat = dOut @ Wo^T
  //    dWo = concat^T @ dOut
  const WoT = transpose(Wo);
  const dConcat = matmul(dOut, WoT);
  const concatT = transpose(concatenated);
  const dWo = matmul(concatT, dOut);

  // 2. Split dConcat into per-head gradients
  const dFullQ = Tensor.zeros(seqLen, embeddingDim);
  const dFullK = Tensor.zeros(seqLen, embeddingDim);
  const dFullV = Tensor.zeros(seqLen, embeddingDim);

  for (let h = 0; h < numHeads; h++) {
    const dHeadOut = extractHead(dConcat, h, headDim);

    const Q = headQ[h];
    const K = headK[h];
    const V = headV[h];
    const W = headWeights[h];

    // Backward through headOut = weights @ V
    // dWeights = dHeadOut @ V^T
    // dV = weights^T @ dHeadOut
    const Vt = transpose(V);
    const dWeights = matmul(dHeadOut, Vt);
    const Wt = transpose(W);
    const dV = matmul(Wt, dHeadOut);

    // Backward through softmax
    // dScores[i][j] = weights[i][j] * (dWeights[i][j] - sum_k(dWeights[i][k] * weights[i][k]))
    const dScores = softmaxBackward(dWeights, W);

    // Apply causal mask gradient (masked positions had -1e9, their gradient is 0)
    const dMaskedScores = dScores.map((val, row, col) =>
      col > row ? 0 : val
    );

    // Backward through scaling
    const dRawScores = scale(dMaskedScores, scaleFactor);

    // Backward through rawScores = Q @ K^T
    // dQ = dRawScores @ K
    // dK = dRawScores^T @ Q
    const dQ = matmul(dRawScores, K);
    const dRawScoresT = transpose(dRawScores);
    const dK = matmul(dRawScoresT, Q);

    // Scatter per-head gradients back to full gradients
    scatterHead(dFullQ, dQ, h, headDim);
    scatterHead(dFullK, dK, h, headDim);
    scatterHead(dFullV, dV, h, headDim);
  }

  // 3. Backward through Q,K,V projections: fullQ = x @ Wq, etc.
  const xT = transpose(x);

  const dWq = matmul(xT, dFullQ);
  const dWk = matmul(xT, dFullK);
  const dWv = matmul(xT, dFullV);

  const WqT = transpose(Wq);
  const WkT = transpose(Wk);
  const WvT = transpose(Wv);

  // dX = dFullQ @ Wq^T + dFullK @ Wk^T + dFullV @ Wv^T
  const dX1 = matmul(dFullQ, WqT);
  const dX2 = matmul(dFullK, WkT);
  const dX3 = matmul(dFullV, WvT);

  const dXData = new Float32Array(seqLen * embeddingDim);
  for (let i = 0; i < dXData.length; i++) {
    dXData[i] = dX1.data[i] + dX2.data[i] + dX3.data[i];
  }
  const dX = new Tensor(seqLen, embeddingDim, dXData);

  return { dX, dWq, dWk, dWv, dWo };
}

/**
 * Backward pass through the embedding lookup.
 *
 * The forward pass selects rows from the embedding matrix; the backward
 * pass scatter-adds the upstream gradient back to the corresponding rows.
 *
 * @param dOut      Upstream gradient of shape [seqLen, embeddingDim]
 * @param tokenIds  The token IDs used in the forward lookup
 * @param vocabSize Total vocabulary size
 * @returns Gradient for embedding weights of shape [vocabSize, embeddingDim]
 */
export function embeddingBackward(
  dOut: Tensor,
  tokenIds: number[],
  vocabSize: number
): Tensor {
  const embeddingDim = dOut.cols;
  const gradData = new Float32Array(vocabSize * embeddingDim);

  for (let i = 0; i < tokenIds.length; i++) {
    const tokenId = tokenIds[i];
    const srcOffset = i * embeddingDim;
    const dstOffset = tokenId * embeddingDim;
    for (let j = 0; j < embeddingDim; j++) {
      gradData[dstOffset + j] += dOut.data[srcOffset + j];
    }
  }

  return new Tensor(vocabSize, embeddingDim, gradData);
}

// ---- Helper functions ----

/** Extract the h-th head from a full projection tensor [seqLen, embeddingDim]. */
function extractHead(full: Tensor, h: number, headDim: number): Tensor {
  const seqLen = full.rows;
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

/** Concatenate per-head outputs [seqLen, headDim] into [seqLen, embeddingDim]. */
function concatHeads(
  heads: Tensor[],
  embeddingDim: number,
  headDim: number
): Tensor {
  const seqLen = heads[0].rows;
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

/** Scatter a per-head gradient [seqLen, headDim] into a full gradient [seqLen, embeddingDim]. */
function scatterHead(
  full: Tensor,
  head: Tensor,
  h: number,
  headDim: number
): void {
  const seqLen = head.rows;
  const colStart = h * headDim;

  for (let r = 0; r < seqLen; r++) {
    const srcOffset = r * headDim;
    const dstOffset = r * full.cols + colStart;
    for (let c = 0; c < headDim; c++) {
      full.data[dstOffset + c] += head.data[srcOffset + c];
    }
  }
}

/**
 * Backward pass through row-wise softmax.
 *
 * Given dOut (upstream gradient of softmax output) and S (softmax output):
 * dInput[i][j] = S[i][j] * (dOut[i][j] - sum_k(dOut[i][k] * S[i][k]))
 */
function softmaxBackward(dOut: Tensor, S: Tensor): Tensor {
  const rows = S.rows;
  const cols = S.cols;
  const result = new Float32Array(rows * cols);

  for (let r = 0; r < rows; r++) {
    const rowOffset = r * cols;

    // Compute dot product of dOut[r] and S[r]
    let dot = 0;
    for (let c = 0; c < cols; c++) {
      dot += dOut.data[rowOffset + c] * S.data[rowOffset + c];
    }

    // dInput[r][c] = S[r][c] * (dOut[r][c] - dot)
    for (let c = 0; c < cols; c++) {
      result[rowOffset + c] =
        S.data[rowOffset + c] * (dOut.data[rowOffset + c] - dot);
    }
  }

  return new Tensor(rows, cols, result);
}
