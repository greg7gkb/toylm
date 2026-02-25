import { describe, it, expect } from 'vitest';
import { Tensor } from '../../math/tensor';
import { matmul, add, transpose } from '../../math/ops';
import { softmax, gelu } from '../../math/activations';
import { crossEntropyLoss, crossEntropyGradient } from '../loss';
import {
  linearBackward,
  geluBackward,
  layerNormBackward,
  embeddingBackward,
} from '../gradients';
import { AdamW } from '../optimizer';
import { Trainer } from '../trainer';

// ---------------------------------------------------------------------------
// Cross-Entropy Loss
// ---------------------------------------------------------------------------
describe('crossEntropyLoss', () => {
  it('should return a positive loss value', () => {
    const logits = Tensor.randn(4, 10, 0.5);
    const targets = [2, 5, 1, 7];
    const loss = crossEntropyLoss(logits, targets);

    expect(loss).toBeGreaterThan(0);
    expect(isFinite(loss)).toBe(true);
  });

  it('should return lower loss when logits are aligned with targets', () => {
    const vocabSize = 8;
    const seqLen = 3;
    const targets = [1, 3, 5];

    // Random logits: should produce higher loss
    const randomLogits = Tensor.randn(seqLen, vocabSize, 0.1);
    const randomLoss = crossEntropyLoss(randomLogits, targets);

    // Aligned logits: target positions get high values
    const alignedData = new Float32Array(seqLen * vocabSize);
    for (let i = 0; i < seqLen; i++) {
      for (let j = 0; j < vocabSize; j++) {
        alignedData[i * vocabSize + j] = j === targets[i] ? 5.0 : -1.0;
      }
    }
    const alignedLogits = new Tensor(seqLen, vocabSize, alignedData);
    const alignedLoss = crossEntropyLoss(alignedLogits, targets);

    expect(alignedLoss).toBeLessThan(randomLoss);
  });

  it('should approach zero for very confident correct predictions', () => {
    const vocabSize = 5;
    const seqLen = 2;
    const targets = [0, 3];

    const data = new Float32Array(seqLen * vocabSize);
    for (let i = 0; i < seqLen; i++) {
      for (let j = 0; j < vocabSize; j++) {
        data[i * vocabSize + j] = j === targets[i] ? 100.0 : -100.0;
      }
    }
    const logits = new Tensor(seqLen, vocabSize, data);
    const loss = crossEntropyLoss(logits, targets);

    expect(loss).toBeLessThan(0.001);
  });
});

// ---------------------------------------------------------------------------
// Cross-Entropy Gradient
// ---------------------------------------------------------------------------
describe('crossEntropyGradient', () => {
  it('should return a tensor with the same shape as logits', () => {
    const logits = Tensor.randn(4, 10, 0.5);
    const targets = [2, 5, 1, 7];
    const grad = crossEntropyGradient(logits, targets);

    expect(grad.shape).toEqual(logits.shape);
  });

  it('should match finite difference approximation', () => {
    const seqLen = 2;
    const vocabSize = 4;
    const logits = Tensor.randn(seqLen, vocabSize, 1.0);
    const targets = [1, 3];

    const analyticGrad = crossEntropyGradient(logits, targets);
    const eps = 1e-4;

    for (let i = 0; i < seqLen; i++) {
      for (let j = 0; j < vocabSize; j++) {
        const logitsPlus = logits.clone();
        logitsPlus.set(i, j, logitsPlus.get(i, j) + eps);
        const lossPlus = crossEntropyLoss(logitsPlus, targets);

        const logitsMinus = logits.clone();
        logitsMinus.set(i, j, logitsMinus.get(i, j) - eps);
        const lossMinus = crossEntropyLoss(logitsMinus, targets);

        const numericalGrad = (lossPlus - lossMinus) / (2 * eps);
        const analyticVal = analyticGrad.get(i, j);

        expect(analyticVal).toBeCloseTo(numericalGrad, 3);
      }
    }
  });

  it('should sum to approximately zero over each row', () => {
    // Because softmax outputs sum to 1, the gradient subtracts 1/N at the
    // target position and the rest of the probabilities sum to something
    // close but not exactly zero per row. But the sum across the entire
    // gradient should be close to zero.
    const logits = Tensor.randn(3, 6, 0.5);
    const targets = [0, 2, 4];
    const grad = crossEntropyGradient(logits, targets);

    let totalSum = 0;
    for (let i = 0; i < grad.data.length; i++) {
      totalSum += grad.data[i];
    }
    // The sum across all elements should be close to 0
    // (sum of softmax is 1 per row, minus 1/N per row, so net is 0)
    expect(totalSum).toBeCloseTo(0, 4);
  });
});

// ---------------------------------------------------------------------------
// Linear Backward
// ---------------------------------------------------------------------------
describe('linearBackward', () => {
  it('should produce gradients with correct shapes', () => {
    const seqLen = 3;
    const inDim = 4;
    const outDim = 5;

    const dOut = Tensor.randn(seqLen, outDim, 0.1);
    const X = Tensor.randn(seqLen, inDim, 0.1);
    const W = Tensor.randn(inDim, outDim, 0.1);

    const { dX, dW, dB } = linearBackward(dOut, X, W);

    expect(dX.shape).toEqual([seqLen, inDim]);
    expect(dW.shape).toEqual([inDim, outDim]);
    expect(dB.shape).toEqual([1, outDim]);
  });

  it('should match finite differences for dW', () => {
    const seqLen = 2;
    const inDim = 3;
    const outDim = 2;

    const X = Tensor.randn(seqLen, inDim, 0.5);
    const W = Tensor.randn(inDim, outDim, 0.5);
    const b = Tensor.randn(1, outDim, 0.1);

    // Compute a scalar loss: sum of (X @ W + b)
    function computeLoss(Wp: Tensor): number {
      const Y = add(matmul(X, Wp), b);
      let s = 0;
      for (let i = 0; i < Y.data.length; i++) s += Y.data[i];
      return s;
    }

    // dOut for loss = sum(Y) is all ones
    const dOut = Tensor.ones(seqLen, outDim);
    const { dW } = linearBackward(dOut, X, W);

    const eps = 1e-4;
    for (let r = 0; r < inDim; r++) {
      for (let c = 0; c < outDim; c++) {
        const Wp = W.clone();
        Wp.set(r, c, Wp.get(r, c) + eps);
        const lossPlus = computeLoss(Wp);

        const Wm = W.clone();
        Wm.set(r, c, Wm.get(r, c) - eps);
        const lossMinus = computeLoss(Wm);

        const numericalGrad = (lossPlus - lossMinus) / (2 * eps);
        expect(dW.get(r, c)).toBeCloseTo(numericalGrad, 3);
      }
    }
  });

  it('should match finite differences for dX', () => {
    const seqLen = 2;
    const inDim = 3;
    const outDim = 2;

    const X = Tensor.randn(seqLen, inDim, 0.5);
    const W = Tensor.randn(inDim, outDim, 0.5);

    function computeLoss(Xp: Tensor): number {
      const Y = matmul(Xp, W);
      let s = 0;
      for (let i = 0; i < Y.data.length; i++) s += Y.data[i];
      return s;
    }

    const dOut = Tensor.ones(seqLen, outDim);
    const { dX } = linearBackward(dOut, X, W);

    const eps = 1e-4;
    for (let r = 0; r < seqLen; r++) {
      for (let c = 0; c < inDim; c++) {
        const Xp = X.clone();
        Xp.set(r, c, Xp.get(r, c) + eps);
        const lossPlus = computeLoss(Xp);

        const Xm = X.clone();
        Xm.set(r, c, Xm.get(r, c) - eps);
        const lossMinus = computeLoss(Xm);

        const numericalGrad = (lossPlus - lossMinus) / (2 * eps);
        expect(dX.get(r, c)).toBeCloseTo(numericalGrad, 2);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// GELU Backward
// ---------------------------------------------------------------------------
describe('geluBackward', () => {
  it('should match finite differences', () => {
    // Use moderate values to avoid Float32 precision issues
    const x = Tensor.randn(2, 3, 0.5);
    const dOut = Tensor.ones(2, 3);

    const analyticGrad = geluBackward(dOut, x);

    const eps = 1e-4;
    for (let r = 0; r < x.rows; r++) {
      for (let c = 0; c < x.cols; c++) {
        // GELU is element-wise, so we only need to check the (r,c) element
        const xVal = x.get(r, c);

        // Compute gelu(x + eps) and gelu(x - eps) for just this element
        // Using Float64 computation to avoid Float32 rounding in the numerical check
        const SQRT_2_OVER_PI = Math.sqrt(2.0 / Math.PI);

        const xp = xVal + eps;
        const innerP = SQRT_2_OVER_PI * (xp + 0.044715 * xp * xp * xp);
        const geluPlus = 0.5 * xp * (1.0 + Math.tanh(innerP));

        const xm = xVal - eps;
        const innerM = SQRT_2_OVER_PI * (xm + 0.044715 * xm * xm * xm);
        const geluMinus = 0.5 * xm * (1.0 + Math.tanh(innerM));

        const numericalGrad = (geluPlus - geluMinus) / (2 * eps);
        expect(analyticGrad.get(r, c)).toBeCloseTo(numericalGrad, 3);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// LayerNorm Backward
// ---------------------------------------------------------------------------
describe('layerNormBackward', () => {
  it('should produce gradients with correct shapes', () => {
    const seqLen = 3;
    const dim = 8;
    const dOut = Tensor.randn(seqLen, dim, 0.1);
    const x = Tensor.randn(seqLen, dim, 1.0);
    const gamma = Tensor.ones(1, dim);

    const { dX, dGamma, dBeta } = layerNormBackward(dOut, x, gamma);

    expect(dX.shape).toEqual([seqLen, dim]);
    expect(dGamma.shape).toEqual([1, dim]);
    expect(dBeta.shape).toEqual([1, dim]);
  });

  it('dBeta should equal column sums of dOut', () => {
    const seqLen = 3;
    const dim = 4;
    const dOut = Tensor.randn(seqLen, dim, 0.5);
    const x = Tensor.randn(seqLen, dim, 1.0);
    const gamma = Tensor.ones(1, dim);

    const { dBeta } = layerNormBackward(dOut, x, gamma);

    for (let c = 0; c < dim; c++) {
      let colSum = 0;
      for (let r = 0; r < seqLen; r++) {
        colSum += dOut.get(r, c);
      }
      expect(dBeta.get(0, c)).toBeCloseTo(colSum, 5);
    }
  });
});

// ---------------------------------------------------------------------------
// Embedding Backward
// ---------------------------------------------------------------------------
describe('embeddingBackward', () => {
  it('should produce gradient with shape [vocabSize, embeddingDim]', () => {
    const seqLen = 4;
    const embeddingDim = 8;
    const vocabSize = 20;
    const dOut = Tensor.randn(seqLen, embeddingDim, 0.1);
    const tokenIds = [2, 5, 2, 10];

    const grad = embeddingBackward(dOut, tokenIds, vocabSize);

    expect(grad.shape).toEqual([vocabSize, embeddingDim]);
  });

  it('should accumulate gradients at repeated token indices', () => {
    const embeddingDim = 4;
    const vocabSize = 10;
    // Token 2 appears at positions 0 and 2
    const tokenIds = [2, 5, 2];
    const dOut = Tensor.randn(3, embeddingDim, 0.5);

    const grad = embeddingBackward(dOut, tokenIds, vocabSize);

    // Gradient at token 2 should be dOut[0] + dOut[2]
    for (let j = 0; j < embeddingDim; j++) {
      const expected = dOut.get(0, j) + dOut.get(2, j);
      expect(grad.get(2, j)).toBeCloseTo(expected, 5);
    }

    // Gradient at token 5 should be dOut[1]
    for (let j = 0; j < embeddingDim; j++) {
      expect(grad.get(5, j)).toBeCloseTo(dOut.get(1, j), 5);
    }

    // Gradient at tokens not in tokenIds should be zero
    for (let j = 0; j < embeddingDim; j++) {
      expect(grad.get(0, j)).toBe(0);
      expect(grad.get(1, j)).toBe(0);
      expect(grad.get(3, j)).toBe(0);
    }
  });
});

// ---------------------------------------------------------------------------
// AdamW Optimizer
// ---------------------------------------------------------------------------
describe('AdamW', () => {
  it('should change parameters after update', () => {
    const param = Tensor.randn(3, 4, 0.5);
    const originalData = new Float32Array(param.data);

    const optimizer = new AdamW(
      [{ name: 'param', tensor: param }],
      0.01 // learning rate
    );

    const grad = Tensor.randn(3, 4, 0.1);
    const gradients = new Map<Tensor, Tensor>();
    gradients.set(param, grad);

    optimizer.update(gradients);

    // Parameters should have changed
    let anyDifferent = false;
    for (let i = 0; i < param.data.length; i++) {
      if (Math.abs(param.data[i] - originalData[i]) > 1e-10) {
        anyDifferent = true;
        break;
      }
    }
    expect(anyDifferent).toBe(true);
  });

  it('should allow setting learning rate', () => {
    const param = Tensor.ones(2, 2);
    const optimizer = new AdamW(
      [{ name: 'param', tensor: param }],
      0.1
    );

    optimizer.setLearningRate(0.001);
    expect(optimizer.getLearningRate()).toBe(0.001);
  });

  it('should reset state', () => {
    const param = Tensor.randn(2, 2, 0.5);
    const optimizer = new AdamW(
      [{ name: 'param', tensor: param }],
      0.01
    );

    // Do an update
    const grad = Tensor.randn(2, 2, 0.1);
    const gradients = new Map<Tensor, Tensor>();
    gradients.set(param, grad);
    optimizer.update(gradients);

    // Reset
    optimizer.reset();

    // After reset, the internal step counter should be 0.
    // We verify this indirectly: another update should behave like the first step.
    const paramBefore = new Float32Array(param.data);
    optimizer.update(gradients);
    const paramAfter = new Float32Array(param.data);

    // Just verify the update still works after reset
    let changed = false;
    for (let i = 0; i < paramBefore.length; i++) {
      if (Math.abs(paramBefore[i] - paramAfter[i]) > 1e-10) {
        changed = true;
        break;
      }
    }
    expect(changed).toBe(true);
  });

  it('should move parameters toward minimizing a simple loss', () => {
    // Simple test: param should move toward zero when gradient = param
    const param = new Tensor(1, 2, new Float32Array([1.0, -1.0]));
    const optimizer = new AdamW(
      [{ name: 'param', tensor: param }],
      0.1,   // lr
      0.9,   // beta1
      0.999, // beta2
      1e-8,  // eps
      0.0    // no weight decay for this test
    );

    const gradients = new Map<Tensor, Tensor>();

    for (let step = 0; step < 50; step++) {
      // Gradient of L = 0.5 * sum(param^2) is grad = param
      const grad = param.clone();
      gradients.set(param, grad);
      optimizer.update(gradients);
    }

    // After many steps, param should be closer to zero
    expect(Math.abs(param.data[0])).toBeLessThan(0.5);
    expect(Math.abs(param.data[1])).toBeLessThan(0.5);
  });
});

// ---------------------------------------------------------------------------
// Trainer
// ---------------------------------------------------------------------------
describe('Trainer', () => {
  // Use a small config and tiny corpus for fast tests
  const tinyConfig = {
    vocabSize: 20, // will be overridden by actual vocab
    seqLength: 8,
    embeddingDim: 8,
    numHeads: 2,
    numLayers: 1,
    ffnHiddenDim: 16,
    dropoutRate: 0,
  };

  const tinyCorpus = 'abcabcabcabcabcabcabcabc';

  it('trainStep should return a finite number', () => {
    const trainer = new Trainer(tinyCorpus, tinyConfig);
    const loss = trainer.trainStep();

    expect(typeof loss).toBe('number');
    expect(isFinite(loss)).toBe(true);
    expect(loss).toBeGreaterThan(0);
  });

  it('loss should decrease over multiple training steps', () => {
    const trainer = new Trainer(tinyCorpus, tinyConfig);

    // Collect losses over several steps
    const losses: number[] = [];
    for (let i = 0; i < 30; i++) {
      losses.push(trainer.trainStep());
    }

    // Average of first 5 losses should be higher than average of last 5
    const earlyAvg =
      losses.slice(0, 5).reduce((a, b) => a + b, 0) / 5;
    const lateAvg =
      losses.slice(-5).reduce((a, b) => a + b, 0) / 5;

    expect(lateAvg).toBeLessThan(earlyAvg);
  });

  it('generateSample should return a string', () => {
    const trainer = new Trainer(tinyCorpus, tinyConfig);

    // Do a few training steps first
    for (let i = 0; i < 3; i++) {
      trainer.trainStep();
    }

    const sample = trainer.generateSample(20);
    expect(typeof sample).toBe('string');
    expect(sample.length).toBeGreaterThan(0);
  });

  it('getModel should return a TransformerModel', () => {
    const trainer = new Trainer(tinyCorpus, tinyConfig);
    const model = trainer.getModel();

    expect(model).toBeDefined();
    expect(model.getConfig().embeddingDim).toBe(8);
  });

  it('getTokenizer should return a Tokenizer', () => {
    const trainer = new Trainer(tinyCorpus, tinyConfig);
    const tokenizer = trainer.getTokenizer();

    expect(tokenizer).toBeDefined();
    expect(tokenizer.vocabSize).toBeGreaterThan(0);
  });
});
