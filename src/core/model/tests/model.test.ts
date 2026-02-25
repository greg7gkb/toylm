import { describe, it, expect } from 'vitest';
import { Tensor } from '../../math/tensor';
import { TokenEmbedding, PositionalEncoding } from '../embedding';
import { MultiHeadAttention } from '../attention';
import { FeedForward } from '../feedforward';
import { LayerNorm } from '../layernorm';
import { TransformerBlock, TransformerModel } from '../transformer';
import { DEFAULT_CONFIG } from '../config';
import { PipelineStep } from '../../types';

// ---------------------------------------------------------------------------
// TokenEmbedding
// ---------------------------------------------------------------------------
describe('TokenEmbedding', () => {
  it('should produce output of shape [seqLen, embeddingDim]', () => {
    const vocabSize = 50;
    const embeddingDim = 16;
    const embed = new TokenEmbedding(vocabSize, embeddingDim);

    const tokenIds = [0, 5, 10, 3];
    const output = embed.forward(tokenIds);

    expect(output.shape).toEqual([4, 16]);
  });

  it('should look up the correct embedding rows', () => {
    const vocabSize = 10;
    const embeddingDim = 4;
    const embed = new TokenEmbedding(vocabSize, embeddingDim);

    const tokenIds = [2];
    const output = embed.forward(tokenIds);

    // Output row 0 should match weights row 2
    const expected = embed.weights.getRow(2);
    const actual = output.getRow(0);
    for (let i = 0; i < embeddingDim; i++) {
      expect(actual[i]).toBeCloseTo(expected[i]);
    }
  });

  it('getParams should return weights', () => {
    const embed = new TokenEmbedding(10, 8);
    const params = embed.getParams();
    expect(params.length).toBe(1);
    expect(params[0].name).toBe('weights');
    expect(params[0].tensor.shape).toEqual([10, 8]);
  });
});

// ---------------------------------------------------------------------------
// PositionalEncoding
// ---------------------------------------------------------------------------
describe('PositionalEncoding', () => {
  it('should produce output of correct shape', () => {
    const maxSeqLen = 64;
    const embeddingDim = 16;
    const pe = new PositionalEncoding(maxSeqLen, embeddingDim);

    const output = pe.forward(10);
    expect(output.shape).toEqual([10, 16]);
  });

  it('should produce values between -1 and 1', () => {
    const pe = new PositionalEncoding(32, 16);
    const output = pe.forward(32);

    for (let i = 0; i < output.data.length; i++) {
      expect(output.data[i]).toBeGreaterThanOrEqual(-1);
      expect(output.data[i]).toBeLessThanOrEqual(1);
    }
  });

  it('should have sinusoidal pattern: even dims use sin, odd dims use cos', () => {
    const pe = new PositionalEncoding(10, 4);
    const output = pe.forward(10);

    // Position 0 should have sin(0)=0 for even dims and cos(0)=1 for odd dims
    expect(output.get(0, 0)).toBeCloseTo(0, 5);    // sin(0) = 0
    expect(output.get(0, 1)).toBeCloseTo(1, 5);    // cos(0) = 1
    expect(output.get(0, 2)).toBeCloseTo(0, 5);    // sin(0) = 0
    expect(output.get(0, 3)).toBeCloseTo(1, 5);    // cos(0) = 1
  });

  it('getParams should return empty array (no trainable params)', () => {
    const pe = new PositionalEncoding(32, 16);
    expect(pe.getParams()).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// MultiHeadAttention
// ---------------------------------------------------------------------------
describe('MultiHeadAttention', () => {
  it('should produce output of shape [seqLen, embeddingDim]', () => {
    const embeddingDim = 16;
    const numHeads = 2;
    const attn = new MultiHeadAttention(embeddingDim, numHeads);

    const x = Tensor.randn(5, embeddingDim, 0.1);
    const output = attn.forward(x);

    expect(output.shape).toEqual([5, 16]);
  });

  it('attention weights should sum to 1 per row (captured via trace)', () => {
    const embeddingDim = 8;
    const numHeads = 2;
    const attn = new MultiHeadAttention(embeddingDim, numHeads);

    const x = Tensor.randn(4, embeddingDim, 0.1);
    const steps: PipelineStep[] = [];
    attn.forward(x, steps, 0);

    // Should have numHeads attention steps
    const attnSteps = steps.filter((s) => s.type === 'attention');
    expect(attnSteps.length).toBe(numHeads);

    // Check weights sum to 1 for each row
    for (const step of attnSteps) {
      if (step.type === 'attention') {
        const weightsData = step.weights.data;
        for (const row of weightsData) {
          const rowSum = row.reduce((a, b) => a + b, 0);
          expect(rowSum).toBeCloseTo(1.0, 4);
        }
      }
    }
  });

  it('should throw if embeddingDim is not divisible by numHeads', () => {
    expect(() => new MultiHeadAttention(15, 4)).toThrow();
  });

  it('getParams should return Wq, Wk, Wv, Wo', () => {
    const attn = new MultiHeadAttention(16, 2);
    const params = attn.getParams();
    expect(params.length).toBe(4);
    const names = params.map((p) => p.name);
    expect(names).toContain('Wq');
    expect(names).toContain('Wk');
    expect(names).toContain('Wv');
    expect(names).toContain('Wo');
  });
});

// ---------------------------------------------------------------------------
// FeedForward
// ---------------------------------------------------------------------------
describe('FeedForward', () => {
  it('should produce output with same shape as input', () => {
    const embeddingDim = 16;
    const ffnHiddenDim = 64;
    const ffn = new FeedForward(embeddingDim, ffnHiddenDim);

    const x = Tensor.randn(5, embeddingDim, 0.1);
    const output = ffn.forward(x);

    expect(output.shape).toEqual([5, 16]);
  });

  it('should capture trace when steps array is provided', () => {
    const ffn = new FeedForward(8, 32);
    const x = Tensor.randn(3, 8, 0.1);
    const steps: PipelineStep[] = [];
    ffn.forward(x, steps, 0);

    const ffnSteps = steps.filter((s) => s.type === 'feedforward');
    expect(ffnSteps.length).toBe(1);
    if (ffnSteps[0].type === 'feedforward') {
      expect(ffnSteps[0].input.shape).toEqual([3, 8]);
      expect(ffnSteps[0].hidden.shape).toEqual([3, 32]);
      expect(ffnSteps[0].output.shape).toEqual([3, 8]);
    }
  });

  it('getParams should return W1, b1, W2, b2', () => {
    const ffn = new FeedForward(8, 32);
    const params = ffn.getParams();
    expect(params.length).toBe(4);
    const names = params.map((p) => p.name);
    expect(names).toContain('W1');
    expect(names).toContain('b1');
    expect(names).toContain('W2');
    expect(names).toContain('b2');
  });
});

// ---------------------------------------------------------------------------
// LayerNorm
// ---------------------------------------------------------------------------
describe('LayerNorm', () => {
  it('should produce approximately normalized output', () => {
    const dim = 16;
    const ln = new LayerNorm(dim);

    // Create input with non-zero mean and non-unit variance
    const x = new Tensor(3, dim, new Float32Array(3 * dim).map((_, i) => i * 0.5 + 2));
    const output = ln.forward(x);

    expect(output.shape).toEqual([3, 16]);

    // Each row should have approximately zero mean and unit std
    for (let r = 0; r < output.rows; r++) {
      const row = output.getRow(r);
      const mean = row.reduce((a, b) => a + b, 0) / row.length;
      expect(mean).toBeCloseTo(0, 3);

      const variance = row.reduce((a, b) => a + (b - mean) ** 2, 0) / row.length;
      const std = Math.sqrt(variance);
      expect(std).toBeCloseTo(1, 3);
    }
  });

  it('should capture trace when steps array is provided', () => {
    const ln = new LayerNorm(8);
    const x = Tensor.randn(3, 8, 1.0);
    const steps: PipelineStep[] = [];
    ln.forward(x, steps, 0, 'pre-attention');

    const lnSteps = steps.filter((s) => s.type === 'layernorm');
    expect(lnSteps.length).toBe(1);
    if (lnSteps[0].type === 'layernorm') {
      expect(lnSteps[0].position).toBe('pre-attention');
      expect(lnSteps[0].layer).toBe(0);
    }
  });

  it('getParams should return gamma and beta', () => {
    const ln = new LayerNorm(8);
    const params = ln.getParams();
    expect(params.length).toBe(2);
    const names = params.map((p) => p.name);
    expect(names).toContain('gamma');
    expect(names).toContain('beta');
  });
});

// ---------------------------------------------------------------------------
// TransformerBlock
// ---------------------------------------------------------------------------
describe('TransformerBlock', () => {
  it('should preserve input/output shape', () => {
    const embeddingDim = 16;
    const numHeads = 2;
    const ffnHiddenDim = 64;
    const block = new TransformerBlock(embeddingDim, numHeads, ffnHiddenDim);

    const x = Tensor.randn(5, embeddingDim, 0.1);
    const output = block.forward(x);

    expect(output.shape).toEqual([5, 16]);
  });

  it('should produce different output than input (residual + sublayers)', () => {
    const block = new TransformerBlock(16, 2, 64);
    const x = Tensor.randn(3, 16, 0.1);
    const output = block.forward(x);

    // Output should differ from input due to attention + FFN
    let allSame = true;
    for (let i = 0; i < x.data.length; i++) {
      if (Math.abs(x.data[i] - output.data[i]) > 1e-6) {
        allSame = false;
        break;
      }
    }
    expect(allSame).toBe(false);
  });

  it('getParams should return params from all sub-layers', () => {
    const block = new TransformerBlock(16, 2, 64);
    const params = block.getParams();
    // ln1 (gamma, beta) + attention (Wq, Wk, Wv, Wo) + ln2 (gamma, beta) + ffn (W1, b1, W2, b2) = 12
    expect(params.length).toBe(12);
  });
});

// ---------------------------------------------------------------------------
// TransformerModel
// ---------------------------------------------------------------------------
describe('TransformerModel', () => {
  const smallConfig = {
    vocabSize: 20,
    seqLength: 16,
    embeddingDim: 8,
    numHeads: 2,
    numLayers: 2,
    ffnHiddenDim: 32,
    dropoutRate: 0,
  };

  it('should produce logits of shape [seqLen, vocabSize]', () => {
    const model = new TransformerModel(smallConfig);
    const tokenIds = [0, 1, 2, 3, 4];
    const { logits } = model.forward(tokenIds);

    expect(logits.shape).toEqual([5, 20]);
  });

  it('should produce logits with finite values', () => {
    const model = new TransformerModel(smallConfig);
    const tokenIds = [1, 2, 3];
    const { logits } = model.forward(tokenIds);

    for (let i = 0; i < logits.data.length; i++) {
      expect(isFinite(logits.data[i])).toBe(true);
    }
  });

  it('traced forward should produce steps array', () => {
    const model = new TransformerModel(smallConfig);
    const tokenIds = [0, 1, 2];
    const { logits, steps } = model.forward(tokenIds, true);

    expect(logits).toBeDefined();
    expect(steps).toBeDefined();
    expect(steps!.length).toBeGreaterThan(0);

    // Should contain at least: embedding, layernorm, attention, feedforward, logits steps
    const types = new Set(steps!.map((s) => s.type));
    expect(types.has('embedding')).toBe(true);
    expect(types.has('attention')).toBe(true);
    expect(types.has('feedforward')).toBe(true);
    expect(types.has('layernorm')).toBe(true);
    expect(types.has('logits')).toBe(true);
  });

  it('non-traced forward should not produce steps', () => {
    const model = new TransformerModel(smallConfig);
    const tokenIds = [0, 1, 2];
    const { steps } = model.forward(tokenIds, false);

    expect(steps).toBeUndefined();
  });

  it('getParams should return non-empty array of named parameters', () => {
    const model = new TransformerModel(smallConfig);
    const params = model.getParams();

    expect(params.length).toBeGreaterThan(0);

    // Should have hierarchical names
    const names = params.map((p) => p.name);
    expect(names.some((n) => n.startsWith('embedding.'))).toBe(true);
    expect(names.some((n) => n.startsWith('layer0.'))).toBe(true);
    expect(names.some((n) => n.startsWith('layer1.'))).toBe(true);
    expect(names.some((n) => n.startsWith('finalNorm.'))).toBe(true);
    expect(names.includes('outputProjection')).toBe(true);

    // Check for specific parameter names
    expect(names.includes('embedding.weights')).toBe(true);
    expect(names.includes('layer0.attention.Wq')).toBe(true);
    expect(names.includes('layer0.ffn.W1')).toBe(true);
  });

  it('getConfig should return the model config', () => {
    const model = new TransformerModel(smallConfig);
    const config = model.getConfig();
    expect(config).toEqual(smallConfig);
  });

  it('should work with DEFAULT_CONFIG', () => {
    const model = new TransformerModel(DEFAULT_CONFIG);
    const tokenIds = [0, 1, 2];
    const { logits } = model.forward(tokenIds);

    expect(logits.shape).toEqual([3, DEFAULT_CONFIG.vocabSize]);
  });
});
