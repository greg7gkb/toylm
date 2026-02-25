import { describe, it, expect } from 'vitest';
import {
  applyTemperature,
  applyTopK,
  applyTopP,
  sample,
  softmax,
  DEFAULT_SAMPLER_CONFIG,
  SamplerConfig,
} from '../sampler';
import { InferencePipeline } from '../pipeline';
import { TransformerModel } from '../../model/transformer';
import { DEFAULT_CONFIG } from '../../model/config';
import { Tokenizer } from '../../tokenizer/tokenizer';
import { buildVocab } from '../../tokenizer/vocab';

// ---------------------------------------------------------------------------
// softmax
// ---------------------------------------------------------------------------
describe('softmax', () => {
  it('should return probabilities that sum to 1', () => {
    const logits = [1.0, 2.0, 3.0, 4.0];
    const probs = softmax(logits);
    const sum = probs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1.0, 5);
  });

  it('should assign highest probability to largest logit', () => {
    const logits = [1.0, 5.0, 2.0, 0.5];
    const probs = softmax(logits);
    const maxIdx = probs.indexOf(Math.max(...probs));
    expect(maxIdx).toBe(1);
  });
});

// ---------------------------------------------------------------------------
// sample
// ---------------------------------------------------------------------------
describe('sample', () => {
  it('with temperature=1 should return a valid token ID', () => {
    const logits = [0.1, 0.5, 0.3, 0.2, 0.8];
    const config: SamplerConfig = { temperature: 1.0, topK: 0, topP: 1.0 };
    const result = sample(logits, config);

    expect(result.tokenId).toBeGreaterThanOrEqual(0);
    expect(result.tokenId).toBeLessThan(logits.length);
  });

  it('adjustedProbs should sum to approximately 1', () => {
    const logits = [0.1, 0.5, 0.3, 0.2, 0.8];
    const config: SamplerConfig = { temperature: 1.0, topK: 0, topP: 1.0 };
    const result = sample(logits, config);

    const sum = result.adjustedProbs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1.0, 5);
  });

  it('originalProbs should sum to approximately 1', () => {
    const logits = [1.0, 2.0, 3.0];
    const config: SamplerConfig = { temperature: 1.0, topK: 0, topP: 1.0 };
    const result = sample(logits, config);

    const sum = result.originalProbs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1.0, 5);
  });
});

// ---------------------------------------------------------------------------
// applyTemperature
// ---------------------------------------------------------------------------
describe('applyTemperature', () => {
  it('higher temperature should produce more uniform distribution', () => {
    const logits = [1.0, 2.0, 3.0, 4.0];

    const lowTemp = softmax(applyTemperature(logits, 0.5));
    const highTemp = softmax(applyTemperature(logits, 2.0));

    // Higher temperature -> more uniform -> lower max probability
    const maxLow = Math.max(...lowTemp);
    const maxHigh = Math.max(...highTemp);
    expect(maxHigh).toBeLessThan(maxLow);
  });

  it('lower temperature should produce more peaked distribution', () => {
    const logits = [1.0, 2.0, 3.0, 4.0];

    const lowTemp = softmax(applyTemperature(logits, 0.1));
    const normalTemp = softmax(applyTemperature(logits, 1.0));

    // Lower temperature -> more peaked -> higher max probability
    const maxLow = Math.max(...lowTemp);
    const maxNormal = Math.max(...normalTemp);
    expect(maxLow).toBeGreaterThan(maxNormal);
  });

  it('temperature=1 should not change logits', () => {
    const logits = [1.0, 2.0, 3.0];
    const result = applyTemperature(logits, 1.0);
    for (let i = 0; i < logits.length; i++) {
      expect(result[i]).toBeCloseTo(logits[i]);
    }
  });
});

// ---------------------------------------------------------------------------
// applyTopK
// ---------------------------------------------------------------------------
describe('applyTopK', () => {
  it('should keep only k tokens with non-negative-infinity values', () => {
    const logits = [1.0, 5.0, 3.0, 2.0, 4.0];
    const k = 3;
    const result = applyTopK(logits, k);

    const nonInfCount = result.filter(v => v !== -Infinity).length;
    expect(nonInfCount).toBe(k);
  });

  it('should keep the top-k highest values', () => {
    const logits = [1.0, 5.0, 3.0, 2.0, 4.0];
    const k = 2;
    const result = applyTopK(logits, k);

    // Top 2 are indices 1 (5.0) and 4 (4.0)
    expect(result[1]).toBe(5.0);
    expect(result[4]).toBe(4.0);
    expect(result[0]).toBe(-Infinity);
    expect(result[2]).toBe(-Infinity);
    expect(result[3]).toBe(-Infinity);
  });

  it('k=0 should return logits unchanged', () => {
    const logits = [1.0, 2.0, 3.0];
    const result = applyTopK(logits, 0);
    for (let i = 0; i < logits.length; i++) {
      expect(result[i]).toBe(logits[i]);
    }
  });

  it('k >= length should return logits unchanged', () => {
    const logits = [1.0, 2.0, 3.0];
    const result = applyTopK(logits, 10);
    for (let i = 0; i < logits.length; i++) {
      expect(result[i]).toBe(logits[i]);
    }
  });
});

// ---------------------------------------------------------------------------
// applyTopP
// ---------------------------------------------------------------------------
describe('applyTopP', () => {
  it('cumulative probability of non-zero tokens should be >= p', () => {
    const probs = [0.1, 0.4, 0.3, 0.15, 0.05];
    const p = 0.8;
    const result = applyTopP(probs, p);

    const nonZeroSum = result.filter(v => v > 0).reduce((a, b) => a + b, 0);
    // After re-normalization, non-zero should sum to 1
    expect(nonZeroSum).toBeCloseTo(1.0, 5);

    // The original cumulative of kept tokens should be >= p
    const keptOriginalSum = probs
      .filter((_, i) => result[i] > 0)
      .reduce((a, b) => a + b, 0);
    expect(keptOriginalSum).toBeGreaterThanOrEqual(p);
  });

  it('p=1.0 should return probabilities unchanged', () => {
    const probs = [0.2, 0.3, 0.5];
    const result = applyTopP(probs, 1.0);
    for (let i = 0; i < probs.length; i++) {
      expect(result[i]).toBeCloseTo(probs[i]);
    }
  });

  it('should zero out low-probability tokens', () => {
    const probs = [0.01, 0.02, 0.02, 0.05, 0.9];
    const p = 0.9;
    const result = applyTopP(probs, p);

    // Token at index 4 (prob 0.9) should be kept
    expect(result[4]).toBeGreaterThan(0);

    // At least some of the low-probability tokens should be zeroed out
    const numZero = result.filter(v => v === 0).length;
    expect(numZero).toBeGreaterThan(0);
  });
});

// ---------------------------------------------------------------------------
// InferencePipeline.generateToken
// ---------------------------------------------------------------------------
describe('InferencePipeline.generateToken', () => {
  // Create a small model and tokenizer for testing
  const config = { ...DEFAULT_CONFIG, vocabSize: 50 };
  const model = new TransformerModel(config);
  const vocab = buildVocab('hello world test');
  const tokenizer = new Tokenizer(vocab);

  it('should return a valid PipelineTrace with all expected step types', () => {
    const pipeline = new InferencePipeline(model, tokenizer);
    const inputIds = tokenizer.encode('hel');
    const trace = pipeline.generateToken(inputIds);

    // Should have inputText and inputIds
    expect(trace.inputText).toBeDefined();
    expect(trace.inputIds).toEqual(inputIds);

    // Should have an output token
    expect(trace.outputTokenId).toBeGreaterThanOrEqual(0);
    expect(trace.outputTokenId).toBeLessThan(config.vocabSize);
    expect(trace.outputToken).toBeDefined();

    // Should contain expected step types
    const stepTypes = new Set(trace.steps.map(s => s.type));
    expect(stepTypes.has('tokenization')).toBe(true);
    expect(stepTypes.has('embedding')).toBe(true);
    expect(stepTypes.has('attention')).toBe(true);
    expect(stepTypes.has('feedforward')).toBe(true);
    expect(stepTypes.has('layernorm')).toBe(true);
    expect(stepTypes.has('logits')).toBe(true);
    expect(stepTypes.has('sampling')).toBe(true);
  });

  it('tokenization step should contain correct token info', () => {
    const pipeline = new InferencePipeline(model, tokenizer);
    const inputIds = tokenizer.encode('he');
    const trace = pipeline.generateToken(inputIds);

    const tokenStep = trace.steps.find(s => s.type === 'tokenization');
    expect(tokenStep).toBeDefined();
    if (tokenStep && tokenStep.type === 'tokenization') {
      expect(tokenStep.ids).toEqual(inputIds);
      expect(tokenStep.tokens.length).toBe(inputIds.length);
    }
  });

  it('logits step should have topTokens populated', () => {
    const pipeline = new InferencePipeline(model, tokenizer);
    const inputIds = tokenizer.encode('te');
    const trace = pipeline.generateToken(inputIds);

    const logitsStep = trace.steps.find(s => s.type === 'logits');
    expect(logitsStep).toBeDefined();
    if (logitsStep && logitsStep.type === 'logits') {
      expect(logitsStep.topTokens.length).toBeGreaterThan(0);
      expect(logitsStep.topTokens.length).toBeLessThanOrEqual(10);
      // Top tokens should have descending probabilities
      for (let i = 1; i < logitsStep.topTokens.length; i++) {
        expect(logitsStep.topTokens[i].prob).toBeLessThanOrEqual(
          logitsStep.topTokens[i - 1].prob
        );
      }
    }
  });

  it('sampling step should have valid data', () => {
    const pipeline = new InferencePipeline(model, tokenizer);
    const inputIds = tokenizer.encode('wo');
    const samplerConfig: SamplerConfig = { temperature: 0.8, topK: 5, topP: 0.9 };
    const trace = pipeline.generateToken(inputIds, samplerConfig);

    const samplingStep = trace.steps.find(s => s.type === 'sampling');
    expect(samplingStep).toBeDefined();
    if (samplingStep && samplingStep.type === 'sampling') {
      expect(samplingStep.temperature).toBe(0.8);
      expect(samplingStep.topK).toBe(5);
      expect(samplingStep.topP).toBe(0.9);
      expect(samplingStep.sampledTokenId).toBeGreaterThanOrEqual(0);
      expect(samplingStep.sampledToken).toBeDefined();

      // originalProbs should sum to ~1
      const origSum = samplingStep.originalProbs.reduce((a, b) => a + b, 0);
      expect(origSum).toBeCloseTo(1.0, 3);

      // adjustedProbs should sum to ~1
      const adjSum = samplingStep.adjustedProbs.reduce((a, b) => a + b, 0);
      expect(adjSum).toBeCloseTo(1.0, 3);
    }
  });
});

// ---------------------------------------------------------------------------
// InferencePipeline.generate
// ---------------------------------------------------------------------------
describe('InferencePipeline.generate', () => {
  const config = { ...DEFAULT_CONFIG, vocabSize: 50 };
  const model = new TransformerModel(config);
  const vocab = buildVocab('hello world test');
  const tokenizer = new Tokenizer(vocab);

  it('should yield multiple traces', () => {
    const pipeline = new InferencePipeline(model, tokenizer);
    const traces: ReturnType<typeof pipeline.generateToken>[] = [];

    for (const trace of pipeline.generate('hel', 3)) {
      traces.push(trace);
    }

    expect(traces.length).toBeGreaterThan(0);
    expect(traces.length).toBeLessThanOrEqual(3);
  });

  it('each trace should have an outputToken', () => {
    const pipeline = new InferencePipeline(model, tokenizer);

    for (const trace of pipeline.generate('te', 3)) {
      expect(trace.outputTokenId).toBeDefined();
      expect(trace.outputToken).toBeDefined();
      expect(typeof trace.outputTokenId).toBe('number');
      expect(typeof trace.outputToken).toBe('string');
    }
  });

  it('should respect maxTokens limit', () => {
    const pipeline = new InferencePipeline(model, tokenizer);
    const traces: ReturnType<typeof pipeline.generateToken>[] = [];

    for (const trace of pipeline.generate('h', 5)) {
      traces.push(trace);
    }

    expect(traces.length).toBeLessThanOrEqual(5);
  });

  it('each trace should contain all expected step types', () => {
    const pipeline = new InferencePipeline(model, tokenizer);

    for (const trace of pipeline.generate('wo', 2)) {
      const stepTypes = new Set(trace.steps.map(s => s.type));
      expect(stepTypes.has('tokenization')).toBe(true);
      expect(stepTypes.has('embedding')).toBe(true);
      expect(stepTypes.has('sampling')).toBe(true);
    }
  });

  it('input IDs should grow with each successive trace', () => {
    const pipeline = new InferencePipeline(model, tokenizer);
    const traces: ReturnType<typeof pipeline.generateToken>[] = [];

    for (const trace of pipeline.generate('he', 3)) {
      traces.push(trace);
    }

    if (traces.length >= 2) {
      // Each subsequent trace should have one more input token
      for (let i = 1; i < traces.length; i++) {
        expect(traces[i].inputIds.length).toBe(traces[i - 1].inputIds.length + 1);
      }
    }
  });
});
