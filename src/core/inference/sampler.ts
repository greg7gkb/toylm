/**
 * Sampling strategies for selecting the next token from a probability distribution.
 *
 * Supports temperature scaling, top-k filtering, and top-p (nucleus) filtering.
 */

export interface SamplerConfig {
  temperature: number;  // default 1.0
  topK: number;         // default 0 (disabled)
  topP: number;         // default 1.0 (disabled)
}

export const DEFAULT_SAMPLER_CONFIG: SamplerConfig = {
  temperature: 1.0,
  topK: 0,
  topP: 1.0,
};

/**
 * Apply temperature scaling to logits.
 * Divides each logit by the temperature value.
 * Higher temperature -> more uniform distribution (more random).
 * Lower temperature -> more peaked distribution (more deterministic).
 */
export function applyTemperature(logits: number[], temperature: number): number[] {
  if (temperature <= 0) {
    throw new Error('Temperature must be positive');
  }
  return logits.map(l => l / temperature);
}

/**
 * Apply top-k filtering: keep only the top-k highest logits, set the rest to -Infinity.
 * If k <= 0 or k >= logits.length, returns the logits unchanged.
 */
export function applyTopK(logits: number[], k: number): number[] {
  if (k <= 0 || k >= logits.length) {
    return logits.slice();
  }

  // Find the k-th largest value
  const sorted = logits.slice().sort((a, b) => b - a);
  const threshold = sorted[k - 1];

  // Keep only values >= threshold, set the rest to -Infinity.
  // If there are ties at the threshold, we may keep slightly more than k,
  // but that is acceptable behavior.
  return logits.map(l => (l >= threshold ? l : -Infinity));
}

/**
 * Apply top-p (nucleus) filtering to a probability distribution.
 * Keeps the smallest set of tokens whose cumulative probability >= p,
 * zeros out the rest, and re-normalizes.
 */
export function applyTopP(probs: number[], p: number): number[] {
  if (p >= 1.0) {
    return probs.slice();
  }

  // Create indexed array and sort by probability descending
  const indexed = probs.map((prob, idx) => ({ prob, idx }));
  indexed.sort((a, b) => b.prob - a.prob);

  // Accumulate until cumSum >= p
  let cumSum = 0;
  const keepSet = new Set<number>();
  for (const item of indexed) {
    cumSum += item.prob;
    keepSet.add(item.idx);
    if (cumSum >= p) {
      break;
    }
  }

  // Zero out tokens not in the keep set
  const filtered = probs.map((prob, idx) => (keepSet.has(idx) ? prob : 0));

  // Re-normalize
  const sum = filtered.reduce((a, b) => a + b, 0);
  if (sum > 0) {
    return filtered.map(v => v / sum);
  }
  return filtered;
}

/**
 * Compute softmax over an array of logits.
 * Uses the numerical stability trick of subtracting the max value.
 */
export function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map(l => Math.exp(l - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(e => e / sum);
}

/**
 * Full sampling pipeline:
 * 1. Apply temperature to logits
 * 2. Compute softmax to get probs (these are the "original" probs for visualization)
 * 3. Apply top-k if k > 0 (on the temperature-scaled logits, then recompute probs)
 * 4. Apply top-p if p < 1.0 (on the probabilities)
 * 5. Re-normalize
 * 6. Sample from the distribution (weighted random selection)
 *
 * Returns the sampled token ID and both original and adjusted probability distributions.
 */
export function sample(
  logits: number[],
  config: SamplerConfig
): { tokenId: number; originalProbs: number[]; adjustedProbs: number[] } {
  // 1. Apply temperature
  let scaledLogits = applyTemperature(logits, config.temperature);

  // 2. Compute softmax to get original probabilities (after temperature)
  const originalProbs = softmax(scaledLogits);

  // 3. Apply top-k if enabled
  if (config.topK > 0) {
    scaledLogits = applyTopK(scaledLogits, config.topK);
  }

  // Compute probabilities after top-k
  let adjustedProbs = softmax(scaledLogits);

  // 4. Apply top-p if enabled
  if (config.topP < 1.0) {
    adjustedProbs = applyTopP(adjustedProbs, config.topP);
  }

  // 5. Re-normalize (applyTopP already re-normalizes, but ensure correctness)
  const sum = adjustedProbs.reduce((a, b) => a + b, 0);
  if (sum > 0 && Math.abs(sum - 1.0) > 1e-6) {
    adjustedProbs = adjustedProbs.map(p => p / sum);
  }

  // 6. Sample from the distribution using weighted random selection
  const r = Math.random();
  let cumulative = 0;
  let tokenId = adjustedProbs.length - 1; // fallback to last token
  for (let i = 0; i < adjustedProbs.length; i++) {
    cumulative += adjustedProbs[i];
    if (r < cumulative) {
      tokenId = i;
      break;
    }
  }

  return { tokenId, originalProbs, adjustedProbs };
}
