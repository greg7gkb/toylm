/**
 * Step-by-step inference pipeline with full trace capture for visualization.
 *
 * Wraps the transformer model and tokenizer to provide token-by-token
 * generation with detailed traces of every intermediate computation.
 */

import { TransformerModel } from '../model/transformer';
import { Tokenizer } from '../tokenizer/tokenizer';
import { SamplerConfig, DEFAULT_SAMPLER_CONFIG, sample, softmax } from './sampler';
import {
  PipelineTrace,
  PipelineStep,
  TokenizationStep,
  LogitsStep,
  SamplingStep,
  snapshotTensor,
} from '../types';
import { EOS_ID } from '../tokenizer/vocab';

export class InferencePipeline {
  private model: TransformerModel;
  private tokenizer: Tokenizer;

  constructor(model: TransformerModel, tokenizer: Tokenizer) {
    this.model = model;
    this.tokenizer = tokenizer;
  }

  /**
   * Generate one token with full trace.
   *
   * @param inputIds The current sequence of token IDs
   * @param samplerConfig Sampling configuration (temperature, top-k, top-p)
   * @returns A PipelineTrace containing all intermediate steps
   */
  generateToken(
    inputIds: number[],
    samplerConfig: SamplerConfig = DEFAULT_SAMPLER_CONFIG
  ): PipelineTrace {
    const steps: PipelineStep[] = [];

    // 1. Create a TokenizationStep from input IDs (decode them back to chars for visualization)
    const inputText = this.tokenizer.decode(inputIds);
    const tokenizationStep: TokenizationStep = {
      type: 'tokenization',
      tokens: inputIds.map(id => ({
        char: this.tokenizer.decode([id]),
        id,
      })),
      ids: inputIds.slice(),
    };
    steps.push(tokenizationStep);

    // 2. Run model.forward with trace=true to get logits and intermediate steps
    const { logits, steps: modelSteps } = this.model.forward(inputIds, true);

    // Add model steps to our steps array
    if (modelSteps) {
      steps.push(...modelSteps);
    }

    // 3. Take the logits for the LAST position only (logits row at index seqLen-1)
    const seqLen = inputIds.length;
    const lastPositionLogits: number[] = logits.getRow(seqLen - 1);

    // 4. Compute softmax to get probabilities for the LogitsStep
    const probs = softmax(lastPositionLogits);

    // 5. Create a LogitsStep with the top ~10 tokens by probability
    const topN = 10;
    const indexed = probs.map((prob, idx) => ({ prob, idx }));
    indexed.sort((a, b) => b.prob - a.prob);
    const topTokens = indexed.slice(0, topN).map(item => ({
      token: this.tokenizer.decode([item.idx]),
      id: item.idx,
      prob: item.prob,
    }));

    // Update the logits step that was already pushed by model.forward (last step of type 'logits')
    // or create a new one if none exists
    const existingLogitsIdx = steps.findIndex(s => s.type === 'logits');
    if (existingLogitsIdx >= 0) {
      (steps[existingLogitsIdx] as LogitsStep).topTokens = topTokens;
    } else {
      const logitsStep: LogitsStep = {
        type: 'logits',
        logits: snapshotTensor(logits, 'logits'),
        topTokens,
      };
      steps.push(logitsStep);
    }

    // 6. Run the sampler
    const sampleResult = sample(lastPositionLogits, samplerConfig);

    // 7. Create a SamplingStep
    const samplingStep: SamplingStep = {
      type: 'sampling',
      temperature: samplerConfig.temperature,
      topK: samplerConfig.topK,
      topP: samplerConfig.topP,
      originalProbs: sampleResult.originalProbs,
      adjustedProbs: sampleResult.adjustedProbs,
      sampledTokenId: sampleResult.tokenId,
      sampledToken: this.tokenizer.decode([sampleResult.tokenId]),
    };
    steps.push(samplingStep);

    // 8. Build and return the full PipelineTrace
    const outputToken = this.tokenizer.decode([sampleResult.tokenId]);

    return {
      inputText,
      inputIds: inputIds.slice(),
      steps,
      outputTokenId: sampleResult.tokenId,
      outputToken,
    };
  }

  /**
   * Generate multiple tokens as a generator.
   *
   * Yields one PipelineTrace per generated token. Stops after maxTokens
   * or when EOS is generated.
   *
   * @param prompt The text prompt to start generation from
   * @param maxTokens Maximum number of tokens to generate
   * @param samplerConfig Sampling configuration
   */
  *generate(
    prompt: string,
    maxTokens: number,
    samplerConfig: SamplerConfig = DEFAULT_SAMPLER_CONFIG
  ): Generator<PipelineTrace> {
    // 1. Encode the prompt to get initial input IDs
    let inputIds = this.tokenizer.encode(prompt);
    const seqLength = this.model.getConfig().seqLength;

    // 2. Loop up to maxTokens times
    for (let i = 0; i < maxTokens; i++) {
      // a. Truncate input IDs to model's seqLength if needed (take the last seqLength tokens)
      let truncatedIds = inputIds;
      if (inputIds.length > seqLength) {
        truncatedIds = inputIds.slice(inputIds.length - seqLength);
      }

      // b. Call generateToken
      const trace = this.generateToken(truncatedIds, samplerConfig);

      // c. Yield the trace
      yield trace;

      // d. Append the output token ID to input IDs
      inputIds.push(trace.outputTokenId);

      // e. If the output is EOS, stop
      if (trace.outputTokenId === EOS_ID) {
        break;
      }
    }
  }
}
