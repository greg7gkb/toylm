import { Tensor } from '../math/tensor';
import { matmul, add } from '../math/ops';
import { softmax, gelu } from '../math/activations';
import { ModelConfig } from '../model/config';
import { TransformerModel } from '../model/transformer';
import { Tokenizer } from '../tokenizer/tokenizer';
import { buildVocab } from '../tokenizer/vocab';
import { crossEntropyLoss, crossEntropyGradient } from './loss';
import {
  linearBackward,
  geluBackward,
  layerNormBackward,
  attentionBackward,
  embeddingBackward,
} from './gradients';
import { AdamW } from './optimizer';

/**
 * Trainer orchestrates the training loop for a TransformerModel.
 *
 * It handles:
 * - Building the tokenizer from the corpus
 * - Creating random training batches (sliding window over tokenized corpus)
 * - Forward pass, loss computation, backward pass, and parameter updates
 * - Sample generation for monitoring training progress
 */
export class Trainer {
  private model: TransformerModel;
  private optimizer: AdamW;
  private tokenizer: Tokenizer;
  private config: ModelConfig;
  private corpus: string;
  private corpusIds: number[];
  private running: boolean;

  constructor(corpus: string, config: ModelConfig) {
    this.corpus = corpus;
    this.config = config;

    // Build tokenizer from corpus
    const vocab = buildVocab(corpus);

    // Override vocabSize in config to match the corpus vocabulary
    this.config = { ...config, vocabSize: vocab.size };

    this.tokenizer = new Tokenizer(vocab);
    this.corpusIds = this.tokenizer.encode(corpus);

    // Create model with the updated config
    this.model = new TransformerModel(this.config);

    // Create optimizer
    this.optimizer = new AdamW(this.model.getParams(), 0.001);

    this.running = false;
  }

  /**
   * Run one training step on a random batch from the corpus.
   *
   * Steps:
   * 1. Sample a random sequence from the corpus
   * 2. Forward pass to get logits (manual, to capture intermediates)
   * 3. Compute cross-entropy loss
   * 4. Compute gradient of loss w.r.t. logits
   * 5. Backpropagate through the entire model
   * 6. Update parameters via AdamW
   *
   * @returns The loss value for this step
   */
  trainStep(): number {
    const { inputIds, targetIds } = this.prepareBatch();

    // ---- Forward pass (manual, capturing intermediates for backprop) ----
    const seqLen = inputIds.length;

    // 1. Token embedding
    const tokenEmb = this.model.tokenEmbedding.forward(inputIds);

    // 2. Positional encoding
    const posEnc = this.model.positionalEncoding.forward(seqLen);

    // 3. Combine embeddings
    const embedded = add(tokenEmb, posEnc);

    // 4. Pass through transformer blocks, saving inputs for backward pass
    const blockInputs: Tensor[] = [];
    let x = embedded;

    for (let i = 0; i < this.model.layers.length; i++) {
      blockInputs.push(x);
      const block = this.model.layers[i];

      // Pre-LN attention: x = x + attention(ln1(x))
      const normed1 = block.ln1.forward(x);
      const attnOut = block.attention.forward(normed1);
      x = add(x, attnOut);

      // Pre-LN FFN: x = x + ffn(ln2(x))
      const normed2 = block.ln2.forward(x);
      const ffnLinear1 = add(matmul(normed2, block.ffn.W1), block.ffn.b1);
      const ffnHidden = gelu(ffnLinear1);
      const ffnOut = add(matmul(ffnHidden, block.ffn.W2), block.ffn.b2);
      x = add(x, ffnOut);
    }

    // 5. Final layer norm
    const preNormFinal = x;
    const normedFinal = this.model.finalNorm.forward(x);

    // 6. Output projection
    const logits = matmul(normedFinal, this.model.outputProjection);

    // ---- Compute loss ----
    const loss = crossEntropyLoss(logits, targetIds);

    // ---- Backward pass ----
    const gradients = new Map<Tensor, Tensor>();

    // Gradient of loss w.r.t. logits
    const dLogits = crossEntropyGradient(logits, targetIds);

    // Backward through output projection: logits = normedFinal @ outputProjection
    const { dX: dNormedFinal, dW: dOutputProjection } = linearBackward(
      dLogits,
      normedFinal,
      this.model.outputProjection
    );
    gradients.set(this.model.outputProjection, dOutputProjection);

    // Backward through final layer norm
    const { dX: dPreNormFinal, dGamma: dFinalGamma, dBeta: dFinalBeta } =
      layerNormBackward(dNormedFinal, preNormFinal, this.model.finalNorm.gamma);
    gradients.set(this.model.finalNorm.gamma, dFinalGamma);
    gradients.set(this.model.finalNorm.beta, dFinalBeta);

    // Backward through transformer blocks in reverse order
    let dX = dPreNormFinal;

    for (let i = this.model.layers.length - 1; i >= 0; i--) {
      const block = this.model.layers[i];
      const blockInput = blockInputs[i];

      // Redo forward to get intermediates needed for backward
      const normed1 = block.ln1.forward(blockInput);
      const attnOut = block.attention.forward(normed1);
      const afterAttn = add(blockInput, attnOut);

      const normed2 = block.ln2.forward(afterAttn);
      const ffnLinear1 = add(matmul(normed2, block.ffn.W1), block.ffn.b1);
      const ffnPreGelu = ffnLinear1;
      const ffnHidden = gelu(ffnLinear1);

      // --- FFN residual backward ---
      // x_out = afterAttn + ffnOut
      // Residual: dFFNOut = dX, and dAfterAttn accumulates dX too
      const dFFNOut = dX;

      // Backward through FFN output linear: ffnOut = ffnHidden @ W2 + b2
      const { dX: dFFNHidden, dW: dW2, dB: dB2 } = linearBackward(
        dFFNOut,
        ffnHidden,
        block.ffn.W2
      );
      gradients.set(block.ffn.W2, dW2);
      gradients.set(block.ffn.b2, dB2);

      // Backward through GELU
      const dFFNPreGelu = geluBackward(dFFNHidden, ffnPreGelu);

      // Backward through FFN input linear: ffnLinear1 = normed2 @ W1 + b1
      const { dX: dNormed2, dW: dW1, dB: dB1 } = linearBackward(
        dFFNPreGelu,
        normed2,
        block.ffn.W1
      );
      gradients.set(block.ffn.W1, dW1);
      gradients.set(block.ffn.b1, dB1);

      // Backward through ln2
      const {
        dX: dAfterAttnFromFFN,
        dGamma: dLn2Gamma,
        dBeta: dLn2Beta,
      } = layerNormBackward(dNormed2, afterAttn, block.ln2.gamma);
      gradients.set(block.ln2.gamma, dLn2Gamma);
      gradients.set(block.ln2.beta, dLn2Beta);

      // Add residual gradient
      const dAfterAttn = addTensors(dX, dAfterAttnFromFFN);

      // --- Attention residual backward ---
      const dAttnOut = dAfterAttn;

      // Backward through attention
      const { dX: dNormed1, dWq, dWk, dWv, dWo } = attentionBackward(
        dAttnOut,
        normed1,
        block.attention.Wq,
        block.attention.Wk,
        block.attention.Wv,
        block.attention.Wo,
        block.attention.numHeads
      );
      gradients.set(block.attention.Wq, dWq);
      gradients.set(block.attention.Wk, dWk);
      gradients.set(block.attention.Wv, dWv);
      gradients.set(block.attention.Wo, dWo);

      // Backward through ln1
      const {
        dX: dBlockInputFromAttn,
        dGamma: dLn1Gamma,
        dBeta: dLn1Beta,
      } = layerNormBackward(dNormed1, blockInput, block.ln1.gamma);
      gradients.set(block.ln1.gamma, dLn1Gamma);
      gradients.set(block.ln1.beta, dLn1Beta);

      // Add residual gradient
      dX = addTensors(dAfterAttn, dBlockInputFromAttn);
    }

    // Backward through embedding
    const dEmbWeights = embeddingBackward(
      dX,
      inputIds,
      this.config.vocabSize
    );
    gradients.set(this.model.tokenEmbedding.weights, dEmbWeights);

    // ---- Update parameters ----
    this.optimizer.update(gradients);

    return loss;
  }

  /**
   * Generate a sample from the model for monitoring training progress.
   *
   * Uses greedy decoding (argmax) for simplicity.
   *
   * @param maxLen Maximum number of tokens to generate (default 50)
   * @returns Generated text string
   */
  generateSample(maxLen: number = 50): string {
    // Start with a random short seed from the corpus
    const seedLen = Math.min(3, this.corpusIds.length);
    const seedStart = Math.floor(
      Math.random() * Math.max(1, this.corpusIds.length - seedLen)
    );
    let currentIds = this.corpusIds.slice(seedStart, seedStart + seedLen);

    for (let t = 0; t < maxLen; t++) {
      // Truncate to seqLength if needed
      const inputIds = currentIds.slice(
        Math.max(0, currentIds.length - this.config.seqLength)
      );

      const { logits } = this.model.forward(inputIds);

      // Get the last row of logits (next-token prediction)
      const lastRow = logits.slice(logits.rows - 1, logits.rows);
      const probs = softmax(lastRow);

      // Greedy decoding: pick the token with highest probability
      let maxProb = -Infinity;
      let maxId = 0;
      for (let i = 0; i < probs.cols; i++) {
        if (probs.data[i] > maxProb) {
          maxProb = probs.data[i];
          maxId = i;
        }
      }

      currentIds.push(maxId);
    }

    return this.tokenizer.decodeClean(currentIds);
  }

  /** Get the model instance. */
  getModel(): TransformerModel {
    return this.model;
  }

  /** Get the tokenizer instance. */
  getTokenizer(): Tokenizer {
    return this.tokenizer;
  }

  /** Get the current learning rate from the optimizer. */
  getLearningRate(): number {
    return this.optimizer.getLearningRate();
  }

  /** Set the learning rate on the optimizer. */
  setLearningRate(lr: number): void {
    this.optimizer.setLearningRate(lr);
  }

  /**
   * Prepare a training batch by sampling a random window from the corpus.
   *
   * Input is sequence[0..len-1], target is sequence[1..len].
   */
  private prepareBatch(): { inputIds: number[]; targetIds: number[] } {
    const seqLength = this.config.seqLength;

    // Need at least seqLength + 1 tokens for input + target
    const maxStart = Math.max(0, this.corpusIds.length - seqLength - 1);
    const start = Math.floor(Math.random() * (maxStart + 1));
    const end = Math.min(start + seqLength + 1, this.corpusIds.length);

    const sequence = this.corpusIds.slice(start, end);

    const inputIds = sequence.slice(0, sequence.length - 1);
    const targetIds = sequence.slice(1);

    return { inputIds, targetIds };
  }
}

// ---- Helpers ----

/** Element-wise addition of two tensors (returns new tensor). */
function addTensors(a: Tensor, b: Tensor): Tensor {
  const data = new Float32Array(a.data.length);
  for (let i = 0; i < data.length; i++) {
    data[i] = a.data[i] + b.data[i];
  }
  return new Tensor(a.rows, a.cols, data);
}
