import { Tensor } from './math/tensor';
import { ModelConfig } from './model/config';

// Snapshot of a tensor for serialization/visualization
export interface TensorSnapshot {
  label: string;
  shape: [number, number];
  data: number[][]; // Full data as nested arrays
}

export function snapshotTensor(t: Tensor, label: string): TensorSnapshot {
  return { label, shape: t.shape, data: t.toArray() };
}

// Pipeline step types for inference visualization
export interface TokenizationStep {
  type: 'tokenization';
  tokens: Array<{ char: string; id: number }>;
  ids: number[];
}

export interface EmbeddingStep {
  type: 'embedding';
  tokenEmbeddings: TensorSnapshot;
  positionalEncoding: TensorSnapshot;
  combined: TensorSnapshot;
}

export interface AttentionStep {
  type: 'attention';
  layer: number;
  head: number;
  Q: TensorSnapshot;
  K: TensorSnapshot;
  V: TensorSnapshot;
  scores: TensorSnapshot;        // pre-softmax attention scores
  weights: TensorSnapshot;       // post-softmax attention weights
  output: TensorSnapshot;        // attention output
}

export interface FeedForwardStep {
  type: 'feedforward';
  layer: number;
  input: TensorSnapshot;
  hidden: TensorSnapshot;        // after first linear + gelu
  output: TensorSnapshot;        // after second linear
}

export interface LayerNormStep {
  type: 'layernorm';
  layer: number;
  position: 'pre-attention' | 'pre-ffn';
  input: TensorSnapshot;
  output: TensorSnapshot;
}

export interface LogitsStep {
  type: 'logits';
  logits: TensorSnapshot;        // raw logits [1, vocabSize]
  topTokens: Array<{ token: string; id: number; prob: number }>;
}

export interface SamplingStep {
  type: 'sampling';
  temperature: number;
  topK: number;
  topP: number;
  originalProbs: number[];        // full probability distribution
  adjustedProbs: number[];        // after temperature/top-k/top-p
  sampledTokenId: number;
  sampledToken: string;
}

export type PipelineStep =
  | TokenizationStep
  | EmbeddingStep
  | AttentionStep
  | FeedForwardStep
  | LayerNormStep
  | LogitsStep
  | SamplingStep;

// Full trace for one token generation
export interface PipelineTrace {
  inputText: string;
  inputIds: number[];
  steps: PipelineStep[];
  outputTokenId: number;
  outputToken: string;
}

// Training types
export interface TrainingSnapshot {
  epoch: number;
  step: number;
  loss: number;
  sampleOutput: string;
  learningRate: number;
}

// Worker message protocol
export type TrainerCommand =
  | { type: 'init'; corpus: string; config: ModelConfig }
  | { type: 'start' }
  | { type: 'pause' }
  | { type: 'reset' }
  | { type: 'getWeights' }
  | { type: 'setConfig'; config: ModelConfig }
  | { type: 'setLearningRate'; lr: number };

export type TrainerEvent =
  | { type: 'snapshot'; data: TrainingSnapshot }
  | { type: 'weights'; data: SerializedModel }
  | { type: 'status'; status: 'training' | 'paused' | 'idle' | 'ready' | 'done' }
  | { type: 'error'; message: string };

export interface SerializedModel {
  config: ModelConfig;
  vocab: { charToId: [string, number][]; idToChar: [number, string][] };
  weights: { [key: string]: { shape: [number, number]; data: number[] } };
}
