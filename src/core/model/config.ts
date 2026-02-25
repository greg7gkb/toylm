export interface ModelConfig {
  vocabSize: number;
  seqLength: number;       // max sequence length (default 64)
  embeddingDim: number;    // default 32
  numHeads: number;        // default 2
  numLayers: number;       // default 2
  ffnHiddenDim: number;    // default 128
  dropoutRate: number;     // default 0 (no dropout for simplicity)
}

export const DEFAULT_CONFIG: ModelConfig = {
  vocabSize: 100,
  seqLength: 64,
  embeddingDim: 32,
  numHeads: 2,
  numLayers: 2,
  ffnHiddenDim: 128,
  dropoutRate: 0,
};
