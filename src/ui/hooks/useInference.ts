import { useState, useCallback, useRef } from 'react';
import { InferencePipeline } from '../../core/inference/pipeline';
import { SamplerConfig, DEFAULT_SAMPLER_CONFIG } from '../../core/inference/sampler';
import { PipelineTrace, SerializedModel } from '../../core/types';
import { TransformerModel } from '../../core/model/transformer';
import { Tokenizer } from '../../core/tokenizer/tokenizer';
import { ModelConfig } from '../../core/model/config';

export interface InferenceState {
  traces: PipelineTrace[];          // All traces (one per generated token)
  currentTraceIndex: number;        // Which token's trace we're viewing
  currentStepIndex: number;         // Which step within that trace
  generatedText: string;            // Accumulated generated text
  isGenerating: boolean;
  samplerConfig: SamplerConfig;
  modelLoaded: boolean;
}

export function useInference() {
  const pipelineRef = useRef<InferencePipeline | null>(null);
  const [state, setState] = useState<InferenceState>({
    traces: [],
    currentTraceIndex: 0,
    currentStepIndex: 0,
    generatedText: '',
    isGenerating: false,
    samplerConfig: { ...DEFAULT_SAMPLER_CONFIG },
    modelLoaded: false,
  });

  // Load model from serialized weights
  const loadModel = useCallback((serialized: SerializedModel) => {
    // Reconstruct the model from serialized data
    const config: ModelConfig = serialized.config;
    const model = new TransformerModel(config);

    // Load weights
    const params = model.getParams();
    for (const p of params) {
      const saved = serialized.weights[p.name];
      if (saved) {
        const data = new Float32Array(saved.data);
        for (let i = 0; i < data.length; i++) {
          p.tensor.data[i] = data[i];
        }
      }
    }

    // Reconstruct tokenizer
    const charToId = new Map(serialized.vocab.charToId);
    const idToChar = new Map(serialized.vocab.idToChar);
    const vocab = { charToId, idToChar, size: charToId.size };
    const tokenizer = new Tokenizer(vocab);

    pipelineRef.current = new InferencePipeline(model, tokenizer);
    setState(prev => ({ ...prev, modelLoaded: true }));
  }, []);

  // Generate text from prompt
  const generate = useCallback((prompt: string, maxTokens: number = 50) => {
    if (!pipelineRef.current) return;

    setState(prev => ({ ...prev, isGenerating: true, traces: [], generatedText: '', currentTraceIndex: 0, currentStepIndex: 0 }));

    const pipeline = pipelineRef.current;
    const traces: PipelineTrace[] = [];
    let text = '';

    // Run generation synchronously (it's fast at this scale)
    for (const trace of pipeline.generate(prompt, maxTokens, state.samplerConfig)) {
      traces.push(trace);
      text += trace.outputToken;
    }

    setState(prev => ({
      ...prev,
      traces,
      generatedText: text,
      isGenerating: false,
      currentTraceIndex: 0,
      currentStepIndex: 0,
    }));
  }, [state.samplerConfig]);

  // Navigation
  const setTraceIndex = useCallback((idx: number) => {
    setState(prev => ({
      ...prev,
      currentTraceIndex: Math.max(0, Math.min(idx, prev.traces.length - 1)),
      currentStepIndex: 0,
    }));
  }, []);

  const setStepIndex = useCallback((idx: number) => {
    setState(prev => {
      const trace = prev.traces[prev.currentTraceIndex];
      if (!trace) return prev;
      return {
        ...prev,
        currentStepIndex: Math.max(0, Math.min(idx, trace.steps.length - 1)),
      };
    });
  }, []);

  const nextStep = useCallback(() => {
    setState(prev => {
      const trace = prev.traces[prev.currentTraceIndex];
      if (!trace) return prev;
      if (prev.currentStepIndex < trace.steps.length - 1) {
        return { ...prev, currentStepIndex: prev.currentStepIndex + 1 };
      }
      // Move to next trace
      if (prev.currentTraceIndex < prev.traces.length - 1) {
        return { ...prev, currentTraceIndex: prev.currentTraceIndex + 1, currentStepIndex: 0 };
      }
      return prev;
    });
  }, []);

  const prevStep = useCallback(() => {
    setState(prev => {
      if (prev.currentStepIndex > 0) {
        return { ...prev, currentStepIndex: prev.currentStepIndex - 1 };
      }
      // Move to previous trace
      if (prev.currentTraceIndex > 0) {
        const prevTrace = prev.traces[prev.currentTraceIndex - 1];
        return {
          ...prev,
          currentTraceIndex: prev.currentTraceIndex - 1,
          currentStepIndex: prevTrace ? prevTrace.steps.length - 1 : 0,
        };
      }
      return prev;
    });
  }, []);

  const setSamplerConfig = useCallback((config: Partial<SamplerConfig>) => {
    setState(prev => ({
      ...prev,
      samplerConfig: { ...prev.samplerConfig, ...config },
    }));
  }, []);

  return {
    ...state,
    loadModel,
    generate,
    setTraceIndex,
    setStepIndex,
    nextStep,
    prevStep,
    setSamplerConfig,
  };
}
