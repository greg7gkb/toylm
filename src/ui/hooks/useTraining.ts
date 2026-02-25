import { useState, useCallback, useRef, useEffect } from 'react';
import { ModelConfig, DEFAULT_CONFIG } from '../../core/model/config';
import { TrainerCommand, TrainerEvent, TrainingSnapshot, SerializedModel } from '../../core/types';

export interface TrainingState {
  status: 'idle' | 'ready' | 'training' | 'paused' | 'done';
  snapshots: TrainingSnapshot[];
  config: ModelConfig;
  error: string | null;
}

export function useTraining() {
  const workerRef = useRef<Worker | null>(null);
  const [state, setState] = useState<TrainingState>({
    status: 'idle',
    snapshots: [],
    config: DEFAULT_CONFIG,
    error: null,
  });
  const [serializedModel, setSerializedModel] = useState<SerializedModel | null>(null);

  // Initialize worker on mount
  useEffect(() => {
    const worker = new Worker(
      new URL('../../core/training/worker.ts', import.meta.url),
      { type: 'module' }
    );
    workerRef.current = worker;

    worker.onmessage = (e: MessageEvent<TrainerEvent>) => {
      const event = e.data;
      switch (event.type) {
        case 'snapshot':
          setState(prev => ({
            ...prev,
            snapshots: [...prev.snapshots, event.data],
          }));
          break;
        case 'status':
          setState(prev => ({ ...prev, status: event.status }));
          break;
        case 'weights':
          setSerializedModel(event.data);
          break;
        case 'error':
          setState(prev => ({ ...prev, error: event.message }));
          break;
      }
    };

    return () => worker.terminate();
  }, []);

  const sendCommand = useCallback((cmd: TrainerCommand) => {
    workerRef.current?.postMessage(cmd);
  }, []);

  const init = useCallback((corpus: string, config: ModelConfig) => {
    setState(prev => ({ ...prev, config, snapshots: [], error: null }));
    sendCommand({ type: 'init', corpus, config });
  }, [sendCommand]);

  const start = useCallback(() => sendCommand({ type: 'start' }), [sendCommand]);
  const pause = useCallback(() => sendCommand({ type: 'pause' }), [sendCommand]);
  const reset = useCallback(() => {
    setState(prev => ({ ...prev, status: 'idle', snapshots: [], error: null }));
    sendCommand({ type: 'reset' });
  }, [sendCommand]);
  const getWeights = useCallback(() => sendCommand({ type: 'getWeights' }), [sendCommand]);
  const setConfig = useCallback((config: ModelConfig) => {
    setState(prev => ({ ...prev, config }));
    sendCommand({ type: 'setConfig', config });
  }, [sendCommand]);

  const setLearningRate = useCallback((lr: number) => {
    sendCommand({ type: 'setLearningRate', lr });
  }, [sendCommand]);

  return {
    ...state,
    serializedModel,
    init,
    start,
    pause,
    reset,
    getWeights,
    setConfig,
    setLearningRate,
  };
}
