/**
 * Web Worker script that runs the training loop off the main thread.
 *
 * Communication uses the TrainerCommand / TrainerEvent protocol defined in
 * `../types.ts`.  The main thread sends commands (init, start, pause, reset,
 * getWeights, setConfig) and the worker posts back status updates, training
 * snapshots, and serialized model weights.
 */
import { Trainer } from './trainer';
import { TrainerCommand, TrainerEvent, SerializedModel } from '../types';
import { ModelConfig } from '../model/config';

// Narrow the global scope type for `self` to the Worker context.
declare const self: DedicatedWorkerGlobalScope;

let trainer: Trainer | null = null;
let running = false;
let config: ModelConfig | null = null;
let corpus: string | null = null;

/** Post a TrainerEvent to the main thread. */
function postEvent(event: TrainerEvent): void {
  self.postMessage(event);
}

/**
 * Serialize the current model weights, config, and vocabulary so the main
 * thread can persist or inspect them without touching the model directly.
 */
function serializeModel(): SerializedModel {
  const model = trainer!.getModel();
  const tokenizer = trainer!.getTokenizer();
  const params = model.getParams();

  const weights: SerializedModel['weights'] = {};
  for (const p of params) {
    weights[p.name] = {
      shape: p.tensor.shape,
      data: Array.from(p.tensor.data),
    };
  }

  // Serialize vocab maps to transferable arrays of tuples
  const vocab = tokenizer.vocab;
  const charToId = Array.from(vocab.charToId.entries());
  const idToChar = Array.from(vocab.idToChar.entries());

  return {
    config: model.getConfig(),
    vocab: { charToId, idToChar },
    weights,
  };
}

/**
 * Main training loop.  Runs steps continuously while `running` is true,
 * posting snapshots every 5 steps.  Yields control between steps so that
 * incoming messages (pause, reset, etc.) can be processed.
 */
async function trainLoop(): Promise<void> {
  if (!trainer) return;

  let epoch = 0;
  let step = 0;
  const stepsPerEpoch = 50; // Arbitrary epoch boundary for reporting

  while (running) {
    const loss = trainer.trainStep();
    step++;

    if (step % stepsPerEpoch === 0) {
      epoch++;
    }

    // Post a training snapshot every 5 steps
    if (step % 5 === 0) {
      const sampleOutput = trainer.generateSample(100);
      postEvent({
        type: 'snapshot',
        data: {
          epoch,
          step,
          loss,
          sampleOutput,
          learningRate: trainer.getLearningRate(),
        },
      });
    }

    // Yield to the event loop so incoming messages can be processed
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }
}

/**
 * Handle commands from the main thread.
 */
self.onmessage = (e: MessageEvent<TrainerCommand>): void => {
  const cmd = e.data;

  switch (cmd.type) {
    case 'init':
      corpus = cmd.corpus;
      config = cmd.config;
      trainer = new Trainer(corpus, config);
      running = false;
      postEvent({ type: 'status', status: 'ready' });
      break;

    case 'start':
      if (!trainer) {
        postEvent({ type: 'error', message: 'Model not initialized' });
        return;
      }
      running = true;
      postEvent({ type: 'status', status: 'training' });
      trainLoop();
      break;

    case 'pause':
      running = false;
      postEvent({ type: 'status', status: 'paused' });
      break;

    case 'reset':
      running = false;
      if (config && corpus) {
        trainer = new Trainer(corpus, config);
        postEvent({ type: 'status', status: 'idle' });
      } else {
        postEvent({
          type: 'error',
          message: 'Cannot reset: model was never initialized',
        });
      }
      break;

    case 'getWeights':
      if (trainer) {
        postEvent({ type: 'weights', data: serializeModel() });
      } else {
        postEvent({
          type: 'error',
          message: 'Cannot get weights: model not initialized',
        });
      }
      break;

    case 'setConfig':
      config = cmd.config;
      break;

    case 'setLearningRate':
      if (trainer) {
        trainer.setLearningRate(cmd.lr);
      }
      break;
  }
};
