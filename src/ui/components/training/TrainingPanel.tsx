import React, { useState, useCallback } from 'react';
import { useTraining } from '../../hooks/useTraining';
import { ModelConfigPanel } from './ModelConfigPanel';
import { CorpusEditor } from './CorpusEditor';
import { TrainingControls } from './TrainingControls';
import { LossCurve } from './LossCurve';
import { SampleOutput } from './SampleOutput';

interface Props {
  onModelReady: (serializedModel: any) => void;
}

export function TrainingPanel({ onModelReady }: Props) {
  const training = useTraining();
  const [corpus, setCorpus] = useState<string>('');
  const [corpusLoaded, setCorpusLoaded] = useState(false);

  // Load default corpus on mount
  React.useEffect(() => {
    fetch('/corpus/nursery-rhymes.txt')
      .then((r) => r.text())
      .then((text) => {
        setCorpus(text);
        setCorpusLoaded(true);
      })
      .catch(() => {
        // If fetch fails, leave corpus empty for manual input
        setCorpusLoaded(true);
      });
  }, []);

  const handleInit = useCallback(() => {
    training.init(corpus, training.config);
  }, [corpus, training]);

  const handleExport = useCallback(() => {
    training.getWeights();
  }, [training]);

  // Watch for serialized model and pass to parent
  React.useEffect(() => {
    if (training.serializedModel) {
      onModelReady(training.serializedModel);
    }
  }, [training.serializedModel, onModelReady]);

  const configLocked = training.status !== 'idle';
  const latestSnapshot = training.snapshots[training.snapshots.length - 1];

  return (
    <div className="split-panel">
      <div className="panel-sidebar" style={{ display: 'flex', flexDirection: 'column', gap: '0' }}>
        <ModelConfigPanel
          config={training.config}
          onChange={training.setConfig}
          disabled={configLocked}
        />
        <CorpusEditor
          corpus={corpus}
          onChange={setCorpus}
          disabled={configLocked}
        />
        <TrainingControls
          status={training.status}
          onInit={handleInit}
          onStart={training.start}
          onPause={training.pause}
          onReset={training.reset}
          onExport={handleExport}
          learningRate={latestSnapshot?.learningRate ?? 0.001}
          onLearningRateChange={training.setLearningRate}
          currentStep={latestSnapshot?.step ?? 0}
          currentLoss={latestSnapshot?.loss ?? null}
        />
      </div>
      <div className="panel-content" style={{ display: 'flex', flexDirection: 'column', gap: '0' }}>
        <LossCurve snapshots={training.snapshots} />
        <SampleOutput snapshots={training.snapshots} />
        {training.error && (
          <div
            className="card"
            style={{
              borderColor: 'var(--accent-danger)',
              color: 'var(--accent-danger)',
            }}
          >
            {training.error}
          </div>
        )}
      </div>
    </div>
  );
}
