import React from 'react';
import { useInference } from '../../hooks/useInference';
import { SerializedModel, PipelineStep } from '../../../core/types';
import { PromptInput } from './PromptInput';
import { PipelineStepper } from './PipelineStepper';
import { GeneratedText } from './GeneratedText';
import { TokenizationViz } from './steps/TokenizationViz';
import { EmbeddingViz } from './steps/EmbeddingViz';
import { AttentionViz } from './steps/AttentionViz';
import { FeedForwardViz } from './steps/FeedForwardViz';
import { LayerNormViz } from './steps/LayerNormViz';
import { LogitsViz } from './steps/LogitsViz';
import { SamplingViz } from './steps/SamplingViz';

interface Props {
  serializedModel: SerializedModel | null;
}

export function InferencePanel({ serializedModel }: Props) {
  const inference = useInference();

  // Load model when serializedModel changes
  React.useEffect(() => {
    if (serializedModel) {
      inference.loadModel(serializedModel);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [serializedModel]);

  const currentTrace = inference.traces[inference.currentTraceIndex];
  const currentStep = currentTrace?.steps[inference.currentStepIndex];

  // Get token labels from the tokenization step for the attention visualization
  const tokenLabels = currentTrace?.steps
    .find((s): s is Extract<PipelineStep, { type: 'tokenization' }> => s.type === 'tokenization')
    ?.tokens.map((t) => t.char);

  // Extract the prompt text from the first trace's inputText field
  const promptText = inference.traces.length > 0 ? inference.traces[0].inputText : '';

  // Render the appropriate visualization for the current step
  function renderStep(step: PipelineStep) {
    switch (step.type) {
      case 'tokenization':
        return <TokenizationViz step={step} isActive />;
      case 'embedding':
        return <EmbeddingViz step={step} isActive />;
      case 'attention':
        return <AttentionViz step={step} isActive tokenLabels={tokenLabels} />;
      case 'feedforward':
        return <FeedForwardViz step={step} isActive />;
      case 'layernorm':
        return <LayerNormViz step={step} isActive />;
      case 'logits':
        return <LogitsViz step={step} isActive />;
      case 'sampling':
        return <SamplingViz step={step} isActive />;
      default:
        return null;
    }
  }

  // Human-readable label for the current step
  function getStepLabel(step?: PipelineStep): string {
    if (!step) return '';
    switch (step.type) {
      case 'tokenization':
        return 'Tokenization';
      case 'embedding':
        return 'Embedding + Positional Encoding';
      case 'attention':
        return `Attention (Layer ${step.layer}, Head ${step.head})`;
      case 'feedforward':
        return `Feed-Forward (Layer ${step.layer})`;
      case 'layernorm':
        return `Layer Norm (Layer ${step.layer}, ${step.position})`;
      case 'logits':
        return 'Output Logits';
      case 'sampling':
        return 'Token Sampling';
      default:
        return 'Unknown';
    }
  }

  if (!inference.modelLoaded) {
    return (
      <div className="card">
        <div className="card-content">
          No model loaded. Train a model first, then export it.
        </div>
      </div>
    );
  }

  return (
    <div className="split-panel">
      <div className="panel-sidebar" style={{ display: 'flex', flexDirection: 'column', gap: 0 }}>
        <PromptInput
          onGenerate={inference.generate}
          disabled={inference.isGenerating}
          samplerConfig={inference.samplerConfig}
          onSamplerConfigChange={inference.setSamplerConfig}
        />
        {inference.traces.length > 0 && (
          <GeneratedText
            prompt={promptText}
            generatedText={inference.generatedText}
            currentTokenIndex={inference.currentTraceIndex}
          />
        )}
      </div>
      <div className="panel-content" style={{ display: 'flex', flexDirection: 'column', gap: 0 }}>
        {inference.traces.length > 0 && (
          <>
            <PipelineStepper
              totalTraces={inference.traces.length}
              currentTraceIndex={inference.currentTraceIndex}
              totalSteps={currentTrace?.steps.length ?? 0}
              currentStepIndex={inference.currentStepIndex}
              onPrevStep={inference.prevStep}
              onNextStep={inference.nextStep}
              onSetTraceIndex={inference.setTraceIndex}
              onSetStepIndex={inference.setStepIndex}
              stepLabel={getStepLabel(currentStep)}
            />
            {currentStep && renderStep(currentStep)}
          </>
        )}
      </div>
    </div>
  );
}
