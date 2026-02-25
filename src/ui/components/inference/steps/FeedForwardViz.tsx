import { FeedForwardStep } from '../../../../core/types';
import { TensorDisplay } from '../../shared/TensorDisplay';
import { StepCard } from '../../shared/StepCard';

interface Props {
  step: FeedForwardStep;
  isActive?: boolean;
}

export function FeedForwardViz({ step, isActive }: Props) {
  return (
    <StepCard
      title="Feed-Forward Network"
      description="The position-wise feed-forward sub-layer applies two linear transformations with a GELU activation in between: FFN(x) = W2 * GELU(W1 * x + b1) + b2. The hidden dimension is typically 4x the model dimension, allowing the network to learn richer intermediate representations before projecting back down."
      isActive={isActive}
    >
      <div
        style={{
          fontSize: '0.82rem',
          color: 'var(--text-secondary)',
          marginBottom: 12,
          fontFamily: 'var(--font-mono)',
        }}
      >
        Layer {step.layer}
      </div>

      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: 12,
          alignItems: 'flex-start',
        }}
      >
        <TensorDisplay
          data={step.input.data}
          label={`Input ${formatShape(step.input.shape)}`}
          colorScheme="diverging"
          width={260}
          height={180}
        />

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            fontSize: '1.1rem',
            color: 'var(--text-muted)',
            fontWeight: 700,
            paddingTop: 90,
          }}
        >
          {'\u2192'}
        </div>

        <TensorDisplay
          data={step.hidden.data}
          label={`Hidden (GELU) ${formatShape(step.hidden.shape)}`}
          colorScheme="diverging"
          width={260}
          height={180}
        />

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            fontSize: '1.1rem',
            color: 'var(--text-muted)',
            fontWeight: 700,
            paddingTop: 90,
          }}
        >
          {'\u2192'}
        </div>

        <TensorDisplay
          data={step.output.data}
          label={`Output ${formatShape(step.output.shape)}`}
          colorScheme="diverging"
          width={260}
          height={180}
        />
      </div>
    </StepCard>
  );
}

function formatShape(shape: [number, number]): string {
  return `[${shape[0]}, ${shape[1]}]`;
}
