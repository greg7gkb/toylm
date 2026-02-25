import { LayerNormStep } from '../../../../core/types';
import { TensorDisplay } from '../../shared/TensorDisplay';
import { VectorBar } from '../../shared/VectorBar';
import { StepCard } from '../../shared/StepCard';

interface Props {
  step: LayerNormStep;
  isActive?: boolean;
}

const POSITION_LABELS: Record<string, string> = {
  'pre-attention': 'Pre-Attention',
  'pre-ffn': 'Pre-FFN',
};

export function LayerNormViz({ step, isActive }: Props) {
  const inputData = step.input.data;
  const outputData = step.output.data;

  // Extract the last row from each for the VectorBar comparison
  const lastInputRow = inputData.length > 0 ? inputData[inputData.length - 1] : [];
  const lastOutputRow = outputData.length > 0 ? outputData[outputData.length - 1] : [];

  const dimLabels = lastInputRow.map((_, i) => `d${i}`);
  const showBarLabels = lastInputRow.length <= 32;

  return (
    <StepCard
      title="Layer Normalization"
      description="Layer normalization stabilizes training by re-centering and re-scaling each token's representation to have zero mean and unit variance: LN(x) = gamma * (x - mean) / sqrt(var + eps) + beta. Applied before attention and before the feed-forward network in each transformer layer."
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
        Layer {step.layer}, {POSITION_LABELS[step.position] ?? step.position}
      </div>

      {/* Side-by-side heatmaps */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: 16,
          marginBottom: 20,
        }}
      >
        <TensorDisplay
          data={inputData}
          label={`Input ${formatShape(step.input.shape)}`}
          colorScheme="diverging"
          width={340}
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
          data={outputData}
          label={`Output ${formatShape(step.output.shape)}`}
          colorScheme="diverging"
          width={340}
          height={180}
        />
      </div>

      {/* Last-row comparison bar charts */}
      {lastInputRow.length > 0 && (
        <div>
          <div
            style={{
              fontWeight: 600,
              fontSize: 13,
              marginBottom: 8,
              color: 'var(--text-secondary)',
            }}
          >
            Last position vector (before vs. after)
          </div>
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              gap: 16,
            }}
          >
            <div>
              <div
                style={{
                  fontSize: '0.75rem',
                  color: 'var(--text-muted)',
                  marginBottom: 4,
                }}
              >
                Input
              </div>
              <div className="bar-chart">
                <VectorBar
                  data={lastInputRow}
                  labels={dimLabels}
                  width={340}
                  height={140}
                  color="#4361ee"
                  showLabels={showBarLabels}
                />
              </div>
            </div>
            <div>
              <div
                style={{
                  fontSize: '0.75rem',
                  color: 'var(--text-muted)',
                  marginBottom: 4,
                }}
              >
                Output (normalized)
              </div>
              <div className="bar-chart">
                <VectorBar
                  data={lastOutputRow}
                  labels={dimLabels}
                  width={340}
                  height={140}
                  color="#2ec4b6"
                  showLabels={showBarLabels}
                />
              </div>
            </div>
          </div>
        </div>
      )}
    </StepCard>
  );
}

function formatShape(shape: [number, number]): string {
  return `[${shape[0]}, ${shape[1]}]`;
}
