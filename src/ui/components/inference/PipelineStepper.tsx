import { useState, useEffect, useRef } from 'react';

interface Props {
  totalTraces: number;
  currentTraceIndex: number;
  totalSteps: number;
  currentStepIndex: number;
  onPrevStep: () => void;
  onNextStep: () => void;
  onSetTraceIndex: (idx: number) => void;
  onSetStepIndex: (idx: number) => void;
  stepLabel: string;
}

export function PipelineStepper({
  totalTraces,
  currentTraceIndex,
  totalSteps,
  currentStepIndex,
  onPrevStep,
  onNextStep,
  onSetTraceIndex,
  onSetStepIndex,
  stepLabel,
}: Props) {
  const [autoplay, setAutoplay] = useState(false);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Compute overall progress
  const totalAllSteps = totalTraces * totalSteps;
  const currentOverall = currentTraceIndex * totalSteps + currentStepIndex;
  const progressPct = totalAllSteps > 0 ? ((currentOverall + 1) / totalAllSteps) * 100 : 0;

  // Check if we're at the very end
  const isAtEnd = currentTraceIndex === totalTraces - 1 && currentStepIndex === totalSteps - 1;

  // Autoplay logic
  useEffect(() => {
    if (autoplay) {
      intervalRef.current = setInterval(() => {
        onNextStep();
      }, 1000);
    }
    return () => {
      if (intervalRef.current !== null) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [autoplay, onNextStep]);

  // Stop autoplay when reaching the end
  useEffect(() => {
    if (autoplay && isAtEnd) {
      setAutoplay(false);
    }
  }, [autoplay, isAtEnd]);

  return (
    <div className="card" style={{ padding: '0.75rem 1.25rem' }}>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 16,
          flexWrap: 'wrap',
        }}
      >
        {/* Token selector */}
        <div className="step-nav">
          <button
            className="btn"
            onClick={() => onSetTraceIndex(currentTraceIndex - 1)}
            disabled={currentTraceIndex === 0}
            style={{ padding: '0.3rem 0.6rem', fontSize: '0.8rem' }}
          >
            &lt;
          </button>
          <span className="step-label">
            Token {currentTraceIndex + 1}/{totalTraces}
          </span>
          <button
            className="btn"
            onClick={() => onSetTraceIndex(currentTraceIndex + 1)}
            disabled={currentTraceIndex >= totalTraces - 1}
            style={{ padding: '0.3rem 0.6rem', fontSize: '0.8rem' }}
          >
            &gt;
          </button>
        </div>

        {/* Step selector */}
        <div className="step-nav">
          <button
            className="btn"
            onClick={() => onSetStepIndex(currentStepIndex - 1)}
            disabled={currentStepIndex === 0}
            style={{ padding: '0.3rem 0.6rem', fontSize: '0.8rem' }}
          >
            &lt;
          </button>
          <span className="step-label" style={{ minWidth: 160 }}>
            Step {currentStepIndex + 1}/{totalSteps}
          </span>
          <button
            className="btn"
            onClick={() => onSetStepIndex(currentStepIndex + 1)}
            disabled={currentStepIndex >= totalSteps - 1}
            style={{ padding: '0.3rem 0.6rem', fontSize: '0.8rem' }}
          >
            &gt;
          </button>
        </div>

        {/* Prev / Next / Autoplay */}
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          <button className="btn" onClick={onPrevStep} style={{ padding: '0.3rem 0.7rem', fontSize: '0.8rem' }}>
            Prev
          </button>
          <button className="btn" onClick={onNextStep} disabled={isAtEnd} style={{ padding: '0.3rem 0.7rem', fontSize: '0.8rem' }}>
            Next
          </button>
          <button
            className={`btn${autoplay ? ' btn-primary' : ''}`}
            onClick={() => setAutoplay((prev) => !prev)}
            disabled={isAtEnd}
            style={{ padding: '0.3rem 0.7rem', fontSize: '0.8rem' }}
          >
            {autoplay ? 'Pause' : 'Play'}
          </button>
        </div>
      </div>

      {/* Step label */}
      {stepLabel && (
        <div
          style={{
            fontSize: '0.82rem',
            color: 'var(--accent-purple-light)',
            fontFamily: 'var(--font-mono)',
            marginTop: 8,
            fontWeight: 500,
          }}
        >
          {stepLabel}
        </div>
      )}

      {/* Progress bar */}
      <div
        style={{
          marginTop: 8,
          height: 4,
          background: 'var(--bg-secondary)',
          borderRadius: 2,
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            height: '100%',
            width: `${progressPct}%`,
            background: 'var(--accent-blue)',
            borderRadius: 2,
            transition: 'width 200ms ease',
          }}
        />
      </div>
    </div>
  );
}
