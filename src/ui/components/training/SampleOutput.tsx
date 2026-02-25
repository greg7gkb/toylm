import React, { useEffect, useRef } from 'react';
import { TrainingSnapshot } from '../../../core/types';

interface Props {
  snapshots: TrainingSnapshot[];
}

const MAX_VISIBLE = 10;

export function SampleOutput({ snapshots }: Props) {
  const scrollRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom when new snapshots arrive
  useEffect(() => {
    const el = scrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [snapshots.length]);

  // Show only the last MAX_VISIBLE entries
  const visible = snapshots.slice(-MAX_VISIBLE);

  return (
    <div className="card">
      <div className="card-title">Sample Outputs</div>
      <div
        ref={scrollRef}
        className="sample-output"
        style={{ marginTop: '0.5rem' }}
      >
        {visible.length === 0 ? (
          <div style={{ color: 'var(--text-muted)', fontStyle: 'italic' }}>
            Generated samples will appear here during training...
          </div>
        ) : (
          visible.map((snap, i) => (
            <div
              key={`${snap.step}-${i}`}
              style={{
                marginBottom: i < visible.length - 1 ? '0.6rem' : 0,
                paddingBottom: i < visible.length - 1 ? '0.6rem' : 0,
                borderBottom:
                  i < visible.length - 1
                    ? '1px solid var(--border-color)'
                    : 'none',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  gap: '0.75rem',
                  marginBottom: '0.25rem',
                  fontSize: '0.72rem',
                  color: 'var(--text-muted)',
                }}
              >
                <span>step {snap.step}</span>
                <span>epoch {snap.epoch}</span>
                <span>loss {snap.loss.toFixed(4)}</span>
              </div>
              <div
                style={{
                  whiteSpace: 'pre-wrap',
                  wordBreak: 'break-word',
                  color: 'var(--text-primary)',
                }}
              >
                {snap.sampleOutput || '(empty)'}
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
