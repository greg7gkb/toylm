import React, { useMemo } from 'react';
import { TrainingSnapshot } from '../../../core/types';

interface Props {
  snapshots: TrainingSnapshot[];
  width?: number;
  height?: number;
}

const PADDING = { top: 20, right: 20, bottom: 40, left: 60 };

export function LossCurve({ snapshots, width = 600, height = 250 }: Props) {
  const chartWidth = width - PADDING.left - PADDING.right;
  const chartHeight = height - PADDING.top - PADDING.bottom;

  const { points, xTicks, yTicks, xMin, xMax, yMin, yMax } = useMemo(() => {
    if (snapshots.length === 0) {
      return { points: '', xTicks: [], yTicks: [], xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
    }

    const steps = snapshots.map((s) => s.step);
    const losses = snapshots.map((s) => s.loss);

    const sMin = Math.min(...steps);
    const sMax = Math.max(...steps);
    const lMin = Math.min(...losses);
    const lMax = Math.max(...losses);

    // Add some padding to the y range
    const yPad = (lMax - lMin) * 0.1 || 0.1;
    const yLo = Math.max(0, lMin - yPad);
    const yHi = lMax + yPad;
    const xLo = sMin;
    const xHi = sMax === sMin ? sMin + 1 : sMax;

    const scaleX = (v: number) => ((v - xLo) / (xHi - xLo)) * chartWidth;
    const scaleY = (v: number) => chartHeight - ((v - yLo) / (yHi - yLo)) * chartHeight;

    const pts = snapshots.map((s) => `${scaleX(s.step)},${scaleY(s.loss)}`).join(' ');

    // Generate ticks
    const numXTicks = Math.min(snapshots.length, 6);
    const xTickStep = Math.max(1, Math.floor((xHi - xLo) / numXTicks));
    const xt: { value: number; x: number }[] = [];
    for (let v = xLo; v <= xHi; v += xTickStep) {
      xt.push({ value: v, x: scaleX(v) });
    }

    const numYTicks = 5;
    const yTickStep = (yHi - yLo) / numYTicks;
    const yt: { value: number; y: number }[] = [];
    for (let i = 0; i <= numYTicks; i++) {
      const v = yLo + i * yTickStep;
      yt.push({ value: v, y: scaleY(v) });
    }

    return { points: pts, xTicks: xt, yTicks: yt, xMin: xLo, xMax: xHi, yMin: yLo, yMax: yHi };
  }, [snapshots, chartWidth, chartHeight]);

  // Build area fill path
  const areaPath = useMemo(() => {
    if (snapshots.length === 0) return '';
    const scaleX = (v: number) => ((v - xMin) / ((xMax === xMin ? xMin + 1 : xMax) - xMin)) * chartWidth;
    const scaleY = (v: number) =>
      chartHeight - ((v - yMin) / (yMax - yMin)) * chartHeight;

    let d = `M ${scaleX(snapshots[0].step)},${scaleY(snapshots[0].loss)}`;
    for (let i = 1; i < snapshots.length; i++) {
      d += ` L ${scaleX(snapshots[i].step)},${scaleY(snapshots[i].loss)}`;
    }
    // Close to bottom-right then bottom-left
    d += ` L ${scaleX(snapshots[snapshots.length - 1].step)},${chartHeight}`;
    d += ` L ${scaleX(snapshots[0].step)},${chartHeight} Z`;
    return d;
  }, [snapshots, xMin, xMax, yMin, yMax, chartWidth, chartHeight]);

  const latestLoss = snapshots.length > 0 ? snapshots[snapshots.length - 1].loss : null;

  return (
    <div className="card">
      <div className="card-title">Loss Curve</div>
      <div className="loss-curve">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="xMidYMid meet"
        >
          <g transform={`translate(${PADDING.left},${PADDING.top})`}>
            {/* Grid lines */}
            {yTicks.map((t, i) => (
              <line
                key={`yg-${i}`}
                x1={0}
                y1={t.y}
                x2={chartWidth}
                y2={t.y}
                stroke="var(--border-color)"
                strokeWidth={0.5}
              />
            ))}

            {/* Area fill */}
            {snapshots.length > 1 && (
              <path d={areaPath} fill="var(--accent-blue)" opacity={0.15} />
            )}

            {/* Line */}
            {snapshots.length > 1 && (
              <polyline
                points={points}
                fill="none"
                stroke="var(--accent-blue)"
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            )}

            {/* Single dot when only one point */}
            {snapshots.length === 1 && (
              <circle
                cx={chartWidth / 2}
                cy={chartHeight / 2}
                r={4}
                fill="var(--accent-blue)"
              />
            )}

            {/* X axis */}
            <line
              x1={0}
              y1={chartHeight}
              x2={chartWidth}
              y2={chartHeight}
              stroke="var(--text-muted)"
              strokeWidth={1}
            />
            {xTicks.map((t, i) => (
              <g key={`xt-${i}`}>
                <line
                  x1={t.x}
                  y1={chartHeight}
                  x2={t.x}
                  y2={chartHeight + 4}
                  stroke="var(--text-muted)"
                  strokeWidth={1}
                />
                <text
                  x={t.x}
                  y={chartHeight + 18}
                  textAnchor="middle"
                  fill="var(--text-muted)"
                  fontSize={10}
                  fontFamily="var(--font-mono)"
                >
                  {t.value}
                </text>
              </g>
            ))}
            <text
              x={chartWidth / 2}
              y={chartHeight + 34}
              textAnchor="middle"
              fill="var(--text-secondary)"
              fontSize={11}
            >
              Step
            </text>

            {/* Y axis */}
            <line
              x1={0}
              y1={0}
              x2={0}
              y2={chartHeight}
              stroke="var(--text-muted)"
              strokeWidth={1}
            />
            {yTicks.map((t, i) => (
              <g key={`yt-${i}`}>
                <line
                  x1={-4}
                  y1={t.y}
                  x2={0}
                  y2={t.y}
                  stroke="var(--text-muted)"
                  strokeWidth={1}
                />
                <text
                  x={-8}
                  y={t.y + 3}
                  textAnchor="end"
                  fill="var(--text-muted)"
                  fontSize={10}
                  fontFamily="var(--font-mono)"
                >
                  {t.value.toFixed(2)}
                </text>
              </g>
            ))}
            <text
              x={-PADDING.left + 14}
              y={chartHeight / 2}
              textAnchor="middle"
              fill="var(--text-secondary)"
              fontSize={11}
              transform={`rotate(-90, ${-PADDING.left + 14}, ${chartHeight / 2})`}
            >
              Loss
            </text>

            {/* Latest loss label */}
            {latestLoss !== null && snapshots.length > 0 && (
              <text
                x={chartWidth - 4}
                y={12}
                textAnchor="end"
                fill="var(--accent-blue)"
                fontSize={12}
                fontFamily="var(--font-mono)"
                fontWeight={600}
              >
                Loss: {latestLoss.toFixed(4)}
              </text>
            )}

            {/* Empty state */}
            {snapshots.length === 0 && (
              <text
                x={chartWidth / 2}
                y={chartHeight / 2}
                textAnchor="middle"
                fill="var(--text-muted)"
                fontSize={13}
              >
                No training data yet
              </text>
            )}
          </g>
        </svg>
      </div>
    </div>
  );
}
