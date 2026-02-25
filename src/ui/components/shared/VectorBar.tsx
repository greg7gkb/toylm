import { useState, useMemo, useCallback } from 'react';

interface Props {
  data: number[];
  labels?: string[];
  width?: number;
  height?: number;
  color?: string;
  showLabels?: boolean;
  highlightIndex?: number;
  maxBars?: number;
  sortDescending?: boolean;
}

interface HoverInfo {
  index: number;
  originalIndex: number;
  value: number;
  label?: string;
  cx: number;
  cy: number;
}

const HIGHLIGHT_COLOR = '#7b2ff7';
const MARGIN = { top: 12, right: 12, bottom: 48, left: 48 };

export function VectorBar({
  data,
  labels,
  width = 400,
  height = 200,
  color = '#4361ee',
  showLabels = true,
  highlightIndex,
  maxBars,
  sortDescending,
}: Props) {
  const [hover, setHover] = useState<HoverInfo | null>(null);

  // ---- Prepare entries (preserve original index for highlight matching) ----
  const entries = useMemo(() => {
    let items = data.map((value, i) => ({
      value,
      originalIndex: i,
      label: labels?.[i],
    }));

    if (sortDescending) {
      items = [...items].sort((a, b) => b.value - a.value);
    }

    if (maxBars != null && items.length > maxBars) {
      items = items.slice(0, maxBars);
    }

    return items;
  }, [data, labels, sortDescending, maxBars]);

  const n = entries.length;

  // ---- Layout ----
  const plotW = width - MARGIN.left - MARGIN.right;
  const plotH = height - MARGIN.top - MARGIN.bottom;
  const barW = n > 0 ? Math.max(1, (plotW / n) * 0.8) : 0;
  const gap = n > 0 ? (plotW / n) * 0.2 : 0;

  // ---- Value range ----
  const minVal = Math.min(0, ...entries.map((e) => e.value));
  const maxVal = Math.max(0, ...entries.map((e) => e.value));
  const extent = maxVal - minVal || 1;

  // Baseline y (where value === 0 sits)
  const baselineY = MARGIN.top + plotH * (maxVal / extent);

  // Map a value to a y coordinate
  const yOf = (v: number) => MARGIN.top + plotH * ((maxVal - v) / extent);

  // ---- Events ----
  const handleBarEnter = useCallback(
    (entry: (typeof entries)[number], idx: number, cx: number, cy: number) => {
      setHover({
        index: idx,
        originalIndex: entry.originalIndex,
        value: entry.value,
        label: entry.label,
        cx,
        cy,
      });
    },
    [],
  );

  const handleBarLeave = useCallback(() => setHover(null), []);

  if (n === 0) {
    return (
      <svg width={width} height={height}>
        <text
          x={width / 2}
          y={height / 2}
          textAnchor="middle"
          fill="#999"
          fontSize={13}
        >
          No data
        </text>
      </svg>
    );
  }

  // ---- Y-axis ticks (simple: min, 0 if applicable, max) ----
  const ticks: number[] = [];
  if (minVal < 0) ticks.push(minVal);
  if (minVal < 0 || maxVal > 0) ticks.push(0);
  if (maxVal > 0) ticks.push(maxVal);

  // Deduplicate (e.g. if minVal === 0)
  const uniqueTicks = [...new Set(ticks)];

  return (
    <svg
      width={width}
      height={height}
      style={{ display: 'block', overflow: 'visible' }}
    >
      {/* Y-axis line */}
      <line
        x1={MARGIN.left}
        y1={MARGIN.top}
        x2={MARGIN.left}
        y2={MARGIN.top + plotH}
        stroke="#ccc"
        strokeWidth={1}
      />

      {/* Baseline (y = 0) */}
      <line
        x1={MARGIN.left}
        y1={baselineY}
        x2={MARGIN.left + plotW}
        y2={baselineY}
        stroke="#aaa"
        strokeWidth={1}
      />

      {/* Y-axis tick labels */}
      {uniqueTicks.map((tick) => (
        <text
          key={tick}
          x={MARGIN.left - 6}
          y={yOf(tick)}
          textAnchor="end"
          dominantBaseline="middle"
          fontSize={11}
          fill="#666"
          fontFamily="monospace"
        >
          {formatTick(tick)}
        </text>
      ))}

      {/* Bars */}
      {entries.map((entry, i) => {
        const x = MARGIN.left + i * (barW + gap) + gap / 2;
        const barTop = entry.value >= 0 ? yOf(entry.value) : baselineY;
        const barHeight = Math.max(
          0.5,
          Math.abs(yOf(entry.value) - baselineY),
        );

        const isHighlighted = highlightIndex === entry.originalIndex;
        const isHovered = hover?.index === i;
        const fill = isHighlighted ? HIGHLIGHT_COLOR : color;
        const opacity = isHovered ? 0.85 : 1;

        return (
          <g key={i}>
            <rect
              x={x}
              y={barTop}
              width={barW}
              height={barHeight}
              fill={fill}
              opacity={opacity}
              rx={1}
              onMouseEnter={() =>
                handleBarEnter(entry, i, x + barW / 2, barTop)
              }
              onMouseLeave={handleBarLeave}
              style={{ cursor: 'default' }}
            />

            {/* X-axis labels */}
            {showLabels && entry.label != null && (
              <text
                x={x + barW / 2}
                y={MARGIN.top + plotH + 6}
                textAnchor="end"
                fontSize={11}
                fill={isHighlighted ? HIGHLIGHT_COLOR : '#555'}
                fontFamily="monospace"
                transform={`rotate(-45, ${x + barW / 2}, ${MARGIN.top + plotH + 6})`}
              >
                {entry.label.length > 8
                  ? entry.label.slice(0, 7) + '\u2026'
                  : entry.label}
              </text>
            )}
          </g>
        );
      })}

      {/* Hover tooltip */}
      {hover && (
        <g>
          <rect
            x={hover.cx - 40}
            y={hover.cy - 26}
            width={80}
            height={20}
            rx={4}
            fill="rgba(0,0,0,0.82)"
          />
          <text
            x={hover.cx}
            y={hover.cy - 13}
            textAnchor="middle"
            fontSize={11}
            fill="#fff"
            fontFamily="monospace"
          >
            {hover.label != null
              ? `${hover.label}: ${hover.value.toFixed(4)}`
              : hover.value.toFixed(4)}
          </text>
        </g>
      )}
    </svg>
  );
}

/* ------------------------------------------------------------------ */
/*  Helpers                                                            */
/* ------------------------------------------------------------------ */

function formatTick(v: number): string {
  if (Number.isInteger(v)) return String(v);
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 1) return v.toFixed(1);
  return v.toFixed(2);
}
