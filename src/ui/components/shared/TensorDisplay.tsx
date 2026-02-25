import { useRef, useEffect, useState, useCallback } from 'react';

interface Props {
  data: number[][];
  label?: string;
  colorScheme?: 'diverging' | 'sequential';
  width?: number;
  height?: number;
  showValues?: boolean;
  maxRows?: number;
  maxCols?: number;
}

interface TooltipInfo {
  x: number;
  y: number;
  value: number;
  row: number;
  col: number;
}

/* ------------------------------------------------------------------ */
/*  Color helpers                                                      */
/* ------------------------------------------------------------------ */

/** Blue (neg) -> white (zero) -> red (pos). Input normalised to [-1, 1]. */
function divergingColor(value: number, min: number, max: number): string {
  const extent = Math.max(Math.abs(min), Math.abs(max)) || 1;
  const t = Math.max(-1, Math.min(1, value / extent)); // clamp to [-1, 1]

  let r: number, g: number, b: number;
  if (t < 0) {
    // blue -> white
    const s = -t; // 0..1
    r = Math.round(255 * (1 - s) + 59 * s);
    g = Math.round(255 * (1 - s) + 130 * s);
    b = Math.round(255 * (1 - s) + 246 * s);
  } else {
    // white -> red
    const s = t;
    r = Math.round(255 * (1 - s) + 239 * s);
    g = Math.round(255 * (1 - s) + 71 * s);
    b = Math.round(255 * (1 - s) + 111 * s);
  }
  return `rgb(${r},${g},${b})`;
}

/** White (low) -> purple (high). Input normalised to [0, 1]. */
function sequentialColor(value: number, min: number, max: number): string {
  const range = max - min || 1;
  const t = Math.max(0, Math.min(1, (value - min) / range));

  const r = Math.round(255 * (1 - t) + 114 * t);
  const g = Math.round(255 * (1 - t) + 9 * t);
  const b = Math.round(255 * (1 - t) + 183 * t);
  return `rgb(${r},${g},${b})`;
}

/* ------------------------------------------------------------------ */
/*  Component                                                          */
/* ------------------------------------------------------------------ */

export function TensorDisplay({
  data,
  label,
  colorScheme = 'diverging',
  width = 400,
  height = 300,
  showValues = true,
  maxRows,
  maxCols,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [tooltip, setTooltip] = useState<TooltipInfo | null>(null);

  // ---- Truncate data if needed ----
  const truncatedRows = maxRows != null && data.length > maxRows;
  const truncatedCols =
    maxCols != null && data.length > 0 && data[0].length > maxCols;

  const displayData = data
    .slice(0, maxRows ?? data.length)
    .map((row) => row.slice(0, maxCols ?? row.length));

  const rows = displayData.length;
  const cols = rows > 0 ? displayData[0].length : 0;

  // ---- Global min / max for colour scaling ----
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (const row of displayData) {
    for (const v of row) {
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
  }
  if (!isFinite(minVal)) minVal = 0;
  if (!isFinite(maxVal)) maxVal = 0;

  const colorFn =
    colorScheme === 'diverging' ? divergingColor : sequentialColor;

  // ---- Draw heatmap ----
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || rows === 0 || cols === 0) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cellW = Math.max(1, width / cols);
    const cellH = Math.max(1, height / rows);

    ctx.clearRect(0, 0, width, height);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = colorFn(displayData[r][c], minVal, maxVal);
        ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }

    // Truncation indicators
    ctx.fillStyle = '#666';
    ctx.font = '12px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (truncatedCols) {
      const x = width - 12;
      for (let r = 0; r < rows; r++) {
        ctx.fillText('...', x, r * cellH + cellH / 2);
      }
    }
    if (truncatedRows) {
      const y = height - 10;
      ctx.fillText('...', width / 2, y);
    }
  }, [displayData, rows, cols, width, height, minVal, maxVal, colorFn, truncatedRows, truncatedCols]);

  // ---- Tooltip on mouse move ----
  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      if (!showValues || rows === 0 || cols === 0) return;

      const canvas = canvasRef.current;
      if (!canvas) return;

      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      const cellW = width / cols;
      const cellH = height / rows;

      const c = Math.min(cols - 1, Math.max(0, Math.floor(mx / cellW)));
      const r = Math.min(rows - 1, Math.max(0, Math.floor(my / cellH)));

      setTooltip({
        x: e.clientX - (containerRef.current?.getBoundingClientRect().left ?? 0) + 12,
        y: e.clientY - (containerRef.current?.getBoundingClientRect().top ?? 0) - 24,
        value: displayData[r][c],
        row: r,
        col: c,
      });
    },
    [showValues, rows, cols, width, height, displayData],
  );

  const handleMouseLeave = useCallback(() => setTooltip(null), []);

  // ---- Shape description ----
  const shapeLabel = `[${data.length}, ${data.length > 0 ? data[0].length : 0}]`;

  return (
    <div
      ref={containerRef}
      className="heatmap-container"
      style={{ position: 'relative', display: 'inline-block' }}
    >
      {label && (
        <div
          className="heatmap-label"
          style={{
            fontWeight: 600,
            fontSize: 13,
            marginBottom: 4,
            color: '#333',
          }}
        >
          {label}
        </div>
      )}

      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        style={{
          display: 'block',
          borderRadius: 4,
          border: '1px solid #e0e0e0',
        }}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
      />

      {tooltip && (
        <div
          className="tooltip"
          style={{
            position: 'absolute',
            left: tooltip.x,
            top: tooltip.y,
            background: 'rgba(0,0,0,0.82)',
            color: '#fff',
            padding: '3px 8px',
            borderRadius: 4,
            fontSize: 12,
            fontFamily: 'monospace',
            pointerEvents: 'none',
            whiteSpace: 'nowrap',
            zIndex: 10,
          }}
        >
          [{tooltip.row}, {tooltip.col}] = {tooltip.value.toFixed(4)}
        </div>
      )}

      <div
        className="heatmap-shape"
        style={{
          textAlign: 'center',
          fontSize: 12,
          color: '#888',
          marginTop: 2,
          fontFamily: 'monospace',
        }}
      >
        {shapeLabel}
      </div>
    </div>
  );
}
