import { describe, it, expect } from 'vitest';
import { Tensor } from '../tensor';
import { matmul, add, scale, transpose, addInPlace, scaleInPlace } from '../ops';
import { softmax, gelu, layerNorm } from '../activations';

// ---------------------------------------------------------------------------
// Tensor
// ---------------------------------------------------------------------------
describe('Tensor', () => {
  it('should create a tensor with given dimensions', () => {
    const t = new Tensor(2, 3);
    expect(t.rows).toBe(2);
    expect(t.cols).toBe(3);
    expect(t.data.length).toBe(6);
  });

  it('should create a tensor from existing Float32Array', () => {
    const data = new Float32Array([1, 2, 3, 4, 5, 6]);
    const t = new Tensor(2, 3, data);
    expect(t.get(0, 0)).toBe(1);
    expect(t.get(1, 2)).toBe(6);
  });

  it('should throw when data length does not match shape', () => {
    expect(() => new Tensor(2, 3, new Float32Array(5))).toThrow();
  });

  it('zeros should create an all-zero tensor', () => {
    const t = Tensor.zeros(3, 4);
    expect(t.shape).toEqual([3, 4]);
    for (let i = 0; i < t.data.length; i++) {
      expect(t.data[i]).toBe(0);
    }
  });

  it('ones should create an all-one tensor', () => {
    const t = Tensor.ones(2, 2);
    for (let i = 0; i < t.data.length; i++) {
      expect(t.data[i]).toBe(1);
    }
  });

  it('rand should produce values in [-0.1, 0.1]', () => {
    const t = Tensor.rand(10, 10);
    for (let i = 0; i < t.data.length; i++) {
      expect(t.data[i]).toBeGreaterThanOrEqual(-0.1);
      expect(t.data[i]).toBeLessThanOrEqual(0.1);
    }
  });

  it('randn should produce values centered around 0 with small std', () => {
    const t = Tensor.randn(100, 100, 0.02);
    let sum = 0;
    for (let i = 0; i < t.data.length; i++) {
      sum += t.data[i];
    }
    const mean = sum / t.data.length;
    // Mean should be close to 0 for 10000 samples
    expect(Math.abs(mean)).toBeLessThan(0.01);
  });

  it('get and set should work correctly', () => {
    const t = Tensor.zeros(3, 3);
    t.set(1, 2, 42);
    expect(t.get(1, 2)).toBe(42);
    expect(t.get(0, 0)).toBe(0);
  });

  it('shape should return [rows, cols]', () => {
    const t = new Tensor(5, 7);
    expect(t.shape).toEqual([5, 7]);
  });

  it('getRow should return a copy of the row', () => {
    const data = new Float32Array([1, 2, 3, 4, 5, 6]);
    const t = new Tensor(2, 3, data);
    const row = t.getRow(1);
    expect(row).toEqual([4, 5, 6]);
    // Modifying the returned array should not affect the tensor
    row[0] = 99;
    expect(t.get(1, 0)).toBe(4);
  });

  it('clone should return an independent copy', () => {
    const t = new Tensor(2, 2, new Float32Array([1, 2, 3, 4]));
    const c = t.clone();
    expect(c.toArray()).toEqual(t.toArray());
    c.set(0, 0, 99);
    expect(t.get(0, 0)).toBe(1); // original unchanged
  });

  it('toArray should return a 2D number array', () => {
    const t = new Tensor(2, 3, new Float32Array([1, 2, 3, 4, 5, 6]));
    expect(t.toArray()).toEqual([
      [1, 2, 3],
      [4, 5, 6],
    ]);
  });

  it('fill should set all elements to the given value', () => {
    const t = Tensor.zeros(2, 3);
    t.fill(7);
    for (let i = 0; i < t.data.length; i++) {
      expect(t.data[i]).toBe(7);
    }
  });

  it('slice should extract a range of rows', () => {
    const t = new Tensor(4, 2, new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]));
    const s = t.slice(1, 3);
    expect(s.shape).toEqual([2, 2]);
    expect(s.toArray()).toEqual([
      [3, 4],
      [5, 6],
    ]);
  });

  it('slice should throw for invalid ranges', () => {
    const t = Tensor.zeros(3, 3);
    expect(() => t.slice(2, 1)).toThrow();
    expect(() => t.slice(-1, 2)).toThrow();
    expect(() => t.slice(0, 5)).toThrow();
  });

  it('map should apply a function element-wise and return new tensor', () => {
    const t = new Tensor(2, 2, new Float32Array([1, 2, 3, 4]));
    const doubled = t.map((val) => val * 2);
    expect(doubled.toArray()).toEqual([
      [2, 4],
      [6, 8],
    ]);
    // Original unchanged
    expect(t.get(0, 0)).toBe(1);
  });

  it('map should receive correct row and col indices', () => {
    const t = Tensor.zeros(2, 3);
    const indexed = t.map((_val, row, col) => row * 10 + col);
    expect(indexed.toArray()).toEqual([
      [0, 1, 2],
      [10, 11, 12],
    ]);
  });
});

// ---------------------------------------------------------------------------
// Matrix Operations
// ---------------------------------------------------------------------------
describe('matmul', () => {
  it('should compute 2x3 * 3x2 = 2x2 with known values', () => {
    // A = [[1, 2, 3],
    //      [4, 5, 6]]
    const a = new Tensor(2, 3, new Float32Array([1, 2, 3, 4, 5, 6]));
    // B = [[7,  8],
    //      [9,  10],
    //      [11, 12]]
    const b = new Tensor(3, 2, new Float32Array([7, 8, 9, 10, 11, 12]));
    const c = matmul(a, b);
    expect(c.shape).toEqual([2, 2]);
    // Row 0: [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
    // Row 1: [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
    expect(c.get(0, 0)).toBeCloseTo(58);
    expect(c.get(0, 1)).toBeCloseTo(64);
    expect(c.get(1, 0)).toBeCloseTo(139);
    expect(c.get(1, 1)).toBeCloseTo(154);
  });

  it('should throw on dimension mismatch', () => {
    const a = new Tensor(2, 3, new Float32Array(6));
    const b = new Tensor(2, 2, new Float32Array(4));
    expect(() => matmul(a, b)).toThrow();
  });
});

describe('add', () => {
  it('should add two tensors element-wise', () => {
    const a = new Tensor(2, 2, new Float32Array([1, 2, 3, 4]));
    const b = new Tensor(2, 2, new Float32Array([10, 20, 30, 40]));
    const c = add(a, b);
    expect(c.toArray()).toEqual([
      [11, 22],
      [33, 44],
    ]);
  });

  it('should broadcast b of shape [1, cols] to match a', () => {
    const a = new Tensor(3, 2, new Float32Array([1, 2, 3, 4, 5, 6]));
    const bias = new Tensor(1, 2, new Float32Array([10, 20]));
    const c = add(a, bias);
    expect(c.shape).toEqual([3, 2]);
    expect(c.toArray()).toEqual([
      [11, 22],
      [13, 24],
      [15, 26],
    ]);
  });

  it('should throw on incompatible shapes', () => {
    const a = new Tensor(2, 3, new Float32Array(6));
    const b = new Tensor(3, 2, new Float32Array(6));
    expect(() => add(a, b)).toThrow();
  });
});

describe('scale', () => {
  it('should multiply every element by the scalar', () => {
    const a = new Tensor(2, 2, new Float32Array([1, 2, 3, 4]));
    const result = scale(a, 3);
    expect(result.toArray()).toEqual([
      [3, 6],
      [9, 12],
    ]);
  });
});

describe('transpose', () => {
  it('should swap rows and columns', () => {
    const a = new Tensor(2, 3, new Float32Array([1, 2, 3, 4, 5, 6]));
    const t = transpose(a);
    expect(t.shape).toEqual([3, 2]);
    // Original row 0: [1, 2, 3] -> becomes column 0
    // Original row 1: [4, 5, 6] -> becomes column 1
    expect(t.toArray()).toEqual([
      [1, 4],
      [2, 5],
      [3, 6],
    ]);
  });

  it('should be its own inverse', () => {
    const a = new Tensor(2, 3, new Float32Array([1, 2, 3, 4, 5, 6]));
    const tt = transpose(transpose(a));
    expect(tt.shape).toEqual([2, 3]);
    expect(tt.toArray()).toEqual(a.toArray());
  });
});

describe('addInPlace', () => {
  it('should mutate the first tensor', () => {
    const a = new Tensor(2, 2, new Float32Array([1, 2, 3, 4]));
    const b = new Tensor(2, 2, new Float32Array([10, 20, 30, 40]));
    addInPlace(a, b);
    expect(a.toArray()).toEqual([
      [11, 22],
      [33, 44],
    ]);
  });
});

describe('scaleInPlace', () => {
  it('should mutate the tensor', () => {
    const a = new Tensor(1, 3, new Float32Array([2, 4, 6]));
    scaleInPlace(a, 0.5);
    expect(a.toArray()).toEqual([[1, 2, 3]]);
  });
});

// ---------------------------------------------------------------------------
// Activation Functions
// ---------------------------------------------------------------------------
describe('softmax', () => {
  it('should produce rows that sum to 1', () => {
    const t = new Tensor(3, 4, new Float32Array([
      1, 2, 3, 4,
      5, 6, 7, 8,
      -1, 0, 1, 2,
    ]));
    const s = softmax(t);
    expect(s.shape).toEqual([3, 4]);
    for (let r = 0; r < s.rows; r++) {
      const row = s.getRow(r);
      const sum = row.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 5);
    }
  });

  it('should produce all positive values', () => {
    const t = new Tensor(2, 3, new Float32Array([-10, -5, 0, 5, 10, 15]));
    const s = softmax(t);
    for (let i = 0; i < s.data.length; i++) {
      expect(s.data[i]).toBeGreaterThan(0);
    }
  });

  it('should handle extreme values without NaN', () => {
    const t = new Tensor(1, 3, new Float32Array([1000, 1001, 1002]));
    const s = softmax(t);
    const row = s.getRow(0);
    const sum = row.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1.0, 5);
    expect(row.every((v) => !isNaN(v))).toBe(true);
  });
});

describe('gelu', () => {
  it('should return approximately 0 for input 0', () => {
    const t = new Tensor(1, 1, new Float32Array([0]));
    const g = gelu(t);
    expect(g.get(0, 0)).toBeCloseTo(0, 5);
  });

  it('should return approximately the input for large positive values', () => {
    const t = new Tensor(1, 3, new Float32Array([5, 10, 20]));
    const g = gelu(t);
    expect(g.get(0, 0)).toBeCloseTo(5, 1);
    expect(g.get(0, 1)).toBeCloseTo(10, 1);
    expect(g.get(0, 2)).toBeCloseTo(20, 1);
  });

  it('should return approximately 0 for large negative values', () => {
    const t = new Tensor(1, 2, new Float32Array([-5, -10]));
    const g = gelu(t);
    expect(Math.abs(g.get(0, 0))).toBeLessThan(0.01);
    expect(Math.abs(g.get(0, 1))).toBeLessThan(0.001);
  });

  it('should handle a known value: gelu(1) ≈ 0.8413', () => {
    const t = new Tensor(1, 1, new Float32Array([1]));
    const g = gelu(t);
    expect(g.get(0, 0)).toBeCloseTo(0.8413, 2);
  });
});

describe('layerNorm', () => {
  it('should produce output rows with mean ≈ 0 and std ≈ 1 when gamma=1, beta=0', () => {
    const t = new Tensor(3, 4, new Float32Array([
      2, 4, 6, 8,
      1, 3, 5, 7,
      10, 20, 30, 40,
    ]));
    const gamma = Tensor.ones(1, 4);
    const beta = Tensor.zeros(1, 4);
    const result = layerNorm(t, gamma, beta);

    expect(result.shape).toEqual([3, 4]);

    for (let r = 0; r < result.rows; r++) {
      const row = result.getRow(r);
      // Mean should be ~0
      const mean = row.reduce((a, b) => a + b, 0) / row.length;
      expect(mean).toBeCloseTo(0, 4);
      // Standard deviation should be ~1
      const variance =
        row.reduce((a, b) => a + (b - mean) ** 2, 0) / row.length;
      const std = Math.sqrt(variance);
      expect(std).toBeCloseTo(1, 4);
    }
  });

  it('should apply gamma and beta correctly', () => {
    // Uniform row [1, 1, 1, 1] => after norm all zeros => gamma*0 + beta = beta
    const t = new Tensor(1, 4, new Float32Array([5, 5, 5, 5]));
    const gamma = new Tensor(1, 4, new Float32Array([2, 2, 2, 2]));
    const beta = new Tensor(1, 4, new Float32Array([3, 3, 3, 3]));
    const result = layerNorm(t, gamma, beta);
    // All values are the same, so normalized values are all 0 (variance ~0 + eps)
    // Result = gamma * 0 + beta = beta = 3
    for (let c = 0; c < 4; c++) {
      expect(result.get(0, c)).toBeCloseTo(3, 2);
    }
  });

  it('should throw on mismatched gamma/beta shapes', () => {
    const t = Tensor.zeros(2, 4);
    const badGamma = Tensor.ones(1, 3);
    const beta = Tensor.zeros(1, 4);
    expect(() => layerNorm(t, badGamma, beta)).toThrow();
  });
});
