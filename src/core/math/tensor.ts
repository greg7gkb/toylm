/**
 * A 2D Tensor class backed by Float32Array for efficient numerical computation.
 */
export class Tensor {
  readonly rows: number;
  readonly cols: number;
  readonly data: Float32Array;

  constructor(rows: number, cols: number, data?: Float32Array) {
    this.rows = rows;
    this.cols = cols;
    if (data) {
      if (data.length !== rows * cols) {
        throw new Error(
          `Data length ${data.length} does not match shape [${rows}, ${cols}] (expected ${rows * cols})`
        );
      }
      this.data = data;
    } else {
      this.data = new Float32Array(rows * cols);
    }
  }

  /** Returns the shape as a [rows, cols] tuple. */
  get shape(): [number, number] {
    return [this.rows, this.cols];
  }

  /** Creates a tensor filled with zeros. */
  static zeros(rows: number, cols: number): Tensor {
    return new Tensor(rows, cols);
  }

  /** Creates a tensor filled with ones. */
  static ones(rows: number, cols: number): Tensor {
    const data = new Float32Array(rows * cols).fill(1);
    return new Tensor(rows, cols, data);
  }

  /** Creates a tensor with uniform random values in [-0.1, 0.1]. */
  static rand(rows: number, cols: number): Tensor {
    const size = rows * cols;
    const data = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      data[i] = (Math.random() - 0.5) * 0.2; // range [-0.1, 0.1]
    }
    return new Tensor(rows, cols, data);
  }

  /**
   * Creates a tensor with Gaussian random values using Box-Muller transform.
   * @param rows Number of rows
   * @param cols Number of columns
   * @param std Standard deviation (default 0.02)
   */
  static randn(rows: number, cols: number, std: number = 0.02): Tensor {
    const size = rows * cols;
    const data = new Float32Array(size);
    for (let i = 0; i < size; i += 2) {
      // Box-Muller transform: generate two independent standard normal values
      const u1 = Math.random() || 1e-10; // avoid log(0)
      const u2 = Math.random();
      const mag = std * Math.sqrt(-2.0 * Math.log(u1));
      const z0 = mag * Math.cos(2.0 * Math.PI * u2);
      const z1 = mag * Math.sin(2.0 * Math.PI * u2);
      data[i] = z0;
      if (i + 1 < size) {
        data[i + 1] = z1;
      }
    }
    return new Tensor(rows, cols, data);
  }

  /** Gets the value at (row, col). */
  get(row: number, col: number): number {
    return this.data[row * this.cols + col];
  }

  /** Sets the value at (row, col). */
  set(row: number, col: number, val: number): void {
    this.data[row * this.cols + col] = val;
  }

  /** Returns a copy of the specified row as a plain number array. */
  getRow(row: number): number[] {
    const start = row * this.cols;
    const result: number[] = new Array(this.cols);
    for (let c = 0; c < this.cols; c++) {
      result[c] = this.data[start + c];
    }
    return result;
  }

  /** Returns a deep clone of this tensor. */
  clone(): Tensor {
    return new Tensor(this.rows, this.cols, new Float32Array(this.data));
  }

  /** Converts the tensor to a 2D number array. */
  toArray(): number[][] {
    const result: number[][] = [];
    for (let r = 0; r < this.rows; r++) {
      result.push(this.getRow(r));
    }
    return result;
  }

  /** Fills all elements with the given value. */
  fill(val: number): void {
    this.data.fill(val);
  }

  /**
   * Applies a function to every element, returning a new tensor.
   * @param fn Mapping function receiving (value, row, col).
   */
  map(fn: (val: number, row: number, col: number) => number): Tensor {
    const result = new Float32Array(this.rows * this.cols);
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const idx = r * this.cols + c;
        result[idx] = fn(this.data[idx], r, c);
      }
    }
    return new Tensor(this.rows, this.cols, result);
  }

  /**
   * Returns a new tensor containing rows [rowStart, rowEnd).
   * @param rowStart Start row index (inclusive)
   * @param rowEnd End row index (exclusive)
   */
  slice(rowStart: number, rowEnd: number): Tensor {
    const numRows = rowEnd - rowStart;
    if (numRows <= 0 || rowStart < 0 || rowEnd > this.rows) {
      throw new Error(
        `Invalid slice range [${rowStart}, ${rowEnd}) for tensor with ${this.rows} rows`
      );
    }
    const start = rowStart * this.cols;
    const end = rowEnd * this.cols;
    const slicedData = new Float32Array(this.data.slice(start, end));
    return new Tensor(numRows, this.cols, slicedData);
  }
}
