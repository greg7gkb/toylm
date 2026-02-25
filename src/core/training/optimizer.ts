import { Tensor } from '../math/tensor';

/**
 * AdamW optimizer with decoupled weight decay.
 *
 * Implements the Adam optimization algorithm with weight decay regularization
 * applied directly to the parameters (not through the gradient), as described
 * in "Decoupled Weight Decay Regularization" (Loshchilov & Hutter, 2019).
 */
export class AdamW {
  private lr: number;
  private beta1: number;
  private beta2: number;
  private eps: number;
  private weightDecay: number;
  private step: number;
  private m: Map<Tensor, Float32Array>; // first moments
  private v: Map<Tensor, Float32Array>; // second moments
  private params: Tensor[];

  /**
   * @param params       Named parameters to optimize
   * @param lr           Learning rate (default 0.001)
   * @param beta1        Exponential decay rate for first moment (default 0.9)
   * @param beta2        Exponential decay rate for second moment (default 0.999)
   * @param eps          Small constant for numerical stability (default 1e-8)
   * @param weightDecay  Weight decay coefficient (default 0.01)
   */
  constructor(
    params: { name: string; tensor: Tensor }[],
    lr: number = 0.001,
    beta1: number = 0.9,
    beta2: number = 0.999,
    eps: number = 1e-8,
    weightDecay: number = 0.01
  ) {
    this.lr = lr;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.eps = eps;
    this.weightDecay = weightDecay;
    this.step = 0;
    this.params = params.map((p) => p.tensor);

    // Initialize moment estimates to zero
    this.m = new Map();
    this.v = new Map();
    for (const p of this.params) {
      const size = p.rows * p.cols;
      this.m.set(p, new Float32Array(size));
      this.v.set(p, new Float32Array(size));
    }
  }

  /**
   * Apply one optimization step given gradients.
   *
   * For each parameter:
   *   m = beta1 * m + (1 - beta1) * grad
   *   v = beta2 * v + (1 - beta2) * grad^2
   *   mHat = m / (1 - beta1^step)
   *   vHat = v / (1 - beta2^step)
   *   param -= lr * (mHat / (sqrt(vHat) + eps) + weightDecay * param)
   *
   * All operations are element-wise, mutating parameter tensors in-place.
   *
   * @param gradients Map from parameter tensor to its gradient tensor
   */
  update(gradients: Map<Tensor, Tensor>): void {
    this.step++;

    const biasCorrection1 = 1.0 - Math.pow(this.beta1, this.step);
    const biasCorrection2 = 1.0 - Math.pow(this.beta2, this.step);

    for (const param of this.params) {
      const grad = gradients.get(param);
      if (!grad) continue;

      const mArr = this.m.get(param)!;
      const vArr = this.v.get(param)!;
      const size = param.rows * param.cols;

      for (let i = 0; i < size; i++) {
        const g = grad.data[i];

        // Update biased first moment estimate
        mArr[i] = this.beta1 * mArr[i] + (1.0 - this.beta1) * g;

        // Update biased second raw moment estimate
        vArr[i] = this.beta2 * vArr[i] + (1.0 - this.beta2) * g * g;

        // Compute bias-corrected estimates
        const mHat = mArr[i] / biasCorrection1;
        const vHat = vArr[i] / biasCorrection2;

        // Update parameter with AdamW rule (decoupled weight decay)
        param.data[i] -=
          this.lr * (mHat / (Math.sqrt(vHat) + this.eps) + this.weightDecay * param.data[i]);
      }
    }
  }

  /** Reset optimizer state (moments and step counter). */
  reset(): void {
    this.step = 0;
    for (const param of this.params) {
      const size = param.rows * param.cols;
      this.m.set(param, new Float32Array(size));
      this.v.set(param, new Float32Array(size));
    }
  }

  /** Set the learning rate. */
  setLearningRate(lr: number): void {
    this.lr = lr;
  }

  /** Get the current learning rate. */
  getLearningRate(): number {
    return this.lr;
  }
}
