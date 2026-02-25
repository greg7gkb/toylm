# ToyLM — Educational Toy Language Model

An interactive web app that lets you **train a tiny transformer from scratch** and **watch every step of inference** with real tensor values, attention matrices, and sampling visualizations.

Built entirely in TypeScript with zero ML or charting dependencies — all math and visualizations from scratch.

## Quick Start

```bash
npm install
npm run dev
```

Open http://localhost:5173 in your browser.

## How It Works

### Training Mode
1. The app comes with a built-in nursery rhymes corpus (~2KB)
2. Configure the model (embedding dim, heads, layers, etc.)
3. Click **Initialize** then **Start** to begin training
4. Watch the loss curve decrease and sample outputs improve in real-time
5. Training runs in a Web Worker so the UI stays responsive
6. Click **Export Model** to send weights to inference mode

### Inference Mode
1. After training, switch to the **Inference** tab
2. Type a prompt and click **Generate**
3. Step through every stage of the transformer pipeline:
   - **Tokenization** — see how text becomes token IDs
   - **Embeddings** — view token and positional encoding heatmaps
   - **Attention** — interactive attention weight matrices (the crown jewel)
   - **Feed-Forward** — before/after MLP transformation
   - **Layer Norm** — normalization visualization
   - **Logits** — top-token probability bar chart
   - **Sampling** — temperature, top-k, top-p distribution effects

## Architecture

| Parameter | Value |
|-----------|-------|
| Tokenizer | Character-level (~100-200 vocab) |
| Sequence length | 64 |
| Embedding dim | 32 |
| Attention heads | 2 |
| Transformer layers | 2 |
| FFN hidden dim | 128 |
| Positional encoding | Sinusoidal (fixed) |
| Architecture | Pre-LN transformer |

## Tech Stack

- **TypeScript** — model math, tokenizer, training, UI
- **React 18** + **Vite** — web app
- **Vitest** — unit tests
- **Canvas** — heatmap rendering
- **SVG** — bar charts and line charts
- **Web Workers** — non-blocking training

No charting libraries. No tensor libraries. No CSS frameworks.

## Tests

```bash
npm test
```

131 tests covering tensor ops, tokenizer roundtrips, model shapes, gradient correctness (numerical vs analytical), loss convergence, and inference pipeline.

## Project Structure

```
src/
  core/           # Pure TypeScript, zero React imports
    math/         # Tensor class, matmul, softmax, gelu, layerNorm
    tokenizer/    # Character-level tokenizer
    model/        # Embedding, attention, FFN, transformer
    training/     # Loss, gradients, AdamW, trainer, web worker
    inference/    # Sampler, pipeline with trace capture
  ui/
    components/   # React components
      layout/     # Header, mode selector
      training/   # Training panel, loss curve, controls
      inference/  # Inference panel, step visualizations
      shared/     # Heatmap, bar chart, step card
    hooks/        # useTraining, useInference
    styles/       # Global CSS
```

## License

MIT
