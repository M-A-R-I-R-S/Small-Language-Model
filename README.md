# Small Language Model (SLM) – Built from Scratch

A GPT-style Small Language Model implemented with **Python and PyTorch**. The project builds a decoder-only Transformer and trains it on the **TinyStories** dataset to learn next-token prediction and generate story-like text from prompts.

## Project Goals

- Understand how GPT-style language models work internally.
- Implement the main components of a decoder-only Transformer.
- Build a data-preparation and training pipeline.
- Train a model with next-token prediction and generate text autoregressively.

## Architecture

The model follows a GPT-style decoder-only Transformer architecture:

1. **Token embeddings** convert token IDs into vector representations.
2. **Positional embeddings** add information about token positions.
3. **Causal self-attention** uses Query, Key, and Value (Q, K, V) projections and prevents tokens from attending to future positions.
4. **Multi-head attention** learns relationships between tokens through multiple attention heads.
5. **Feed-forward network (MLP)** applies linear transformations and GELU activation.
6. **Layer normalization and residual connections** are used within each Transformer block.
7. **Language-model head** produces vocabulary logits for next-token prediction.

The implementation uses PyTorch's scaled dot-product attention when available, with a causal-mask fallback.

## Model Configuration

| Setting | Value |
|---|---:|
| Architecture | Decoder-only Transformer (GPT-style) |
| Vocabulary size | 50,257 |
| Context length (`block_size`) | 128 tokens |
| Transformer layers | 6 |
| Attention heads | 6 |
| Embedding dimension | 384 |
| Dropout | 0.1 |
| MLP hidden dimension | 4 × embedding dimension |
| Activation | GELU |
| Normalization | LayerNorm |
| Output objective | Next-token prediction |

The token embedding and language-model output weights are tied.

## Dataset and Tokenization

- **Dataset:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- **Loader:** Hugging Face `datasets`
- **Tokenizer:** GPT-2 encoding from [`tiktoken`](https://github.com/openai/tiktoken)

The notebook tokenizes each story, removes the original text column from the processed dataset, and writes token IDs to binary files (`train.bin` and `validation.bin`) using NumPy memory maps. Training batches contain an input sequence and the same sequence shifted by one token as the target.

## Training

The training pipeline includes:

- Cross-entropy loss for next-token prediction.
- AdamW optimizer.
- Linear learning-rate warmup followed by cosine annealing.
- Gradient accumulation and gradient clipping.
- Automatic device selection (CUDA GPU when available, otherwise CPU).
- Mixed precision on supported CUDA devices.
- Periodic training and validation loss estimation.
- Saving the model state when validation loss improves.

**Notebook settings:** learning rate `1e-4`, 15,000 training iterations, 1,000 warmup steps, batch size 32, context length 128, 32 gradient-accumulation steps, weight decay 0.1, and gradient-clipping limit 0.5. The notebook evaluates every 500 iterations.

> **Configuration check before a full training run:** the notebook currently sets `min_lr = 5e-4` while `learning_rate = 1e-4`. Since the cosine scheduler's minimum learning rate should generally not exceed its starting learning rate, review and correct this setting before training. Also verify the training runtime and available GPU memory.

## Text Generation

After training, the notebook loads the saved `best_model_params.pt` checkpoint and generates up to 200 new tokens from example prompts, such as:

- `Once upon a time there was a pumpkin.`
- `A little girl went to the woods`

Generation is autoregressive: the model predicts a next token, appends it to the context, and repeats. The implementation supports temperature and optional top-k sampling.

## Tech Stack

- Python
- PyTorch
- NumPy
- Hugging Face Datasets
- `tiktoken`
- Matplotlib
- `tqdm`

## Run the Project

The project is provided as a Jupyter Notebook and is designed to run in Google Colab.

1. Open `SMALL LANGUAGE MODEL.ipynb` in Google Colab.
2. Select a runtime; a CUDA-enabled GPU is recommended for training.
3. Install the notebook dependencies:

   ```bash
   pip install -U datasets tiktoken torch numpy matplotlib tqdm
   ```

4. Run the notebook cells in order to load and tokenize TinyStories, create the binary data files, define the model, and train it.
5. Review the training and validation loss plot.
6. Run the generation cells to produce text from the sample prompts.

The notebook saves the best model weights as `best_model_params.pt`. The dataset binary files and checkpoint are generated during execution; they are not required to be committed to GitHub.

## Repository Contents

```text
.
├── SMALL LANGUAGE MODEL.ipynb
└── README.md
```

## Learning Outcomes

This project provided hands-on practice with Transformer architecture, tokenization, embeddings, causal self-attention, Q/K/V projections, model parameters, backpropagation, optimization, validation, checkpointing, and autoregressive generation.

## Possible Future Improvements

- Tune the learning-rate schedule and training configuration.
- Track and report final validation loss and perplexity.
- Compare sampling strategies and evaluate generated text.
- Experiment with model sizes and longer context windows.
- Explore fine-tuning and instruction tuning.

---

**Project area:** Generative AI · Natural Language Processing · Deep Learning · Language Models
