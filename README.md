# Project 62: Automatic Text Summarization with T5

This project implements an **Automatic Text Summarization** pipeline utilizing a pre-trained **T5 (Text-to-Text Transfer Transformer)** model (`t5-small`) running on a native TensorFlow backend (`TFT5ForConditionalGeneration`). 

T5 models all tasks as text-to-text problems. By prepending the `"summarize:"` task prefix to input texts, the model triggers its text summarization weights to generate concise, abstractive summaries using autoregressive beam search decoding.

---

## 1. Concept & Mathematical Foundation

### A. Prefix-Driven Multi-Task Framework
T5 is pre-trained to perform multiple NLP tasks (translation, summarization, question answering, etc.) on a single shared set of parameters. To distinguish between tasks, the model is fed a textual instruction prefix:
$$\text{Input} = \text{"summarize: [Source Passage]"}$$

This prefix shifts the internal attention queries to activate representation subspaces associated with conditional text compression rather than language translation or question extraction.

### B. Sequence-to-Sequence Conditioning
The model maps a long source sequence $X = (x_1, \dots, x_T)$ to a short summary sequence $Y = (y_1, \dots, y_{T'})$ by computing:
$$P(Y \mid X) = \prod_{i=1}^{T'} P(y_i \mid y_{<i}, X)$$
where $y_{<i}$ is the generated sequence history. 

### C. Multi-Head Cross-Attention
The decoder states query the bidirectional representations of the encoder using Multi-Head Cross-Attention:
$$\text{Attention}(Q_{dec}, K_{enc}, V_{enc}) = \text{softmax}\left(\frac{Q_{dec} K_{enc}^T}{\sqrt{d_k}}\right) V_{enc}$$
where key $K_{enc}$ and value $V_{enc}$ matrices capture context-wide semantics from the input passage, and queries $Q_{dec}$ direct the decoder.

### D. Beam Search Decoding
To explore high-probability token combinations, **Beam Search** maintains the top $B$ candidate sequences at each generation step. Candidates are ranked based on their length-normalized log probability score:
$$\text{Score}_{lp}(y_{1:i} \mid X) = \frac{\sum_{j=1}^{i} \log P(y_j \mid y_{<j}, X)}{\left(\frac{(5 + i)^\alpha}{(5 + 1)^\alpha}\right)}$$
where $\alpha \in [0.6, 1.0]$ is the length penalty, ensuring that the model does not disproportionately penalize longer, grammatically necessary summary completions.

---

## 2. Pipeline Design

1. **Input Formatting**: Formats text documents with the required task prefix: `"summarize: <text>"`.
2. **Subword Tokenizer (`AutoTokenizer`)**: Maps texts to SentencePiece subword token IDs.
3. **Seq2Seq Architecture (`TFT5ForConditionalGeneration`)**: Feeds token representations to a pre-trained T5-small transformer backbone.
4. **Decoder Parameters**:
   - `num_beams=4` (explores 4 parallel search paths).
   - `min_length=15` and `max_length=60` (enforces length constraints).
   - `no_repeat_ngram_size=3` (minimizes word loop repetitions).
   - `early_stopping=True`.
5. **Post-processing**: Converts output IDs to plain text summaries.
6. **Visual Analysis Dashboard**: Evaluates and plots:
   - Word count compression bar chart.
   - Text summarization metrics (reduction ratios and latencies).
   - A highlighted "Original vs. Summary" layout.
   - A flowchart diagram showing T5's prefix-driven architecture.

---

## 3. How to Run

Execute the pipeline to run text summarization and save the performance dashboard:
```bash
python main.py
```

---

## Results

The pipeline generates short, coherent summaries and outputs the following metrics dashboard:

![T5 Summarization Results](summarization_t5_results.png)
