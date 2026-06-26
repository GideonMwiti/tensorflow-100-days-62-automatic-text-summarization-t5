import os
# Suppress TensorFlow and tokenizers warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import time
import numpy as np
import tensorflow as tf
from transformers import TFT5ForConditionalGeneration, AutoTokenizer
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

# ------------------------------------------------------------------ #
# Constants & Model Choice
# ------------------------------------------------------------------ #
MODEL_NAME = "t5-small"

# ------------------------------------------------------------------ #
# Summarization Dataset
# ------------------------------------------------------------------ #
CORPUS = {
    "Space Loon": (
        "Google's parent company Alphabet has announced that its high-altitude balloon project, Loon, "
        "which aimed to provide wireless internet access to rural areas, is being shut down. "
        "The project was launched nine years ago with great fanfare, showing promise in bringing "
        "connectivity to regions with poor infrastructure. However, despite successfully deploying "
        "balloons in Kenya and disaster zones in Puerto Rico, the company stated that it has not found "
        "a viable business model to make the project commercially sustainable. Alastair Westgarth, Loon's CEO, "
        "explained that while they found willing partners and built a ground-breaking solution, "
        "the road to commercial viability has proven much longer and riskier than anticipated. "
        "Loon will wrap up its operations over the next few months, and Alphabet plans to redirect "
        "the technology and team members to other projects within its portfolio."
    ),
    "Clean Energy": (
        "The transition to clean energy is accelerating globally, driven by sharp declines in the cost of "
        "solar panels and wind turbines, coupled with aggressive government climate policies. "
        "A new report from the International Energy Agency (IEA) highlights that renewable energy sources "
        "will account for over 90% of global electricity expansion over the next five years. "
        "This growth is particularly pronounced in China, the United States, and the European Union, "
        "where manufacturing capacities and regulatory incentives have surged. However, the report also warns "
        "that grid modernization and energy storage capabilities must keep pace to manage the intermittent nature "
        "of wind and solar power. Without significant infrastructure investment, some of the clean energy generated "
        "risks being wasted, highlighting the critical need for battery storage technologies."
    ),
    "Ocean Warming": (
        "A study published in the journal Nature Climate Change reveals that deep ocean warming is occurring "
        "at a faster rate than previously estimated, threatening marine ecosystems and accelerating sea-level rise. "
        "Researchers analyzed temperature records from floating ocean sensors called Argo floats, which measure "
        "heat content up to two kilometers deep. The data shows that the Earth's oceans have absorbed more than "
        "90% of the excess heat trapped by greenhouse gas emissions, with the deeper layers absorbing a disproportionate "
        "share in recent decades. This warming is causing thermal expansion of water, which accounts for about "
        "a third of global sea-level rise. Furthermore, warmer ocean temperatures are disrupting marine life, "
        "leading to widespread coral bleaching events and forcing fish species to migrate to cooler waters."
    )
}

def main():
    print("====================================================")
    print("Project 62: Automatic Text Summarization with T5")
    print("====================================================")

    # 1. Load Tokenizer & Model
    print("Step 1: Loading pre-trained T5 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    print("Step 2: Loading T5-small transformer model weights (TF)...")
    # Load PyTorch weights to TensorFlow on-the-fly via from_pt=True
    model = TFT5ForConditionalGeneration.from_pretrained(MODEL_NAME, from_pt=True)
    print("  Model loaded successfully.\n")

    # 2. Run Inference and Calculate Metrics
    print("Step 3: Generating summaries using 'summarize:' instruction format...")
    results = {}
    
    for key, text in CORPUS.items():
        print(f"\n--- Summarizing Passage: {key} ---")
        orig_words = len(text.split())
        orig_chars = len(text)
        
        # Prepend the task instruction: "summarize: "
        input_text = f"summarize: {text}"
        
        # Tokenize
        start_time = time.time()
        features = tokenizer([input_text], return_tensors='tf', max_length=512, truncation=True)
        
        # Generate summary using Beam Search decoding
        outputs = model.generate(
            input_ids=features['input_ids'],
            attention_mask=features['attention_mask'],
            num_beams=4,
            min_length=15,
            max_length=60,
            no_repeat_ngram_size=3,
            early_stopping=True
        )
        
        latency = time.time() - start_time
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        sum_words = len(summary.split())
        sum_chars = len(summary)
        compression_ratio = sum_words / orig_words
        
        results[key] = {
            "orig_text": text,
            "summary": summary,
            "orig_words": orig_words,
            "sum_words": sum_words,
            "orig_chars": orig_chars,
            "sum_chars": sum_chars,
            "ratio": compression_ratio,
            "time": latency
        }
        
        print(f"  Original Words : {orig_words} | Character Count: {orig_chars}")
        print(f"  Summary        : \"{summary}\"")
        print(f"  Summary Words  : {sum_words} | Character Count: {sum_chars}")
        print(f"  Compression    : {compression_ratio:.2%} | Latency: {latency:.2f}s")

    # 3. Create Dashboard Visuals
    print("\nStep 4: Drawing results dashboard...")
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.30)

    # ── Panel 1: Bar Chart of Word Counts ──
    ax1 = fig.add_subplot(gs[0, 0])
    labels = list(results.keys())
    orig_vals = [res["orig_words"] for res in results.values()]
    sum_vals = [res["sum_words"] for res in results.values()]
    
    x = np.arange(len(labels))
    width = 0.35
    
    ax1.bar(x - width/2, orig_vals, width, label='Original Word Count', color='#34495e', edgecolor='black', alpha=0.9)
    ax1.bar(x + width/2, sum_vals, width, label='Summary Word Count', color='#2ecc71', edgecolor='black', alpha=0.9)
    
    ax1.set_ylabel('Word Count', fontsize=11, fontweight='bold')
    ax1.set_title('Passage vs. Summary Word Count Comparison', fontsize=12, fontweight='bold', pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight='semibold')
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.3)

    # ── Panel 2: Table Summary of Generative Performance ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    ax2.set_title("T5 Summarization Quality Metrics", fontsize=12, fontweight='bold', pad=15)
    
    table_data = []
    for key, val in results.items():
        table_data.append([
            key,
            f"{val['orig_words']} -> {val['sum_words']}",
            f"{val['ratio']:.1%}",
            f"{val['time']:.2f}s"
        ])
        
    table = ax2.table(
        cellText=table_data,
        colLabels=["Source Passage", "Word Reduction", "Compression %", "Latency (sec)"],
        loc='center',
        cellLoc='center',
        colWidths=[0.30, 0.25, 0.22, 0.23]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 2.5)
    # Color header row
    for col in range(4):
        table[(0, col)].set_facecolor('#2980b9')
        table[(0, col)].get_text().set_color('white')
        table[(0, col)].get_text().set_weight('bold')

    # ── Panel 3: Highlighted Text Viewer (Sample 1: Space Loon) ──
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.axis('off')
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.set_title("Highlighted Original vs. Summary (Space Loon)", fontsize=12, fontweight='bold', pad=15)
    
    # Outer box
    ax3.add_patch(mpatches.Rectangle((0.2, 0.5), 9.6, 8.5, facecolor='#fdfefe', edgecolor='#bdc3c7', linewidth=1.5))
    
    sample_key = "Space Loon"
    sample = results[sample_key]
    
    ax3.text(0.5, 8.1, "ORIGINAL SOURCE TEXT (TRUNCATED):", fontsize=9.5, fontweight='bold', color='#34495e')
    
    # Simple word wrapping of source text (first 3 sentences or so)
    source_words = sample["orig_text"].split()
    source_lines = [" ".join(source_words[i:i+9]) for i in range(0, min(len(source_words), 45), 9)]
    y_coord = 7.5
    for line in source_lines:
        ax3.text(0.5, y_coord, line, fontsize=8.5, color='#7f8c8d')
        y_coord -= 0.45
    if len(source_words) > 45:
        ax3.text(0.5, y_coord, "[... truncated for visualization ...]", fontsize=8, color='#7f8c8d', fontstyle='italic')
        y_coord -= 0.45
        
    y_coord -= 0.4
    ax3.text(0.5, y_coord, "T5 GENERATED SUMMARY:", fontsize=9.5, fontweight='bold', color='#27ae60')
    y_coord -= 0.55
    
    # Word wrap summary
    sum_words_list = sample["summary"].split()
    sum_lines = [" ".join(sum_words_list[i:i+8]) for i in range(0, len(sum_words_list), 8)]
    for line in sum_lines:
        ax3.text(0.5, y_coord, line, fontsize=10.5, fontweight='bold', color='#16a085',
                 bbox=dict(facecolor='#e8f8f5', edgecolor='#a3e4d7', boxstyle='round,pad=0.2'))
        y_coord -= 0.60

    # ── Panel 4: T5 Architecture Pipeline Flowchart ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    ax4.set_title("T5 Prefix-Driven Summarization Flow", fontsize=12, fontweight='bold')

    flow_boxes = [
        (5.0, 9.2, "Prefix Formatting", "Prepend task instruction: \"summarize: [Source Text]\"", "#7f8c8d"),
        (5.0, 7.2, "SentencePiece Tokenization", "Maps subwords to token ID tensors", "#3498db"),
        (5.0, 5.2, "Bidirectional Encoder (T5)", "Computes self-attention state representations", "#9b59b6"),
        (5.0, 3.2, "Causal Decoder & Cross-Attention", "Autoregressively decodes summaries (beam width = 4)", "#e67e22"),
        (5.0, 1.2, "Generated Summary Output", "Returns post-processed short-text tokens", "#2ecc71")
    ]
    
    for x, y_coord, title, desc, color in flow_boxes:
        ax4.add_patch(mpatches.FancyBboxPatch(
            (x - 3.8, y_coord - 0.65), 7.6, 1.3,
            boxstyle="round,pad=0.08", facecolor=color, alpha=0.12, edgecolor=color, linewidth=2.0))
        ax4.text(x, y_coord + 0.18, title, ha='center', va='center', fontsize=9.5, color=color, fontweight='bold')
        ax4.text(x, y_coord - 0.32, desc, ha='center', va='center', fontsize=8, color='#34495e')
        
        # Draw connector arrow down to next box
        if y_coord > 2.0:
            ax4.annotate('', xy=(x, y_coord - 0.73), xytext=(x, y_coord - 1.48),
                         arrowprops=dict(arrowstyle="->", color="#bdc3c7", lw=2.0))

    fig.suptitle("Project 62: Automatic Text Summarization (T5-small)\n"
                 "Pretrained Multi-Task Seq2Seq Transformer  |  Beam Search Decode (num_beams=4)",
                 fontsize=14, fontweight='bold', color='#2c3e50', y=0.96)
                 
    output_filename = "summarization_t5_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"\n[OK] Evaluation dashboard saved as '{output_filename}'")
    print("====================================================")

if __name__ == "__main__":
    main()
