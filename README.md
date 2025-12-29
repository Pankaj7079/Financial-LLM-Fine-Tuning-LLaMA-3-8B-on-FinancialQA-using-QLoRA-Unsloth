
# Financial LLM – Fine-Tuning LLaMA-3-8B on FinancialQA using QLoRA & Unsloth

> **A domain-adapted Financial Language Model fine-tuned on real SEC filings using QLoRA, Unsloth, and Retrieval-Augmented Generation (RAG).**

---

## Project Overview

This project focuses on building a **financially intelligent Large Language Model (LLM)** by fine-tuning **LLaMA-3-8B-Instruct** on a curated **FinancialQA dataset** derived from SEC 10-K filings.

The goal was to create a **lightweight, efficient, and production-ready Financial Analyst LLM** capable of answering company-specific financial questions using **retrieval-augmented context**, while staying within **single-GPU (Colab) constraints**.

This project demonstrates  fine-tuning and quantization to inference and real-world financial data retrieval.

---

##  Key Features

*  Domain-specific fine-tuning on **7,000+ financial Q&A samples**
*  **QLoRA (4-bit quantization)** for memory-efficient training
*  **Unsloth** for 2× faster fine-tuning on limited GPUs
*  **LoRA adapters** using PEFT
*  **RAG pipeline** using real SEC 10-K filings
*  **FAISS vector database** for fast semantic retrieval
*  Financial question answering with **context grounding**
*  Resume-ready, industry-relevant GenAI project

---

##  System Architecture

```
User Question
     ↓
SEC 10-K Retrieval (SEC API) & HuggingFace Tokens
     ↓
Text Chunking
     ↓
Embedding Model (bge-large-en-v1.5)
     ↓
FAISS Vector Store
     ↓
Context Retrieval
     ↓
Fine-Tuned LLaMA-3-8B (QLoRA + Unsloth)
     ↓
Grounded Financial Answer
```

---

##  Dataset

* **Source:** `virattt/llama-3-8b-financialQA`
* **Size:** ~7,000 samples
* **Fields:**

  * Question
  * Context (SEC filing excerpts)
  * Answer
  * Ticker
  * Filing type (10-K)

Each sample is formatted using **LLaMA-3 instruction-style prompts** to ensure instruction alignment.

---

## ⚙️ Tech Stack & Tools

### 🔹 Model & Training

* **Base Model:** Meta LLaMA-3-8B-Instruct
* **Fine-Tuning:**

  * QLoRA (4-bit quantization)
  * LoRA adapters (rank=16)
  * PEFT
  * Unsloth (fast patching + gradient checkpointing)

### 🔹 Libraries & Frameworks

* PyTorch
* Hugging Face Transformers
* TRL (SFTTrainer)
* BitsAndBytes
* Accelerate
* Datasets

### 🔹 Retrieval & RAG

* SEC-API (real 10-K filings)
* LangChain
* FAISS (GPU)
* Sentence-Transformers
* Recursive Text Splitter

### 🔹 Infrastructure

* Google Colab GPU (L4 / T4)
* Mixed Precision (FP16 / BF16)

---

##  Training Configuration

| Parameter             | Value         |
| --------------------- | ------------- |
| Batch Size            | 2             |
| Gradient Accumulation | 4             |
| Effective Batch Size  | 8             |
| Learning Rate         | 2e-4          |
| Max Steps             | 60            |
| Optimizer             | AdamW (8-bit) |
| LoRA Rank             | 16            |
| Trainable Params      | ~42M          |
| Sequence Length       | 2048          |

---

##  Training Results

* **Training Loss:** Reduced from **4.58 → ~0.99**
* **Stable convergence** 
* Efficient learning despite aggressive quantization

This confirms that **QLoRA + Unsloth** is highly effective for domain adaptation under constrained resources.

---

##  Inference & Usage

The fine-tuned model can:

* Analyze **real company 10-K filings**
* Answer **finance-specific questions**
* Provide **context-grounded responses**
* Avoid hallucinations through retrieval grounding

Example:

```
Q: What were the primary drivers of Apple’s R&D expense increase?
A: Increased compensation, employee growth, engineering development costs,
   and expanded data center infrastructure.

---

##  What This Project Demonstrates

* Strong understanding of **LLM fine-tuning**
* Practical experience with **quantization & PEFT**
* Ability to build **real-world RAG systems**
* Efficient GPU utilization
* Financial domain knowledge
* Production-oriented GenAI thinking

---

##  Future Improvements

* RLHF / DPO alignment for financial safety
* Multi-document reasoning across filings
* Evaluation with financial benchmarks
* Deployment via FastAPI + vLLM

---

##  Author

**Pankaj Kumar(IIIT LUCKNOW)**