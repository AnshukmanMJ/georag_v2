# Detailed Mathematical and Architectural Explanation: GeoRAG

## This document provides a rigorous mathematical breakdown and architectural deep-dive into the **GeoRAG** framework.

## 1. Multimodal Hypersphere

In traditional RAG pipelines, vector indexes operate exclusively within a single modality (typically text). GeoRAG overcomes this limitation by aligning two completely heterogeneous data spaces—multi-spectral/RGB satellite imagery patches ($x_v$) and unstructured textual climate/geological bulletins ($x_t$)—into a single, unified coordinate system: a shared vector hypersphere of dimension $d = 768$.

### A. Feature Extraction & Embedding Mechanics

Let $x_v$ denote a target satellite image patch of shape $(224 \times 224 \times 3)$, and $x_t$ denote its corresponding textual sequence.

1. **Vision Representation Layer ($f_v$):** The image patch is tokenized into non-overlapping spatial patches by a Vision Transformer backbone (`google/vit-base-patch16-224`). The raw global visual feature map is derived by isolating the final hidden state representation of the dedicated `[CLS]` token:
   $$\mathbf{h}_v = \text{ViT}(x_v) \in \mathbb{R}^{d_v} \quad (d_v = 768)$$

2. **Textual Representation Layer ($f_t$):** The text block is parsed into a sequence of sub-word tokens of maximum length $L$. To avoid text representation degradation caused by zero-padded sequences, we apply a token-masked global average pooling operation over the final hidden states of the transformer backbone (`sentence-transformers/all-mpnet-base-v2`):
   $$\mathbf{h}_t = \frac{1}{\sum_{i=1}^{L} m_i} \sum_{i=1}^{L} \left( \text{Transformer}(x_t)_i \cdot m_i \right) \in \mathbb{R}^{d_t} \quad (d_t = 768)$$
   Where $m_i \in \{0, 1\}$ is the binary attention mask element filtering out trailing padding indices.

### B. Hyperspherical Projection and Normalization

Because the native output spaces of independently initialized weights are semantically disjointed, separate linear mapping matrices $W_v \in \mathbb{R}^{d \times d_v}$ and $W_t \in \mathbb{R}^{d \times d_t}$ project both vectors into the target dimension $d$.

To prevent optimization instability stemming from variance in vector magnitudes, both projected outputs are explicitly $L_2$-normalized onto the surface of a unit hypersphere:

$$\mathbf{z}_v = \frac{W_v \mathbf{h}_v}{\|W_v \mathbf{h}_v\|_2}, \quad \mathbf{z}_t = \frac{W_t \mathbf{h}_t}{\|W_t \mathbf{h}_t\|_2}$$

This mathematical constraint forces the vector length to $\|\mathbf{z}\|_2 = 1$. Consequently, the standard dot product between any vision vector and text vector simplifies directly to their exact **Cosine Similarity**:

$$\text{Sim}(\mathbf{z}_v, \mathbf{z}_t) = \langle \mathbf{z}_v, \mathbf{z}_t \rangle = \mathbf{z}_v^T \mathbf{z}_t \in [-1, 1]$$

---

## 2. Optimization: Symmetrical InfoNCE Loss

To structure this shared space during training, the network optimizes an InfoNCE objective using **Multiple Negatives Ranking (MNR)** loss.

For a mini-batch of size $N$, we inject $N$ parallel, ground-truth matched geospatial image-text pairs: $(x_{v,1}, x_{t,1}), \dots, (x_{v,N}, x_{t,N})$. For an individual vision vector $\mathbf{z}_{v,i}$, its parallel text vector $\mathbf{z}_{t,i}$ serves as the true positive class target, while the remaining $N-1$ text samples within the same mini-batch act as **in-batch negatives** (structural hard distractors).

The system computes an $N \times N$ similarity matrix and optimizes cross-entropy loss bidirectionally along both axes:

### A. Image-to-Text Classification ($I \rightarrow T$)

$$\mathcal{L}_{I \rightarrow T} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp\left(\mathbf{z}_{v,i}^T \mathbf{z}_{t,i} \cdot e^\tau\right)}{\sum_{j=1}^{N} \exp\left(\mathbf{z}_{v,i}^T \mathbf{z}_{t,j} \cdot e^\tau\right)}$$

### B. Text-to-Image Classification ($T \rightarrow I$)

$$\mathcal{L}_{T \rightarrow I} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp\left(\mathbf{z}_{t,i}^T \mathbf{z}_{v,i} \cdot e^\tau\right)}{\sum_{j=1}^{N} \exp\left(\mathbf{z}_{t,i}^T \mathbf{z}_{v,j} \cdot e^\tau\right)}$$

### C. Total Symmetric Objective Function

$$\mathcal{L}_{\text{Total}} = \frac{\mathcal{L}_{I \rightarrow T} + \mathcal{L}_{T \rightarrow I}}{2}$$

- **Log-Scale Temperature Parameter ($\tau$):** The coefficient $\tau$ is initialized as $\ln(1/0.07)$ and registered as a learnable `nn.Parameter`. By scaling the similarities by $e^\tau$, the network controls the steepness of the softmax distribution dynamically during backpropagation. This forces the model to heavily penalize highly ambiguous, out-of-distribution negative pairings rather than optimizing for easy, distinct samples.

---

## 3. Alignment with Hands-On LLM Engineering Paradigms

The technical design of GeoRAG transitions away from generic naive retrieval blocks toward advanced, production-grade LLM system patterns:

1. **Dense Retrieval Foundations:** Traditional keyword-based lexical search (e.g., BM25) fails completely on complex geospatial data because satellite images have no natural vocabulary, and scientific texts use dense, varied nomenclature. GeoRAG replaces lexical search with a continuous dense semantic index.
2. **Bi-Encoder Latency Decoupling:** Running a unified heavy cross-attention multi-modal transformer at query time is too slow for production. GeoRAG uses a **Bi-Encoder Layout**—independent vision and text tracks. This allows satellite patches and reference corpuses to be processed and indexed offline into an accelerated Qdrant database instance using Hierarchical Navigable Small World (HNSW) graphs, reducing online retrieval times to sub-millisecond windows.
3. **Agentic Multi-Hop Synthesis Loop:** Standard RAG setups suffer from single-hop limitations—they fetch data exactly once and write an answer. Complex environmental hypotheses require multi-hop reasoning loops (similar to the **ReAct: Reason + Action** framework):
   - **Hop 1 (Visual Location Tracking):** The user enters a complex query. The orchestrator LLM maps the natural text string to a vector, queries the Qdrant `image_collection`, and isolates matching satellite patch elements to extract geographic boundary coordinates from metadata.
   - **Hop 2 (Textual Localized Discovery):** Using the localized bounding coordinates found in Hop 1, the agent creates a targeted text query to search the `text_collection`, isolating local environmental, climate, or disaster logs.
   - **Hop 3 (Context Synthesis):** The retrieved structural vision IDs and dense text contexts are compiled into a highly structured prompt context and passed into a sequence-to-sequence model (`FLAN-T5-Base`) to generate an accurate, grounded analytical brief.

---

## 4. Scientific Literature References

The mathematical architecture, vector space mapping, and contrastive optimization strategies implemented in GeoRAG are built directly upon these foundational milestones:

- **Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2021). "Learning Transferable Visual Models From Natural Language Supervision." (OpenAI CLIP)**
  - _Contribution:_ Popularized the scalable dual-encoder architecture using bidirectional symmetric InfoNCE loss and in-batch negative contrastive estimation.
- **Knopp, L., et al. (2024). "GeoCLIP: Identity Clip for Geolocation Prediction."**
  - _Contribution:_ Proved that aligning satellite imagery features directly with text representations on a unified hypersphere allows neural networks to capture robust, fine-grained semantic insights of physical geography.
- **Karpukhin, V., et al. (2020). "Dense Passage Retrieval for Open-Domain Question Answering." (Facebook AI Research DPR)**
  - _Contribution:_ Proved that dense continuous bi-encoder spaces significantly outperform traditional keyword indices for text retrieval accuracy inside open-domain downstream generation (RAG) environments.
- **Sohn, K. (2016). "Improved Deep Metric Learning with Multi-class N-pair Loss Objective."**
  - _Contribution:_ Developed the core multi-class N-pair metric optimization layer (the structural forerunner to modern Multiple Negatives Ranking loss), proving that leveraging $N-1$ negative instances inside a parallel batch accelerates deep embedding convergence.
