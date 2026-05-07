# CDCIR: CLIP-DINOv2 for Composed Image Retrieval

Composed Image Retrieval (CIR) takes a reference image and a textual modification (for example, "is darker colored and red with black lettering") and must return the target image that satisfies the described change. 

![CDCIR Gradio Web Interface](assets/example.png)

Most existing systems rely on CLIP as their visual backbone, but CLIP struggles to ground modifications that act on specific regions of the reference image. **CDCIR** solves this by fusing the language-aligned global semantics of **CLIP (ViT-B/16)** with the dense, locally coherent patch features of **DINOv2 (ViT-S/14)**. 

With only **7.22 M trainable parameters** and frozen backbones, CDCIR reaches an average Recall@10 of 40.22% and Recall@50 of 61.83% on FashionIQ. It matches the performance of a fully fine-tuned CLIP4CIR baseline that has 30x more trainable parameters and surpasses recent textual-inversion and diffusion-based methods.

## 🧠 Architecture Overview
* **Backbones:** Frozen CLIP and frozen DINOv2.
* **TQDKV Layer:** A text-query DINO key-value cross-attention layer that lets the CLIP text tokens look up, patch by patch, where in the reference image each modification applies.
* **Gated Fusion:** A gated three-way fusion mechanism that combines the attention-pooled output with CLIP's global image and text embeddings, yielding a composed query.

## 📂 Repository Structure
* `models.py`: PyTorch implementation of the TQDKV layer and Combiner network.
* `feature_extraction.py`: Preprocessing and feature extraction logic for CLIP and DINOv2.
* `retrieval.py`: Gallery management and fast cosine-similarity retrieval logic.
* `app.py`: Gradio web interface for real-time interactive retrieval.

## 🚀 How to Run the Demo

### Prerequisites
1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
