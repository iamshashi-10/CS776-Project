# Spatia+

---

## Quick Start & Inference

### Google Colab (Recommended)

The most direct and resilient way to execute Spatia+ is via our provided Google Colab notebook, which automates environment setup, checkpoint downloads, and networking over an Ngrok tunnel:

1. Open `Group3_inference_notebook.ipynb` in Google Colab.
2. Execute the cells sequentially. The notebook will automatically download the required model weights, clone the repository, and install all dependencies.
3. Once running, click the provided **Ngrok Public URL** to access the UI interface across the web.


**Launch Instructions:**

```bash
# To run the full system inside Colab or local machine with frontend bridging, 
# please use the provided Group3_inference_notebook.ipynb
```


---

## Codebase Structure

```text
CS776_Project/
├── api_server.py            # FastAPI backend server
├── custom_pipeline.py       # [*] Intercepted diffusion pipeline with novel mask blending
├── pipeline_engine.py       # Agentic multi-step execution loop
├── llm_provider.py          # LLM backend logic (Gemini/Groq routing)
├── config.py                # Abstract configuration schema
│
├── core/
│   ├── vlm_spatial_grounding.py   # [*] Language → Depth Zone topological mapping
│   ├── mobile_sam_segmenter.py    # [*] Click-to-Mask + Region Propagation algorithm
│   ├── critique_agent.py          # VLM-directed critique generation
│   └── edit_memory.py             # Agentic contextual short-term memory
│
├── utils/
│   ├── depth_estimator.py         # Monocular ONNX estimation lifecycle
│   └── lighting_utils.py          # [*] Monocular depth-aware synthetic relighting
│
├── frontend/                      # Web GUI configuration
├── tests/                         # Unit testing fixtures
├── models/                        # Pre-trained checkpoint directory (git-ignored)
└── outputs/                       # Algorithmic output caching
```

*Notes marked with `[*]` represent proprietary research contributions unique to this repository.*

---



## Literature Citations

- [CosXL](https://huggingface.co/stabilityai/cosxl) — Primary generation foundation
- [InstructPix2Pix](https://arxiv.org/abs/2211.09800) — Foundational instruction translation
- [Depth Anything V2](https://arxiv.org/abs/2406.09414) — Geometric topology mapping
- [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) — Foundational spatial classification
- [MobileSAM](https://arxiv.org/abs/2306.14289) — Algorithmic area segmentation
- [IP-Adapter](https://arxiv.org/abs/2308.06721) — Algorithmic stylistic injection
