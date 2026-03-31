# VideoLLaMA2 Development Instructions

## Project Overview

**VideoLLaMA2** is an advanced spatial-temporal video-language understanding model supporting multi-modal inputs (video, image, audio). The codebase is production-ready with:
- Multiple LLM backbones (Llama, Mistral, Mixtral, Qwen2)
- Vision-language pretraining and instruction-tuning pipelines
- Comprehensive evaluation across 10+ video understanding benchmarks
- Web/CLI serving infrastructure with distributed inference support

**Key Reference:** arXiv:2406.07476 | [HuggingFace Hub](https://huggingface.co/collections/DAMO-NLP-SG/videollama-2-6669b6b6f0493188305c87ed)

---

## Architecture Overview

```
┌─────────────────────────────────────┐
│ LLM Backbone                        │  (Llama/Mistral/Mixtral/Qwen2)
│ - videollama2_llama.py             │  
│ - videollama2_mistral.py, etc.     │
└─────────────────────────────────────┘
           ↑ Receives embeddings
┌─────────────────────────────────────┐
│ Multimodal Projector                │  (linear, stc_connector_v35)
│ - projector.py                      │  Projects vision/audio to LLM space
└─────────────────────────────────────┘
           ↑ Receives features
┌─────────────────────────────────────┐
│ Vision Tower + Audio                │  (SigLIP encoder + audio processing)
│ - encoder.py                        │  Temporal: 8-32 frames @ 1fps
└─────────────────────────────────────┘
```

**Core Components:**
- `videollama2/model/` - Architecture implementations
- `videollama2/train.py` - Training entry point
- `videollama2/videollama2_trainer.py` - Custom Trainer with LoRA/QLoRA support
- `videollama2/eval/` - Benchmark evaluation scripts
- `videollama2/serve/` - Inference serving (CLI, Gradio, SGLang)
- `scripts/` - Training/evaluation bash scripts

---

## Development Setup

### Installation

```bash
# Option 1: Development Mode (Recommended)
pip install -r requirements.txt
pip install flash-attn==2.5.8 --no-build-isolation

# Option 2: Package Mode (For deployment)
pip install -e .
pip install flash-attn==2.5.8 --no-build-isolation
```

**Environment Requirements:**
- Python >= 3.8
- PyTorch >= 2.2.0 with CUDA >= 11.8
- transformers == 4.40.0 (for exact paper reproduction)
- Recommended: 40GB+ GPU memory for 7B models (80GB+ for 70B)

### Offline Development Mode
```bash
# Useful for environments without internet access
pip install -r requirements.txt
TRANSFORMERS_OFFLINE=1 python videollama2/train.py ...
```

---

## Code Organization & Conventions

### Modal Token Indexing (constants.py)
```python
IMAGE_TOKEN_INDEX = -200      # <image> token
VIDEO_TOKEN_INDEX = -201      # <video> token  
AUDIO_TOKEN_INDEX = -202      # <audio> token
NUM_FRAMES = 8                # Default temporal frames
NUM_FRAMES_PER_SECOND = 1     # Sample rate (1 = every 1s)
```
When adding new modalities, follow this pattern with unique negative indices.

### Model Type Naming
- Format: `videollama2[_<llm_backbone>]`
- Examples: `videollama2_llama`, `videollama2_qwen2`, `videollama2_mixtral`
- Add to registry in `videollama2/model/__init__.py`

### Projector Architecture Types
- `linear` - Simple linear projection
- `stc_connector_v35` - Spatial-temporal-channel connector with temporal modeling
Configured via `projector_type` argument in training scripts.

### Vision Tower Configuration
- Primary: `google/siglip-so400m-patch14-384` (recommended)
- Alternatives: Any CLIP-compatible encoder from timm
- Frame resolution: 384x384 (per frame before aspect ratio handling)

---

## Common Development Workflows

### 1. Training Workflows

**Pretraining (Vision-Language Alignment)**
```bash
# Aligns vision tower and projector; LLM frozen
bash scripts/vllava/pretrain.sh \
  --model-path <base_llm_path> \
  --vision-tower google/siglip-so400m-patch14-384 \
  --output-dir ./outputs/pretrain
```

**Standard Fine-tuning**
```bash
# Full model training with DeepSpeed ZeRO-3
bash scripts/custom/finetune.sh \
  --model-path <pretrained_checkpoint> \
  --num-frames 16 \
  --output-dir ./outputs/finetune
```

**LoRA Fine-tuning (Memory Efficient)**
```bash
# Low-rank adapters on existing weights - 50% less memory
bash scripts/custom/finetune_lora.sh \
  --model-path <pretrained_checkpoint> \
  --lora-r 64 \
  --lora-alpha 128 \
  --output-dir ./outputs/finetune_lora
```

**QLoRA Fine-tuning (Extreme Efficiency)**
```bash
# 4-bit quantization + LoRA - fit 72B models on 24GB GPU
bash scripts/custom/finetune_qlora.sh \
  --model-path <pretrained_checkpoint> \
  --output-dir ./outputs/finetune_qlora
```

**Multi-GPU Distributed Training**
- Scripts automatically use `torchrun` with DeepSpeed
- ZeRO Stage 3 (scripts/zero3.json) for 70B+ models / multi-node
- ZeRO Stage 2 (scripts/zero2.json) for 7B-8x7B single-node
- Key settings: `overlap_comm: true`, `contiguous_gradients: true`

### 2. Evaluation Workflows

**Video QA (Multi-Choice) - MVBench Example**
```bash
bash scripts/eval/eval_video_mcqa_mvbench.sh \
  --model-path <checkpoint> \
  --video-folder /path/to/mvbench \
  --output-dir ./results
```

**Video Captioning - MSVC Example**
```bash
bash scripts/eval/eval_video_cap_msvc.sh \
  --model-path <checkpoint> \
  --output-dir ./results
```

**Supported Benchmarks:**
| Task | Benchmarks |
|------|-----------|
| Multi-Choice QA | MVBench, VideoMME, EgoSchema, Perception Test |
| Open-Ended QA | ActivityNet, VCGPT (5 subtasks) |
| Captioning | MSVC (2 aspects) |

### 3. Inference Workflows

**CLI Inference**
```bash
python videollama2/serve/cli.py \
  --model-path DAMO-NLP-SG/VideoLLaMA2-7B-16F \
  --video-path sample.mp4 \
  --prompt "Describe this video"
```

**Web UI (Gradio)**
```bash
python videollama2/serve/gradio_web_server.py \
  --model-path DAMO-NLP-SG/VideoLLaMA2-7B-16F \
  --num-gpus 1
```

**Distributed Inference (Multi-Worker)**
```bash
# Controller coordinates multiple inference workers
python videollama2/serve/controller.py
python videollama2/serve/model_worker.py --model-name videollama2-7b
python videollama2/serve/gradio_web_server.py --controller-url http://localhost:21001
```

---

## File Structure Reference

```
videollama2/
├── model/
│   ├── __init__.py                    # Model registry (VLLMs, VLLMConfigs dicts)
│   ├── videollama2_arch.py            # Base architecture pattern
│   ├── videollama2_llama.py           # Llama backbone
│   ├── videollama2_mistral.py         # Mistral backbone
│   ├── videollama2_mixtral.py         # Mixtral backbone (8x7B)
│   ├── videollama2_qwen2.py           # Qwen2 backbone
│   ├── encoder.py                     # Vision tower (SigLIP, ViT)
│   └── projector.py                   # Multimodal projector layers
├── eval/
│   ├── inference_video_*.py           # Generate model predictions
│   └── eval_video_*.py                # Score predictions (LLM-based or metric-based)
├── serve/
│   ├── cli.py                         # Command-line inference
│   ├── gradio_web_server.py           # Web UI
│   ├── controller.py                  # Multi-worker coordinator
│   ├── model_worker.py                # Individual inference worker
│   └── sglang_worker.py               # SGLang backend (optimized inference)
├── train.py                           # Training entry point
├── videollama2_trainer.py             # Custom Trainer class
├── conversation.py                    # Conversation templates (SINGLE, TWO, PLAIN, LLAMA2, QWEN)
├── constants.py                       # Modal indices, frame configs
├── mm_utils.py                        # Video/image processing (tokenization, resizing)
└── utils.py                           # Logger, utilities

scripts/
├── custom/                            # Standard training scripts
│   ├── finetune.sh                    # Full model training
│   ├── finetune_lora.sh               # LoRA training
│   └── finetune_qlora.sh              # QLoRA training
├── vllava/                            # Pre-training + fine-tuning pipeline
│   ├── pretrain.sh
│   └── (implicit finetune follows pretrain.sh output)
├── eval/                              # Evaluation scripts by benchmark
│   ├── eval_video_mcqa_mvbench.sh
│   ├── eval_video_oqa_activitynet.sh
│   └── ...
├── zero2.json                         # DeepSpeed ZeRO-2 config
└── zero3.json                         # DeepSpeed ZeRO-3 config
```

---

## Best Practices

### ✅ DO:

1. **Use versioned dependencies** - requirements.txt pins all versions (transformers==4.40.0 crucial for paper results)
2. **Enable DeepSpeed** - Always use `--deepspeed` flag; it handles distributed training and memory optimization automatically
3. **Experiment with frame counts** - 8, 16, 32 frames offer different speed/quality tradeoffs; tune for your dataset
4. **Log with W&B** - Integrate wandb for reproducible experiment tracking
5. **Use flash-attn** - Significantly speeds up attention computation; install without build isolation
6. **Freeze components during pretraining** - Keeps vision tower and LLM stable; only train projector
7. **Test on single GPU first** - Before multi-GPU runs, validate single-GPU training works
8. **Version model checkpoints** - Use descriptive names: `siglip_tcv35_7b_16f_v1` (encoder_projector_backbone_frames_version)

### ❌ DON'T:

1. **Don't modify conversation templates without testing** - impacts tokenization and model output quality
2. **Don't mix ZeRO stages mid-training** - Stage 3 and Stage 2 have incompatible optimizer states
3. **Don't assume uniform frame dimensions** - Always handle aspect ratio properly (see mm_utils.py)
4. **Don't forget to merge LoRA weights** - LoRA adapters need merging into base model for deployment
5. **Don't train vision tower and projector simultaneously without pretraining** - Can destabilize training
6. **Don't change NUM_FRAMES_PER_SECOND without resampling data** - Will break temporal consistency
7. **Don't use full precision (FP32) for 70B+ models** - Use BF16 or QLoRA; FP32 won't fit on 24GB GPUs

### Common Pitfalls:

| Issue | Solution |
|-------|----------|
| CUDA OOM during training | Enable ZeRO-3, reduce batch size, use QLoRA, or increase gradient accumulation |
| Model predicts repetitive tokens | Check `max_new_tokens` in inference config; increase if truncating |
| Evaluation crashes on large videos | Frame sampling might create invalid segments; adjust `num_frames` |
| Mismatched token indices | Ensure custom modalities use unique negative indices (< -202) in constants.py |
| Slow inference | Use sglang_worker.py instead of model_worker.py for 2-3x speedup |

---

## Extending the Model

### Adding a New LLM Backbone

1. **Create new model file:** `videollama2/model/videollama2_<backbone>.py`
   ```python
   from videollama2.model.videollama2_arch import VideoLLaMAArchForCausalLM
   
   class VideoLLaMAForCausalLM_<Backbone>(VideoLLaMAArchForCausalLM):
       # Implement backbone-specific initialization
       pass
   ```

2. **Register in `videollama2/model/__init__.py`:**
   ```python
   VLLMs = {
       "videollama2_qwen2": VideoLLaMAForCausalLM_Qwen2,
       "videollama2_<newname>": VideoLLaMAForCausalLM_<NewBackbone>,  # Add here
   }
   ```

3. **Add config:** Register model config in VLLMConfigs dict
4. **Test:** Run quick training script with `--model-type videollama2_<newname>`

### Adding a New Vision Tower

1. Update `encoder.py` to support new encoder:
   ```python
   if "new-encoder" in vision_tower_name:
       self.image_processor = AutoImageProcessor.from_pretrained(vision_tower_name)
       self.vision_tower = timm.create_model(vision_tower_name)
   ```

2. Update `mm_utils.py` if image preprocessing differs (e.g., different input resolution)
3. Adjust projector input dimension in training script

### Adding a New Benchmark

1. **Inference script:** Create `videollama2/eval/inference_video_<benchmark>.py`
   - Extract frames, tokenize videos
   - Generate model predictions batch-wise
   - Save predictions to JSON

2. **Evaluation script:** Create `videollama2/eval/eval_video_<benchmark>.py`
   - Load predictions JSON
   - Compute metrics (accuracy, BLEU, CIDEr, etc.)
   - Output results table

3. **Bash wrapper:** Create `scripts/eval/eval_video_<benchmark>.sh`

---

## Testing & Validation

### Quick Sanity Check
```bash
# Test with a synthetic 2-frame video, single GPU
python videollama2/train.py \
  --model-path meta-llama/Llama-2-7b-hf \
  --vision-tower google/siglip-so400m-patch14-384 \
  --num-frames 2 \
  --per-device-train-batch-size 1 \
  --max-steps 5 \
  --output-dir ./test_output
```

### Verify Model Registry
```bash
python -c "from videollama2.model import VLLMs; print(list(VLLMs.keys()))"
```

### Check Data Loading
```python
# In Python interactive shell
from videollama2.mm_utils import VideoProcessor
processor = VideoProcessor(num_frames=16)
frames = processor("path/to/video.mp4")
print(frames.shape)  # Should be (16, 3, 384, 384)
```

---

## Performance Optimization Tips

- **Flash Attention:** Critical for 7B models; 2-3x speedup in attention computation
- **Gradient Checkpointing:** Reduce memory at cost of ~10% training time (enabled by default with ZeRO-3)
- **Batch Size Tuning:** 
  - Single 40GB GPU: batch_size=4, gradient_accumulation=1 (7B); batch_size=1, gradient_accumulation=4 (70B)
  - Multi GPU (8x40GB): batch_size=4, gradient_accumulation=1 locally, ~32-64 effective globally
- **Frame Count:** 16 frames balances speed/quality; use 8 for rapid iteration, 32 for final runs
- **Data Sampling:** Efficient HDF5 or memmap storage for large video datasets

---

## Debugging

### Enable Verbose Logging
```bash
TRANSFORMERS_VERBOSITY=debug python videollama2/train.py ...
```

### DeepSpeed Debugging
```bash
# Check distributed setup
python -c "import deepspeed; deepspeed.utils.logger.logger.setLevel('DEBUG')"
```

### Profile Training
```bash
python -m cProfile -m videollama2.train ... > profile.txt
```

---

## References

- **Paper:** arXiv:2406.07476
- **HuggingFace Models:** https://huggingface.co/collections/DAMO-NLP-SG/videollama-2-6669b6b6f0493188305c87ed
- **Benchmarks:** VideoMME, MVBench, ActivityNet, EgoSchema, MSVC, etc.
- **Key Dependencies:** transformers 4.40.0, deepspeed 0.13.1, timm 1.0.3

---

*Last updated: 2026-03-15*
