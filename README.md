# VTETree

**Mitigating Tool Unawareness of VLM-Based Agents via Visual-Centric Tool-Evidence Tree**

[Method](#method) · [Results](#results) · [Demo](#demo) · [Installation](#installation) · [VStarBench evaluation](#vstarbench-evaluation) · [Citation](#citation)

VTETree is a training-free, zero-shot framework for vision-language agents. A detector can miss a child when prompted with `girl` yet return a useful crop for `person`. VTETree tries several tool configurations, checks the evidence they produce, and keeps useful observations available across branches of a search tree.

![VTETree architecture with the Tree Planner, Parallel Executor, evidence tree, and hierarchical tool cards](docs/assets/overview.png)

## Method

VTETree addresses two reasons why a frozen vision-language model can struggle with visual tools.

- **Tool-preference unawareness.** A model may choose a label or parameter that works poorly for a particular tool. The **Parallel Executor** proposes alternative commands for the same subgoal. The **Verifier** checks which results provide useful evidence.
- **Tool-cooperation unawareness.** An early mistake can steer subsequent tools toward the wrong region. The **Tree Planner** maintains alternative paths so the agent can revisit earlier observations, switch tools, and combine evidence from different branches.

The **Visual-Centric Tool-Evidence Tree** records how each observation depends on earlier tool calls. In the example below, a successful detection gives the visual question answering tool a crop to inspect. If detection fails, the planner can still explore the zoom branch.

![Tree evolution after detection succeeds or fails](docs/assets/evolution.png)

The main experiments used a maximum tree width of **B = 3** and **M = 5** candidate commands. On VStarBench with GPT-4.1, increasing M from 1 to 5 raised the valid-call rate from **54.3% to 70.5%**. A call counted as valid when a retained crop covered at least 90% of a ground-truth box.

## Results

Accuracy (%) from Tables 1 and 2 of the paper. Each row uses VTETree with the indicated backbone. Bold marks the highest score in each column.

| Backbone | VStarBench | HRBench4K | VLMsAreBlind¹ | MathVista | MathVision_MINI |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-4o | 83.8 | 74.1 | 59.8 | 66.2 | 35.2 |
| GPT-4.1 | 86.9 | 77.4 | **70.5** | 73.8 | **51.3** |
| Qwen2.5-VL-72B-Instruct | **88.5** | **77.6** | 62.6 | **75.4** | 39.5 |
| Qwen2.5-VL-7B-Instruct | 82.7 | 71.4 | 54.3 | 67.6 | 28.9 |

¹ The VLMsAreBlind subset contains one example per prompt and DPI combination.

On VStarBench, GPT-4.1 improves from 68.1% with direct prompting to 86.9% with VTETree, a gain of **18.8 percentage points**. The GPT-4.1 runner here follows the third repeat run. That run answered 167 of 191 questions correctly (87.4%). The 86.9% figure is the main result reported in Table 1.

This repository includes the VStarBench runner and evaluator. The other four benchmarks are reported here for context. The Qwen serving path is experimental.

## Demo

**What is the color of the little girl's shirt?** · [VStarBench example sa_17](demo/examples/direct_attributes@sa_17/request.json)

| Original image | Retained crop |
| :---: | :---: |
| <img src="demo/examples/direct_attributes@sa_17/sa_17.jpg" width="425" alt="Street scene with a child near the right edge"> | <img src="docs/assets/sa17-crop.jpg" width="196" alt="A child wearing a pink shirt beside an adult"> |

GPT-4.1 proposed five detector labels for this question — `person`, `child`, `girl`, `shirt`, and `clothing`. The verifier retained the crop above from the `person` call. The model answered **(C) Pink**, matching the reference answer.

## Installation

### Choose the environment for each component

VTETree uses six tools. **Three require separate model services.** The full runner connects to all three at startup, even when a question uses only one of them. Zoomer crops images locally. Image VQA and the Python code generator use the configured language model.

| Component | Conda environment | PyTorch | Model or checkpoint | Default port |
| --- | --- | --- | --- | ---: |
| VTETree runner | `vtetree` | 2.6.0 | GPT-4.1 API and Qwen image processor | — |
| Object detector | `vtetree-vision` | 1.13.1 | Grounding DINO Swin-T · `groundingdino_swint_ogc.pth` | 8081 |
| Depth estimator | `vtetree-vision` | 1.13.1 | Depth Anything ViT-L · `LiheYoung/depth_anything_vitl14` | 8082 |
| Segmenter | `vtetree-sam` | 2.7.1 | SAM 2.1 Hiera Base+ · `sam2.1_hiera_base_plus.pt` | 18080 |

The runner requirements come from the OctoTools Conda environment used for the experiments. We follow [Visual Sketchpad](https://github.com/Yushi-Hu/VisualSketchpad) for detection and depth. For segmentation we use SAM 2.1 with an adapter based on [VADAR](https://github.com/damianomarsili/VADAR). The server environments use different PyTorch and Gradio dependencies from the runner. Keep them separate.

### Install the runner

Run all commands from the repository root on Linux.

```bash
conda create -n vtetree python=3.10 -y
conda activate vtetree
python -m pip install -r requirements.txt
python -m pip check
bash scripts/run_demo.sh --check
```

The last command validates the two example images and requests without calling a model. It should list `direct_attributes@sa_17` and `direct_attributes@sa_30034`.

### Prepare the external models

Follow the [vision expert installation guide](vision_experts/README.md) once to create the two server environments, check out the source revisions, and download the weights. The guide uses the following layout.

```text
external/
├── VisualSketchpad/vision_experts/
│   ├── GroundingDINO/weights/groundingdino_swint_ogc.pth
│   └── Depth-Anything/torchhub/facebookresearch_dinov2_main/
└── sam2/checkpoints/sam2.1_hiera_base_plus.pt
```

Depth Anything downloads its ViT-L weights from Hugging Face on first launch. Grounding DINO may also download its BERT text encoder. For an offline deployment, populate the caches before disconnecting.

### Start the three services

Open three terminals at the repository root. Run one block per terminal and leave each service running. The examples use GPU 0. Change `CUDA_VISIBLE_DEVICES` to distribute the models across GPUs if needed.

**Terminal 1 · Grounding DINO**

```bash
conda activate vtetree-vision
CUDA_VISIBLE_DEVICES=0 bash scripts/serve.sh detector external/VisualSketchpad/vision_experts/GroundingDINO
```

**Terminal 2 · Depth Anything**

```bash
conda activate vtetree-vision
CUDA_VISIBLE_DEVICES=0 bash scripts/serve.sh depth external/VisualSketchpad/vision_experts/Depth-Anything
```

**Terminal 3 · SAM 2.1**

```bash
conda activate vtetree-sam
CUDA_VISIBLE_DEVICES=0 bash scripts/serve.sh sam2 external/sam2
```

### Configure the runner and check connectivity

In a fourth terminal, activate the runner and copy the configuration template on first use.

```bash
conda activate vtetree
cp -n .env.example .env
python scripts/check_experts.py
```

Expect three `OK` lines, one per Gradio `/predict` endpoint. This check queries the service APIs without sending any images. If a service is on a different host, edit its address in `.env` using the [configuration template](.env.example) before running the check.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Set a restricted key in the environment or local `.env` before inference. |
| `OPENAI_BASE_URL` | Optional API root for an OpenAI-compatible endpoint. |
| `VTETREE_PROCESSOR` | Defaults to `Qwen/Qwen2.5-VL-7B-Instruct`. The runner uses its processor to calculate image dimensions even for GPT-4.1. A local processor directory also works. |
| `GROUNDING_DINO_ADDRESS` | Defaults to `http://localhost:8081/`. |
| `DEPTH_ANYTHING_ADDRESS` | Defaults to `http://localhost:8082/`. |
| `SEGMENT_ADDRESS` | Defaults to `http://localhost:18080/`. |

## Run the demo

> **Execution and data access**  
> VTETree executes model-generated Python with the runner's permissions. Use a disposable, isolated environment with no personal files or long-lived credentials. Restrict network access to the intended services. The execution flag does not provide isolation. Prompts, images, and tool results may be sent to your configured model endpoint. Inference and grading may incur charges.

Run only the example shown above with the default model, `gpt-4.1-2025-04-14`.

```bash
bash scripts/run_demo.sh --index 0 --allow-code-execution
```

Open `runs/demo/results/output_0.json` to inspect `original_plan`, `Tool`, `Action`, `final_output`, and `token`. The corresponding crops are in `runs/demo/cache/0/`. Each run requires an empty output directory. To run both examples, omit `--index 0` and pass `--output runs/both`.

For a locally served Qwen model, set `OPENAI_BASE_URL` to its API root and pass `--model vllm-Qwen/Qwen2.5-VL-7B-Instruct`. The runner removes the `vllm-` prefix before sending the request.

## VStarBench evaluation

Prepare the full dataset separately under `data/vstar/processed/`. Follow the [two bundled examples](demo/examples). Each folder must contain a `request.json` and the image files it references. Include the question and lettered options in `query`, image filenames in `images`, and the correct option in `answer`, for example `(C)`.

| Folder prefix | Questions |
| --- | ---: |
| `direct_attributes@` | 115 |
| `relative_position@` | 76 |

```bash
bash scripts/run_vstar.sh --check
bash scripts/run_vstar.sh --allow-code-execution
python evaluation/score_vstar.py runs/vstar/results
```

The first command checks the category counts and prints sample IDs. Numeric indices follow the natural sort order of all input folders. Compare runs by sample ID if folder layouts differ.

The evaluator asks GPT-4o mini to extract an option letter from each answer and compares it with the local key. It expects 191 unique results. To grade the single example above, run `python evaluation/score_vstar.py runs/demo/results --expected 1`. If inference used a local endpoint, configure the evaluator process with an endpoint and key that support the grading model.

## Development

| Module | Responsibility |
| --- | --- |
| [Solver](vtetree/solver.py) | Parse plans, schedule steps, and save traces |
| [Planner](vtetree/models/planner.py) | Propose commands, verify evidence, replan, and synthesize answers |
| [Memory](vtetree/models/memory.py) | Track the tree and evidence dependencies |
| [Executor](vtetree/models/executor.py) | Run commands and maintain per-example state |
| [Tools](vtetree/tools) | Implement the six tool interfaces |

Run `python -m unittest discover -s tests -v` with the Qwen processor cached locally. Export `VTETREE_PROCESSOR` in the shell if you use a custom directory. The tests use scripted model responses and mock service clients. They exercise image cropping, evidence handling, tool registration, and answer extraction.

## Citation

```bibtex
@inproceedings{xiang2027vtetree,
  title     = {{VTETree}: Mitigating Tool Unawareness of {VLM}-Based Agents via Visual-Centric Tool-Evidence Tree},
  author    = {Xiang, Yuran and Wang, Zifan and Wu, Yunong and Wu, Yutong and Deng, Zhi-Hong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments and licensing

VTETree builds on OctoTools and uses vision service adapters derived from Visual Sketchpad and VADAR. The engine files acknowledge TextGrad. The demo images come from VStarBench. We thank the authors of these projects and the developers of Grounding DINO, Depth Anything, and SAM 2.

The [upstream notices](LICENSES/) cover OctoTools software and tasks. Third-party code, datasets, and model weights remain subject to their respective terms. A license for the original VTETree contributions has yet to be specified.
