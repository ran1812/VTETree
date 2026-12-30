# Vision expert setup

VTETree follows [Visual Sketchpad's Gradio deployment](https://github.com/Yushi-Hu/VisualSketchpad/blob/7f311f1b8dd1f19016a85f2ee16c900af2b2403f/vision_experts/installation.md) for detection and depth. The segmentation adapter comes from the [VADAR](https://github.com/damianomarsili/VADAR) setup and uses Meta's **SAM 2.1 Hiera Base+**. Skip Visual Sketchpad's Semantic-SAM, SoM, and Detectron2 installation steps. Use the VTETree server scripts for all three models so the inputs and outputs match the clients.

The commands below assume Linux, Bash, Conda, Git, curl, and an NVIDIA GPU. Run them from the VTETree repository root. The launcher sets the working directory and Python import path for each model. It binds the services to localhost with Gradio sharing disabled.

## 1. Prepare Grounding DINO and Depth Anything

Both services share one environment. Grounding DINO builds a CUDA extension. Install a C++ compiler and a CUDA toolkit compatible with the PyTorch build first. The reference environment used CUDA 11.7. Check that `nvcc --version` and `torch.version.cuda` agree before building.

```bash
conda create -n vtetree-vision python=3.10 -y
conda activate vtetree-vision
python -m pip install "setuptools>=65,<81" wheel ninja
python -m pip install -r vision_experts/requirements-vision.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
nvcc --version

mkdir -p external
git clone https://github.com/Yushi-Hu/VisualSketchpad.git external/VisualSketchpad
git -C external/VisualSketchpad checkout 7f311f1b8dd1f19016a85f2ee16c900af2b2403f
DINO=external/VisualSketchpad/vision_experts/GroundingDINO
python -m pip install --no-build-isolation -e "$DINO"
mkdir -p "$DINO/weights"
curl -fL https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth \
  -o "$DINO/weights/groundingdino_swint_ogc.pth"
python -c 'from groundingdino import _C'
python -m pip check
```

- **Grounding DINO** reads `groundingdino/config/GroundingDINO_SwinT_OGC.py` and the checkpoint above. The text encoder may fetch `bert-base-uncased` on first launch.
- **Depth Anything** loads [LiheYoung/depth_anything_vitl14](https://huggingface.co/LiheYoung/depth_anything_vitl14) on first launch. The pinned checkout includes the local DINOv2 source under `Depth-Anything/torchhub/`. Keep that directory in place. This adapter uses the original Depth Anything model.

## 2. Prepare SAM 2.1

Use a separate environment for the newer PyTorch version. The adapter calls the image predictor with mask postprocessing disabled.

```bash
conda create -n vtetree-sam python=3.10 -y
conda activate vtetree-sam
python -m pip install "setuptools>=65,<81" wheel
python -m pip install -r vision_experts/requirements-sam2.txt
git clone https://github.com/facebookresearch/sam2.git external/sam2
git -C external/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -e external/sam2
mkdir -p external/sam2/checkpoints
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt \
  -o external/sam2/checkpoints/sam2.1_hiera_base_plus.pt
python -m pip check
```

The configuration is `sam2/configs/sam2.1/sam2.1_hiera_b+.yaml` inside the checkout. The build flag skips the optional extension. The adapter still uses a CUDA GPU at runtime.

## 3. Launch and verify

Follow [Start the three services](../README.md#start-the-three-services) from the project root. Leave the terminals open during inference. To stop a server, press Ctrl+C in its terminal.

| Symptom | What to check |
| --- | --- |
| Grounding DINO cannot import `_C` | Check GPU visibility, `CUDA_HOME`, and the CUDA toolkit version, then rebuild the editable package. |
| Depth Anything cannot find `hubconf.py` | Pass the Visual Sketchpad `Depth-Anything` directory to the launcher. |
| SAM 2 cannot locate its configuration | Check the SAM 2 revision, editable install, and Base+ checkpoint name. |
| A client cannot find `/predict` | Confirm the server has finished loading. Check the port, server Gradio version, and client address in `.env`. Exclude localhost from HTTP proxies. |

## Environment notes

The original runner used the OctoTools Conda environment with Hugging Face Hub 0.30.2 loaded separately. Detection and depth used a shared environment with PyTorch 1.13.1. SAM 2 used PyTorch 2.7.1 in a separate environment with Gradio 4 and its API dependencies loaded from the shared environment. SGLang itself is unnecessary for these adapters.

The supplied requirements separate these environments and express the Gradio 4 dependencies as installable packages. In particular, the server environments use Pillow 10.2.0 and gradio-client 1.1.1. The runner uses Pillow 11.1.0 and gradio-client 1.9.0. The reference runs used existing environments. Clean installs of these files have not been independently verified.
