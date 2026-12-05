<div align="center">

<h1>PanoVGGT<br>Feed-Forward 3D Reconstruction from Panoramic Imagery</h1>

<p>
  Yijing Guo<sup>1</sup> · Mengjun Chao<sup>1</sup> · Luo Wang<sup>1</sup> · Tianyang Zhao<sup>1</sup><br>
  Haizhao Dai<sup>1</sup> · Yingliang Zhang<sup>2</sup> · Jingyi Yu<sup>1</sup> · Yujiao Shi<sup>1†</sup>
</p>

<p><sub><sup>1</sup> ShanghaiTech University &nbsp;·&nbsp; <sup>2</sup> Sudo &nbsp;·&nbsp; † Corresponding author</sub></p>

<p>
  <a href="https://arxiv.org/abs/2603.17571"><img src="assets/readme/paper.png" alt="Paper on arXiv" height="36"></a>
  &nbsp;
  <a href="https://github.com/YijingGuo-June/PanoVGGT/tree/main"><img src="assets/readme/code.png" alt="Source code" height="36"></a>
  &nbsp;
  <a href="https://huggingface.co/YijingGuo/PanoVGGT"><img src="assets/readme/weights.png" alt="Pretrained weights on Hugging Face" height="36"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/YijingGuo/PanoCity"><img src="assets/readme/dataset.png" alt="PanoCity dataset on Hugging Face" height="36"></a>
  &nbsp;
  <a href="https://yijingguo-june.github.io/PanoVGGT/#demos"><img src="assets/readme/demos.png" alt="Interactive reconstruction demos" height="36"></a>
</p>

<p>
  <a href="https://yijingguo-june.github.io/PanoVGGT/">Project Page</a> &nbsp;·&nbsp;
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p>
  <a href="#multi-view-reconstruction"><img src="assets/readme/cathedral.webp" alt="PanoVGGT point cloud orbit around a cathedral square, with a 360-degree input panorama inset" width="49%"></a>
  <a href="#long-route-reconstruction"><img src="assets/readme/yuto-mms.webp" alt="PanoVGGT point cloud accumulating along the YUTO MMS campus drive beside the original panorama and predicted trajectory" width="49%"></a>
</p>

<p><sub>Cathedral square from five panoramas (left) and a 2.39 km YUTO MMS drive sampled at 201 panoramas (right).</sub></p>

</div>

## Overview

**PanoVGGT** is a permutation-equivariant Transformer for 3D reconstruction from one or more unordered equirectangular panoramas. In a single forward pass, it predicts camera poses, dense radial depth, and 3D point clouds in a shared coordinate frame.

- **Spherical geometry.** Spherical-aware positional embeddings and three-axis SO(3) rotation augmentation account for the geometry of 360° images.
- **Unordered inputs.** The model reasons across views and uses stochastic anchoring during training to handle the choice of global reference frame.
- **PanoCity.** The public aerial panorama dataset contains **119,537** RGB panoramas with paired depth and pose annotations across Beijing, Jinan, and Ningbo. [Dataset card](https://huggingface.co/datasets/YijingGuo/PanoCity)

## Reconstruction demos

### Multi-view reconstruction

PanoVGGT reconstructs the cathedral square from five full 360° panoramas. The animation shows the colored point cloud and two of the input views. SAM 3.1 removes sky points as a post-processing step. [OmniPhotos source, CC BY 4.0](https://doi.org/10.15125/BATH-00948)

### Long-route reconstruction

The York University campus drive covers **2.39 km** of recorded travel. We sampled **201 panoramas** from YUTO MMS Sequence B Part 1, ran PanoVGGT on overlapping windows, and aligned the windows using predictions for shared RGB rays. The animation follows the predicted camera path as the map grows. [Source imagery](https://zenodo.org/records/10576909) · [YUTO MMS paper](https://doi.org/10.1177/02783649241261079)

## Method

<p align="center">
  <img src="assets/readme/method.webp" alt="PanoVGGT architecture with panorama rotation augmentation, spherical position embeddings, cross-view attention, and camera and point-map branches" width="100%">
</p>

## Release status

| Resource | Availability |
| --- | --- |
| Source code | [MIT-licensed inference, Gradio demo, training, and evaluation](https://github.com/YijingGuo-June/PanoVGGT/tree/main) |
| High-resolution checkpoint | [`model.pt` · recommended for inference and fine-tuning](https://huggingface.co/YijingGuo/PanoVGGT/resolve/main/model.pt) |
| Paper checkpoint | [`model_lowres.pt` · first-stage checkpoint for reproducing the paper](https://huggingface.co/YijingGuo/PanoVGGT/resolve/main/model_lowres.pt) |
| PanoCity | [CC BY 4.0 dataset on Hugging Face](https://huggingface.co/datasets/YijingGuo/PanoCity) · [Train, validation, and test indices](training/data/splits/panocity/) |

The paper and PanoCity were released in March 2026. The two checkpoints followed in April 2026. Additional weather data and the collection pipeline are planned.

## Quick start

### Install

The following example uses Python 3.11 on Linux with CUDA 12.4. The xFormers release is compatible with the PyTorch version pinned in [`requirements.txt`](requirements.txt).

```bash
git clone https://github.com/YijingGuo-June/PanoVGGT.git
cd PanoVGGT

conda create -n panovggt python=3.11 -y
conda activate panovggt

python -m pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 \
  xformers==0.0.28.post2 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

### Download the checkpoint

```bash
mkdir -p checkpoints
curl -fL https://huggingface.co/YijingGuo/PanoVGGT/resolve/main/model.pt \
  -o checkpoints/model.pt
```

Training uses two stages at **336 × 672** and **518 × 1036** (height × width). The released `model.pt` is the second-stage checkpoint. The paper’s quantitative results use the first-stage [`model_lowres.pt`](https://huggingface.co/YijingGuo/PanoVGGT/resolve/main/model_lowres.pt), evaluated at 518 × 1036.

### Run inference

Supply a folder of equirectangular images. The CLI exports camera poses, radial depth, and point clouds. The optional `--mask_dir` argument supplies valid-pixel masks for export.

```bash
python inference.py \
  --config training/config/default.yaml \
  --checkpoint checkpoints/model.pt \
  --image_dir /path/to/panoramas \
  --output_dir panovggt_output
```

### Launch the Gradio demo

```bash
python app.py \
  --config training/config/default.yaml \
  --checkpoint checkpoints/model.pt \
  --device cuda \
  --port 7860
```

Open `http://localhost:7860`. You can pass `--share` for a Gradio share link or `--tmp-dir` to choose a temporary session directory.

<details>
<summary>Repository layout</summary>

| Path | Contents |
| --- | --- |
| [`panovggt/`](panovggt/) | Model, geometry, and projections |
| [`inference.py`](inference.py) | Batch panorama inference |
| [`app.py`](app.py) | Gradio application |
| [`training/`](training/) | Training code, configs, and data splits |
| [`evaluation/`](evaluation/) | Evaluation scripts and metrics |
| [`examples/`](examples/) | Example panoramic sequences |

</details>

## Training

Configure the dataset paths in [`training/config/default_dataset.yaml`](training/config/default_dataset.yaml) and set the model and training parameters in [`training/config/default.yaml`](training/config/default.yaml). Start training from the repository root.

```bash
TORCH_NCCL_ASYNC_ERROR_HANDLING=1 torchrun --standalone --nproc_per_node=8 training/launch.py
```

## Evaluation

The evaluation script lists the dataset paths and available options.

```bash
python evaluation/eval_allpano.py --help
```

### High-resolution results

Results below use the released [high-resolution checkpoint](https://huggingface.co/YijingGuo/PanoVGGT/resolve/main/model.pt) at **518 × 1036** with three input frames per sequence in the multi-view fusion setting.

| Dataset | # Seq. | AUC@30 ↑ | AUC@15 ↑ | AUC@5 ↑ | AUC@3 ↑ | Abs Rel ↓ | RMSE ↓ | δ &lt; 1.25 ↑ | Global Overall Mean ↓ | Global Overall Med. ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AerialGo | 253 | 0.998 | 0.996 | 0.987 | 0.978 | 0.026 | 5.765 | 0.977 | 1.817 | 0.609 |
| Matterport3D | 129 | 0.902 | 0.854 | 0.701 | 0.581 | 0.052 | 0.218 | 0.971 | 0.059 | 0.034 |
| Stanford2D3DS | 37 | 0.917 | 0.881 | 0.809 | 0.757 | 0.046 | 0.248 | 0.968 | 0.057 | 0.033 |

## Citation

```bibtex
@article{guo2026panovggt,
  title   = {PanoVGGT: Feed-Forward 3D Reconstruction from Panoramic Imagery},
  author  = {Guo, Yijing and Chao, Mengjun and Wang, Luo and Zhao, Tianyang
             and Dai, Haizhao and Zhang, Yingliang and Yu, Jingyi and Shi, Yujiao},
  journal = {arXiv preprint arXiv:2603.17571},
  year    = {2026}
}
```

## License and credits

- The source code uses the [MIT license](LICENSE). The [model card](https://huggingface.co/YijingGuo/PanoVGGT) lists the weights under MIT. The PanoCity dataset uses [CC BY 4.0](https://huggingface.co/datasets/YijingGuo/PanoCity).
- The cathedral animation uses frames from *OmniPhotos* by Tobias Bertel, Mingze Yuan, Reuben Lindroos, and Christian Richardt. The frames were sampled and resized for reconstruction and visualization. [Dataset](https://doi.org/10.15125/BATH-00948) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The drive animation adapts *YUTO MMS* by Yujia Zhang, SeyedMostafa Ahmadi, Jungwon Kang, Zahra Arjmandi, and Gunho Sohn at AUSM Lab. The frames were sampled and resized, and the animation is shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). [Dataset terms](https://ausmlab.github.io/yutomms/download.html)
- Outdoor sky masks were produced with [Meta SAM 3.1](https://huggingface.co/facebook/sam3.1).
