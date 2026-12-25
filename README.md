# Image-Segmentation
Built-up area segmentation from Sentinel-1 SAR for cloudy conditions. A Restormer generates synthetic optical images from SAR, and a dual-stream DeepLabV3 fuses both through cross-attention, guided by a teacher trained on real Sentinel-2 images. Tested on Bangalore. Includes pretrained models and a Dockerized GUI.

# Built-up Area Segmentation from SAR and Synthetic Optical Images

Optical satellite images are well suited to mapping built-up areas, but clouds often block them. Sentinel-1 SAR works in any weather, but is harder to interpret. This project generates a synthetic optical image from SAR and uses both together, so no real optical image is needed at inference.

## How it works
1. **Probability maps:** a preliminary SAR-only model estimates where built-up areas are.
2. **SAR-to-optical translation:** a Restormer-style network turns SAR and the probability map into a SAR-derived optical representation, called synthetic optical here.
3. **Fusion:** two ResNet-50 encoders process SAR and optical features, which are combined with cross-attention and decoded by a DeepLabV3 head.
4. **Knowledge distillation:** a teacher that sees real Sentinel-2 images guides the student, which sees only SAR-derived inputs.

## Results
Bangalore test set: 784 tiles from a city not used for training or validation.

| Configuration | Built-up IoU | Built-up F1 | Mean IoU |
|---|---|---|---|
| SAR only (baseline) | 0.6133 | 0.7603 | 0.7611 |
| **SAR + SAR-derived (synthetic) optical + KD (proposed)** | **0.6214** | **0.7665** | **0.7638** |
| SAR + true optical (teacher, upper bound) | 0.6995 | 0.8232 | 0.8151 |

The baseline uses a single prediction. The other two use test-time augmentation (3 scales × 4 flips), and the proposed model also uses a threshold of 0.44 tuned on Jaipur.

## Run the dashboard
Choose SAR only, SAR + optical, or SAR + synthetic optical, then view the segmented image, ground truth, error map and scores. The dashboard uses the pretrained models and does no training.

You need Docker, about 30 GB of free space and, ideally, an NVIDIA GPU with an up-to-date driver.

### Option 1: ready-made image
Download `segmentation_laksh_acrs.tar.gz` (5.3 GB) from https://drive.google.com/drive/folders/1Txssq0soUDA04jf90fR-MpxtGWzDQjM6?usp=drive_link. The codes, models and test tiles are already inside.

```bash
docker load -i segmentation_laksh_acrs.tar.gz
docker run --gpus all -p 127.0.0.1:7860:7860 --name segmentation_laksh_acrs segmentation_laksh_acrs
```

Without an NVIDIA GPU, leave out `--gpus all`. It will be slow.

### Option 2: build it yourself
1. Clone this repository.
2. Put the `.pth` files from https://drive.google.com/drive/folders/1yCDOXVnTyXRsKVhqnTXVnulx9xqja5Mn?usp=sharing 
3. Put the test tiles from https://drive.google.com/drive/folders/1Txssq0soUDA04jf90fR-MpxtGWzDQjM6?usp=drive_link in `test/`, with the folders `sar`, `optical`, `masks` and `sar_probmaps`.
4. Run `docker compose up --build`.

With either option, open <http://localhost:7860>.

## Data
Tiles are 256×256 pixels at 10 m, with Sentinel-1 VV and VH, Sentinel-2 RGB, and built-up labels from ESA WorldCover.

| Split | Source | Tiles |
|---|---|---|
| Training | TUM Urban only | 3,999 |
| Training | Delhi | 868 |
| Training | Mumbai | 812 |
| Validation | Jaipur | 868 |
| Testing | Bangalore | 784 |
| **Total** | | **7,331** |

## Models
| File | Used for |
|---|---|
| `best_seg_mode1.pth` | SAR-only baseline |
| `best_teacher_dual_stream.pth` | Teacher: SAR + real optical |
| `best_stu_dual_stream_symmetric_kd.pth` | Student: SAR + synthetic optical |
| `latest_G_restormer.pth` | SAR-to-optical translator |
| `best_sar_seg.pth` | Preliminary model that makes the probability maps |

## Repository structure
```
app.py, engine.py, data.py    Dashboard, inference and metrics
restormer_generator.py        Translator model
templates/                    Dashboard page
codes/                        Research codes
weights/                      Model files (not in Git)
dataset_split/                Dataset (not in Git)
```

## Research codes (in the codes folder)
The steps, in order:

1. `train_sar_seg.py`: train the preliminary SAR-only model
2. `generate_sar_probmaps.py`: create the probability maps
3. `train_restormer_generator.py`: train the translator
4. `train_teacher_dual_stream.py`: train the teacher
5. `train_student_dual_stream_kd.py`: train the student

`sar_only_segmentation.py` is the separate baseline, and `show_probmaps.py` plots a probability map.

**The released codes are set to skip training**, so they don't overwrite the provided models. To retrain, set `EPOCHS` to 40 for the translator and 20 for the SAR-only baseline, and set `EVAL_ONLY = False` for the teacher and student (maximum 20 epochs). `train_sar_seg.py` is also set to 0 epochs.

## Implementation details
- **Teacher and student:** Dice + 0.5 focal loss, AdamW, learning rate 1e-4 with cosine annealing to 1e-6, batch size 4. Loss weights are 0.35 (auxiliary), 0.02 (output distillation) and 0.05 (feature distillation).
- **Translator:** L1, adversarial, Sobel edge and VGG perceptual losses weighted 100, 1, 10 and 10, with Adam at 2e-4 and batch size 4.
- **SAR-only baseline:** 0.5 cross-entropy + 0.5 Dice loss, batch size 16.
- **SAR encoder warm start:** the student code loads it from `best_sar_seg.pth`. The released student checkpoint, which gives the results above, was trained before this loading step was fixed and started from COCO-pretrained weights.
- **Training data:** the TUM tiles, called "Sen1-2" in the paper, are from SEN12MS.

## Citation
> Laksh Alawadhi and Prakhar Misra. "Cross-Attention Fusion and Knowledge Distillation of SAR and SAR-Derived Optical Representations for Cloud-Resilient Built-up Area Segmentation." 47th Asian Conference on Remote Sensing (ACRS), 2026.
