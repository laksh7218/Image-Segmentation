# Built-up Area Segmentation from SAR and Synthetic Optical Images

This is the code for my [ACRS 2026 paper](https://acrs2026.in/uploadfiles/fullpaper/ACRS26_ABS_O811603_ACRS26R_297012_Laksh_ACRS.pdf) on mapping built-up areas when clouds block the optical images.

Sentinel-1 SAR works in any weather, but it is harder to read than an optical image. So I first generate a synthetic optical image from SAR, and then use both together for segmentation. Real optical images are used only during training. At test time the model needs only SAR.

I have already trained all the models and shared the `.pth` files, so you don't have to train anything. You can directly open the dashboard or run the codes to get the results below.

**Links(you can get access by sending a message through linkedin or [mail](lakshalawadhi7218@gmail.com)) at :** [Paper](https://acrs2026.in/uploadfiles/fullpaper/ACRS26_ABS_O811603_ACRS26R_297012_Laksh_ACRS.pdf) | [Trained models (.pth files)](https://drive.google.com/drive/folders/1yCDOXVnTyXRsKVhqnTXVnulx9xqja5Mn?usp=sharing) | [Dataset](https://drive.google.com/drive/folders/1Txssq0soUDA04jf90fR-MpxtGWzDQjM6?usp=drive_link) | [Docker image](https://drive.google.com/drive/folders/1Txssq0soUDA04jf90fR-MpxtGWzDQjM6?usp=drive_link)

## How it works

1. A SAR-only model first makes a probability map of where built-up areas could be.
2. A Restormer-style network takes SAR and this map and generates the synthetic optical image.
3. Two ResNet-50 encoders extract features from SAR and synthetic optical. These are fused with cross-attention, and a DeepLabV3 head gives the final mask.
4. During training, a teacher model that sees real Sentinel-2 images guides the student, which sees only SAR and synthetic optical.

## Results

I tested on 784 tiles from Bangalore. This city was not used for training or validation.

| Configuration | Built-up IoU | Built-up F1 | Mean IoU |
|---|---|---|---|
| SAR only (baseline) | 0.6133 | 0.7603 | 0.7611 |
| **SAR + synthetic optical + KD (proposed)** | **0.6214** | **0.7665** | **0.7638** |
| SAR + true optical (teacher, upper bound) | 0.6995 | 0.8232 | 0.8151 |

The baseline uses a single prediction. The other two use test-time augmentation (3 scales × 4 flips). For the proposed model I also used a threshold of 0.44, tuned on Jaipur.

## Run the dashboard

In the dashboard you can choose SAR only, SAR + optical, or SAR + synthetic optical, and see the segmented image, ground truth, error map and scores.

You need Docker and about 30 GB of free space. An NVIDIA GPU is better, but it also works without one.

Download `segmentation_laksh_acrs.tar.gz` (5.3 GB) from [this Drive folder](https://drive.google.com/drive/folders/1Txssq0soUDA04jf90fR-MpxtGWzDQjM6?usp=drive_link). The codes, models and test tiles are already inside it. Then run:

```bash
docker load -i segmentation_laksh_acrs.tar.gz
docker run --gpus all -p 127.0.0.1:7860:7860 --name segmentation_laksh_acrs segmentation_laksh_acrs
```

and open <http://localhost:7860>. If you don't have an NVIDIA GPU, remove `--gpus all`. It will be slow.

## Run the codes with my trained models

```bash
git clone https://github.com/laksh7218/Image-Segmentation.git
cd Image-Segmentation
pip install -r requirements.txt
```

Download the `.pth` files from [here](https://drive.google.com/drive/folders/1yCDOXVnTyXRsKVhqnTXVnulx9xqja5Mn?usp=sharing) and put them in a folder named `weights`. Download the test tiles (in the `test` folder) from [here](https://drive.google.com/drive/folders/1Txssq0soUDA04jf90fR-MpxtGWzDQjM6?usp=drive_link) and put the `sar`, `optical`, `masks` and `sar_probmaps` folders in `dataset_split/test/`. Then run:

```bash
python codes/train_student_dual_stream_kd.py   # SAR + synthetic optical
python codes/train_teacher_dual_stream.py      # SAR + true optical
```

Don't worry about the word "train" in the file names. Training is switched off, so they only load the `.pth` files and print the scores on the Bangalore tiles.

## Trained models

| File | Used for |
|---|---|
| `best_seg_mode1.pth` | SAR-only baseline |
| `best_teacher_dual_stream.pth` | Teacher: SAR + real optical |
| `best_stu_dual_stream_symmetric_kd.pth` | Student: SAR + synthetic optical |
| `latest_G_restormer.pth` | Generates the synthetic optical image from SAR |
| `best_sar_seg.pth` | Makes the probability maps |

## Data

The tiles are 256×256 pixels at 10 m. I used Sentinel-1 (VV and VH), Sentinel-2 RGB, and built-up labels from ESA WorldCover.

| Split | Source | Tiles |
|---|---|---|
| Training | TUM Urban only | 3,999 |
| Training | Delhi | 868 |
| Training | Mumbai | 812 |
| Validation | Jaipur | 868 |
| Testing | Bangalore | 784 |
| **Total** | | **7,331** |

The TUM tiles are from SEN12MS. They are called "Sen1-2" in the paper.

## If you want to train again

The training codes are in the `codes` folder, and the order matters because each step uses the output of the earlier ones. First run `train_sar_seg.py`, which trains a simple SAR-only model. Then run `generate_sar_probmaps.py`, which uses that model to make the probability maps. After that, run `train_restormer_generator.py` to train the model that generates synthetic optical images from SAR and these maps. Next, run `train_teacher_dual_stream.py` to train the teacher on SAR, the probability maps and real optical images. Run `train_student_dual_stream_kd.py` last, because the student needs the SAR-only model, the synthetic optical images and the trained teacher.

In short:

```bash
python codes/train_sar_seg.py
python codes/generate_sar_probmaps.py
python codes/train_restormer_generator.py
python codes/train_teacher_dual_stream.py
python codes/train_student_dual_stream_kd.py
```

Run these from the main project folder, with your tiles in `dataset_split/train`, `dataset_split/val` and `dataset_split/test`.

Training is switched off by default. To switch it on, set `EVAL_ONLY = False` in the teacher and student codes (maximum 20 epochs). In the other training codes, change `EPOCHS` from 0. I used 40 for the SAR-to-optical model and 20 for the SAR-only baseline. Keep a copy of the `.pth` files first, because training can overwrite them.

`sar_only_segmentation.py` is the separate SAR-only baseline, so you can run it at any time. `show_probmaps.py` only plots a probability map.

## Training details

- Teacher and student: Dice + 0.5 focal loss, AdamW, learning rate 1e-4 with cosine annealing to 1e-6, batch size 4. Loss weights are 0.35 (auxiliary), 0.02 (output distillation) and 0.05 (feature distillation).
- SAR-to-optical model: L1, adversarial, Sobel edge and VGG perceptual losses with weights 100, 1, 10 and 10. Adam at 2e-4, batch size 4.
- SAR-only baseline: 0.5 cross-entropy + 0.5 Dice loss, batch size 16.
- The student code starts its SAR encoder from `best_sar_seg.pth`. I fixed this loading step after training the shared student model, so that model (which gives the results above) started from COCO weights instead.

## Citation

> Laksh Alawadhi and Prakhar Misra. "Cross-Attention Fusion and Knowledge Distillation of SAR and SAR-Derived Optical Representations for Cloud-Resilient Built-up Area Segmentation." 47th Asian Conference on Remote Sensing (ACRS), 2026. [Paper Link](https://acrs2026.in/uploadfiles/fullpaper/ACRS26_ABS_O811603_ACRS26R_297012_Laksh_ACRS.pdf)
