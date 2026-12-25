FROM python:3.11-slim
WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 120 --retries 10 -r requirements.txt

# Trained models and dataset, stored inside the image
COPY weights/ weights/
COPY dataset_split/ dataset_split/

# Project codes. The links let them find the models and dataset from /app/codes
COPY codes/ codes/
RUN mkdir -p codes/outputs_restormer /root/.cache/torch/hub/checkpoints \
 && ln -s /app/dataset_split codes/dataset_split \
 && ln -s /app/weights/latest_G_restormer.pth codes/outputs_restormer/latest_G_restormer.pth \
 && for f in best_sar_seg best_seg_mode1 best_teacher_dual_stream best_stu_dual_stream_symmetric_kd; do \
      ln -s /app/weights/$f.pth codes/$f.pth; done \
 && for f in deeplabv3_resnet50_coco-cd0a2569 vgg16-397923af; do \
      ln -s /app/weights/$f.pth /root/.cache/torch/hub/checkpoints/$f.pth; done

# GUI app
COPY app.py engine.py data.py restormer_generator.py ./
COPY templates/ templates/

EXPOSE 7860
CMD ["python", "app.py"]
