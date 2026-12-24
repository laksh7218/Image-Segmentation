# Image-Segmentation
Built-up area segmentation from Sentinel-1 SAR for cloudy conditions. A Restormer generates synthetic optical images from SAR, and a dual-stream DeepLabV3 fuses both through cross-attention, guided by a teacher trained on real Sentinel-2 images. Tested on Bangalore. Includes pretrained models and a Dockerized GUI.
