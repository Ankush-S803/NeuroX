---
title: NeuroX Brain MRI Tumor Classifier
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Educational brain MRI tumor classifier with Grad-CAM
---

# NeuroX: Brain MRI Tumor Classifier

A student deep-learning project. Upload a brain MRI slice and the app:

1. checks that the image looks like an MRI (denoising autoencoder),
2. predicts glioma, meningioma, pituitary tumor or no tumor (DenseNet-121),
3. shows a Grad-CAM heatmap of the regions behind the prediction.

**Educational use only. This is not a medical device and must not be used for diagnosis.**

Source code and results: https://github.com/Ankush-S803/NeuroX
