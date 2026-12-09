# RCKD: Receptive-Field-Compensated Knowledge Distillation for Lightweight Learned Remote Sensing Image Compression

This is the project page for the RCKD paper by Chunyu Tan, Kai Yao, Yang Wang, Yun Zhou, and Liming Zhang.

## What the method does

RCKD trains a lightweight image codec with guidance from a frozen teacher. During training, a projector at each of three student encoder stages aligns its features with the teacher's latent representation. The projector combines an inverted residual block with attention to give the student features access to additional spatial context.

Distillation has two parts: a global loss compares the full feature maps, and a local loss compares channel relations at positions and channels selected from teacher activations. The student also optimizes its own rate–distortion objective. At inference, only the student codec is used; the teacher and projectors are removed.

The paper evaluates RGB remote sensing image compression on DOTA and UC-Merced. Its receptive-field measurements describe the training-time projector output, not a change to the deployed student's architecture.

## Code availability

This repository currently contains the paper overview. We will publish the RCKD training and evaluation code here.
