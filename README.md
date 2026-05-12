# Brain Tumor Prediction Using Machine Learning

## Overview
Brain tumors are among the most complex and life-threatening cancers. Manual MRI interpretation is time-consuming and prone to human error. This project leverages deep learning to automate tumor detection, providing reliable and rapid decision support.

## Features
- Accepts MRI images as input
- Preprocessing: grayscale conversion, histogram equalization, Gaussian blurring, morphological operations, normalization & resizing
- Custom CNN architecture with convolution, pooling, dropout, and fully connected layers
- Outputs tumor classification ("Tumor" / "No Tumor") with confidence percentage
- Exception handling for faulty inputs
- Results displayed with metrics and visualizations

## Dataset
- Annotated Brain MRI dataset
- Split: 80% training, 10% validation, 10% testing

## Performance
- **Accuracy:** 95.8%  
- **Precision:** 94.6%  
- **Recall:** 96.4%  
- **F1-Score:** 95.5%

## Workflow
1. **Image Input** → Upload MRI scan  
2. **Preprocessing** → Noise reduction & normalization  
3. **CNN Model** → Feature extraction & classification  
4. **Prediction Output** → Label + confidence score  
5. **Result Display** → GUI/console with visualization  

## System Architecture

MRI Image Input
        │
        ▼
 ┌───────────────┐
 │ Preprocessing │
 │ (Grayscale,   │
 │ Histogram Eq.,│
 │ Noise Removal,│
 │ Normalization)│
 └───────────────┘
        │
        ▼
 ┌───────────────┐
 │ Feature       │
 │ Extraction    │
 │ (CNN Layers)  │
 └───────────────┘
        │
        ▼
 ┌───────────────┐
 │ Classification│
 │ (Softmax:     │
 │ Tumor / No    │
 │ Tumor)        │
 └───────────────┘
        │
        ▼
 ┌───────────────┐
 │ Output Display│
 │ (Label +      │
 │ Confidence %) │
 └───────────────┘


## Future Work
- Multiclass classification (glioma, meningioma, etc.)
- Tumor segmentation using U-Net
- Larger dataset integration for better generalization
- Mobile/web deployment for real-time predictions

---

### Contributors
- built with Team members for University project
