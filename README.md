# Knowledge Distillation

This project explores **knowledge distillation** for neural networks, a model compression technique where a smaller "student" model learns from a larger "teacher" model. The goal is to achieve high performance while reducing model size and computational cost.

## Project Structure

```
├── `README.md`
├── `slides`: Presentation files, images, and preparation notebooks.  
└── src
    ├── experiments
    ├── `src/gigsn-project-milestone-1.ipynb`: Initial experiments with MNIST and ResNet models.  
    ├── `src/gigsn-project-milestone-2.ipynb`: Extended experiments on Imagenette with different model sizes and dataset fractions.  
    ├── `pykndistill`: Custom library for knowledge distillation (soft targets, temperature scaling, etc.).  
```

## How It Works

1. Train a **cumbersome/teacher model** (e.g., ResNet152).  
2. Generate **soft targets** using a higher softmax temperature.  
3. Train a **smaller student model** (e.g., ResNet18) to mimic the teacher.  
4. Evaluate performance on validation data.  

## Key Findings

- Distilled models generalize better than small models trained on hard labels alone.  
- Even very small fractions of the dataset can produce competitive performance when using soft targets.  
- Increasing student model size yields diminishing returns beyond a certain point.  

## Requirements

- Python 3.9+  
- PyTorch, fastai  
- Jupyter Notebook  

## Usage

1. Run `gigsn-project-milestone-1.ipynb` for MNIST experiments.  
2. Run `gigsn-project-milestone-2.ipynb` for Imagenette experiments.  
3. Use the `pykndistill` library to implement custom distillation workflows.  

## References

- [rajistics video](https://www.instagram.com/reel/C4WfWKTAkHx/?igsh=MTBkbm05NTlraHdvMg%3D%3D) - the inspiration
- [Hinton et al., *Distilling the Knowledge in a Neural Network*, 2015](https://arxiv.org/pdf/1503.02531.pdf)
- [Imagenette dataset](https://www.kaggle.com/datasets/jhoward/imagenette-160-px)



