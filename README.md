# 🐶🐱 CNN para Classificação Dogs vs. Cats — PyTorch
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-CNN-red)
![Kaggle](https://img.shields.io/badge/Kaggle-Log%20Loss%200.25-20beff?logo=kaggle)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## 📌 Visão Geral

Este projeto implementa uma **Rede Neural Convolucional (CNN)** utilizando **PyTorch** para resolver o desafio **Dogs vs. Cats Redux: Kernels Edition** do Kaggle. O objetivo é classificar imagens de cães e gatos através de deep learning aplicado à visão computacional.

A arquitetura da CNN foi projetada com:
- **Camadas Convolucionais:** Extração de features das imagens.
- **Pooling Layers:** Redução dimensional e invariância espacial.
- **Camadas Totalmente Conectadas:** Classificação binária (gato ou cachorro).
- **Funções de Ativação:** ReLU para camadas intermediárias e Softmax na saída.

Todo o pipeline foi implementado com PyTorch:
- Carregamento e pré-processamento de imagens usando `torchvision.transforms`.
- Data augmentation para melhorar a generalização do modelo.
- Treinamento com otimizador Adam e função de perda Cross-Entropy.
- Validação do modelo com split de dados de treino.
- Geração de submissão para o Kaggle com probabilidades de classificação.

---

## 🏆 Resultados no Kaggle

- ✅ **Log Loss: 0.25**

O modelo alcançou um Log Loss de **0.25** na submissão do Kaggle, demonstrando excelente capacidade de classificação e confiança nas predições.

---

## 🖼️ Resultados Visuais

### Predições na Prática

Exemplos visuais de como a CNN classifica as imagens após o treinamento:

![Exemplo Predição](imgs/output.png)

---

### Resultado Kaggle

Resultado obtido na competição:

![Score Kaggle](imgs/score.png)

---

## 🧠 Arquitetura da Rede Neural

A CNN implementada segue uma arquitetura clássica para classificação de imagens:

### 📐 Estrutura da Rede

1. **Camadas Convolucionais:**
   - Extração de features através de filtros 3x3
   - Ativação ReLU para introduzir não-linearidade
   - Batch Normalization para estabilização do treinamento

2. **Pooling Layers:**
   - Max Pooling 2x2 para redução dimensional
   - Preservação das features mais importantes

3. **Camadas Fully Connected:**
   - Flatten da saída das convoluções
   - Camadas densas com Dropout para regularização
   - Camada de saída com 2 neurônios (gato/cachorro)

### ⚡ Funções de Ativação

- **ReLU (Hidden Layers):** $f(z) = \max(0, z)$
- **Softmax (Output Layer):** Converte logits em probabilidades que somam 1

### 📉 Função de Perda

- **Cross-Entropy Loss:** Mede a divergência entre a distribuição predita e a distribuição real das classes

$$\mathcal{L} = -\sum_{i=1}^{C} y_i \log(\hat{y}_i)$$

onde $y_i$ é o valor verdadeiro e $\hat{y}_i$ é a probabilidade predita para a classe $i$.

---

## 🔧 Pipeline de Processamento

### Pré-processamento de Imagens

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])
```

### Data Augmentation (Treino)

- Redimensionamento
- Normalização RGB
- Conversão para tensores PyTorch

### Validação

- Mesmo pipeline de treino, sem augmentation
- Avaliação com `model.eval()` e `torch.no_grad()`

---

## ⚙️ Tecnologias Utilizadas

- **Python 3.12**
- **PyTorch** (Framework de Deep Learning)
- **torchvision** (Transformações e datasets)
- **NumPy** (Operações numéricas)
- **Pandas** (Manipulação de dados)
- **Matplotlib** (Visualização)
- **PIL/Pillow** (Processamento de imagens)
- **scikit-learn** (Split de dados)

---

## 📊 Métricas de Avaliação

- **Log Loss:** Métrica principal do Kaggle para classificação probabilística
- **Acurácia de Validação:** Monitorada durante o treinamento
- **Visualização de Predições:** Inspeção qualitativa dos resultados

---


## 👤 Autor

**Kauã Dias**  
Estudante de Estatística e entusiasta de Ciência de Dados

- 🐙 GitHub: https://github.com/Kauadp  
- 🔗 LinkedIn: https://www.linkedin.com/in/kauad/

---