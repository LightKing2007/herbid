## **Data Statement: CHM-100 Dataset**

## **1. Dataset Identification**

* **Dataset Name**: CHM-100 (Chinese Herbal Medicine-100)
* **Associated Paper**: MPM-Net: Multi-task Interactive Network with Progressive Multi-granularity Learning for Herbal Medicine Recognition
* **Version**: 1.0

## **2. Intended Uses**

### Primary Use Cases

* **Fine-grained visual recognition** of Chinese herbal medicines

### Out-of-Scope Uses

* **Medical diagnosis**: This dataset is intended for recognition purposes only and should not be used for clinical diagnosis, treatment recommendation, or prescription.
* **Safety-critical systems**: Predictions from models trained on this dataset require expert human verification before any practical deployment.



## **3. Ethical Considerations**

* All images were collected with necessary permissions from relevant institutions and individuals.
* The dataset does not contain any personally identifiable information.
* The dataset is intended to support the digitization and modernization of Traditional Chinese Medicine, contributing to healthcare accessibility.
* Users of this dataset should be aware of the cultural and medical significance of the depicted herbs and should not use the dataset in ways that misrepresent or decontextualize TCM knowledge.



## **4. Limitations**

* **Geographic bias**: The dataset primarily covers herbs commonly used in Chinese traditional medicine systems and may not generalize to other ethnobotanical contexts.
* **Visual variability**: Some visually similar species may pose challenges for fine-grained discrimination.
* **Temporal variability**: Herbal materials may exhibit visual changes depending on harvest season, drying process, and storage conditions, which are not fully captured in this dataset version.



## **5. Citation**

**The CHM-100 dataset is publicly available for academic research purposes.**

**If you use the CHM-100 dataset in your research, please cite the following paper:**

```

*Kaiwen Yang, Guanqun Ding, Leyuan Sun, Jingzhong Chen, Guangying Du, Quan Zheng, Tao Zhang,*

*MPM-Net: Multi-task interactive network with progressive multi-granularity learning for herbal medicine recognition,*

*Pattern Recognition,*

Volume 169,

2026,

111868,

ISSN 0031-3203,

https://doi.org/10.1016/j.patcog.2025.111868.

(https://www.sciencedirect.com/science/article/pii/S003132032500528X)

Abstract: Traditional Chinese medicine plays a crucial role in healthcare, with Chinese herbal medicine (CHM) forming its core. Accurate identification of CHM is essential for ensuring their efficacy and safety, but this process often requires specialized expertise. Despite significant advances in deep learning for image recognition, the field of CHM identification lags behind. Specifically, the challenges in automatic image recognition of CHM stem from the lack of fully public CHM datasets and the inherent visual similarity and variability of CHM data. To address these issues, we collect a CHM-100 dataset, which is the first fully public dataset for CHM image recognition. Compared with existing CHM recognition datasets, CHM-100 has more diverse samples and higher quality annotations, thus establishing a new benchmark for the development of CHM recognition models. Furthermore, we propose a multi-task interactive network with progressive multi-granularity learning (MPM-Net), designed to enhance the accuracy of CHM recognition. MPM-Net employs a progressive learning strategy to capture detailed local features and is jointly trained with a task for identifying medicinal parts to learn global features. Additionally, we use the cross-attention interaction fusion module to explore the relationship between CHM recognition and biology domain knowledge to enhance the feature representation. We evaluate MPM-Net using the CHM-100 dataset and compare its performance with various state-of-the-art image classification methods, including popular deep networks and fine-grained approaches. The results demonstrate that MPM-Net outperforms existing methods by significant margins, achieving a Top-1 accuracy of 90.86% (1.29% absolute improvement over current state-of-the-art) on the CHM-100 dataset.

Keywords: Image recognition of Chinese herbal; Image dataset of Chinese herbal; Deep learning; Multi-task learning; Attention mechanism

```

