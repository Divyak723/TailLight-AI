\# TailLight AI



\## AI-Based Intelligent Car Taillight Recognition and Analysis System

## Live Application

The application is publicly deployed using Render.

**Live Website:** [TailLight AI](https://taillight-ai.onrender.com/)

No local installation is required to access the deployed application.

A web-based Digital Image Processing and intelligent image

analysis system for recognizing car models using taillight

shape, intensity and texture features.



\## Project Information



\- Student: Divyashree K

\- Programme: M.Tech CSE

\- Course: DSC4019 - Digital Image Processing

\- Academic Year: 2026



\## Project Overview



TailLight AI integrates traditional Digital Image Processing

techniques with machine learning to analyze automotive

taillight silhouettes and recognize car models.



The system provides an interactive web interface for image

acquisition, enhancement, frequency analysis, compression,

segmentation, feature extraction and classification.



\## Dataset



Car Taillights Shapes Dataset - Kaggle



https://www.kaggle.com/datasets/michabularz/car-taillights-shapes



\- Dataset subset: ISODATA

\- Total images: 10,000

\- Car model classes: 100

\- Images per class: 100

\- Image dimensions: 64 x 64 pixels

\- Image type: Grayscale

\- Training images: 8,000

\- Testing images: 2,000



\## System Features



\### 1. Image Acquisition



\- Image upload and validation

\- Dataset sample explorer

\- Image metadata extraction

\- Grayscale conversion and resizing



\### 2. Image Enhancement



\- Histogram equalization

\- Gaussian filtering

\- Median filtering

\- Image sharpening



\### 3. Frequency Domain Analysis



\- Fast Fourier Transform (FFT)

\- Frequency spectrum visualization

\- Low-pass filtering

\- High-pass filtering



\### 4. Image Compression



\- JPEG compression

\- Adjustable compression quality

\- Compression ratio

\- Mean Squared Error (MSE)

\- Peak Signal-to-Noise Ratio (PSNR)



\### 5. Image Segmentation



\- Otsu thresholding

\- Canny edge detection

\- Sobel edge detection

\- Erosion and dilation

\- Opening and closing

\- Connected component analysis



\### 6. Feature Extraction



A total of 18 image features are extracted:



\- 5 shape descriptors

\- 7 Hu moments

\- 6 GLCM texture descriptors



\### 7. Intelligent Recognition



\- Support Vector Machine (SVM)

\- RBF kernel

\- Standardization

\- SelectKBest feature selection experiment

\- GridSearchCV hyperparameter optimization



\### 8. Interactive Web Application



\- Original and processed image comparison

\- Interactive histogram visualization

\- Adjustable processing parameters

\- Car model recognition

\- Model performance evaluation

\- Processed image download

\- CSV analysis report download



\## System Workflow



Image Acquisition

\-> Preprocessing

\-> Image Enhancement

\-> Frequency Analysis and Segmentation

\-> Feature Extraction

\-> SVM Classification

\-> Result Visualization



The recognition pipeline uses median filtering, Otsu

thresholding, morphological closing, feature extraction,

standardization and tuned SVM classification.



\## Model Performance



| Model | Features | Accuracy |

|---|---:|---:|

| Baseline SVM | 18 | 69.00% |

| Feature-Selected SVM | 12 | 67.65% |

| Tuned SVM | 18 | 86.30% |



\### Final Model



\- Algorithm: Support Vector Machine

\- Kernel: RBF

\- C: 100

\- Gamma: scale

\- Test Accuracy: 86.30%

\- Macro Precision: 86.61%

\- Macro Recall: 86.30%

\- Macro F1-Score: 86.12%



\## Technologies Used



\### Backend



\- Python

\- Flask

\- OpenCV

\- NumPy

\- Pandas

\- SciPy

\- Scikit-learn

\- Scikit-image

\- Joblib



\### Frontend



\- HTML

\- CSS

\- JavaScript

\- Plotly.js



\### Deployment



\- GitHub

\- Gunicorn

\- Render (planned)



\## Project Structure



```text

Car\_Taillight\_Recognition/

|

|-- Models/

|   |-- svm\_tuned.pkl

|   |-- feature\_columns.pkl

|

|-- samples/

|

|-- static/

|   |-- style.css

|   |-- script.js

|

|-- templates/

|   |-- index.html

|

|-- image\_processing.py

|-- server.py

|-- requirements.txt

|-- Car\_Taillight\_Recognition.ipynb

|-- .gitignore

|-- README.md

```



\## Running the Application Locally



Install the required dependencies:



```bash

pip install -r requirements.txt

```



Start the Flask application:



```bash

python server.py

```



Open the application in a web browser:



http://127.0.0.1:5000



\## Limitations



\- Designed for grayscale taillight silhouette images.

\- Recognition is restricted to 100 trained car model classes.

\- Similar taillight shapes may cause misclassification.

\- Potential augmentation-related data leakage cannot be ruled out.

\- Independent real-world recognition accuracy has not been established.



\## Applications



\- Intelligent transportation systems

\- Automotive image analysis

\- Vehicle model recognition research

\- Traffic monitoring research

\- Digital Image Processing education



\## Conclusion



TailLight AI demonstrates the integration of traditional

Digital Image Processing techniques and machine learning

within an interactive web application.



The tuned SVM achieved 86.30% accuracy on the held-out

dataset split, demonstrating the potential of shape and

texture descriptors for taillight-based car model recognition.



\## Author



Divyashree K



M.Tech CSE



Digital Image Processing Mini Project - 2026

