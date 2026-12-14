# Artificial Intelligence Course - Professor Munif - Unicesumar 2026

## Classifying the Beekeeping Potential of Flowers with Artificial Intelligence (BeeAI Project)

### Team
* **Lucas de Oliveira Lima - RA: 23000810-2**
* **Alexandre Lozano de Souza - RA: 23003803-2**
* **Gabriel do Nascimento Cano Andrade - RA: 23000555-2**
* **Daniel Andrade Mendonça - RA: 23000397-2**

---

### 1. Project Goal, Context and Hypothesis

#### Context and Goal
In commercial beekeeping and the **Agrotech** ecosystem, choosing where to place apiaries is critical to honey production. Mapping the local flora by hand takes a lot of time and requires specialized botanical knowledge.

The goal of this project is to build an automated Computer Vision solution that analyzes images of flowers captured in the field and determines whether they have real beekeeping potential. The system classifies the detected species into two categories:
1. **Suitable (Melliferous):** species with a high supply of nectar and pollen, essential for the sustenance and productivity of hives (*Apis mellifera*).
2. **Unsuitable (Non-melliferous):** species with low or no commercial beekeeping value, used as a negative control.

#### Scientific Hypothesis
**Hypothesis:** Deep Learning models based on **Convolutional Neural Networks (CNNs)** will perform statistically better (Accuracy and F1-Score) than traditional and statistical algorithms (such as KNN and Naive Bayes).

*Rationale:* Classical algorithms require flattening multidimensional image data into a single linear row. This completely destroys the spatial and neighborhood relationships between pixels, preventing traditional models from capturing complex textures and geometric petal patterns. A CNN, through its convolutional filters and pooling layers, automatically learns hierarchies of structural features and adapts much better to the biological variability found in the field.

---

### 2. Dataset and Data Preparation

#### Origin and Restructuring
The project uses the public **Flowers Recognition** dataset. To adapt the traditional botanical classification problem to beekeeping, we mapped the dataset classes to a binary problem:
* **Suitable class (label 1):** `sunflower` and `dandelion`, species with a high bee visitation rate and excellent nectar yield.
* **Unsuitable class (label 0):** `rose`, `tulip` and `daisy`, species with low appeal, used as the negative control in our pipeline.

#### Data Engineering and Preprocessing
For the models to work correctly, every image goes through an automated pipeline that performs:
1. **Extension filtering:** a file-level scan that accepts only valid image formats (`.jpg`, `.jpeg`, `.png`) and discards unwanted metadata.
2. **Resizing:** every image is resized to **128x128 pixels**, so all classifier inputs are matrices of the same size.
3. **Min-Max normalization:** raw pixel values (RGB scale 0 to 255) are divided by 255.0, rescaling the data to the floating-point range **[0.0, 1.0]**. This improves the numerical stability of gradient descent in the neural networks and of the vector distance calculations.
4. **Train/test split:** a random, stratified split of **80% for training** and **20% for testing (evaluation)**.

---

### 3. Methods from Part 1 of the Course

Following the requirements of the first stage of the course, we implemented:
* **K-Nearest Neighbors (KNN):** a distance-based classifier. It maps the flattened 49,152-feature vector of the test flower and computes the Euclidean distances to the $k=5$ nearest neighbors in the training set, deciding the class by majority vote.
* **Gaussian Naive Bayes:** a statistical classifier based on Bayes' Theorem. It makes the simplifying assumption that all image pixels are independent to compute *prior* probabilities and estimate the chance that a flower is suitable for honey.

---

### 4. Methods from Part 2 of the Course

For the second stage, we expanded the experiments with structurally more complex architectures and deep learning:
* **Support Vector Machine (SVM):** builds a maximum-margin linear hyperplane that tries to separate flowers with positive beekeeping value from the negative ones in the high-dimensional vector space.
* **Random Forest (Ensemble):** an ensemble of 100 decision trees trained in parallel on data subsamples. The final classification averages the trees' decisions, reducing the risk of *overfitting*.
* **Convolutional Neural Network (CNN):** a Deep Learning model designed specifically for computer vision, made of:
  * 3 convolution layers (`Conv2D`) with ReLU activations, gradually extracting edges, geometric patterns and petal textures.
  * Max Pooling layers (`MaxPooling2D`) to reduce spatial dimensionality while keeping invariant features.
  * A `Flatten` layer connecting the extracted feature maps to a hidden dense layer with 64 neurons.
  * 1 output layer with **Sigmoid** activation, producing a probability between 0 and 1 for the binary classification.

---

### 5. How the Code Is Organized

The application separates responsibilities and avoids excessive coupling. It is organized into 4 core modules:

* **`tratar_imagens.py`:** handles the file infrastructure. Instead of physically copying gigabytes of data on the server's disk, the script reads the Kaggle source folder and creates **symbolic links (symlinks)** pointing to the new binary class folders (`adequadas` and `inadequadas`).
* **`carregar_imagens.py`:** the input/output (I/O) pipeline. It uses `OpenCV` to load image matrices efficiently, resizes them and normalizes them to $[0, 1]$, returning ready-to-use `NumPy` arrays.
* **`gerar_graficos.py`:** dedicated to statistical and visual evaluation. It isolates `Matplotlib` and automatically generates the deep neural network's *Loss Curve*, the confusion matrix and the overall comparison chart.
* **`main.py`:** the entry point. It imports the functions from the other files, splits the data with `train_test_split`, reshapes the arrays in 3D for the CNN, flattens them to feed the traditional models, trains everything and plots the final metrics.

---

### 6. Results and Conclusion

| AI Method | Stage | Accuracy |
| :--- | :--- | :--- |
| **KNN** | Part 1 | `0.52` |
| **Naive Bayes** | Part 1 | `0.69` |
| **SVM** | Part 2 | `0.65` |
| **Random Forest** | Part 2 | `0.76` |
| **Neural Network (CNN)** | Part 2 | `0.85` |

#### Critical Analysis and Conclusion
The experiments confirmed our initial hypothesis. The **Convolutional Neural Network (CNN)** reached the highest classification accuracy, showing its superior ability to capture the three-dimensional biological arrangement of petals without losing the proximity relationships between pixels.

Random Forest was the best option among the algorithms that use the flattened vector, outperforming SVM and KNN thanks to its combined decisions. Naive Bayes showed significant limitations because it assumes independence between structured image data.

We conclude that integrating deep Computer Vision into **Agrotech** systems is highly feasible, enabling reliable ecological monitoring and planning solutions for sustainable and industrial honey production.

---

### 🛠️ How to Install and Run

1. Make sure you have cloned the full modular file structure and placed the dataset in `flowers/`:
   ```text
   ├── main.py
   ├── tratar_imagens.py
   ├── carregar_imagens.py
   ├── gerar_graficos.py
   ├── README.md
   └── flowers/ (dataset)
   ```
2. Install the dependencies:
   ```bash
   pip install numpy opencv-python scikit-learn tensorflow matplotlib
   ```
3. Run the full pipeline:
   ```bash
   python main.py
   ```
