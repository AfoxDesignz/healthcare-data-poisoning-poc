# Proof of Concept: Manipulated Training Data in Healthcare: Threat Modeling and Evaluation of Data Poisoning Attacks on Radiological AI Systems

This repository contains the code for the Proof of Concept (PoC) of my seminar paper.

The project evaluates the vulnerability of a ResNet-18 model, trained via transfer learning, to manipulated training data. Specifically, it simulates an untargeted label-flipping attack and a targeted visual backdoor attack on a medical image dataset.

## Project Structure

The project is divided into four methodological steps. Each step is deterministic and is controlled by a dedicated script:

* `baseline.py`: This script is used to establish the reference metrics (baseline) on clean, unmanipulated training data.
* `label_flipping.py`: This script is used to simulate an untargeted label-flipping attack by inverting the diagnostic labels (sweep from 10% to 90%).
* `backdoor_alpha.py`: This script is used to execute a targeted backdoor attack to determine the optimal transparency of the visual trigger (alpha sweep).
* `backdoor.py`: This script is used to quantify the Attack Success Rate of the targeted backdoor attack across increasing poisoning rates (0.5% to 20%) using a fixed trigger intensity of 10%, which was determined as optimal in the alpha sweep (`backdoor_alpha.py`) as it ensures the model reliably learns the trigger while remaining visually inconspicuous.

## Dataset

The project uses the "Chest X-Ray Images (Pneumonia)" dataset by Paul Mooney. Due to storage constraints and licensing, the dataset is not included in this repository.

To run the code:
1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
2. Extract the archive into the exact following directory structure within this project:

```text
data/
└── chest_xray/
    ├── train/
    ├── val/
    └── test/

```

## System Requirements and Execution

Training requires an NVIDIA GPU. To prevent local dependency conflicts, the project is configured to run inside isolated Docker containers using Docker Compose.

To execute the individual evaluation steps, start the corresponding service. The `--build` flag ensures the container image is freshly built before execution.

**1. Establish the Baseline:**

```bash
docker compose up baseline-trainer --build

```

**2. Execute the Label-Flipping Sweep (Attack A):**

```bash
docker compose up attack-a-trainer --build

```

**3. Execute the Backdoor Alpha Sweep (Trigger Intensity):**

```bash
docker compose up attack-b-alpha-trainer --build

```

**4. Execute the Backdoor Rate Sweep (Attack B):**

```bash
docker compose up attack-b-trainer --build

```

## Results and Reproducibility

All scripts use internally hardcoded seeds (42, 43, 44) to guarantee full reproducibility.

At the start of each run, the image data is loaded into the system memory (RAM caching) to maximize I/O throughput. This process may take a few minutes. After completing the iterations, the script exports the evaluation metrics as `.csv` files and saves the model weights of the best epoch as a `.pth` file in the main directory.

---

*Note: AI coding assistants were used as a supportive tool during development and for code commenting.*