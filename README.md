# Privacy-Preserving Fuzzy Association Rule Hiding using Genetic Algorithm

This repository contains a full implementation of the research paper: 
**"A New Method for Preserving Privacy in Quantitative Association Rules using Genetic Algorithm"**.

The project implements a complete pipeline for protecting sensitive information in quantitative databases by hiding fuzzy association rules using a Genetic Algorithm (GA), while minimizing side effects like lost rules and ghost rules.

## 🚀 Overview
Traditional association rule hiding often focuses on binary data. This implementation handles **quantitative (numerical) data** by:
1. Transforming numerical attributes into fuzzy sets (Fuzzification).
2. Mining fuzzy association rules.
3. Identifying and hiding sensitive rules using a Genetic Algorithm that modifies the underlying data values.
4. Defuzzifying the data back to its original numerical format while maintaining privacy.

## 🛠️ Key Features
- **Dataset Support**: Includes automated downloading and cleaning for the *Wisconsin Breast Cancer* and *Abalone* datasets.
- **Fuzzification Pipeline**: Implements triangular membership functions for converting quantitative data into fuzzy linguistic terms.
- **Rule Mining**: Efficiently identifies fuzzy association rules based on minimum support and confidence thresholds.
- **Genetic Algorithm Hiding**: Uses a custom fitness function to minimize:
    - **Hiding Failure (HF)**: Ensuring sensitive rules are actually hidden.
    - **Lost Rules (LR)**: Minimizing the accidental removal of non-sensitive rules.
    - **Ghost Rules (GR)**: Minimizing the accidental creation of new, false rules.
- **Evaluation Suite**: Reproduces full experimental results, including Figures 2-6 and Table 12 from the original paper.

## 📂 Project Structure
```text
├── src/
│   ├── preprocessing.py      # Data cleaning and loading
│   ├── fuzzification.py      # Quantitative to Fuzzy transformation
│   ├── rule_mining.py        # Mining and selecting sensitive rules
│   ├── genetic_algorithm.py  # Core GA implementation for rule hiding
│   ├── defuzzification.py    # Fuzzy to Quantitative (Centroid method)
│   └── evaluation.py         # Metrics (HF, LR, GR, Modified Entries)
├── data/                     # Raw and processed datasets
├── output/                   # Generated plots and experiment results
├── main.py                   # Main pipeline entry point
├── experiments.py            # Script to reproduce paper experiments
└── requirements.txt          # Python dependencies
```

## ⚙️ Installation
Ensure you have Python 3.8+ installed.

1. **Clone the repository** (or navigate to the project directory).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃 How to Run

### **1. Standard Pipeline**
To run the full pipeline on both datasets once and see the evaluation metrics:
```bash
python main.py
```

### **2. Reproduce Paper Results**
To run all experiments and generate the figures and tables used in the research paper (results saved to `output/`):
```bash
python experiments.py
```

## 📊 Experimental Results
The `experiments.py` script reproduces:
- **Figure 2**: Number of rules vs. varying confidence levels.
- **Figure 3**: Total and sensitive rules across varying transaction counts.
- **Figures 4 & 5**: Ghost rules and Lost rules analysis.
- **Figure 6**: Long-term performance on the full Abalone dataset.
- **Table 12**: Data modification ratio analysis.

## 📝 Dependencies
- `numpy`, `pandas`: Data processing
- `matplotlib`: Visualization
- `scikit-learn`: Data utilities
- `tabulate`: CLI formatting
