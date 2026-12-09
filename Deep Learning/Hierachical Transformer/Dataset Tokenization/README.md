# 🧩 Tokenizer Exploration

Comprehensive evaluation and optimization of tokenization strategies for MRI <br>
text data processing.

---

## 🎯 Objectives

- 🚀 **Strategy Comparison:** Systematic evaluation of popular pretrained tokenizers <br>
  and preprocessing approaches
- 📝 **Domain Adaptation:** Custom tokenizer training on the complete MRI text <br>
  dataset for optimal performance
- 🏆 **Performance Optimization:** Comparative analysis to identify the most <br>
  effective tokenization method for this specific domain

## 📋 Implementation

**📄 train_tokenizer.ipynb**
- **🔬 Tokenizer Evaluation:** Comprehensive testing of three major tokenization approaches:
  - **BPE (Byte-Pair Encoding):** Standard subword tokenization method
  - **WordPiece:** Google's tokenization algorithm used in BERT
  - **Unigram:** Probabilistic subword tokenization approach
- **📊 Training Data:** `train_text.txt` contains the complete MRI text corpus including:
  - BodyRegion_exam, Program_exam, LeanExamination_exam
  - BodyRegion_meas, LeanProtocol_meas, Coils_meas
- **🛠️ Preprocessing Pipeline:** Advanced text normalization and special token handling:
  - Custom special tokens: `[SEP]`, `[NAN]`, `[SUBSEQ]`, `[SUB]`, `[REPEAT]`, `[PAD]`, `[UNK]`
  - Text normalization with lowercase conversion and accent removal
  - Strategic pattern splitting for MRI-specific terminology

## 🏆 Results

**WordPiece Tokenizer** emerged as the optimal solution for this MRI domain:
- Superior handling of medical terminology and technical sequences
- Effective subword segmentation for MRI-specific compound terms
- Best balance between vocabulary size and semantic preservation
- Robust performance on domain-specific special tokens and patterns

The trained WordPiece tokenizer is saved as `tokenizer_wordpiece.json` and <br>
integrated into the multimodal dataset pipeline.

---

# 🛠️ Custom Dataset

Comprehensive multimodal dataset construction optimized for the Hierarchical <br>
Multimodal Transformer architecture.

## 🎯 Objectives

- 🏗️ Build a multimodal custom dataset tailored for the Transformer model
- 🏆 Integrate the best-performing tokenizer as determined in <br>
`train_tokenizer_1.1.ipynb`
- 🧩 Implement all required utility functions for preprocessing and <br>
feature handling
- 📝 Design a modular custom dataset class that includes these utilities <br>
for clarity and maintainability
- ✅ Thoroughly test and validate the dataset implementation

## 📋 Implementation
**📄 custom_dataset_1.1**

### 🔤 Text Data

- **Tokenizer**: Utilizes a pre-trained WordPiece tokenizer, fine-tuned on the <br>
entire text corpus for domain-specific relevance. 
- **Tokenization**: Converts text columns into numerical token IDs, capturing <br>
semantic information.
- **Padding**: Sequences are uniformly padded to the maximum length observed <br>
across all text columns. This ensures consistent input dimensions for the Transformer.

### 🔢 Numerical and Categorical Data

- **📅 Datetime Decomposition**: Decomposes datetime columns into individual <br>
components (year, month, day, hour, minute, etc.) to extract granular temporal features.
- **📊 Initial Column Definition**:
    - Creates initial numerical columns, including parameter columns (ending with `_param`).
    - Creates initial categorical columns based on domain knowledge.
- **🔎 Feature Type Validation**:
    - Dynamically identifies numerical and categorical columns based on data characteristics.
    - Categorical columns are defined as those containing fewer than 10 unique values.
- **🗺️ Categorical Mapping**:
    -   Divides categorical columns into two types:
        - **Categorical Columns**: Directly used as categorical features.
        - **Mapping Categorical Columns**: Columns with values mapped to numerical indices.
            - Columns are designated as "mapping categorical" if their unique <br>
            values have a high average distance (over 100), indicating a <br>
            need for index-based representation.
- **Numerical Feature Normalization**: Numerical features are z-normalized <br>
to have a mean of 0 and a standard deviation of 1.
- **Categorical Feature Handling**: The overall minimum value is added to <br>
all categorical columns to ensure that all values are non-negative.