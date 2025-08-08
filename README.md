# Task-Oriented Instruction Generation Fine-Tuning with FLAN 2022 + LoRA (Study Case: PLN Mobile)

## 1. Choose an Open-Source LLM
![Instruct-LM](https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEhkXcxHrOqj8CzonSKhoN6hLU9umKLEJ_rz80SmDPI7KfrxvHNnwitn_a1gL0qqrBGoKeR_feF3zZXW6bV16GkhFOmLhfxropAk3A1eDWCh-hmS872NvC2T1ckUg_nJStVEELYv6Nzv3ffPIAqLNPPqy61v8QmUFtqwR89vogivpr_ScSbeOOwLP8Olhw/s16000/image2.jpg)
One of the open-source models that I believe would be suitable for generating structured, task-oriented instructions based on natural language prompts is **Flan** (Fine-tuned Language Net), especially the **2022 version**. Flan 2022 is an advanced model developed from the original 2020 Flan-T5 and Flan-PaLM. It is one of Google's open-source large language models (LLMs) that has been instruction-tuned using the **Flan 2022 Collection**. This collection combines datasets from Flan, P3/T0, and Natural Instructions with newly added dialog, program synthesis, and complex reasoning tasks.  

This LLM is selected because it demonstrates strong generalization in zero-shot and few-shot settings, is capable of handling diverse NLP tasks, and can generate coherent, contextually relevant outputs that align with given instructions.

---

## 2. Dataset Design and Preparation

### 2.1 Type of Data
Since the dataset used by Flan 2022 already incorporates various forms of instructions from multiple dataset collections, the dataset I use here should emphasize the desired format and enrich the target domain.  

#### a. User intent: can be in the form of complaints, questions, or service requests. Examples:  
`"Listrik di rumah saya padam sejak jam 2 siang"`,
`"Tagihan saya bulan ini terlalu besar, mohon penjelasannya"`

#### b. Structured Task-Oriented Input and Output  

## Format JSON
```json
{
  "goal": "Mengembalikan aliran listrik di rumah",
  "input": "Listrik di rumah saya padam sejak jam 2 siang",
  "output": {
    "goal": "Listrik kembali menyala",
    "steps": [
      "Periksa apakah pemadaman terjadi hanya di rumah atau di lingkungan sekitar",
      "Cek MCB/sekering di rumah",
      "Hubungi PLN melalui aplikasi atau call center",
      "Laporkan nomor ID pelanggan dan detail kejadian",
      "Tunggu teknisi PLN melakukan perbaikan"
    ],
    "constraints": [
      "Tidak ada peralatan listrik berbahaya yang digunakan",
      "Ikuti prosedur keselamatan saat memeriksa MCB"
    ],
    "deliverables": [
      "Konfirmasi laporan diterima PLN",
      "Listrik kembali normal"
    ],
    "escalation_path": [
      "Hubungi kantor PLN terdekat jika tidak ada respon dalam 24 jam",
      "Laporkan ke pihak RT/RW untuk koordinasi tambahan"
    ]
  }
}
```

### 2.2 Hypothetical Data Collection & Annotation Process
There are several hypothetical steps that can be taken to obtain the data source:  

#### a. Data Source Retrieval: 
Based on historical interactions from PLN Mobile Customer Service (with permission & anonymization), PLN SOP templates (for new installation, outage, bill checking, capacity change), and simulated data (created by customer service agents based on common customer scenarios).  

#### b. Data Annotation: 
Annotators read the user intent, convert it into a structured format (initially in table form for clarity), and create an escalation path if necessary.  

#### c. Quality Control: 
Reviewed by at least one senior Customer Service agent to ensure the steps comply with PLN's official SOP.  

---

### 2.3 Preprocessing Steps
Several preprocessing stages are performed, namely:  

#### 1. Anonymization
Remove/mask all customer-related data such as names; one possible method is NER-based anonymization.  
#### 2. Convert tables to JSONL 
Since data annotation is done in table form, the next step to make it LLM-readable is to convert it into JSONL format.  
#### 3. Tokenization
LLMs do not read characters/words directly but convert them into numbers. Tokenization can also involve determining input length to ensure text can be truncated or padded if too long or short.  

---

### 2.4 Self-Correction / Edge Cases
Potential issues include data imbalance, sensitive information, and ensuring diversity and generalization across different instruction types:  

#### 1. Data Imbalance
For example, if 80% of the dataset is about “power outage” but only 5% covers other services, the model can become biased and assume all issues are outages. The solution is balanced sampling during training and weighted loss for rare domains.  
#### 2. Sensitive Information
Meter numbers, names, addresses, and phone numbers are customer private data and should be masked/anonymized before tokenization.  
#### 3. Ensuring Diversity & Generalization
If the dataset only contains similar instruction formats, the model may overfit and answer based on that pattern, whereas customer service must adapt to various language styles. The solution is manual paraphrasing or paraphrase augmentation.  

---

## 3. Fine-Tuning Strategy
![LoRA](https://www.ibm.com/content/dam/connectedassets-adobe-cms/worldwide-content/creative-assets/s-migr/ul/g/fa/f5/lora-2.component.xl.ts=1749835902438.png/content/adobe-cms/us/en/think/topics/lora/jcr:content/root/table_of_contents/body-article-8/image)
### 3.1 Fine-Tuning Approach
The most suitable fine-tuning strategy for this case is **PEFT (LoRA)** rather than full fine-tuning. Parameter-Efficient Fine-Tuning (PEFT) is a family of techniques designed to adapt large pretrained models without updating all of their parameters, thereby reducing GPU memory usage, training time, and storage requirements while maintaining performance close to full fine-tuning. One widely used PEFT method is Low-Rank Adaptation (LoRA), which freezes the original model weights and inserts small trainable low-rank matrices—typically in attention layers, that learn task-specific adjustments. By training only these lightweight adapters, LoRA enables efficient adaptation of large language models to new tasks, minimizes computational cost, and allows multiple adapters to be swapped for different domains without altering the base model.

The reasons why we choosing LoRA than full tine tuning:

#### a. Efficiency
Flan 2022 has already been trained using a collection of instruction-tuned datasets, so the model understands instruction formats and how to respond, meaning we only need to adapt it to the domain (e.g., PLN Mobile).  

#### b. Updating fewer parameters
Compared to full fine-tuning, which consumes more resources like storage and time, we can train a small subset of parameters using LoRA/QLoRA, improving training efficiency.  

#### c. Avoiding catastrophic forgetting
Flan already contains much of the instruction-related weights, so it can retain them while learning the new format and domain.  

---

### 3.2 Hyperparameters
Several hyperparameters should be considered before model training:  

| Hyperparameter        | Description | Effects of High Value | Effects of Low Value |
|-----------------------|-------------|-----------------------|----------------------|
| **LoRA Rank**         | Size of LoRA adapter matrices, affecting learning capacity. | More learning capacity, but higher memory usage and overfitting risk. | Lower memory usage, but reduced ability to learn new patterns. |
| **LoRA Alpha**        | Controls how much the LoRA adapter contributes to the original weights before summation. | May overpower existing knowledge. | LoRA becomes less effective. |
| **Learning Rate**     | Magnitude of weight updates per iteration. | Overshooting, instability. | Slow convergence, stuck in local minima. |
| **Batch Size**        | Number of samples processed before weight updates. | Higher memory usage, overfitting risk. | Noisy gradients, slower convergence. |
| **Number of Epochs**  | Times the dataset is fully processed during training. | Overfitting. | Underfitting. |
| **Dropout Rate**      | Randomly deactivates neurons to prevent overfitting. | Hinders learning. | Increases overfitting risk. |
| **Weight Decay**      | Regularizes weights to reduce overfitting. | Underfitting. | Overfitting. |
| **Max Sequence Length** | Maximum token length processed by the model. | More memory/time consumption, unnecessary padding. | Important information may be truncated. |
 

---

### 3.3 Potential Challenges
Before training, there are challenges and mitigations such as computational resources, overfitting, and catastrophic forgetting:  
#### 1. Computational Resources
LLM training can be time-consuming and memory-intensive, increasing costs. Mitigation: use PEFT such as LoRA, adding a few extra layers without full fine-tuning.  

#### 2. Overfitting
Causes good performance on training data but poor generalization on new data. Solutions: add dropout, apply early stopping, or use data augmentation.  

#### 3. Catastrophic forgetting
Catastrophic Forgetting occurs when a model loses previously acquired capabilities; the solution is to freeze most of the parameters using LoRA.

## 4. Evaluation and Benchmarking

This repository follows the **Flan 2022** evaluation methodology for assessing model performance.

### 4.1 Evaluation Metrics
- **Accuracy** → Percentage of correct predictions from the total dataset.  
  - Measures how often the model follows the expected answer pattern in instruction-based tasks.
- **F1 Score** → Harmonic mean of precision and recall.  
  - Ensures fair evaluation across all classes, especially for imbalanced instruction types or output categories.

### 4.2 Benchmarks
- **Held-in** → In-distribution performance.  
  - Evaluates how well the model imitates patterns from fine-tuning data.
- **BBH-CoT** (Big-Bench Hard – Chain of Thought) → Reasoning ability.  
  - Evaluates multi-step reasoning for complex problems beyond simple direct answers.

### 4.3.1 Quantitative Evaluation
| Benchmark | Metrics            | Purpose                                     |
|-----------|--------------------|---------------------------------------------|
| Held-in   | Accuracy, F1 Score | Pattern imitation from fine-tuning data     |
| BBH-CoT   | Accuracy, F1 Score | Complex reasoning ability                   |

### 4.3.2 Qualitative Evaluation
We also apply a **Likert Scale (1–5)** for:
- **Quality** → Clarity and readability of the response.
- **Relevance** → Alignment with the instruction.
- **Correctness** → Factual and logical accuracy.


