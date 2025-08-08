**1. Import Required Libraries**

   **- transformers, datasets, peft (for LoRA), torch**



**2. Load Pretrained Base Model**

   **- Choose FLAN-T5 checkpoint from Hugging Face Hub**

   **- Load tokenizer for text processing**



**3. Configure LoRA Adapters**

   **- Define LoRA rank, alpha, dropout**

   **- Inject LoRA layers into attention blocks**



**4. Load and Prepare Dataset**

   **- Load JSON/CSV/JSONL file with instruction–output pairs**

   **- Tokenize inputs and outputs**

   **- Split into train/validation/test sets**



**5. Define Training Arguments**

   **- Set batch size, learning rate, epochs**

   **- Specify evaluation strategy (per epoch/steps)**

   **- Define where to save checkpoints**



**6. Define Evaluation Metrics**

   **- Accuracy, F1 score**

   **- Create a `compute\_metrics` function**



**7. Initialize Trainer**

   **- Pass model, dataset, tokenizer, metrics, and training args**



**8. Train the Model**

   **- Call `trainer.train()`**

   **- Save LoRA adapter weights**



**9. Evaluate the Model**

   **- Run `trainer.evaluate()` on validation/test sets**

   **- Report accuracy and F1 score**



**10. Inference / Deployment**

    **- Load fine-tuned model**

    **- Pass a new instruction (e.g., PLN complaint)**

    **- Generate structured response**



