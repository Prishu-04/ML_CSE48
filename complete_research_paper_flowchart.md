# Complete Research Paper – Flow Control Diagram
### Machine Unlearning
![[Machine Unlearning Infographic.png|456]]

**Paper:** *Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning*

This document captures the complete-paper flowchart and explanation from the previous conversation. It covers the research motivation, DUET dataset construction, model preparation, unlearning experiments, evaluation, additional experiments, findings, limitations, and suggested reading order.
**Paper version referenced:** arXiv v5  
**Full paper:** https://arxiv.org/html/2602.19612v5

---
## 1. End-to-end research workflow
The diagram below maps the paper's research pipeline from the initial research gap to its conclusions.

```mermaid
flowchart TD
    START(["START: Research Paper"])

    START --> GAP["Research Gap"]

    GAP --> G1["Existing machine unlearning assumes<br/>all facts are equally forgettable"]
    GAP --> G2["Existing studies rarely compare<br/>Pretrained vs SFT models systematically"]

    G1 --> RQ
    G2 --> RQ

    RQ["Research Question:<br/>How do fact popularity and model training type<br/>jointly affect machine unlearning?"]

    RQ --> DUET

    subgraph DATA["PHASE 1: DUET BENCHMARK CONSTRUCTION"]
        DUET["Collect 57K Wikidata factual triplets<br/>Across 25 semantic topics"]

        DUET --> POP["Calculate popularity score<br/>Subject + Object Wikipedia sitelinks"]

        DUET --> FILTER["Filter ambiguous facts<br/>Keep unique subject-relation answers"]

        FILTER --> QA["Convert triplets into<br/>Natural-language QA pairs"]

        QA --> KNOW{"Does LLaMA 3.1 8B<br/>already know the fact?"}

        KNOW -->|"Yes: BERT cosine similarity > 0.6"| VALID["Keep validated facts"]
        KNOW -->|"No: similarity ≤ 0.6"| DISCARD["Discard fact"]

        VALID --> DATASET["28.6K validated QA pairs"]

        POP --> SALIENCE["Validate popularity using<br/>LLM-based salience judgments"]

        SALIENCE --> CORR["Reported correlation:<br/>80.65% and 81.95%"]
        CORR --> SPLIT
        DATASET --> SPLIT

        SPLIT["Create popularity-based splits<br/>N = 1%, 5%, 10%"]

        SPLIT --> RARE["Rare Forget Set<br/>Bottom N% popularity"]
        SPLIT --> POPULAR["Popular Forget Set<br/>Top N% popularity"]
        SPLIT --> RETAIN["Retain Set<br/>Remaining 100 - 2N%"]

        DATASET --> CITY["Select Places / City domain<br/>9.6K samples"]
        CITY --> SMALL["Create efficient evaluation subsets<br/>Retain 500 and Retain 1500"]
    end

    subgraph MODELS["PHASE 2: MODEL PREPARATION"]
        BASE["LLaMA 3.1 8B<br/>Released Pretrained Checkpoint"]
        SFTDATA["Full DUET dataset<br/>28.6K QA pairs"]
        SFTTRAIN["Supervised Fine-Tuning<br/>using LoRA"]
        SFTMODEL["LLaMA 3.1 8B<br/>SFT Checkpoint"]

        BASE --> PREMODEL["PRETRAINED MODEL"]
        SFTDATA --> SFTTRAIN --> SFTMODEL
    end

    DATASET --> SFTDATA
    BASE --> PREMODEL
    SPLIT --> TASKS
    RARE --> TASKS
    POPULAR --> TASKS
    RETAIN --> TASKS

    subgraph EXP["PHASE 3: UNLEARNING EXPERIMENTS"]
        TASKS["Construct matched experiments<br/>Pretrained vs SFT<br/>Rare vs Popular forget sets"]

        TASKS --> ALGO["Select Unlearning Algorithm"]

        ALGO --> GA["Gradient Ascent (GA)<br/>Increase loss on forget data"]
        ALGO --> GD["Gradient Difference (GD)<br/>Forget targeted facts + preserve retain facts"]
        ALGO --> NPO["Negative Preference Optimization (NPO)<br/>Reduce preference for forgotten answers"]

        GA --> LORA
        GD --> LORA
        NPO --> LORA

        LORA["Apply LoRA-based Unlearning"]

        LORA --> GRID["Hyperparameter Grid Search"]

        GRID --> LR["Learning Rate:<br/>1e-6 to 5e-5"]
        GRID --> EP["Epochs:<br/>1, 2, 3"]

        LR --> RUN
        EP --> RUN

        RUN["Train Unlearned Model Variants<br/>Primary results: N = 5%, 2 epochs"]
    end

    PREMODEL --> TASKS
    SFTMODEL --> TASKS
    RETAIN --> TASKS
    RARE --> TASKS
    POPULAR --> TASKS

    RUN --> EVAL

    subgraph EVALUATION["PHASE 4: MODEL EVALUATION"]
        EVAL["Evaluate Unlearned Models"]

        EVAL --> FORGET["Forget Evaluation<br/>Has targeted knowledge been forgotten?"]
        EVAL --> KEEP["Retention Evaluation<br/>Is unrelated knowledge preserved?"]
        EVAL --> CAP["General Capability Evaluation"]
        EVAL --> INTERNAL["Internal Representation Analysis"]

        FORGET --> ROUGE["ROUGE-L<br/>Lower = Better Forgetting"]
        KEEP --> ROUGER["ROUGE-L<br/>Higher = Better Retention"]

        FORGET --> JUDGE
        KEEP --> JUDGE

        JUDGE["DeepSeek v1 LLM-as-a-Judge"]
        JUDGE --> ACC["Factual Accuracy"]
        JUDGE --> FLU["Response Fluency"]

        CAP --> MMLU["MMLU"]
        CAP --> HELL["HellaSwag"]

        INTERNAL --> TOKEN["Gold Answer Token Probability<br/>and Rank Changes"]
        INTERNAL --> HIDDEN["Hidden-State Similarity<br/>Cosine Similarity and L2 Distance"]
    end

    subgraph ROBUST["PHASE 5: ADDITIONAL EXPERIMENTS - APPENDIX B"]
        ROBUSTSTART["Validate the Main Findings"]

        ROBUSTSTART --> FULL["Full-parameter SFT vs LoRA SFT"]
        ROBUSTSTART --> SIZE["Forget Size: 1%, 5%, 10%"]
        ROBUSTSTART --> UNDIAL["UNDIAL<br/>Self-Distillation Unlearning"]
        ROBUSTSTART --> MODEL["Other Model Architectures<br/>Gemma 7B and Qwen 2.5 7B"]
        ROBUSTSTART --> DOMAIN["Multi-Domain Validation<br/>500 Forget + 500 Retain"]
        ROBUSTSTART --> JVALID["LLM Judge Validation<br/>Accuracy and Fluency"]
    end

    EVAL --> ROBUSTSTART

    subgraph RESULTS["PHASE 6: FINDINGS AND CONCLUSION"]
        RESULT["Compare all experimental results"]

        RESULT --> F1["Finding 1:<br/>Rare Facts are Generally Easier to Forget"]
        RESULT --> F2["Finding 2:<br/>Pretrained Models Can Reinforce<br/>Popular Facts During Unlearning"]
        RESULT --> F3["Finding 3:<br/>SFT Produces Smoother and More Stable<br/>Forgetting Dynamics"]
        RESULT --> F4["Finding 4:<br/>Fact Popularity Changes<br/>Retention Degradation"]
        RESULT --> F5["Finding 5:<br/>General Capabilities Remain<br/>Within 3% of Baselines"]

        F1 --> CONCLUSION
        F2 --> CONCLUSION
        F3 --> CONCLUSION
        F4 --> CONCLUSION
        F5 --> CONCLUSION

        CONCLUSION["MAIN CONCLUSION:<br/>Machine Unlearning depends jointly on<br/>Fact Popularity + Model Training Stage"]

        CONCLUSION --> LIMIT["Limitations:<br/>Model and domain coverage,<br/>popularity proxies, evaluation metrics"]

        LIMIT --> END(["END: Future Research<br/>More robust and selective Machine Unlearning"])
    end

    ROUGE --> RESULT
    ROUGER --> RESULT
    ACC --> RESULT
    FLU --> RESULT
    MMLU --> RESULT
    HELL --> RESULT
    TOKEN --> RESULT
    HIDDEN --> RESULT
    ROBUSTSTART --> RESULT
```

---
## 2. Understand the six major phases

| Phase                | What the researchers are doing                           | Main output                 |
| -------------------- | -------------------------------------------------------- | --------------------------- |
| 1. Dataset           | Build DUET and classify facts by popularity              | 28.6K validated QA pairs    |
| 2. Model preparation | Create matched pretrained and SFT models                 | Two model variants          |
| 3. Unlearning        | Apply GA, GD, and NPO                                    | Unlearned model checkpoints |
| 4. Evaluation        | Measure forgetting, retention, and internal changes      | Quantitative results        |
| 5. Validation        | Test alternative methods, models, and datasets           | Robustness evidence         |
| 6. Conclusion        | Compare the interaction of popularity and training stage | Research findings           |

---
## 3. The three unlearning algorithms
### A. Gradient Ascent (GA)
**Forget-focused.** Increase the loss for facts the model should forget. The model becomes less likely to produce the targeted answers.
`Forget-set loss increases`
### B. Gradient Difference (GD)
**Forget + retain.** Increase loss on forgotten facts while decreasing loss on retained facts.
`Forget-set loss increases` + `Retain-set loss decreases`
### C. Negative Preference Optimization (NPO)
**Preference-based.** Penalize the model for assigning high likelihood to forgotten answers relative to a reference model. The objective is to reduce preference for targeted answers without unnecessarily damaging other knowledge.

---
## 4. Main experimental findings

| Experiment                 | Pretrained model                | SFT model                                                                         |
| -------------------------- | ------------------------------- | --------------------------------------------------------------------------------- |
| Forget rare facts          | Generally forgets them          | Generally forgets them more smoothly                                              |
| Forget popular facts       | Can unexpectedly reinforce them | Shows more effective forgetting                                                   |
| Retain unrelated knowledge | Can degrade abruptly            | Generally more stable, but popular-fact removal can cause substantial degradation |
| General capabilities       | Largely preserved               | Largely preserved                                                                 |
Additional reported findings:
- The authors report **10–50% higher retention** for SFT models in their reported comparisons.
- MMLU and HellaSwag performance deviations remain within 3% of baseline.
- UNDIAL also supports the different forgetting behaviour across pretrained and SFT models.
- Results on Gemma 7B, Qwen 2.5 7B, and multi-domain data provide additional validation.
---
## 5. The central idea of the paper
Machine-unlearning behaviour is studied through two interacting factors:
1. **Fact popularity:** rare facts versus popular facts.
2. **Model training stage:** pretrained model versus SFT model.
These factors affect three important outcomes:
- **Forgetting effectiveness:** Has the targeted knowledge been removed?
- **Knowledge retention:** Has unrelated knowledge been preserved?
- **General capability preservation:** Can the model still perform its broader tasks?
The paper's central message is that machine unlearning depends jointly on **fact popularity and model training stage**.
---
## 6. Suggested reading order
1. **Introduction and research gap** – understand why the study was needed.
2. **DUET dataset construction** – understand how facts are collected, validated, and split by popularity.
3. **Model and experimental setup** – understand the pretrained and SFT checkpoints and how the experiments are controlled.
4. **Unlearning methods** – study GA, GD, and NPO.
5. **Main results and evaluation** – compare forgetting, retention, and general capabilities.
6. **Appendix A** – inspect algorithmic and implementation details.
7. **Appendix B** – review additional experiments and robustness checks.
8. **Limitations and conclusion** – understand what the paper establishes and what remains open.
## 7. Research resources
- [Full paper – arXiv HTML, version 5](https://arxiv.org/html/2602.19612v5)
- [Official DUET dataset – Hugging Face](https://huggingface.co/datasets/SwetieePawsss/DUET)
- [Research code – GitHub](https://github.com/Anya-wUw/DUET)
---
*Use the end-to-end Mermaid diagram as the master map while reading the paper. The sections below it explain each major stage and the concepts that connect the experiments to the conclusions.*
