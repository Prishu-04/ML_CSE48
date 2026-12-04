# Block Diagram of Machine Learning
```mermaid
flowchart LR
    IN["Input<br/>(Task Experience)"] --> LM["Learning Machine<br/>(Computer Program)"]
    MP["Measure of performance"] --> LM
    LM -->|"Output: Model of learned<br/>knowledge (after training)"| M(["Model"])
    NEW["Input<br/>(cannot be in task experience,<br/>i.e. new / unseen data)"] --> M
    M --> D["Decision / Prediction"]
```
![[Pasted image 20261204230251.png]]![[Pasted image 20261204230305.jpg]]

---
# Annotation
```mermaid
flowchart LR
    Q["Provide Ques / Ans"] --> S["System"]
    S -->|"(Indirectly)"| T(["Training the AI"])
```
* Annotation (data labelling) means attaching the correct answer, or label, to each data sample, such as "this email is spam". Training on those labelled examples is how the model learns.
* Training does **not automatically reduce bias**. It reduces bias only if the annotated data is **diverse, balanced and correctly labelled**. Biased or poor labels give a biased model.
---
```mermaid
flowchart TD
    TT(("Two Things")) --> A["AI use for anything"]
    TT --> B["Using AI for anything"]
```
* Both bubbles read almost the same. 
* They probably mean :
	(1) *AI that can be used for any task* and 
	(2) *using AI for a specific task*.
* ***Important note:** For any problem there should be an **end point**. It has to be defined, otherwise there is an **infinite loop**.
*  To verify an algorithm you need **both**: the input, and the output you expect for it.
---
# 3. Python in ML and File Handling
The Machine Learning start file handling.
![[Pasted image 20261204230745.png]]
### File Handling Operations
![[Pasted image 20261204230821.png]]
* "Append (Insert)": append adds data at the **end** of the file. It is not an insert at an arbitrary position.
* "Delete" is not a file mode of `open()`. It is done with `os.remove()`. `open()` and `close()` are the steps that wrap Read, Write and Append.
---
# 4. Graph Interpretation
