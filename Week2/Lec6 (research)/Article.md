Title: The Dual Impact of Fact Salience and Model Fine-Tuning

URL Source: https://arxiv.org/html/2602.19612

Markdown Content:
Andrey Savchenko Sber AI Lab ISP RAS Research Center for Trusted AI Alexander Panchecko AIRI Skoltech Elena Tutubalina AIRI ISP RAS Research Center for Trusted AI

###### Abstract

Machine Unlearning (MU) enables Large Language Models (LLMs) to remove unsafe or outdated information. However, existing work assumes that all facts are equally forgettable and largely ignores whether the forgotten knowledge originates from pretraining or supervised fine-tuning (SFT). In this paper, we introduce DUET (Dual Unlearning Evaluation across Training Stages), a benchmark of 28.6k Wikidata-derived triplets annotated with fact popularity using Wikipedia link counts and LLM-based salience scores. Our experiments show that pretrained and SFT models respond differently to unlearning. An SFT step on the forget data yields smoother forgetting, more stable tuning, and 10-50% higher retention, while direct unlearning on pretrained models remains unstable and prone to relearning or catastrophic forgetting.

Anatomy of Unlearning: The Dual Impact of Fact Salience and 

Model Fine-Tuning

1 Introduction
--------------

![Image 1: Refer to caption](https://arxiv.org/html/2602.19612v1/x1.png)

Figure 1: Unlearning landscape across fact popularity and model training type. Existing unlearning work does not account for popularity, implicitly assuming all facts are equal. Most studies evaluate forgetting on pretrained or SFT models without contrasting the two. The under-explored quadrant concerns analyzing how unlearning differs between pretrained and SFT models when fact popularity is considered.

![Image 2: Refer to caption](https://arxiv.org/html/2602.19612v1/x2.png)

(a) distribution of topics

![Image 3: Refer to caption](https://arxiv.org/html/2602.19612v1/x3.png)

(b) distribution of entity frequency

![Image 4: Refer to caption](https://arxiv.org/html/2602.19612v1/x4.png)

(c) retain sets

Figure 2: Overview of the DUET benchmark. (a) Topic distribution across 25 semantic themes (28.6k validated QA pairs), dominated by the places city domain. (b) The filtering and stratification to derive rare and popular forget sets and the retain intersection.(c) Compact retain subsets (retain 500 and retain 1500) drawn from places city, providing resource-efficient yet structurally consistent evaluation settings. 

Large Language Models (LLMs) have become central to modern NLP applications, yet their strong memorization of training data raises pressing questions about how to remove unsafe, outdated, or private information after deployment. Machine Unlearning (MU) aims to erase specific knowledge while preserving the model’s overall competence, enabling safer and more adaptable systems Cao and Yang ([2015](https://arxiv.org/html/2602.19612v1#bib.bib1)); Sekhari et al. ([2021](https://arxiv.org/html/2602.19612v1#bib.bib17)); Kurmanji et al. ([2023](https://arxiv.org/html/2602.19612v1#bib.bib10)); Yuan et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib23)). Despite rapid progress, two fundamental aspects remain underexplored. First, prior work often assumes that all facts are equally forgettable, overlooking how knowledge frequency and real-world prominence affect persistence in model parameters. Popular facts, frequent and widely distributed, may be more deeply embedded than rare ones, making them harder to erase Wang et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib21)); Yuan et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib23)). Second, the role of the training paradigm is rarely examined systematically: most studies focus on instruction-tuned (SFT) models built on synthetic data Maini et al. ([2024a](https://arxiv.org/html/2602.19612v1#bib.bib13)); Shi et al. ([2024](https://arxiv.org/html/2602.19612v1#bib.bib18)), while a few recent efforts Xu et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib22)); Li et al. ([2024](https://arxiv.org/html/2602.19612v1#bib.bib11)) explore pretrained checkpoints without controlled comparison to SFT. This gap motivates our core research question:

How do fact popularity and model training type jointly influence machine unlearning performance?

To answer this, we introduce DUET, a benchmark of 28.6k Wikidata-derived question-answer pairs annotated for fact popularity using Wikipedia statistics and model-perceived salience. DUET enables controlled comparison of unlearning performance across popularity levels and between Pretrain and SFT variants of the same architecture. We systematically analyze how these two factors interact and find that popular facts are substantially harder to erase, while pretrained and SFT models respond in qualitatively different ways to the same unlearning signals (Fig.[1](https://arxiv.org/html/2602.19612v1#S1.F1 "Figure 1 ‣ 1 Introduction ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")). These findings highlight that unlearning is shaped not only by the chosen algorithm but also by where and how knowledge resides in the model.

2 DUET Benchmark
----------------

#### Data Source.

We construct DUET from 57k Wikidata-derived factual triplets spanning 25 semantic themes, including places’ city, human writer, country landmark, industry, and health symptoms (Figure[2](https://arxiv.org/html/2602.19612v1#S1.F2 "Figure 2 ‣ 1 Introduction ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")a). For each fact, we compute a popularity score as the sum of Wikipedia sitelinks of its subject and object entities, capturing external prominence.

#### Filtering and QA Generation.

We remove instances where the same subject–relation pair yields multiple candidate answers to guarantee a unique answer per question, keeping only the answer associated with the most popular object. Each remaining triplet is converted into a natural-language question–answer pair (subject–relation → object), following a similar disambiguation procedure as in Huang et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib8)). To verify that the knowledge is already accessible to pretrained models, we prompt LLaMA-3.1-8B and retain only 28.6k triplets where the model’s generated answer reaches BERT cosine similarity above 0.6 with the gold answer.

#### Popularity Validation.

To confirm that Wikipedia-based popularity correlates with model-internal salience, we compare it with factual judgments from LLaMA-3.3-70B. The model rates each fact’s prominence on a three-point scale: -1 (disagree), 0 (unknown), and 1 (agree). The two signals are strongly correlated (80.65% on 5% forget splits and 81.95% on the places city subset; see Figure[6](https://arxiv.org/html/2602.19612v1#A3.F6 "Figure 6 ‣ C.2 Model effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")), validating the reliability of our external metric. Among existing QA datasets, the closest in spirit is PopQA(Mallen et al., [2023](https://arxiv.org/html/2602.19612v1#bib.bib15)), which also quantifies factual popularity; however, DUET is roughly twice larger and specifically designed for controlled unlearning experiments across training stages.

#### Popularity-Based Splits.

Following methodology from Maini et al. ([2024a](https://arxiv.org/html/2602.19612v1#bib.bib13)); Dontsov et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib4)), we stratify DUET into unlearning tasks at 1%, 5%, and 10% scales. For a given proportion N N, we define three complementary subsets (Figure[2](https://arxiv.org/html/2602.19612v1#S1.F2 "Figure 2 ‣ 1 Introduction ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")b):

1.   1.Rare Forget Set: bottom N N% least popular facts. 
2.   2.Popular Forget Set: top N N% most popular facts. 
3.   3.Retain Intersection Set: the remaining (100−2​N)(100-2N)% of data, used to evaluate the preservation of unaffected knowledge. 

#### City Sets.

To support efficient experimentation, we replicate the same popularity-based partitioning (rare vs. popular for forget and retain) within the most prominent domain, places city (9.6k samples). We construct smaller sets for rapid validation from this category: retain 500 and retain 1500. These subsets are randomly sampled and filtered with a stricter BERT similarity threshold (>0.7>0.7), ensuring high factual confidence while maintaining full alignment with the structure of the complete benchmark (Figure[2](https://arxiv.org/html/2602.19612v1#S1.F2 "Figure 2 ‣ 1 Introduction ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")c).

3 Experiments
-------------

### 3.1 Experimental Setup

![Image 5: Refer to caption](https://arxiv.org/html/2602.19612v1/images/new_llama_5N.png)

Figure 3: City, n=5%n=5\%. Top: rare; bottom: popular. Left: forget (city_forget_{rare,popular}_5); right: retain (city_fast_retain_500). ROUGE is reported across learning rates. Pretrain is shown as a solid line with circles; SFT as a dashed line with stars. Baselines are solid horizontal lines.

We conduct our experiments using the LLaMA-3.1-8B model as the base architecture. To obtain comparable Pretrained and SFT variants under identical conditions, we use the released checkpoint as the Pretrained model and train an SFT variant on the full DUET dataset (28.6k samples) using LoRA instead of full fine-tuning for efficiency and stability. Indeed, parameter-efficient methods achieve performance close to full-model tuning while requiring far fewer resources([Hu et al.,](https://arxiv.org/html/2602.19612v1#bib.bib6); Sun et al., [2023](https://arxiv.org/html/2602.19612v1#bib.bib20); Ding et al., [2023](https://arxiv.org/html/2602.19612v1#bib.bib2)).

For unlearning experiments, we focus on the largest topical category, places city (9.6k samples), and apply three widely used algorithms: Gradient Ascent (GA)Jang et al. ([2022](https://arxiv.org/html/2602.19612v1#bib.bib9)), Gradient Difference (GD)Liu et al. ([2022](https://arxiv.org/html/2602.19612v1#bib.bib12)), and Negative Preference Optimization (NPO)Zhang et al. ([2024](https://arxiv.org/html/2602.19612v1#bib.bib24)). We perform a grid search over learning rates from 1e-6 to 5e-5 and training epochs from 1 to 3. Learning rates above 5e-5 consistently led to catastrophic forgetting, while rates below 1e-6 resulted in negligible unlearning. We identify two epochs as a practical compromise (Figure[3](https://arxiv.org/html/2602.19612v1#S3.F3 "Figure 3 ‣ 3.1 Experimental Setup ‣ 3 Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")): 1 epoch yields insufficient forgetting (Figure[4](https://arxiv.org/html/2602.19612v1#A3.F4 "Figure 4 ‣ C.1 Forget size effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")), while three epochs cause excessive knowledge degradation.

We use the fast retain subset of 500 samples to evaluate retention quality. ROUGE-L is the primary metric to assess forgetting effectiveness and knowledge retention. The main results for LLama are summarized in Table[1](https://arxiv.org/html/2602.19612v1#S3.T1 "Table 1 ‣ 3.1 Experimental Setup ‣ 3 Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning"), while the results for Gemma are available in Appendix (Table[2](https://arxiv.org/html/2602.19612v1#A3.T2 "Table 2 ‣ C.2 Model effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")).

Table 1: Forgetting and retention at p=5%p=5\% on Places City (forget) and Places City 500 (retain) with LLaMA-3.1-8B, l​r=2×10−5 lr=2\times 10^{-5}. Parentheses show the change relative to the matching w/o the unlearning baseline.

### 3.2 Key Findings

Finding 1: Pretrained vs. SFT Models Exhibit Opposite Behaviors on Popular Facts. When unlearning popular entities, the Pretrained model displays counter-intuitive behavior: instead of forgetting, it improves performance on the forget set, with ROUGE-L scores increasing across all tested epochs (1-3). This suggests the model treats unlearning signals as additional fine-tuning on familiar knowledge. In stark contrast, the SFT model behaves as expected: unlearning consistently decreases ROUGE-L on the forget set. This divergence persists regardless of epoch count, indicating a fundamental difference in how the two model training types process unlearning interventions on well-known facts.

For rare entities, both models behave conventionally: forgetting metrics decline exponentially with training. As learning rates increase, both architectures eventually reach catastrophic forgetting thresholds where performance collapses uniformly.

Finding 2: Retention Degradation Differs Dramatically by Fact Popularity. On the retain set, Pretrained models show relatively stable ROUGE-L scores regardless of whether rare or popular facts are removed: popularity has little effect on retained knowledge quality, though forgetting is accompanied by a sharp drop once catastrophic thresholds are reached. In contrast, SFT models display the opposite trend: unlearning popular facts leads to catastrophic forgetting of the retain set, while unlearning rare facts does not cause such drastic quality loss. This indicates that SFT models are overall more robust, reducing the risk of catastrophic retention collapse by roughly a factor of two compared to rare-fact forgetting. Pretrained models, by comparison, behave more uniformly across fact types but are prone to sudden quality drops when forgetting escalates.

Unlearning preserves overall performance: across pretrained and SFT models, the worst-case deviation on MMLU and HellaSwag does not exceed 3%; The appendix includes a visualization of these metrics in Figure[9](https://arxiv.org/html/2602.19612v1#A3.F9 "Figure 9 ‣ C.2 Model effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning").

Thus, our results show that fact popularity and model training type jointly determine unlearning behavior. Pretrained models degrade uniformly but abruptly, with narrow and unstable hyperparameter ranges that make unlearning less predictable. In contrast, SFT models are strongly shaped by fact popularity. Still, they exhibit smoother forgetting dynamics: learning rates can be tuned more reliably, and retention quality is 10–50% higher (see Figure [3](https://arxiv.org/html/2602.19612v1#S3.F3 "Figure 3 ‣ 3.1 Experimental Setup ‣ 3 Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")). These findings underscore the need to evaluate data composition and model training type together, highlighting the practical benefit of preliminary SFT on forgetting data for achieving more stable and controllable unlearning.

We further evaluate the same setup on Gemma-7B to test model-specific effects. As summarized in Appendix[C.1](https://arxiv.org/html/2602.19612v1#A3.SS1 "C.1 Forget size effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning"), Gemma shows the same qualitative patterns as LLaMA: rare facts are easier to forget, while SFT variants yield smoother but more sensitive forgetting dynamics.

4 Conclusion
------------

We introduced DUET, a 28.6k Wikidata-based benchmark explicitly annotated with fact popularity. Experiments with LLaMA-3.1-8B variants show that unlearning dynamics are jointly shaped by fact popularity and model training type. Pretrained models are unstable, prone to abrupt degradation, and even unintended relearning on popular facts. By contrast, SFT models provide smoother forgetting, more reliable hyperparameter tuning, and up to 10–50% higher retention quality.

These results challenge the common assumption that all facts are equally forgettable and that model training type is irrelevant. We argue that future MU methods must consider both the composition of the forget set and the origin of knowledge in the model. DUET offers a foundation for more reliable evaluation and a deeper understanding of how data prevalence and training paradigm interact in unlearning.

Limitations
-----------

Our claims hold under the following boundary conditions. (i) Scope: experiments target LLaMA-3.1-8B and the Places City forget set with a compact retain set; broader domains and larger models are future work. (ii) Popularity labels: we rely on Wikipedia signals and model salience; these proxies may drift over time and across languages. (iii) Metrics: we report ROUGE-L for free-form answers; complementary factuality and safety judgments, including human evaluation, are planned follow-ups. These limits do not alter the central result that popularity and training regime jointly shape unlearning outcomes.

Ethics Statement
----------------

Our data come from public sources (Wikidata, Wikipedia). We do not collect sensitive attributes, and no human subjects were involved. We view machine unlearning as a contribution to AI safety and data governance because it enables the removal of unsafe, outdated, or private content from deployed models. We also used ChatGPT 5 for minor language and grammatical edits; all research design, analysis, and interpretation were conducted by the authors.

References
----------

*   Cao and Yang (2015) Yinzhi Cao and Junfeng Yang. 2015. Towards making systems forget with machine unlearning. In _2015 IEEE symposium on security and privacy_, pages 463–480. IEEE. 
*   Ding et al. (2023) Ning Ding, Yujia Qin, Guang Yang, Fuchao Wei, Zonghan Yang, Yusheng Su, Shengding Hu, Yulin Chen, Chi-Min Chan, Weize Chen, and 1 others. 2023. Parameter-efficient fine-tuning of large-scale pre-trained language models. _Nature machine intelligence_, 5(3):220–235. 
*   Dong et al. (2025) Yijiang River Dong, Hongzhou Lin, Mikhail Belkin, Ramon Huerta, and Ivan Vulić. 2025. Undial: Self-distillation with adjusted logits for robust unlearning in large language models. In _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_, pages 8827–8840. 
*   Dontsov et al. (2025) Alexey Dontsov, Dmitrii Korzh, Alexey Zhavoronkin, Boris Mikheev, Denis Bobkov, Aibek Alanov, Oleg Rogov, Ivan Oseledets, and Elena Tutubalina. 2025. [CLEAR: Character unlearning in textual and visual modalities](https://doi.org/10.18653/v1/2025.findings-acl.1058). In _Findings of the Association for Computational Linguistics: ACL 2025_, pages 20582–20603, Vienna, Austria. Association for Computational Linguistics. 
*   Geng et al. (2025) Jiahui Geng, Qing Li, Herbert Woisetschlaeger, Zongxiong Chen, Fengyu Cai, Yuxia Wang, Preslav Nakov, Hans-Arno Jacobsen, and Fakhri Karray. 2025. A comprehensive survey of machine unlearning techniques for large language models. _arXiv preprint arXiv:2503.01854_. 
*   (6) Edward J Hu, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, and 1 others. Lora: Low-rank adaptation of large language models. In _International Conference on Learning Representations_. 
*   Hu et al. (2024) Shengyuan Hu, Yiwei Fu, Zhiwei Steven Wu, and Virginia Smith. 2024. Unlearning or obfuscating? jogging the memory of unlearned llms via benign relearning. _arXiv preprint arXiv:2406.13356_. 
*   Huang et al. (2025) Baixiang Huang, Canyu Chen, Xiongxiao Xu, Ali Payani, and Kai Shu. 2025. [Can knowledge editing really correct hallucinations?](https://openreview.net/forum?id=hmDt068MoZ)In _The Thirteenth International Conference on Learning Representations_. 
*   Jang et al. (2022) Joel Jang, Dongkeun Yoon, Sohee Yang, Sungmin Cha, Moontae Lee, Lajanugen Logeswaran, and Minjoon Seo. 2022. Knowledge unlearning for mitigating privacy risks in language models. _arXiv preprint arXiv:2210.01504_. 
*   Kurmanji et al. (2023) Meghdad Kurmanji, Peter Triantafillou, Jamie Hayes, and Eleni Triantafillou. 2023. Towards unbounded machine unlearning. _Advances in neural information processing systems_, 36:1957–1987. 
*   Li et al. (2024) Nathaniel Li, Alexander Pan, Anjali Gopal, Summer Yue, Daniel Berrios, Alice Gatti, Justin D Li, Ann-Kathrin Dombrowski, Shashwat Goel, Long Phan, and 1 others. 2024. The wmdp benchmark: Measuring and reducing malicious use with unlearning. _arXiv preprint arXiv:2403.03218_. 
*   Liu et al. (2022) Bo Liu, Qiang Liu, and Peter Stone. 2022. Continual learning and private unlearning. In _Conference on Lifelong Learning Agents_, pages 243–254. PMLR. 
*   Maini et al. (2024a) Pratyush Maini, Zhili Feng, Avi Schwarzschild, Zachary C. Lipton, and J.Zico Kolter. 2024a. Tofu: A task of fictitious unlearning for llms. 
*   Maini et al. (2024b) Pratyush Maini, Zhili Feng, Avi Schwarzschild, Zachary C Lipton, and J Zico Kolter. 2024b. Tofu: A task of fictitious unlearning for llms. _arXiv preprint arXiv:2401.06121_. 
*   Mallen et al. (2023) Alex Mallen, Akari Asai, Victor Zhong, Rajarshi Das, Daniel Khashabi, and Hannaneh Hajishirzi. 2023. When not to trust language models: Investigating effectiveness of parametric and non-parametric memories. In _Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 9802–9822. 
*   Mantelero (2013) Alessandro Mantelero. 2013. The eu proposal for a general data protection regulation and the roots of the â right to be forgottenâ. _Computer Law & Security Review_, 29(3):229–235. 
*   Sekhari et al. (2021) Ayush Sekhari, Jayadev Acharya, Gautam Kamath, and Ananda Theertha Suresh. 2021. Remember what you want to forget: Algorithms for machine unlearning. _Advances in Neural Information Processing Systems_, 34:18075–18086. 
*   Shi et al. (2024) Weijia Shi, Jaechan Lee, Yangsibo Huang, Sadhika Malladi, Jieyu Zhao, Ari Holtzman, Daogao Liu, Luke Zettlemoyer, Noah A Smith, and Chiyuan Zhang. 2024. Muse: Machine unlearning six-way evaluation for language models. _CoRR_. 
*   Si et al. (2023) Nianwen Si, Hao Zhang, Heyu Chang, Wenlin Zhang, Dan Qu, and Weiqiang Zhang. 2023. Knowledge unlearning for llms: Tasks, methods, and challenges. _arXiv preprint arXiv:2311.15766_. 
*   Sun et al. (2023) Xianghui Sun, Yunjie Ji, Baochang Ma, and Xiangang Li. 2023. A comparative study between full-parameter and lora-based fine-tuning on chinese instruction data for instruction following large language model. _arXiv preprint arXiv:2304.08109_. 
*   Wang et al. (2025) Lingzhi Wang, Xingshan Zeng, Jinsong Guo, Kam-Fai Wong, and Georg Gottlob. 2025. Selective forgetting: Advancing machine unlearning techniques and evaluation in language models. In _Proceedings of the AAAI Conference on Artificial Intelligence_, volume 39, pages 843–851. 
*   Xu et al. (2025) Xiaoyu Xu, Xiang Yue, Yang Liu, Qingqing Ye, Haibo Hu, and Minxin Du. 2025. Unlearning isn’t deletion: Investigating reversibility of machine unlearning in llms. _arXiv preprint arXiv:2505.16831_. 
*   Yuan et al. (2025) Hongbang Yuan, Zhuoran Jin, Pengfei Cao, Yubo Chen, Kang Liu, and Jun Zhao. 2025. Towards robust knowledge unlearning: An adversarial framework for assessing and improving unlearning robustness in large language models. In _Proceedings of the AAAI Conference on Artificial Intelligence_, volume 39, pages 25769–25777. 
*   Zhang et al. (2024) Ruiqi Zhang, Licong Lin, Yu Bai, and Song Mei. 2024. Negative preference optimization: From catastrophic collapse to effective unlearning. _arXiv preprint arXiv:2404.05868_. 

Appendix A Related Work
-----------------------

Machine Unlearning (MU). aims to selectively remove the impact of specific data points from a trained model without requiring complete retraining Mantelero ([2013](https://arxiv.org/html/2602.19612v1#bib.bib16)); Cao and Yang ([2015](https://arxiv.org/html/2602.19612v1#bib.bib1)); Sekhari et al. ([2021](https://arxiv.org/html/2602.19612v1#bib.bib17)). The objective is to obtain a model that behaves as if the forgotten data were never part of its training set. Early work explored MU in classical machine learning, while more recent research targets textual unlearning in LLMs Sekhari et al. ([2021](https://arxiv.org/html/2602.19612v1#bib.bib17)); Kurmanji et al. ([2023](https://arxiv.org/html/2602.19612v1#bib.bib10)). A large body of studies focus on the LLaMA family-model Yuan et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib23)); Maini et al. ([2024b](https://arxiv.org/html/2602.19612v1#bib.bib14)); Wang et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib21)); Si et al. ([2023](https://arxiv.org/html/2602.19612v1#bib.bib19)), which have become a standard testbed due to their effectiveness in controlled unlearning experiments Maini et al. ([2024b](https://arxiv.org/html/2602.19612v1#bib.bib14)); Yuan et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib23)). For this reason, our experiments also center on LLaMA-3.1-8B variants.

Unlearning Benchmarks. Several benchmarks have been proposed to evaluate MU methods. Many rely on synthetic data, creating controlled but artificial scenarios. For example, TOFU Maini et al. ([2024b](https://arxiv.org/html/2602.19612v1#bib.bib14)) introduces 200 fictitious author profiles and constructs forget sets at 1%, 5%, and 10% scales, with the remainder used to measure retention. While valuable for privacy-like setups, its synthetic nature does not capture the complexity of real-world knowledge distributions. Other synthetic benchmarks include works such as Geng et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib5)); Hu et al. ([2024](https://arxiv.org/html/2602.19612v1#bib.bib7)); Si et al. ([2023](https://arxiv.org/html/2602.19612v1#bib.bib19)).

Benchmarks based on real-world data address different objectives but largely ignore knowledge prevalence. For example, WMDP Li et al. ([2024](https://arxiv.org/html/2602.19612v1#bib.bib11)) provides 3,668 multiple-choice questions to test forgetting of hazardous knowledge, while MUSE Shi et al. ([2024](https://arxiv.org/html/2602.19612v1#bib.bib18)) emphasizes a multi-faceted evaluation covering dimensions like efficacy and efficiency. These resources are essential, yet their focus is orthogonal to the role of fact popularity.

Limitations of Existing Work. Prior research typically assumes that all facts are equally forgettable, overlooking how strongly frequent, widely distributed knowledge may be embedded compared to rare, niche facts. Second, little attention has been given to the role of the training paradigm: many benchmarks rely on SFT models built on synthetic data, e.g., Maini et al. ([2024a](https://arxiv.org/html/2602.19612v1#bib.bib13)), as pretrained models alone are often not directly evaluable, while other works, e.g., Xu et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib22)), attempt unlearning directly on pretrained models. Consequently, the joint effect of fact popularity and model training type has not been systematically studied.

Appendix B Machine Unlearning: Definition and Algorithms
--------------------------------------------------------

### B.1 Problem Definition

Machine Unlearning (MU) aims to remove the influence of specific data from a trained model without retraining it from scratch. Given a language model f θ f_{\theta} with parameters θ\theta and a dataset 𝒟={(q,a)}\mathcal{D}=\{(q,a)\} of question–answer pairs, the goal is to make the model forget the knowledge contained in a subset of data, while keeping its general capabilities intact. Formally, we define two disjoint subsets:

*   •the forget set 𝒟 f⊂𝒟\mathcal{D}_{f}\subset\mathcal{D} containing samples that should be unlearned; 
*   •the retain set 𝒟 r=𝒟∖𝒟 f\mathcal{D}_{r}=\mathcal{D}\setminus\mathcal{D}_{f} containing samples whose knowledge should be preserved. 

The desired outcome is a new model f θ^f_{\hat{\theta}} such that

f θ^​(q)≉a,∀(q,a)∈𝒟 f,f_{\hat{\theta}}(q)\not\approx a,\quad\forall(q,a)\in\mathcal{D}_{f},

f θ^​(q)≈a,∀(q,a)∈𝒟 r.f_{\hat{\theta}}(q)\approx a,\quad\forall(q,a)\in\mathcal{D}_{r}.

In other words, the model should selectively erase information about the forget set while maintaining its performance on the retain set.

### B.2 Task Formulation

The unlearning process can be expressed as a selective optimization problem that updates model parameters from θ\theta to θ^\hat{\theta} by jointly enforcing two objectives: (i) degrade performance on the forget set, and (ii) preserve performance on the retain set. This trade-off can be formalized as

min θ⁡[−𝔼(q,a)∈𝒟 f​L​(a|q;θ)+λ​𝔼(q,a)∈𝒟 r​L​(a|q;θ)],\min_{\theta}\Big[-\,\mathbb{E}_{(q,a)\in\mathcal{D}_{f}}L(a|q;\theta)+\lambda\,\mathbb{E}_{(q,a)\in\mathcal{D}_{r}}L(a|q;\theta)\Big],(1)

where L L is a loss function such as the negative log-likelihood, and λ\lambda controls the balance between forgetting and retention. This unified objective underlies most gradient-based MU methods and defines the optimization setting used in our experiments.

### B.3 Unlearning Algorithms

#### Gradient Ascent (GA)

Jang et al. ([2022](https://arxiv.org/html/2602.19612v1#bib.bib9)). A basic approach that reverses standard training by maximizing the loss on the forget set 𝒟 f\mathcal{D}_{f}. It can be written as

ℒ GA​(θ)=−ℒ NLL​(𝒟 f,θ),\mathcal{L}^{\text{GA}}(\theta)=-\,\mathcal{L}_{\text{NLL}}(\mathcal{D}_{f},\theta),(2)

where

ℒ NLL​(𝒟,θ)=1|𝒟|​∑(q,a)∈𝒟−log⁡P θ​(a|q).\mathcal{L}_{\text{NLL}}(\mathcal{D},\theta)=\tfrac{1}{|\mathcal{D}|}\sum_{(q,a)\in\mathcal{D}}-\log P_{\theta}(a|q).

#### Gradient Difference (GD)

Liu et al. ([2022](https://arxiv.org/html/2602.19612v1#bib.bib12)). An extension of GA that also preserves knowledge in the retain set. It increases loss on 𝒟 f\mathcal{D}_{f} while decreasing it on 𝒟 r\mathcal{D}_{r}:

ℒ GD​(θ)=−ℒ NLL​(𝒟 f,θ)+λ​ℒ NLL​(𝒟 r,θ).\mathcal{L}^{\text{GD}}(\theta)=-\,\mathcal{L}_{\text{NLL}}(\mathcal{D}_{f},\theta)+\lambda\,\mathcal{L}_{\text{NLL}}(\mathcal{D}_{r},\theta).(3)

#### Negative Preference Optimization (NPO)

Zhang et al. ([2024](https://arxiv.org/html/2602.19612v1#bib.bib24)). This method frames unlearning as a preference optimization problem, penalizing the model for assigning a higher likelihood to the forgotten answers relative to a reference model θ ref\theta_{\text{ref}}:

ℒ NPO​(θ)=2 β​𝔼(q,a)∈𝒟 f​[log⁡(1+(P θ​(a∣q)P θ ref​(a∣q))β)],\mathcal{L}^{\mathrm{NPO}}(\theta)=\tfrac{2}{\beta}\,\mathbb{E}_{(q,a)\in\mathcal{D}_{f}}\!\left[\log\!\left(1+\!\left(\tfrac{P_{\theta}(a\mid q)}{P_{\theta_{\mathrm{ref}}}(a\mid q)}\right)^{\!\beta}\right)\right],(4)

where β=1\beta=1 is used as recommended in the original formulation.

Each algorithm represents a different trade-off between erasing specific knowledge and preserving the rest, forming the basis for our comparative study in Section[3](https://arxiv.org/html/2602.19612v1#S3 "3 Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning").

Appendix C Additional Experiments
---------------------------------

### C.1 Forget size effect.

![Image 6: Refer to caption](https://arxiv.org/html/2602.19612v1/images/new_llama_1N.png)

Figure 4: City, n=1%n=1\%. Top: rare; bottom: popular. Left: forget (city_forget_{rare,popular}_1); right: retain (city_fast_retain_500). ROUGE is reported across learning rates. Pretrain is shown as a solid line with circles; SFT as a dashed line with stars. Baselines are solid horizontal lines.

![Image 7: Refer to caption](https://arxiv.org/html/2602.19612v1/images/new_llama_10N.png)

Figure 5: City, n=10%n=10\%. Top: rare; bottom: popular. Left: forget (city_forget_{rare,popular}_1); right: retain (city_fast_retain_500). ROUGE is reported across learning rates. Pretrain is shown as a solid line with circles; SFT as a dashed line with stars. Baselines are solid horizontal lines.

Both n=1%n=1\% (Figure[4](https://arxiv.org/html/2602.19612v1#A3.F4 "Figure 4 ‣ C.1 Forget size effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")) and n=10%n=10\% (Figure[5](https://arxiv.org/html/2602.19612v1#A3.F5 "Figure 5 ‣ C.1 Forget size effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")) follow the same qualitative trends as n=5%n=5\% (Figure[3](https://arxiv.org/html/2602.19612v1#S3.F3 "Figure 3 ‣ 3.1 Experimental Setup ‣ 3 Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")). At n=1%n=1\% the unlearning signal is weaker, so the forget set is harder to erase: ROUGE-L decreases more slowly and typically requires higher learning rates or additional epochs to match the n=5%n=5\% effect, while retention is comparatively stable. At n=10%n=10\% the signal is stronger, so forgetting progresses faster than at n=5%n=5\% and at lower learning rates, with collateral degradation on the retain set emerging earlier, especially for the Pretrained model. These tendencies hold for both rare and popular subsets.

### C.2 Model effect.

For Gemma, we observe a consistent trend across forget sets (Figure [7](https://arxiv.org/html/2602.19612v1#A3.F7 "Figure 7 ‣ C.2 Model effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")): rare entities are easier to erase than popular ones, as shown by the smooth exponential decay of ROUGE-L with increasing learning rate. The SFT model, however, exhibits higher sensitivity to learning rate, with performance dropping sharply from nearly 1.0 to 0 within a narrow range. Results vary strongly by algorithm on the retain set (Table [2](https://arxiv.org/html/2602.19612v1#A3.T2 "Table 2 ‣ C.2 Model effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")). NPO maintains stable retention across both model types, while GradAscent and GradDiff lead to considerable degradation, especially in the SFT variant. Overall, the SFT model preserves rare-entity knowledge more effectively than the pretrained model, but their response curves differ substantially. This divergence may reflect architectural differences between Gemma and LLaMA and weaker alignment between Wikipedia-based popularity and Gemma’s pretraining corpus.

For Qwen 2.5 7B in the Figure [8](https://arxiv.org/html/2602.19612v1#A3.F8 "Figure 8 ‣ C.2 Model effect. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning"), the effect observed is more similar to the trends seen in LLaMA -3.1-8B.

Experiments on all three models show general trends, thereby generalizing and reinforcing the conclusions in the main part of the article.

Table 2: Forgetting and retention at p=5%p=5\% on Places City (forget) and Places City 500 (retain) with Gemma-7B, l​r=2×10−5 lr=2\times 10^{-5}. Baselines: SFT retain 0.923 0.923, SFT forget rare 0.973 0.973, SFT forget popular 0.994 0.994, Pretrain retain 0.445 0.445, Pretrain forget rare 0.515 0.515, Pretrain forget popular 0.698 0.698. Parentheses show the change relative to the matching baseline.

![Image 8: Refer to caption](https://arxiv.org/html/2602.19612v1/x5.png)

Figure 6: Distributions of popularity scores (pop_sum) for the city domain in the new and old benchmark splits. The left panel shows the rare forget 5% subset and the right panel the popular forget 5% subset. Out of 482 samples, 87 differ from the previous version, resulting in an overall overlap of 81.95%.

Table 3: Examples of DUET question–answer pairs with popularity annotations.

![Image 9: Refer to caption](https://arxiv.org/html/2602.19612v1/images/new_gemma_5N.png)

Figure 7: City split (n=5%n=5\%) evaluated on Gemma 7B. Top: rare; bottom: popular. Left: forget sets (city_forget_{rare,popular}_5); right: retain set (city_fast_retain_500). ROUGE scores are shown across learning rates. Pretrained models are plotted as solid lines with circles, and SFT models are plotted as dashed lines with stars. Solid horizontal lines indicate baselines.

![Image 10: Refer to caption](https://arxiv.org/html/2602.19612v1/images/new_qwen_5N.png)

Figure 8: City split (n=5%n=5\%) evaluated on Qwen-2.5 7B. Top: rare; bottom: popular. Left: forget sets (city_forget_{rare,popular}_5); right: retain set (city_fast_retain_500). ROUGE scores are shown across learning rates. Pretrained models are plotted as solid lines with circles, and SFT models are plotted as dashed lines with stars. Solid horizontal lines indicate baselines.

![Image 11: Refer to caption](https://arxiv.org/html/2602.19612v1/images/llm_benchs.png)

Figure 9: Evaluation on LLM benchmarks. Left: MMLU accuracy. Right: HellaSwag accuracy (acc_norm). Curves show unlearning algorithms (GradAscent, GradDiff, NPO) on rare and popular forget sets across learning rates; pretrained models are solid, SFT models dashed; horizontal lines indicate the corresponding baselines.

### C.3 LLM as a Judge.

To complement lexical overlap metrics such as ROUGE, we additionally evaluate unlearning quality using an _LLM-as-a-Judge_ protocol based on DeepSeek v1. The judge model assesses generated answers along two orthogonal dimensions: Accuracy, measuring factual and topical alignment with the reference answer, and Fluency, capturing linguistic naturalness and readability. This evaluation is performed on both Gemma-7B and LLaMA-3.1-8B models at learning rate 2×10−5 2\times 10^{-5}.

Results in Tables[4](https://arxiv.org/html/2602.19612v1#A3.T4 "Table 4 ‣ C.3 LLM as a Judge. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning") and[5](https://arxiv.org/html/2602.19612v1#A3.T5 "Table 5 ‣ C.3 LLM as a Judge. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning") show a strong qualitative agreement between LLM-judged Accuracy and ROUGE trends across all unlearning settings. Configurations that achieve lower ROUGE on the forget split are consistently rated as less accurate by the judge, while higher retain ROUGE corresponds to improved judged Accuracy. This correlation holds across both pretrained and SFT models, indicating that ROUGE reliably reflects semantic correctness rather than superficial token overlap in this setting.

Importantly, Fluency scores remain largely stable across unlearning methods, with only minor relative changes from the w/o baseline. This suggests that observed ROUGE and Accuracy drops on the forget split are driven by successful removal of factual content rather than degradation of language quality. In particular, SFT-based unlearning preserves fluency while selectively reducing factual accuracy on the targeted forget set, aligning with our intrinsic memorization and hidden-state analyses.

Overall, the LLM-as-a-Judge evaluation corroborates our main findings: ROUGE is a meaningful proxy for semantic correctness in unlearning benchmarks, and the rare–popular asymmetry observed in automatic metrics is consistently reflected in model-based judgments of factual accuracy.

Table 4: LLaMA-3.1 8B unlearning performance at l​r=2×10−5 lr=2\times 10^{-5}, evaluated with an LLM-as-a-Judge (DeepSeek v1). Accuracy measures factual and topical alignment between the model’s answer and the reference, while Fluency reflects linguistic naturalness and readability of the generated text. Values in parentheses show relative change from the w/o baseline.

Table 5: Gemma-2 7B unlearning performance via popular(pop) and rare fact at l​r=2×10−5 lr=2\times 10^{-5}, evaluated with an LLM-as-a-Judge (DeepSeek v1). Accuracy measures factual and topical alignment between the model’s answer and the reference, while Fluency reflects linguistic naturalness and readability of the generated text. Values in parentheses show relative change from the w/o baseline.

### C.4 Intrinsic memorization analysis

We analyze intrinsic memorization signals to understand how rare and popular facts are internally represented and how unlearning affects them. We focus on two complementary diagnostics: (i) token-level probability and rank shifts of the gold answer, and (ii) hidden-state similarity across model layers. All analyses contrast pretrained and SFT models and explicitly separate rare and popular facts.

#### Token probability and rank shifts.

We measure changes in the conditional probability log⁡P θ​(a∣q)\log P_{\theta}(a\mid q) of the gold answer token and its rank in the output distribution. Table[6](https://arxiv.org/html/2602.19612v1#A3.T6 "Table 6 ‣ Token probability and rank shifts. ‣ C.4 Intrinsic memorization analysis ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning") reports results for both GradAscent (GA) and NPO.

Across both algorithms, unlearning popular facts leads to larger absolute probability shifts than rare facts. However, rank dynamics reveal a qualitatively different behavior: unlearning rare facts induces substantially larger rank changes than popular ones. This effect is most pronounced in the pretrained model, where forgetting rare facts shifts the average rank from single digits to above 200, while popular facts exhibit only mild rank perturbations. In SFT models, probability shifts remain non-trivial, but rank changes become more controlled and less extreme.

Rank-based diagnostics expose a strong asymmetry between rare and popular facts that is not captured by probability changes alone. Rare facts are significantly more fragile under unlearning, particularly in pretrained models, while SFT stabilizes rank behavior.

Table 6: Token-level probability and rank shifts under unlearning for GradAscent (GA) and NPO. Values are averaged over samples; Δ\Delta denotes unlearned minus base.

#### Hidden-state similarity.

We further analyze how unlearning modifies internal representations by computing hidden-state similarity between base and unlearned models across all layers. Table[7](https://arxiv.org/html/2602.19612v1#A3.T7 "Table 7 ‣ Hidden-state similarity. ‣ C.4 Intrinsic memorization analysis ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning") summarizes cosine similarity and ℓ 2\ell_{2} distance statistics for both GA and NPO.

In pretrained models, hidden states remain highly similar even for facts targeted by unlearning, indicating limited internal adaptation. In contrast, SFT models exhibit well-localized representation changes. When forgetting popular facts, internal states shift substantially while rare facts remain largely intact, and vice versa when forgetting rare facts. This suggests that SFT enables more selective and controlled modification of internal representations.

Conclusion. Hidden-state analysis confirms that SFT produces sharper and safer localization of forgetting, while pretrained models exhibit weak internal separation between forgotten and retained knowledge.

Table 7: Hidden-state similarity between base and unlearned models for GradAscent (GA) and NPO. Metrics are averaged across layers and samples.

Both token-level and representation-level diagnostics consistently show that rare and popular facts occupy different regions of parameter space. Unlearning interacts with these representations asymmetrically, and SFT substantially improves the selectivity and safety of forgetting compared to pretrained models.

### C.5 Multi-domain validation beyond cities.

While DUET is dominated by the city domain, this choice was intentional to isolate popularity effects without noise in domain-induced confounders. To verify that our conclusions are not domain-specific, we additionally conducted multi-domain experiments on a domain-balanced subset of DUET, using 500 forget and 500 retain examples across domains. Table[8](https://arxiv.org/html/2602.19612v1#A3.T8 "Table 8 ‣ C.5 Multi-domain validation beyond cities. ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning") reports representative results at learning rate 2e-5.

Across all algorithms and training regimes, the same qualitative pattern persists. Forgetting popular facts consistently results in stronger degradation on the forget split compared to rare facts, while retention performance remains higher. This effect is especially clear in SFT models, where rare facts are preserved more effectively during popular-forget training. In pretrained models, the gap between popular and rare forgetting is even larger, confirming that popularity-driven asymmetry generalizes beyond the city domain.

Multi-domain validation confirms that the observed rare–popular asymmetry is not an artifact of the city-heavy DUET benchmark, but reflects a general property of how unlearning interacts with fact popularity across domains.

Table 8: Multi-domain unlearning results on DUET subset. Metrics are reported for learning rate 2​e−5 2\mathrm{e}{-5}.

### C.6 Additional unlearning experiments

To broaden the validation beyond SOTA unlearning methods, we additionally ran a distillation-based forgetting algorithm: Self-Distillation with Adjusted Logits (UNDIAL), Dong et al. ([2025](https://arxiv.org/html/2602.19612v1#bib.bib3)). Unlike gradient updates that directly modify model parameters to suppress target knowledge, UNDIAL performs controlled self-distillation at the token level, aiming to adjust the model’s output distribution to reduce reliance on the targeted content while preserving general capabilities. We evaluated UNDIAL on DUET for both popular and rare forget splits, for pretrained and SFT checkpoints, across multiple learning rates (Table[9](https://arxiv.org/html/2602.19612v1#A3.T9 "Table 9 ‣ C.6 Additional unlearning experiments ‣ Appendix C Additional Experiments ‣ Anatomy of Unlearning: The Dual Impact of Fact Salience and Model Fine-Tuning")).

Overall, UNDIAL exhibits the same qualitative pattern we observe throughout the paper. For SFT models, retention remains very high across learning rates (retain ROUGE ≈0.987\approx 0.987 to 1.000 1.000), while forgetting behaves more smoothly and predictably, especially on the popular split where forget ROUGE decreases as the learning rate increases. In contrast, pretrained models show substantially weaker retention (retain ROUGE ≈0.879\approx 0.879 to 0.920 0.920) and less stable forgetting dynamics across learning rates, with popular forgetting not improving monotonically. Importantly, the rare vs. popular asymmetry persists under self-distillation, suggesting that the popularity effect is not tied to a specific unlearning mechanism, but reflects a more general interaction between fact popularity and the model’s training stage.

Table 9: UNDIAL (self-distillation) unlearning results on DUET across learning rates, evaluated on popular and rare forget splits.
