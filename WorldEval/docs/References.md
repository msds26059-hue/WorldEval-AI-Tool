# Verified research references

Metadata verified from primary research records on 15 December 2026. These sources motivate the project; their experiments were not reproduced by this trajectory-only prototype.

1. David Ha, Jürgen Schmidhuber (2018). **World Models**. arXiv preprint. [Primary source](https://arxiv.org/abs/1803.10122).

   Relevance: Historical motivation for separating a learned environment model from the policy that acts within it.

2. Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap (2025). **Mastering diverse control tasks through world models**. Nature. [Primary source](https://www.nature.com/articles/s41586-025-08744-2).

   Relevance: Explains why task returns and policy outcomes must be assessed separately from perceptual video quality.

3. Jake Bruce, Michael D Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, Edward Hughes, Matthew Lai, Aditi Mavalankar, Richie Steigerwald, Chris Apps, Yusuf Aytar, Sarah Maria Elisabeth Bechtle, Feryal Behbahani, Stephanie C. Y. Chan, Nicolas Heess, Lucy Gonzalez, Simon Osindero, Sherjil Ozair, Scott Reed, Jingwei Zhang, Konrad Zolna, Jeff Clune, Nando de Freitas, Satinder Singh, Tim Rocktäschel (2024). **Genie: Generative Interactive Environments**. Proceedings of the 41st International Conference on Machine Learning. [Primary source](https://proceedings.mlr.press/v235/bruce24a.html).

   Relevance: Motivates modality-specific action interfaces; a shared label such as left is not automatically comparable across models.

4. Yixuan Zhu, Jiaqi Feng, Wenzhao Zheng, Yuan Gao, Xin Tao, Pengfei Wan, Jiwen Lu, Jie Zhou (2026). **Astra: General Interactive World Model with Autoregressive Denoising**. International Conference on Learning Representations. [Primary source](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7fc516909e0b90c96bcc75a16ebee6a2-Abstract-Conference.html).

   Relevance: Supports motion-aware evaluation and the need to expose measurement reliability.

5. Haoyi Zhu, Haozhe Liu, Yuyang Zhao, Tian Ye, Junsong Chen, Jincheng Yu, Tong He, Song Han, Enze Xie (2026). **SANA-WM: Efficient Minute-Scale World Modeling with Hybrid Linear Diffusion Transformer**. arXiv preprint. [Primary source](https://arxiv.org/abs/2605.15178).

   Relevance: Motivates horizon-sensitive trajectory diagnostics, while showing why training or running the generator is beyond a CPU prototype.

6. NVIDIA (2025). **World Simulation with Video Foundation Models for Physical AI**. arXiv preprint. [Primary source](https://arxiv.org/abs/2511.00062).

   Relevance: Candidate source of compatible generated rollouts for a future external validity study.

7. NVIDIA (2026). **Cosmos 3: Omnimodal World Models for Physical AI**. arXiv preprint. [Primary source](https://arxiv.org/abs/2606.02800).

   Relevance: Motivates evaluating action response and task outcomes independently when interfaces permit matched experiments.

8. Ziqi Huang, Yinan He, Jiashuo Yu, Fan Zhang, Chenyang Si, Yuming Jiang, Yuanhan Zhang, Tianxing Wu, Qingyang Jin, Nattapol Chanpaisit, Yaohui Wang, Xinyuan Chen, Limin Wang, Dahua Lin, Yu Qiao, Ziwei Liu (2024). **VBench: Comprehensive Benchmark Suite for Video Generative Models**. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. [Primary source](https://openaccess.thecvf.com/content/CVPR2024/html/Huang_VBench_Comprehensive_Benchmark_Suite_for_Video_Generative_Models_CVPR_2024_paper.html).

   Relevance: Complementary visual-quality baseline for the proposed video study, not an implemented metric in the trajectory-only prototype.

9. Dian Zheng, Ziqi Huang, Hongbo Liu, Kai Zou, Yinan He, Fan Zhang, Lulu Gu, Yuanhan Zhang, Jingwen He, Wei-Shi Zheng, Yu Qiao, Ziwei Liu (2025). **VBench-2.0: Advancing Video Generation Benchmark Suite for Intrinsic Faithfulness**. arXiv preprint. [Primary source](https://arxiv.org/abs/2503.21755).

   Relevance: Prevents an inaccurate claim that video evaluation ignores physical faithfulness or control.

10. Yixuan Ye, Xuanyu Lu, Yuxin Jiang, Yuchao Gu, Rui Zhao, Qiwei Liang, Jiachun Pan, Fengda Zhang, Weijia Wu, Alex Jinpeng Wang (2026). **MIND: Benchmarking Memory Consistency and Action Control in World Models**. arXiv preprint. [Primary source](https://arxiv.org/abs/2602.08025).

   Relevance: Direct prior art for temporal and action consistency; motivates held-out action and scene regimes.

11. Tianzhuo Yang, Zihan Shen, Zirui Mi, Zhaoyi Zhang, Jiayi Zhou, Jiaming Ji, Juntao Dai, Jiawei Chen, Boyuan Chen, Yaodong Yang (2026). **MiraBench: Evaluating Action-Conditioned Reliability in Robotic World Models**. arXiv preprint. [Primary source](https://arxiv.org/abs/2605.29360).

   Relevance: Closest benchmark prior art; supplies candidate human labels and demands a narrower claim than first action-faithfulness evaluation.

12. Kaixin Ding, Xi Chen, Minghong Cai, Zhiyuan Xu, Yiyang Wang, Yuxiang Lu, Junyi Li, Shuyang Chen, Yuan Gao, Xin Tao, Pengfei Wan, Hengshuang Zhao (2026). **PlayWorld: Benchmarking World Models with Agent Players over Long-Horizon Objectives**. arXiv preprint. [Primary source](https://arxiv.org/abs/2608.13552).

   Relevance: The proposal should use matched commands only inside a common interface, and objective matching for cross-interface future comparisons.

13. Yaxuan Li, Yichen Zhu, Junjie Wen, Chaomin Shen, Yi Xu (2025). **WorldEval: World Model as Real-World Robot Policies Evaluator**. arXiv preprint. [Primary source](https://arxiv.org/abs/2505.19017).

   Relevance: Direct prior art for policy evaluation and an existing name. WorldEval-TTDS is independent educational software, not this system.

14. Yaxuan Li, Junjie Wen, Zhongyi Zhou, Yefei Chen, Chaomin Shen, Yaxin Peng, Yichen Zhu (2026). **Scaling Robot Policy Evaluation via Discrete Diffusion World Model**. Proceedings of the 43rd International Conference on Machine Learning. [Primary source](https://proceedings.mlr.press/v306/li26hi.html).

   Relevance: Closest policy-evaluation comparison. Supports studying external diagnostics but invalidates any claim to invent world-model-based policy ranking.

15. Xuanlin Li, Kyle Hsu, Jiayuan Gu, Oier Mees, Karl Pertsch, Homer Rich Walke, Chuyuan Fu, Ishikaa Lunawat, Isabel Sieh, Sean Kirmani, Sergey Levine, Jiajun Wu, Chelsea Finn, Hao Su, Quan Vuong, Ted Xiao (2025). **Evaluating Real-World Robot Manipulation Policies in Simulation**. Proceedings of the 8th Conference on Robot Learning. [Primary source](https://proceedings.mlr.press/v270/li25c.html).

   Relevance: A concrete precedent for reference-policy ranking validation and shared task conditions.

16. Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, Peter Stone (2023). **LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning**. Advances in Neural Information Processing Systems. [Primary source](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8c3c666820ea055a77726d66fc7d447f-Abstract-Datasets_and_Benchmarks.html).

   Relevance: Candidate independent simulator task outcomes, explicitly not used in the synthetic prototype.

17. Stone Tao, Fanbo Xiang, Arth Shukla, Yuzhe Qin, Xander Hinrichsen, Xiaodi Yuan, Chen Bao, Xinsong Lin, Yulin Liu, Tse-Kai Chan, Yuan Gao, Xuanlin Li, Tongzhou Mu, Nan Xiao, Arnav Gurha, Viswesh Nagaswamy Rajesh, Yong Woo Choi, Yen-Ru Chen, Zhiao Huang, Roberto Calandra, Rui Chen, Shan Luo, Hao Su (2025). **Demonstrating GPU Parallelized Robot Simulation and Rendering for Generalizable Embodied AI with ManiSkill3**. Proceedings of Robotics: Science and Systems. [Primary source](https://roboticsproceedings.org/rss21/p021.html).

   Relevance: A reproducible reference environment for a future paired policy study.

18. Nikita Karaev, Yuri Makarov, Jianyuan Wang, Natalia Neverova, Andrea Vedaldi, Christian Rupprecht (2025). **CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos**. Proceedings of the IEEE/CVF International Conference on Computer Vision. [Primary source](https://openaccess.thecvf.com/content/ICCV2025/html/Karaev_CoTracker3_Simpler_and_Better_Point_Tracking_by_Pseudo-Labelling_Real_Videos_ICCV_2025_paper.html).

   Relevance: A candidate future observation extractor; requires independent track quality checks before action scoring.

19. Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger (2017). **On Calibration of Modern Neural Networks**. Proceedings of the 34th International Conference on Machine Learning. [Primary source](https://proceedings.mlr.press/v70/guo17a.html).

   Relevance: Motivates evaluating probabilities with held-out proper scores rather than interpreting confidence as certainty.

20. Yonatan Geifman, Ran El-Yaniv (2017). **Selective Classification for Deep Neural Networks**. Advances in Neural Information Processing Systems. [Primary source](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).

   Relevance: Supports explicit coverage and retained-error reporting instead of hiding rejected examples.

21. Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C. Courville, Marc Bellemare (2021). **Deep Reinforcement Learning at the Edge of the Statistical Precipice**. Advances in Neural Information Processing Systems. [Primary source](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html).

   Relevance: Motivates task/episode-level bootstrap intervals and cautious interpretation with few policies.

22. Saman Motamed, Laura Culp, Kevin Swersky, Priyank Jaini, Robert Geirhos (2026). **Do Generative Video Models Understand Physical Principles?**. Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision. [Primary source](https://openaccess.thecvf.com/content/WACV2026/html/Motamed_Do_Generative_Video_Models_Understand_Physical_Principles_WACV_2026_paper.html).

   Relevance: Justifies keeping appearance, motion, physical plausibility and task success as separate constructs.
