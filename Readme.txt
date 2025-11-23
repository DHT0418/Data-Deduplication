[Data Deduplication]/
│
├── ag_news_parquet/ # AG News数据目录
│   ├── test-00000-of-00001.parquet/ # AG News测试集数据
│   └── train-00000-of-00001.parquet/ # AG News训练集数据
│
├── wikitext-103-raw-v1/ # WikiText数据目录
│   ├── test-00000-of-00001.parquet # WikiText测试集数据
│   ├── train-00000-of-00002.parquet  # WikiText训练集数据
│   ├── train-00001-of-00002.parquet  # WikiText训练集数据
│   └── validation-00000-of-00001.parquet  # WikiText验证集数据
│
├── potion-base-8M # 预训练的语义向量化模型
│
├── Baseline.py # Baseline实验：直接对文本两两进行比较的代码
│
├── MinHash+LSH.py  # 在测试集上直接应用MinHash+LSH算法的代码
├── MinHash+LSH+Semantic_Vector.py  # 基于语义化向量的MinHash+LSH算法的代码
├── Faiss+Semantic_Vector.py # 基于语义化向量+Faiss算法的代码
├── Tips.txt # 在Hugging Face上下载数据集/模型的技巧
└── Readme.txt # Project介绍