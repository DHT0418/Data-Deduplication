# 对于 AG News，它有两个列：text 和 label。可以按列处理，分别生成文本和标签的向量，并将它们拼接。
# 对于 WikiText，它只有一个列：text。仍然可以按列处理，虽然这里只需要处理一个文本列，但可以保持统一的代码结构。
import numpy as np
import pandas as pd
import random
from model2vec import StaticModel
import os
from datasketch import MinHash, MinHashLSH

# ==== 加载 AG News 数据集 ====
ag_test_df = pd.read_parquet('ag_news_parquet/test-00000-of-00001.parquet')
ag_texts = ag_test_df['text'].tolist()
ag_labels = ag_test_df['label'].tolist()  # 标签列
# random.shuffle(ag_texts)

# ==== 加载 WikiText 数据集 ====
wikitext_test_df = pd.read_parquet('wikitext-103-raw-v1/test-00000-of-00001.parquet')
wikitext_texts = wikitext_test_df['text'].tolist()
# random.shuffle(wikitext_texts)

# ==== 加载语义向量模型 ====
model_path = r"E:\Data Deduplication\potion-base-8M"  # 修改为你下载的本地模型路径
if not os.path.isdir(model_path):
    raise FileNotFoundError(f"模型路径不存在: {model_path}")
model = StaticModel.from_pretrained(model_path)  # 使用本地加载


# ==== 文本→标签 → 向量化函数 ====
def get_embeddings_by_column(records, columns, model):
    """
    按列处理数据，返回每列的向量化结果。

    :param records: 数据记录，通常是字典列表。
    :param columns: 需要向量化的列名列表。
    :param model: 用于向量化的模型。
    :return: 每列的向量拼接后的结果。
    """
    embeddings_per_col = []
    for col in columns:
        col_texts = [str(r[col]) for r in records]  # 提取每列的文本数据(均为str类型)
        col_emb = model.encode(col_texts)  # 生成该列文本的向量
        embeddings_per_col.append(np.asarray(col_emb))  # 转换为 numpy 数组并保存

    return np.concatenate(embeddings_per_col, axis=1)  # 将每列的向量拼接在一起


# ==== 为 AG News 生成向量 ====
ag_records = [{"text": text, "label": label} for text, label in zip(ag_texts, ag_labels)]  # 将文本和标签包装成字典
columns_ag = ["text", "label"]  # 处理的列：text 和 label

print("生成 AG News 向量 …")
ag_embeddings = get_embeddings_by_column(ag_records, columns_ag, model)
print("AG News 向量生成完成，shape =", ag_embeddings.shape)

# ==== 为 WikiText 生成向量 ====
wikitext_records = [{"text": text} for text in wikitext_texts]  # 只有 text 列
columns_wiki = ["text"]  # 只需要处理 text 列

print("生成 WikiText 向量 …")
wikitext_embeddings = get_embeddings_by_column(wikitext_records, columns_wiki, model)
print("WikiText 向量生成完成，shape =", wikitext_embeddings.shape)

# ==== 打印前几个向量 ====
print("\n打印 AG News 向量的前几个示例：")
for i in range(5):  # 打印前5个文本的向量
    print(f"Text {i+1}：\n{ag_test_df.iloc[i]}")  # 打印一行内容
    print(f"对应的向量：{ag_embeddings[i]}")  # 打印对应的向量
    print("===================================")  # 分隔线

print("\n打印 WikiText 向量的前几个示例：")
for i in range(5):  # 打印前5个文本的向量
    print(f"Text {i+1}：\n{wikitext_test_df.iloc[i]}")  # 打印一行内容
    print(f"对应的向量：{wikitext_embeddings[i]}")  # 打印对应的向量


def deduplicate_with_lsh(embeddings, threshold, num_perm):
    """
    使用 MinHash + LSH 对文本的语义向量进行去重。

    :param embeddings: 文本的语义向量
    :param threshold: 相似度阈值，大于此值的向量将被认为是重复的
    :param num_perm: MinHash排列数，影响去重的精度和计算速度
    :return: 去重后的向量
    """
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes = []

    for i, emb in enumerate(embeddings):
        minhash = MinHash(num_perm=num_perm)
        # 计算每个向量的 MinHash 签名
        for val in emb:
            minhash.update(val.tobytes())
        minhashes.append(minhash)
        lsh.insert(i, minhash)

    # 找到不重复的文本索引
    unique_indices = set(range(len(embeddings)))  # 假设开始时所有文本都是唯一的
    for i in range(len(minhashes)):
        result = lsh.query(minhashes[i])
        if len(result) > 1:  # 如果返回的结果中包含自己，认为有重复
            unique_indices.discard(i)  # 去除重复项

    return embeddings[list(unique_indices)], len(embeddings) - len(unique_indices)  # 返回去重后的文本向量和去除的重复项数量


# 对 AG News 去重后的数据进行处理
print("开始进行 AG News 去重 (基于 MinHash + LSH)...")
ag_unique_embeddings, ag_duplicates_count = deduplicate_with_lsh(ag_embeddings, threshold=0.5874,num_perm=128)

# 对 WikiText 去重后的数据进行处理
print("开始进行 WikiText 去重 (基于 MinHash + LSH)...")
wiki_unique_embeddings, wiki_duplicates_count = deduplicate_with_lsh(wikitext_embeddings, threshold=0.9,num_perm=256)

# 输出去重后的结果
print(f"AG News 去重后剩余 {len(ag_unique_embeddings)} 个向量，去除 {ag_duplicates_count} 个重复项")
print(f"WikiText 去重后剩余 {len(wiki_unique_embeddings)} 个向量，去除 {wiki_duplicates_count} 个重复项")