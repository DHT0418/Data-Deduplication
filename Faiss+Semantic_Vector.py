# 对于 AG News，它有两个列：text 和 label。可以按列处理，分别生成文本和标签的向量，并将它们拼接。
# 对于 WikiText，它只有一个列：text。仍然可以按列处理，虽然这里只需要处理一个文本列，但可以保持统一的代码结构。
import numpy as np
import pandas as pd
import time
from model2vec import StaticModel
import os
import faiss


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


# 去除零向量的函数，只处理 embeddings
def remove_zero_vectors(embeddings):
    """
    去除零向量。

    :param embeddings: 文本的语义向量
    :return: 去除零向量后的向量
    """
    # 计算每个向量的 L2 范数
    norms = np.linalg.norm(embeddings, axis=1)

    # 过滤掉零范数的向量
    non_zero_indices = np.where(norms > 0)[0]  # 获取非零向量的索引

    return embeddings[non_zero_indices]


def deduplicate_with_faiss(embeddings, threshold, all):
    """
    使用 FAISS 加速的IP相似度去重
    """
    # 归一化向量
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    # 创建 FAISS 索引
    index = faiss.IndexFlatIP(embeddings.shape[1])  # 使用内积 (IP) 作为相似度度量
    index.add(embeddings)  # 将所有向量添加到索引

    # 使用 FAISS 查找最近邻
    unique_indices = set(range(len(embeddings)))  # 假设开始时所有文本都是唯一的
    for i in range(len(embeddings)):
        D, I = index.search(embeddings[i:i+1], all)  # 这里不管找到了多少个最相似的，我们考察的都是最相似的那一个
        if D[0][1] >= threshold:  # 如果最相似的向量的距离大于阈值，则认为是重复的
            unique_indices.discard(i)  # 去除重复项

    return embeddings[list(unique_indices)], len(embeddings) - len(unique_indices)  # 返回去重后的文本向量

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

# ==== 发现有可能存在0向量，去除0向量，简化计算 ====
ag_embeddings = remove_zero_vectors(ag_embeddings)
print("Ag News 零向量去除完成，shape =", ag_embeddings.shape)

wikitext_embeddings = remove_zero_vectors(wikitext_embeddings)
print("WikiText 零向量去除完成，shape =", wikitext_embeddings.shape)



# 对 AG News 去重
start_time_ag = time.time()  # 记录开始时间
print("开始进行 AG News 去重 (基于 FAISS)...")
ag_unique_embeddings, ag_duplicates_count = deduplicate_with_faiss(ag_embeddings, threshold=0.86817, all=2)
end_time_ag = time.time()  # 记录结束时间
time_ag = end_time_ag - start_time_ag  # 计算去重时间

# 对 WikiText 去重
start_time_wiki = time.time()  # 记录开始时间
print("开始进行 WikiText 去重 (基于 FAISS)...")
wiki_unique_embeddings, wiki_duplicates_count = deduplicate_with_faiss(wikitext_embeddings, threshold=0.8171, all=2)  # 0.6125
end_time_wiki = time.time()  # 记录结束时间
time_wiki = end_time_wiki - start_time_wiki  # 计算去重时间

# 输出去重后的结果及耗时
print(f"AG News 去重后剩余 {len(ag_unique_embeddings)} 个向量，去除 {ag_duplicates_count} 个重复项，耗时 {time_ag:.2f} 秒")
print(f"WikiText 去重后剩余 {len(wiki_unique_embeddings)} 个向量，去除 {wiki_duplicates_count} 个重复项，耗时 {time_wiki:.2f} 秒")
