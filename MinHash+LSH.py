import random
import time
import pandas as pd
import pathlib
import hashlib
import re
from datasketch import MinHash, MinHashLSH
from multiprocessing import Pool

# ===== 个人化去重参数 =====
# 对于 AG News 和 WikiText 设置不同的阈值、num_perm 和 SHINGLE 值
AG_NEWS_PARAMS = {
    'K': 128,  # AG News 使用较高的 MinHash 排列数
    'SHINGLE': 5,  # 更大的 SHINGLE 来捕捉更多上下文
    'THRESH': 0.3,  # 较高的阈值
    'num_perm': 128
}

WIKITEXT_PARAMS = {
    'K': 128,  # WikiText 使用较低的 MinHash 排列数
    'SHINGLE': 3,  # 默认 SHINGLE 值
    'THRESH': 0.1,  # 较低的阈值
    'num_perm': 128
}


# ===== 工具 =====
def shingles(text, shingle_size=3):
    """
    将文本转换为shingles（子字符串），可以根据不同数据集调整shingle大小。
    """
    text = re.sub(r'\s+', ' ', text.lower())  # 转为小写并去掉多余空格
    return [text[i:i + shingle_size] for i in range(len(text) - shingle_size + 1)]


# 计算 MinHash 签名
def minhash_signature(shg, num_perm):
    sig = [float('inf')] * num_perm
    for s in shg:
        h = int(hashlib.md5(s.encode()).hexdigest(), 16) & 0xffffffffffffffff
        if h < sig[-1]:
            sig[-1] = h
            sig.sort()
    return sig


# 计算Jaccard相似度
def jaccard(a, b):
    return len(set(a) & set(b)) / len(a)


# 去重函数
def dedup(texts, threshold, num_perm, shingle_size):
    """
    去重函数，基于MinHash和Jaccard相似度。
    根据阈值、shingle_size和num_perm来调整去重灵敏度。
    """
    sigs = [minhash_signature(shingles(t, shingle_size), num_perm) for t in texts]  # 计算每个文本的MinHash签名
    keep = set(range(len(texts)))  # 用于标记保留的文本
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):  # 比较每对文本
            if j not in keep:
                continue
            if jaccard(sigs[i], sigs[j]) >= threshold:  # 如果相似度超过阈值，删除
                keep.discard(j)
    return [texts[i] for i in sorted(keep)]


# 通过并行化加速去重过程
def parallel_dedup(texts, threshold, num_perm, shingle_size, num_workers=4):
    chunk_size = len(texts) // num_workers
    chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]

    with Pool(num_workers) as pool:
        results = pool.starmap(dedup, [(chunk, threshold, num_perm, shingle_size) for chunk in chunks])

    # 合并所有结果
    unique_docs = []
    for result in results:
        unique_docs.extend(result)

    return unique_docs


# ===== 离线加载·测试集 =====
def load_ag_news_test():
    file = 'ag_news_parquet/test-00000-of-00001.parquet'
    if pathlib.Path(file).exists():
        df = pd.read_parquet(file)
        texts = df['text'].tolist()  # 读取测试集数据
        random.shuffle(texts)  # 打乱顺序
        return texts
    else:
        print("AG News 测试集文件路径不存在！")
        return []


def load_wikitext_test():
    # 读取 WikiText 测试集的文件
    file = 'wikitext-103-raw-v1/test-00000-of-00001.parquet'
    if pathlib.Path(file).exists():
        wikitext_test_df = pd.read_parquet(file)
        texts = wikitext_test_df['text'].tolist()
        random.shuffle(texts)
        return texts
    else:
        print("WikiText 测试集文件路径不存在！")
        return []


# ===== 主流程·全量 =====
if __name__ == '__main__':
    # 加载并对每个数据集进行独立去重
    for name, loader, params in [('AG News', load_ag_news_test, AG_NEWS_PARAMS),
                                 ('WikiText', load_wikitext_test, WIKITEXT_PARAMS)]:
        print(f"正在加载 {name} 数据集...")  # 调试输出，确保开始加载
        texts = loader()

        # 检查是否加载成功
        if not texts:
            print(f'{name} 数据集加载失败或路径不正确。')
        else:
            # 输出原始文本数据条数
            original_count = len(texts)
            print(f'{name} 原始 {original_count} 条，开始去重...')

            # 记录去重前的时间
            t0 = time.time()
            remain = parallel_dedup(
                texts,
                threshold=params['THRESH'],
                num_perm=params['num_perm'],
                shingle_size=params['SHINGLE']
            )

            # 去重后剩余的文本条数
            remaining_count = len(remain)
            # 计算去除的百分比
            removed_percentage = (1 - remaining_count / original_count) * 100

            print(
                f'{name} 去重完成！剩余 {remaining_count} 条，去除 {removed_percentage:.2f}% 数据，耗时 {time.time() - t0:.1f} 秒')
