import random
import time
import pandas as pd
import pathlib

# ===== 朴素逐个比较去重 =====
def naive_dedup(texts):
    """
    逐个比较文本，找出完全重复的文本对，返回去重后的文本列表和重复的文本对。
    """
    seen = set()  # 用于存储已处理的文本
    keep = []  # 存储去重后的文本
    duplicate_count = 0  # 重复文本对的数量

    # 遍历每个文本，进行逐一比较
    for i, text in enumerate(texts):
        if text not in seen:  # 如果文本没有出现过，则保留
            keep.append(text)
            seen.add(text)
        else:  # 如果文本已经出现过，则是重复的
            duplicate_count += 1

    return keep, duplicate_count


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
    # 加载并对每个数据集进行逐个比较去重
    for name, loader in [('AG News', load_ag_news_test),
                         ('WikiText', load_wikitext_test)]:
        print(f"正在加载 {name} test数据集...")  # 调试输出，确保开始加载
        texts = loader()

        # 检查是否加载成功
        if not texts:
            print(f'{name} 数据集加载失败或路径不正确。')
        else:
            # 输出原始文本数据条数
            original_count = len(texts)
            print(f'{name} test 原始 {original_count} 条，开始去重...')

            # 记录去重前的时间
            start_time = time.time()
            remain, duplicate_count = naive_dedup(texts)
            end_time = time.time()

            # 去重后剩余的文本条数
            remaining_count = len(remain)
            # 计算去除的百分比
            removed_percentage = (1 - remaining_count / original_count) * 100

            print(f'{name} test 去重完成！剩余 {remaining_count} 条，去除 {removed_percentage:.2f}% 数据，'
                  f'重复对数: {duplicate_count}，耗时 {end_time - start_time:.6f} 秒')

            # 输出重复文本对的数量
            print(f'{name} test 重复的文本对数量：{duplicate_count}')
