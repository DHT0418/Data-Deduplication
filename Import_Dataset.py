# 离线加载 ag_news train（parquet）
import pandas as pd
import random
ag_test_df = pd.read_parquet('ag_news_parquet/test-00000-of-00001.parquet')  # 文件就在当前目录
num_columns = ag_test_df.shape[1]
print('AG News test 离线加载完成，共', len(ag_test_df), '条')
print(f"test数据集有 {num_columns} 列")

# 输出前几行数据查看
print("\nAG News test 前 5 行数据：")
print(ag_test_df.head())  # 输出前5行



file = 'wikitext-103-raw-v1/test-00000-of-00001.parquet'
wikitext_test_df = pd.read_parquet(file)
num_columns = len(wikitext_test_df.columns)
print('WikiText test 离线加载完成，共', len(wikitext_test_df), '条')
print(f"test数据集有 {num_columns} 列")

# 输出前几行数据查看
print("\nWikiText test 前 5 行数据：")
print(wikitext_test_df.head())  # 输出前5行

'''
## 读取两个 Parquet 文件
file_1 = 'wikitext-103-raw-v1/train-00000-of-00002.parquet'
file_2 = 'wikitext-103-raw-v1/train-00001-of-00002.parquet'

# 合并这两个 Parquet 文件
wikitext_train_df_1 = pd.read_parquet(file_1)
wikitext_train_df_2 = pd.read_parquet(file_2)

# 合并成一个 DataFrame
wikitext_train_df = pd.concat([wikitext_train_df_1, wikitext_train_df_2], ignore_index=True)

# 假设文本数据列名是 'text'
texts = wikitext_train_df['text'].tolist()

# 打乱文本数据
random.shuffle(texts)

# 输出加载结果
print('wikitext train 离线加载完成，共', len(texts), '条')
'''