import os
import json
import pandas as pd
from collections import Counter
import glob

# -------- 1. 加载JSON文件 --------
def load_json_folder(folder_path: str) -> pd.DataFrame:
    records = []
    for fp in glob.glob(os.path.join(folder_path, "**/*.json"), recursive=True):
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
            records.extend(data)
    return pd.DataFrame(records)

# -------- 2. 多数投票 --------
def majority_vote(series: pd.Series) -> str | None:
    """series 是同一 (image_path, question) 下的 result 列表。"""
    # 先过滤掉空
    valid = [x for x in series if isinstance(x, str) and x.strip() != ""]
    if not valid:
        return None
    
    # 简单计数投票
    cnt = Counter(valid)
    if not cnt:
        return None
    
    # 获取最高票数的结果
    return cnt.most_common(1)[0][0]

# -------- 3. 主流程 --------
def ensemble_direction(folder: str, output_file: str):
    df = load_json_folder(folder)
    
    # 去掉空 result 行
    df = df[df["result"].apply(lambda x: isinstance(x, str) and x.strip() != "")]
    
    # 分组投票
    agg_df = (
        df.groupby(["image_path", "question"], sort=False)["result"]
        .agg(majority_vote)
        .reset_index()
    )
    
    # 后处理：扩展方向词
    agg_df['result'] = agg_df['result'].apply(lambda s:(lambda uniq, syn, t, c: '或'.join(uniq([s]+[w for ch in c for w in syn[ch]] + (['左前方','左后方'] if '左' in c and not {'前','后'}&c else []) + (['右前方','右后方'] if '右' in c and not {'前','后'}&c else []) + (['左前方','右前方'] if '前' in c and not {'左','右'}&c else []) + (['左后方','右后方'] if '后' in c and not {'左','右'}&c else []))))(
        lambda lst:list(dict.fromkeys(lst)),
        {'左':['左方','左侧','左边','左手边'],'右':['右方','右侧','右边','右手边'],'前':['前方','前面','前侧','正前方'],'后':['后方','后面','后侧','正后方'],'上':['上方','上边','正上方'],'下':['下方','下边','正下方']},
        str(s).strip().replace('视角','').replace('视图','').replace('正','').replace('的',''),
        set([ch for ch in '左右前后上下' if ch in str(s)])
    ))
    
    # 保存
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(agg_df.to_dict(orient="records"), f, ensure_ascii=False, indent=2)
    
    print(f"✅ 已生成投票结果 → {output_file}")

# ---------- 调用 ----------
if __name__ == "__main__":
    folder = "./final_submit"  # JSON文件夹路径
    output_file = "./final_submit/ensemble_3_2.json"
    ensemble_direction(folder, output_file)