import pandas as pd

pred = pd.read_csv("output/predictions/baseline_test_predictions.csv")

def get_topk(df, score_col, k=3):
    topk = (
        df.sort_values(["student_id", score_col], ascending=[True, False])
          .groupby("student_id")
          .head(k)
    )
    return topk.groupby("student_id")["item_id"].apply(lambda x: tuple(x.tolist()))

top_pop = get_topk(pred, "popular_score", k=3)
top_lr = get_topk(pred, "lr_score", k=3)

same_count = (top_pop == top_lr).sum()
total_count = len(top_pop)

print("完全相同的用户数:", same_count)
print("总用户数:", total_count)
print("相同比例:", same_count / total_count)