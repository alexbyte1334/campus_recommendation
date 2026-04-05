import pickle
from pprint import pprint

path = "models/twotower_cl_preprocess.pkl"

with open(path, "rb") as f:
    obj = pickle.load(f)

print("对象类型：", type(obj))

if isinstance(obj, dict):
    print("\n=== keys ===")
    pprint(list(obj.keys()))
    print("\n=== 各字段类型 ===")
    for k, v in obj.items():
        print(f"{k}: {type(v)}")
else:
    print("\n=== 可用属性 ===")
    attrs = [x for x in dir(obj) if not x.startswith("__")]
    pprint(attrs[:100])
