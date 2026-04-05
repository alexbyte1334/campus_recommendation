import torch

path = "models/twotower_cl.pt"
ckpt = torch.load(path, map_location="cpu", weights_only=False)

print("对象类型：", type(ckpt))

# state_dict 常为 OrderedDict，也是 dict 的子类
if isinstance(ckpt, dict) and not any(k.startswith("user_") for k in ckpt):
    print("\n=== checkpoint dict 顶层 keys（非纯 state_dict）===")
    for k in ckpt.keys():
        print(k)
elif isinstance(ckpt, dict):
    print("\n=== 判定：纯 model.state_dict()（参数名示例，前 12 个）===")
    for i, k in enumerate(ckpt.keys()):
        if i >= 12:
            print("...")
            break
        print(k)
