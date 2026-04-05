import torch
import torch.nn as nn


class TwoTowerCL(nn.Module):
    """与 scripts/06_train_twotower_cl.py 保持一致的双塔 + CL 结构。"""

    def __init__(
        self,
        user_vocab_sizes,
        item_vocab_size,
        user_num_dim,
        item_num_dim,
        emb_dim=4,
        tower_dim=16,
    ):
        super().__init__()

        self.user_embeddings = nn.ModuleList(
            [nn.Embedding(vocab_size, emb_dim) for vocab_size in user_vocab_sizes]
        )

        self.item_embeddings = nn.ModuleList([nn.Embedding(item_vocab_size, emb_dim)])

        user_input_dim = len(user_vocab_sizes) * emb_dim + user_num_dim
        item_input_dim = emb_dim + item_num_dim

        self.user_tower = nn.Sequential(
            nn.Linear(user_input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, tower_dim),
        )

        self.item_tower = nn.Sequential(
            nn.Linear(item_input_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, tower_dim),
        )

    def encode_user(self, user_cat, user_num):
        user_emb_list = []
        for i, emb in enumerate(self.user_embeddings):
            user_emb_list.append(emb(user_cat[:, i]))
        user_emb = torch.cat(user_emb_list, dim=1)
        user_x = torch.cat([user_emb, user_num], dim=1)
        return self.user_tower(user_x)

    def encode_item(self, item_cat, item_num):
        item_emb_list = []
        for i, emb in enumerate(self.item_embeddings):
            item_emb_list.append(emb(item_cat[:, i]))
        item_emb = torch.cat(item_emb_list, dim=1)
        item_x = torch.cat([item_emb, item_num], dim=1)
        return self.item_tower(item_x)

    def score(self, user_vec, item_vec):
        return (user_vec * item_vec).sum(dim=1)

    def forward(self, user_cat, user_num, item_cat, item_num):
        user_vec = self.encode_user(user_cat, user_num)
        item_vec = self.encode_item(item_cat, item_num)
        logits = self.score(user_vec, item_vec)
        return logits, user_vec, item_vec
