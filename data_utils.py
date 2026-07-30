import torch
from torch.utils.data import TensorDataset, DataLoader, random_split

def prepare_data_mappings(ratings_df):
    ratings_df.drop(columns=['timestamp'])
    user_to_idx = {raw_id: idx for idx, raw_id in enumerate(ratings_df['userId'].unique())}
    movie_to_idx = {raw_id: idx for idx, raw_id in enumerate(ratings_df['movieId'].unique())}
    ratings_df['user_idx'] = ratings_df['userId'].map(user_to_idx)
    ratings_df['movie_idx'] = ratings_df['movieId'].map(movie_to_idx)
    return ratings_df, user_to_idx, movie_to_idx


def get_dataloaders(ratings_df, train_batch_size, eval_batch_size):
    dataset = TensorDataset(
        torch.tensor(ratings_df['user_idx'].values, dtype=torch.long),
        torch.tensor(ratings_df['movie_idx'].values, dtype=torch.long),
        torch.tensor(ratings_df['rating'].values, dtype=torch.float32)
    )

    total_len = len(dataset)
    train_size = int(0.8 * total_len)
    val_size = int(0.10 * total_len)
    test_size = total_len - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=eval_batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False)

    return train_loader, val_loader, test_loader