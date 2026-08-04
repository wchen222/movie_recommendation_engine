import torch
from models import MFModel
import json
import config


@torch.no_grad()
def predict_rating(raw_user_id, raw_movie_id, model, user_to_idx, movie_to_idx):
    model.eval()
    u_idx = user_to_idx.get(str(raw_user_id))
    m_idx = movie_to_idx.get(str(raw_movie_id))
    global_bias = model.global_bias.item()

    if u_idx is None and m_idx is None:
        print("Returning global bias")
        return global_bias

    if u_idx is None:
        m_tensor = torch.tensor([m_idx], dtype=torch.long)
        movie_bias = model.movie_biases(m_tensor).item()
        return global_bias + movie_bias

    if m_idx is None:
        u_tensor = torch.tensor([u_idx], dtype=torch.long)
        user_bias = model.user_biases(u_tensor).item()
        return global_bias + user_bias

    user_tensor = torch.tensor([u_idx], dtype=torch.long)
    movie_tensor = torch.tensor([m_idx], dtype=torch.long)

    with torch.no_grad():
        prediction = model(user_tensor, movie_tensor)

    return prediction.item()


def load_model():
    with open("saved_models/mappings.json", "r") as f:
        mappings = json.load(f)

    user_to_idx = mappings['user_to_idx']
    movie_to_idx = mappings['movie_to_idx']
    idx_to_movie = {v: k for k, v in movie_to_idx.items()}

    model_metadata = torch.load("saved_models/final_movie_model.pt", weights_only=True)

    loaded_model = MFModel(num_users=len(user_to_idx), num_movies=len(movie_to_idx), num_features=config.NUM_FEATURES)
    loaded_model.load_state_dict(model_metadata['model_state_dict'])
    loaded_model.eval()
    return loaded_model, user_to_idx, movie_to_idx, idx_to_movie

def _format_top_k(
    all_scores, top_k, idx_to_movie, movie_dict,
):
    k = min(top_k, len(all_scores))
    top_scores, top_indices = torch.topk(all_scores, k=k)

    recommendations = [(
            raw_id := idx_to_movie[idx.item()],
            movie_dict.get(int(raw_id), "Unknown Title"),
            score.item())
        for score, idx in zip(top_scores, top_indices)]

    return recommendations

def _movie_name(df, movie_id):
    return df.loc[df['movieId'] == movie_id, 'title'].values[0]


def _calculate_item_weight(rating):
    if rating is not None:
        return float(rating) - 2.5 # midpoint so 0 centered
    return 1.0


@torch.no_grad()
def get_top_k_recommendations(
        user_id, model, user_to_idx, movie_to_idx, idx_to_movie,movie_dict,user_history, top_k=10
):
    model.eval()

    user_idx = user_to_idx.get(str(user_id))
    if user_idx is None:
        print(f"User '{user_id}' not found.")
        return []

    all_scores = model.predict_all_scores(user_idx)

    seen_indices = [movie_to_idx[m_id] for m_id in user_history if m_id in movie_to_idx]
    if seen_indices:
        seen_tensor = torch.tensor(seen_indices, dtype=torch.long)
        all_scores[seen_tensor] = float('-inf')

    return _format_top_k(all_scores, top_k, idx_to_movie, movie_dict)


@torch.no_grad()
def cold_start_top_k(
        user_history: list[tuple[str, float]],  # tuples of structure (movieID, rating)
        model: torch.nn.Module,
        movie_to_idx: dict[str, int],
        idx_to_movie: dict[int, str],
        movie_dict: dict[str, str],
        top_k: int = 10,
):
    model.eval()
    valid_items = [
        (movie_to_idx[str(raw_id)], _calculate_item_weight(rating))
        for raw_id, rating in user_history
        if str(raw_id) in movie_to_idx
    ]

    if not valid_items:
        # recommend the general popular movies, scores = deviation of movie bias from global bias
        all_scores = model.global_bias + model.movie_biases.weight.squeeze()
        seen_indices = []
    else:
        seen_indices, weights = zip(*valid_items)
        indices_t = torch.tensor(seen_indices, dtype=torch.long)
        weights_t = torch.tensor(weights, dtype=torch.float32).unsqueeze(1)

        item_vectors = model.get_item_vectors(indices_t)
        amp = 2.5
        u_temp = amp * ((item_vectors * weights_t).sum(dim=0) / (torch.abs(weights_t).sum() + 1e-8))
        all_scores = model.predict_from_user_vector(u_temp)

    if seen_indices:
        # move them to the bottom of the list when sorting
        all_scores[torch.tensor(seen_indices, dtype=torch.long)] = float('-inf')

    return _format_top_k(all_scores, top_k, idx_to_movie, movie_dict)
