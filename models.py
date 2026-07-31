import torch
import torch.nn as nn

class MFModel(nn.Module):
    def __init__(self, num_users, num_movies, num_features=10):
        super().__init__()
        self.user_embeddings = nn.Embedding(num_users, num_features)
        self.movie_embeddings = nn.Embedding(num_movies, num_features)

        self.user_biases = nn.Embedding(num_users, 1)
        self.movie_biases = nn.Embedding(num_movies, 1)

        self.global_bias = nn.Parameter(torch.zeros(1))

        nn.init.normal_(self.user_embeddings.weight, std=0.1)
        nn.init.normal_(self.movie_embeddings.weight, std=0.1)
        nn.init.zeros_(self.user_biases.weight)
        nn.init.zeros_(self.movie_biases.weight)

    def forward(self, user_indices, movie_indices):
        user_vector = self.user_embeddings(user_indices)
        movie_vector = self.movie_embeddings(movie_indices)

        user_bias = self.user_biases(user_indices).squeeze()
        movie_bias = self.movie_biases(movie_indices).squeeze()

        dot_product = (user_vector * movie_vector).sum(dim=1)

        prediction = dot_product + user_bias + movie_bias + self.global_bias
        return prediction

    @torch.no_grad()
    def predict_all_scores(self, user_idx):
        u_vec = self.user_embeddings.weight[user_idx]
        u_bias = self.user_biases.weight[user_idx].squeeze()
        dot_products = torch.matmul(self.movie_embeddings.weight, u_vec)
        all_scores = self.global_bias + u_bias + self.movie_biases.weight.squeeze() + dot_products
        return all_scores

    def get_item_vectors(self, item_indices):
        return self.movie_embeddings(item_indices)

    def predict_from_user_vector(self, user_vector, bias_scale = 0.5):
        dot_products = torch.matmul(self.movie_embeddings.weight, user_vector)
        raw_scores = self.global_bias + (self.movie_biases.weight.squeeze() * bias_scale)+ dot_products
        bounded_scores = torch.clamp(raw_scores, min=1.0, max=5.0)
        return bounded_scores

