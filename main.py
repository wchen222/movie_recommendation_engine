from inference import load_model, predict_rating, get_top_k_recommendations, cold_start_top_k
import pandas as pd


if __name__ == '__main__':
    model, user_to_idx, movie_to_idx, idx_to_movie = load_model()

    # individual prediction
    movie_df = pd.read_csv("data/movies.csv")
    movie_dict = dict(zip(movie_df['movieId'], movie_df['title']))

    print("\n---Individual Prediction---")
    test_user = 50
    test_movie = 130050
    rating = predict_rating(test_user, test_movie, model, user_to_idx, movie_to_idx)
    if rating is not None:
        print(f"Predicted rating for User {test_user} on Movie {movie_dict[test_movie]}: {rating:.2f}")

    # top k recommendations
    print("\n---Top K Prediction---")
    test_history_1 = ['1', '3114', '78499', '4886']

    movie_history_names = [movie_dict[int(m)] for m in test_history_1]
    print("User has watched movies: ")
    print(movie_history_names)

    print("---Recommendations---")
    recs = get_top_k_recommendations(
        test_user, model, user_to_idx, movie_to_idx, idx_to_movie, movie_dict, test_history_1, top_k=10)
    for rec in recs:
        print(rec)

    # top k for cold start
    print("\n---Cold Start Top K Recommendations---")

    test_toy = [('1', 5.0)]
    test_scifi = [('2571', 5.0), ('260', 5.0), ('1196', 5.0), ('541', 4.5)]
    test_crime = [('296', 5.0), ('858', 5.0), ('2959', 5.0), ('47', 4.5)]
    test_implicit = [('79132', None), ('480', None)]
    test_kids_heavy = [
        ('1', 5.0),  # Toy Story
        ('3114', 5.0),  # Toy Story 2
        ('78499', 5.0),  # Toy Story 3
        ('4886', 5.0),  # Monsters, Inc
        ('588', 5.0),  # Aladdin
        ('595', 5.0),  # Beauty and the Beast
        ('364', 5.0),  # Lion King
        ('4306', 5.0),  # Shrek
    ]

    new_recommendations = cold_start_top_k(user_history=test_toy,
                                           model=model,
                                           movie_to_idx=movie_to_idx,
                                           idx_to_movie=idx_to_movie,
                                           movie_dict=movie_dict,
                                           top_k=20)
    for r in new_recommendations:
        print(r)


