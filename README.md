# Movie Recommendation Engine

## Introduction

I started this project with the raw MovieLens small dataset, with 100,000 ratings, 9,000 movies, and 600 users.

Link: [MovieLens Latest Datasets](https://grouplens.org/datasets/movielens/latest/)


What started as a scratchpad for testing the development of a recommendation engine for my book engine ([My Book Engine Here](https://github.com/wchen222/bookapp)) grew to a large project with multiple Python files. I originally ran experiments in a Jupyter notebook, but eventually factorized functions to their own dedicated files so I could use them both in hyperparameter tuning as well as using them for the final training loop.

Although the MovieLens Dataset contains explicit movie features, I decided to remove them and use Collaborative filtering, specifically matrix factorization via gradient descent that Andrew Ng taught in Machine Learning Specialization, inspired by the strategy employed by the famous Netflix prize algorithm Funk-SVD.

Using the Machine Learning Specialization lab project for collaborative filtering with TensorFlow's gradient tape as a template, I adapted it to using PyTorch's nn Module utilizing PyTorch and Optuna that I learned from Aurélien Géron's _Hands-On Machine Learning_. This took more work than anticipated, as lab projects were specifically set up to focus on the core training loop, with data, hyperparameters and helper functions already perfectly formatted.

My most important use case for this project was to test cold start users who I did not obtain a user embedding for in training.

## Training Strategy

It was important for me to find the optimal NUM_FEATURES to use in training to not underfit nor overfit, which is the number of dimensions my user and movie embeddings use to capture both the preferences of the users and features of the movie. The training loop utilizes matrix factorization with mini batch gradient descent. We set up the loss function as $J(w, x, b)$ for all existing ratings where $w$ is the user preference embedding, $x$ is the movie feature embedding and $b$ is our total bias, here captured by global bias + movie biases + user biases. Minimizing this loss function leaves us with the smaller matrices $W$ and $X$ that hold the latent user preferences and latent movie features. These could be used to predict a number rating with a dot product or the embeddings themselves could be used in inference such as for cold start users.

$$J(w, x, b) = \frac{1}{2} \sum_{(j,i) \in R} \left( w_j \cdot x_i + \mu + b_u^{(j)} + b_m^{(i)} - y^{(j,i)} \right)^2 + \text{Regularization}$$

Additions to this project that were not in MLS were the movie biases and global bias. The movie bias captured the general consensus around a certain movie, while the global bias captured the general consensus around what a rating looks like. Initializing the global bias to our mean rating helps drastically cut down our training time and power as it can immediately start learning the user and movie biases as a relativity from the global bias rather than spending precious training iterations learning what a rating looks like in the first place.

The Adam optimizer, L2 regularization, and an early stopper were used to help with training. A patience of 5 was applied to cut training if validation scores did not improve at all during that time.


## Inference Strategy

Our plethora of biases allowed us to cover every scenario within a single prediction rating, a cold start movie and user could return our global bias, which started as the mean rating enhanced by training. A cold start user can be returned as the deviation of the movie bias from the global bias, whereas a cold start movie can be returned as the deviation of the user bias from the global bias. The standard prediction utilizes the full dot product.

Getting top K recommendations returned the top predictions after an entire matrix multiplication between the current user embedding vector and the matrix of all movie embeddings.

Cold start user top K recommendations requires us to build our own user embedding vector as it was not fit during training. This $u_{\text{temp}}$ vector is built through summing the weight of all the movies they rated $\times$ the movie feature embedding $x_i$, divided by the sum of all weights plus a tiny epsilon to prevent division by zero errors. The weight of the movies utilizes implicit ratings as well, where weight of the movie is set to 1.0 if it is in their history but not explicitly rated. The formulas are shown here:


$$u_{\text{temp}} = \frac{\sum_{i \in \text{history}} w_i \cdot x_i}{\sum_{i \in \text{history}} \vert{}w_i\vert{} + \epsilon}$$

Where weight $w_i$ for movie $i$ is calculated as:

$$w_i = \begin{cases} r_i - 2.5 & \text{if explicitly rated} \\ 1.0 & \text{if unrated} \end{cases}$$


And my full cold start prediction formula is:

$$\hat{y}_{\text{cold}}^{(i)} = 2.5 \cdot \left( u_{\text{temp}} \cdot x_i \right) + \mu + 0.5 \cdot b_m^{(i)}$$
Where 2.5 is the amplifier on user history movies and 0.5 is the reducer for movie biases.

## Conclusions

My final model reached a MSE of 0.70, where the RMSE and original units mean my predicted ratings were only about 0.8 stars off. Besides looking at strict error ratings, our embeddings had captured movie features enough to make satisfactory cold start recommendations.

Here are results for the top 20 recommendations based on a cold start user who has rated Toy Story highly:


```
---Cold Start Top 20 Recommendations---
('588', 'Aladdin (1992)', 5.0)
('1270', 'Back to the Future (1985)', 5.0)
('2716', 'Ghostbusters (a.k.a. Ghost Busters) (1984)', 4.675804615020752)
('780', 'Independence Day (a.k.a. ID4) (1996)', 4.60887336730957)
('364', 'Lion King, The (1994)', 4.605583667755127)
('3114', 'Toy Story 2 (1999)', 4.604495525360107)
('1097', 'E.T. the Extra-Terrestrial (1982)', 4.531665802001953)
('595', 'Beauty and the Beast (1991)', 4.515969276428223)
('500', 'Mrs. Doubtfire (1993)', 4.474911689758301)
('919', 'Wizard of Oz, The (1939)', 4.4446024894714355)
('527', "Schindler's List (1993)", 4.428707122802734)
('34', 'Babe (1995)', 4.420840740203857)
('4306', 'Shrek (2001)', 4.399905681610107)
('377', 'Speed (1994)', 4.396391868591309)
('953', "It's a Wonderful Life (1946)", 4.388857841491699)
('318', 'Shawshank Redemption, The (1994)', 4.371889114379883)
('910', 'Some Like It Hot (1959)', 4.36091423034668)
('1028', 'Mary Poppins (1964)', 4.220986366271973)
('1148', 'Wallace & Gromit: The Wrong Trousers (1993)', 4.350804328918457)
('2081', 'Little Mermaid, The (1989)', 4.344964027404785)
```

It can be seen here that many recommendations pertain to the kids and family theme such as Aladdin, Lion King, Toy Story 2, Wizard of Oz, Shrek, Little Mermaid, E.T. There are also highly rated and generally recommended non kids and family shows that are thrown in there, such as Shawshank Redemption and Back to the Future.

A core behavior I noticed through testing is that the movie biases dominated during inference and recommendations were consistently being dominated by the same highly acclaimed movies. I amplified the contribution of the user history movies by a factor of 2.5, and cut down the contribution of the general movie biases by half. This helped reduce unrelated hit movies like Shawshank Redemption from dominating the top 3 list to fall down to rank 16.

After investigation, my theory for the domination of the movie biases is that I had trained my model with Adam rather than AdamW, which could help apply more weight decay on high frequency movies.

There are never ending ways to improve upon and update machine learning models. Rather than going back through the training loop, I decided to stop the project here after weeks of development, to focus on implementing these insights on my book recommendation engine.

An addition I did not add here that I will implement in my next book recommendation engine project is finding similar items given a single item, which will use cosine similarity. This is as it behaves like the dot product, capturing the alignment between vectors but unlike dot product disregards their magnitude, as similar items should not depend on item popularity.

Another addition that I could add is a solid post processing pipeline that flagship recommendation engines such as YouTube and Netflix utilize, which take a larger top K recommendation and finds the perfect blend of movie recommendations that are relevant as well as a good degree of novelty and general popularity mixed in, rather than the basic rating rankings that I have done.

I may revisit this project implementing the insights I gathered from this project and utilizing the full MovieLens dataset, with 33 Million ratings. The new iteration will likely be content based filtering with a two tower network architecture.


## Project Structure:

- **data_utils.py**: Helper functions to prepare Pandas dataframes and PyTorch dataloaders
    
- **train_utils.py**: Helper functions to help with training and evaluation
    
- **models.py**: Contains the matrix factorization model, built with PyTorch's nn.Module
    
- **hyperparameter_tuning.ipynb**: Optuna studies to select hyperparameters
    
- **config.py**: Includes all chosen hyperparameters for training loop
    
- **train.py**: Final production training loop with chosen hyperparameters from config.py
    
- **inference.py**: Functions for inference pipeline, with features of predicting an individual rating, getting top k recommendations, and getting top k recommendations for cold start users
    
- **main.py**: Inference execution and testing