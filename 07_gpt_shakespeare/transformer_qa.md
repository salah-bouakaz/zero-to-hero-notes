# Transformer Q&A

Answers in my own words, written after building the GPT in `07_gpt_shakespeare.ipynb`.

## 1. What are a Query, a Key and a Value?

The query is a token asking "who has what I need?", so it describes what that token is looking for. Each key is a token saying "here is what I am". The query is compared with every key, and that comparison is the score of how related the two tokens are. The value is "here is what I will give you": after the scores become percentages, the token takes a mix of the values, weighted by those percentages, and that changes the token.

## 2. Why do we divide the scores by √d_k?

To keep the scores balanced, so that the differences between them are not too big and softmax does not become too peaked. A score is a sum of d_k products, and variances add up, so the variance of the scores grows to about d_k. Dividing by a constant c divides the variance by c², so dividing by √d_k gives d_k / (√d_k)² = 1. The probabilities stay more balanced, and small scores still get a chance to influence the output of the attention.

## 3. How does the mask work, and why do we need it?

The mask hides the future tokens, so each token only uses itself and the past to predict the next token. Without it, the model could just look at the next token, which is the answer, and be 100% right without learning anything. Before softmax, the future scores are set to −∞. Softmax of −∞ is 0, and the remaining (past) tokens still add up to 100%. This is what makes GPT a decoder.

## 4. Why many heads?

Many heads let us look at the relations between the tokens from many points of view. One big head has only one point of view, so it might not cover all the types of relations our tokens have.

## 5. Why do residual connections help deep networks train?

The output of a layer is added to its input, so x keeps its identity and each layer only adds to it. LayerNorm is applied to the input of the layer, not to x itself, so the values going into the layer stay normalized while the x road stays clean. On the way back, the addition passes the gradient straight through to the earlier layers, so it does not shrink through many layers. If a layer has not learned anything, it just adds about zero and x passes through unchanged.

## 6. LayerNorm vs BatchNorm

BatchNorm normalizes one feature at a time (a column) across all the tokens in the batch, to mean 0 and spread 1. It depends on the other examples in the batch, so in generation, where there is one example, it needs the running mean and variance saved during training. LayerNorm normalizes the features of each token (a row) on its own, independent of the batch, so it works the same in training and in generation.
