Classifies IMDB movie reviews as positive or negative using a 
custom Recurrent Neural Network (RNN) built in PyTorch.

Pipeline:
- Preprocessing → lowercase, remove URLs, HTML tags, 
  punctuation, stopwords, stemming (PorterStemmer)
- Vectorization → TF-IDF (5000 features)
- Label Encoding → positive/negative → 0/1
- Model → custom RNN with fully connected output layer
- Training → BCELoss + Adam optimizer, 10 epochs
- Evaluation → accuracy on test set
