import numpy as np
import tensorflow as tf
import re

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# Read lyrics data from local file
file_path = "/content/sample_data/LYRICS/song_lyrics.txt"
print(f"Reading dataset from {file_path}...")
with open(file_path, 'r', encoding='utf-8') as f:
    data = f.read()

data = data.lower()
data = re.sub(r'[^a-zA-Z\s]', '', data)

tokenizer = Tokenizer()
tokenizer.fit_on_texts([data])
total_words = len(tokenizer.word_index) + 1

input_sequences = []
words = data.split()

for i in range(1, len(words)):
    seq = tokenizer.texts_to_sequences([" ".join(words[:i+1])])[0]
    input_sequences.append(seq)

max_len = max(len(x) for x in input_sequences)
input_sequences = pad_sequences(input_sequences, maxlen=max_len)

X = input_sequences[:, :-1]
y = input_sequences[:, -1]
y = tf.keras.utils.to_categorical(y, num_classes=total_words)

model = Sequential([
    Embedding(total_words, 100, input_length=max_len-1),
    LSTM(150),
    Dense(total_words, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print("Training model...")
model.fit(X, y, epochs=200, batch_size=64)

# Generate lyrics
seed_text = "under the moonlight"
next_words = 20

for _ in range(next_words):
    seq = tokenizer.texts_to_sequences([seed_text])[0]
    seq = pad_sequences([seq], maxlen=max_len-1)
    pred = np.argmax(model.predict(seq), axis=-1)[0]
    for word, index in tokenizer.word_index.items():
        if index == pred:
            seed_text += " " + word
            break

print("Generated Lyrics:")
print(seed_text)
