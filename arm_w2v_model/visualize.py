import sys
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from gensim.models import KeyedVectors


def extract_words(text, model_vocab):
    """
    Cleans text and extracts only words that exist in the Word2Vec vocabulary.
    """
    # Remove punctuation, keep Armenian/English letters
    cleaned = re.sub(r"[^A-Za-zԱ-Ֆա-ֆԱ-Ֆա-ֆՙ՚՟՘՚՜՚՚և՚\s]", " ", text)

    # Split into tokens
    tokens = cleaned.split()

    # Remove duplicates while keeping order
    seen = set()
    result = []
    for t in tokens:
        if t not in seen and t in model_vocab:
            seen.add(t)
            result.append(t)

    return result


def plot(mpath='vectors.bin', wpath='words.txt', savefile='plot.png'):
    # Load Word2Vec
    model = KeyedVectors.load_word2vec_format(mpath, binary=True)

    # Read entire text file
    with open(wpath, 'r', encoding='utf-8') as f:
        raw_text = f.read()

    # Extract words from messy format
    words = extract_words(raw_text, model.key_to_index)

    if not words:
        print("No valid words found in the text file.")
        return

    print(f"Extracted {len(words)} words.")

    # Collect vectors
    vectors = np.vstack([model[word] for word in words])

    # PCA
    pca = PCA(n_components=2)
    result = pca.fit_transform(vectors)

    print("Explained variance ratio:", pca.explained_variance_ratio_)

    x = result[:, 0]
    y = result[:, 1]

    # Plot
    plt.figure(figsize=(12, 10))
    plt.scatter(x, y, s=20)

    for i, word in enumerate(words):
        plt.annotate(word, (x[i], y[i]), xytext=(3, 3),
                     textcoords='offset points', ha='left', va='top')

    plt.tight_layout()
    plt.savefig(savefile, dpi=300)
    print(f"Saved plot to: {savefile}")

    try:
        plt.show()
    except:
        print("Display not available (Agg backend).")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python plot_word2vec.py vectors.bin words.txt plot.png")
    else:
        plot(sys.argv[1], sys.argv[2], sys.argv[3])

