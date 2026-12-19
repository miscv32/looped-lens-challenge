from experiments.benchmark.token_bias import token_bias


def test_token_bias():
    tokens = [" 42", "９", " May", "SATURDAY", " week", "Arithmetic", "cat", "1st", "-2", ""]

    class Tokenizer:
        def __len__(self):
            return len(tokens)

        def decode(self, ids):
            return tokens[ids[0]]

    bias = token_bias(Tokenizer(), len(tokens) + 1)
    assert bias.element_size() == 1
    assert bias.tolist() == [5, 5, 5, 5, -5, -5, 0, 0, 0, 0, 0]
