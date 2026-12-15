# A reinterpretation of Andrej Karpathy's microgpt (https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)
#
# As I typed out the code, I also worked hard to learn what every line means.
# I've also renamed a number of variables in an attempt to make them more comprehensible
# to non-specialists like myself.
# 
# Leaving my explanations here for my own future reference and for anyone
# else interested in learning a bit about how language models work.
import os
import math
import random
random.seed(420)

# This file implements a tiny GPT. TODO: Add more description here.

# Load the list of first names as our core training data set
# The names look like this:
# olivia
# ava
# isabella
# sophia
# charlotte
names_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'names.txt')
docs = [line.strip() for line in open(names_path) if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# Create a little tokenizer, assigning a number to each letter in the names training set

# First, get the set of unique characters from the names data set
uchars = sorted(set(''.join(docs)))

# Next, create a special ID for the BOS (beginning of sequence) token
# This is important for training, because the model needs to be able to delimit the beginning
# and end of a sequence. So, for instance, when training, each document will be wrapped
# in a BOS. Here's what the name "olivia" will look like: [BOS, o, l, i, v, i, a, BOS]
BOS = len(uchars)

# Number of unique characters, plus one for the "beginning of sequence" token
vocab_size = len(uchars) + 1 

print(f"vocab size: {vocab_size}")

# The Value class allows us to implement backpropagation.
# Each Value stores a scalar value (here, "data") as well as the machinery
# for building a computation graph and computing derivitaves.
class Value:
    # Optimize for memory usage
    __slots__ = ('data', 'grad', '_children', '_local_grads') 

    def __init__(self, data, children=(), local_grads=()):
        self.data = data    # The scalar value of this node
        self.grad = 0       # The derivative of the loss w/r/t this node, also known as a "grad" or "gradient"
        self._children = children  # Children of this node in the computation graph
        self._local_grads = local_grads  # local derivative of this node w/r/t its children

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other):
        return Value(self.data ** other, (self,), (other * self.data ** (other-1),))

    def log(self):
        return Value(math.log(self.data), (self,), (1/self.data,))

    def exp(self):
        return Value(math.exp(self.data), (self,), (math.exp(self.data),))

    def relu(self):
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)
    
    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def backward(self):
        topology = []
        visited = set()

        def build_topology(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topology(child)
                topology.append(v)

        build_topology(self)
        self.grad = 1
        for v in reversed(topology):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# Initialize the model's hyperparameters.
# These first three hyperparameters are tunable. They effectively determine the size
# of the model.
number_of_layers = 1         # Number of transformer neural network layers
n_embd = 16                  # Width of the network
number_of_heads = 4          # Number of attention heads (must divide n_embd evenly)
head_dim = n_embd // number_of_heads     # This is the number of dimensions of each head

# Since the longest name in our training set is 15 characters, we need a context length
# that's at least as long. So, we're setting it to 16.
# 
# In Karpathy's original, this is called "block size", but as a user of language models,
# I'm more familiar with the idea of context length. So, I've renamed the variable to match my mental model.
context_length = 16     

# This function builds the various two-dimensional matrices that we'll need for our model.
# "nout" is the number of rows, which is equivalent to the number of outputs
# "nin" is the number of columns, which defines the number of inputs
# If we call matrix(64, 16), we get a matrix with 64 rows and 16 columns
#
# Each cell in the matrix contains a Value object (see above), where the individual values
# are random numbers drawn from a bell curve whose standard deviation is 0.08.
# In practice, most values will be between -0.24 and 0.24 (i.e., within three standard deviations)
matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]

# Now we're going to build all of the matrices used by the model and store them in a dictionary.
#
# 'wte': Weights for token embeddings
# 'wpe': Weights for position embeddings
# 'lm_head': Weights that turn the final vector into 27 next-character scores
state_dict = {'wte':     matrix(vocab_size, n_embd),        # 27 x 16 = 432 knobs
              'wpe':     matrix(context_length, n_embd),    # 16 x 16 = 256 knobs
              'lm_head': matrix(vocab_size, n_embd)}        # 27 x 16 = 432 knobs

# Now create the following set of matrices for each layer in the network:
# 'attn_wq': Query weight matrices
# 'attn_wk': Key weight matrices
# 'attn_wv': Value weight matrices
# 'attn_wo': The matrix that mixes the 4 heads' outputs back together
# 'mlp_fc1': Expands from 16 to 64
# 'mlp_fc2': Squeezes back from 64 to 16
for i in range(number_of_layers):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)     # 16 in, 16 out (256 knobs)
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)     # 16 in, 16 out (256 knobs)
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)     # 16 in, 16 out (256 knobs)
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)     # 16 in, 16 out (256 knobs)
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd) # 16 in, 64 out (1024 knobs)
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd) # 64 in, 16 out (1024 knobs)

# Total number of knobs (i.e., trainable Values in the model) is 4,192
# If we change the hyperparameter values above, we change the number of knobs

# Next, we're going to create a list of all of the Value objects from all of the matrices
# When we train the model, we'll transform each value here using the same rule.
# Since we're always applying the same transformation rule, it's easiest if we have a way to loop over all values.
# Note that values are references, so changing them immediately changes the contents of the
# matrices that make up the neural network.
params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"num params: {len(params)}")

# A common matrix operation, the dot product takes two vectors
# and produces a single scalar by summing the product of each pair
# of matching elements. 
#
# Example:
#   a = [1, 2, 3]
#   b = [4, 5, 6]
#   dot_product(a, b) -> (1 * 4) + (2 * 5) + (3 * 6) = 32
#
# A dot product tells you something about the degree to which two vectors point in
# the same direction:
#
# - A large and positive dot product means that the vectors point in a similar direction.
# - A dot product near zero means that the vectors are unrelated.
# - A negative dot product means that the vectors point in opposite directions.
def dot_product(a, b):
    total = 0
    for i in range(len(a)):
        total = total + a[i] * b[i]
    return total

# A function that takes an input vector and a weights matrix.
# Returns a new vector containing one dot product per row in 'weights'.
# Example:
#
#   inputs  = [1, 2, 3]
#   weights = [[1, 0, 0],     # row 0
#              [0, 1, 1]]     # row 1
#
#   linear(inputs, weights)
#     ->  [ [1, 0, 0] · [1, 2, 3],     (1 * 1) + (0 * 2) + (0 * 3) = 1
#           [0, 1, 1] · [1, 2, 3] ]    (0 * 1) + (1 * 2) + (1 * 3) = 5
#     ->  [1, 5]
def linear(inputs, weights):
    # Note: the original microgpt uses this compressed Python statement, but I find this hard to read and
    # reason about. So I'm rewriting it in a more verbose, but hopefully clearer, way below
    # return [sum(weight * value for weight, value in zip(neuron_weights, inputs)) for neuron_weights in weights]
    outputs = []
    for row in weights:
        outputs.append(dot_product(row, inputs))
    return outputs

# The softmax function is a kind of normalization that takes a vector
# and then returns a new vector of probabilities that sum to 100%.
# Example:
#
#   scores = [1, 2, 3]
#
#   max_score   = 3
#   shifted     = [1-3, 2-3, 3-3]              = [-2, -1, 0]
#   exps_vector = [exp(-2), exp(-1), exp(0)]   = [0.135, 0.368, 1.0]
#   total       = 0.135 + 0.368 + 1.0          = 1.503
#
#   softmax(scores)
#     ->  [0.135 / 1.503, 0.368 / 1.503, 1.0 / 1.503]
#     ->  [0.090, 0.245, 0.665]                  (sums to 1.0)
def softmax(score_vector):
    # Get the max score from the vector
    max_score = max(score.data for score in score_vector)

    # Ensure that all scores are positive and placed somewhere on an exponential
    # curve, from 0 to 1. Note that we take the exp of (value - max_score) for each value in the vector.
    # Thus, the largest score that we send to exp() will be 0, and all others will be
    # negative values. That's why the exps_vector contains values from 0 to 1.
    # exp(0) = 1, whereas exp(negative_numbers) = some decimal < 1.
    # (We need to subtract the max score from each value because exp() of a big number overflows. Shifting
    # every score by the same amount doesn't change the final probabilities.)
    exps_vector = [(value - max_score).exp() for value in score_vector]

    # Now generate the vector of probabilities by dividing each exp(score) by the total of all exp'd scores.
    total = sum(exps_vector)
    return [exp_score / total for exp_score in exps_vector]

# Return a rescaled vector, with the same number of dimensions.
# This function normalizes vectors to the same scale using the root mean square method.
# Example:
# 
#   x = [0.3, -0.4]  ->  scale = 2.83    (grow)        ->  [0.849, -1.131]
#   x = [3,   -4  ]  ->  scale = 0.283   (shrink)      ->  [0.849, -1.131]
#   x = [30,  -40 ]  ->  scale = 0.0283  (shrink more) ->  [0.849, -1.131]
#
# To calculate, first get the mean of the squares of the elements in the vector.
# Then compute a scale factor, 1 / sqrt(mean square + a tiny value to prevent division by zero),
# and multiply each element by that scaling factor.
def rmsnorm(vector):
    mean_square = sum(element * element for element in vector) / len(vector)

    # Note that raising the mean square + 1e-5 to the -0.5 power is the same as the following:
    #       1 / math.sqrt(mean_square + 1e-5)
    # However, we can't use math.sqrt because each element is a Value object, which
    # understands exponentiation but cannot be an input to math.sqrt()
    scale_factor = (mean_square + 1e-5) ** -0.5
    return [element * scale_factor for element in vector]

def gpt(token_id, pos_id, keys, values):
    token_embedding = state_dict['wte'][token_id]
    position_embedding = state_dict['wpe'][pos_id]

    joint_embedding = [t + p for t, p in zip(token_embedding, position_embedding)]
    embedding = rmsnorm(joint_embedding)

    for layer_index in range(number_of_layers):
        # Multi-head attention block
        residual_embedding = embedding # Keep a reference to the original embedding
        embedding = rmsnorm(embedding) # Create a new, normalized version of the embedding

        query_vector = linear(embedding, state_dict[f'layer{layer_index}.attn_wq'])
        key_vector   = linear(embedding, state_dict[f'layer{layer_index}.attn_wk'])
        value_vector = linear(embedding, state_dict[f'layer{layer_index}.attn_wv'])

        # Append the key and value vectors to their corresponding caches (i.e., the key value cache)
        keys[layer_index].append(key_vector)
        values[layer_index].append(value_vector)

        all_attn_head_output = []

        for head_index in range(number_of_heads):
            head_start = head_index * head_dim
            head_query = query_vector[head_start:head_start+head_dim]
            head_keys = [key_vec[head_start:head_start+head_dim] for key_vec in keys[layer_index]]
            head_values = [value_vec[head_start:head_start+head_dim] for value_vec in values[layer_index]]
            attn_logits = [dot_product(head_query, head_key) / head_dim ** 0.5 for head_key in head_keys]
            attn_weights = softmax(attn_logits)
            head_output = [
                sum(attn_weights[position] * head_values[position][dimension]
                    for position in range(len(head_values)))
                for dimension in range(head_dim)
            ]
            all_attn_head_output.extend(head_output)
        embedding = linear(all_attn_head_output, state_dict[f'layer{layer_index}.attn_wo'])
        embedding = [a + b for a, b in zip(embedding, residual_embedding)]

        # MLP block
        residual_embedding = embedding
        embedding = rmsnorm(embedding)

        # Expand 16 -> 64 and apply ReLU
        embedding = linear(embedding, state_dict[f'layer{layer_index}.mlp_fc1'])
        embedding = [element.relu() for element in embedding]

        # Squeeze 64 -> 16
        embedding = linear(embedding, state_dict[f'layer{layer_index}.mlp_fc2'])
        embedding = [a + b for a, b in zip(embedding, residual_embedding)]

    scores = linear(embedding, state_dict['lm_head'])
    return scores

# Generate one name, one letter at a time.
#
# Start with BOS, ask the model for the next letter, then feed that letter
# back in to get the one after it. Stop when the model picks BOS again,
# which means "end of name".
#
# Training also runs the model one token at a time, but there the next token
# always comes from a real name. Here, it's whatever the model just picked.
# There's no correct answer to compare with, so there's no loss.
def generate(temperature=0.5):
    # Initialize the key value cache
    keys, values = [[] for _ in range(number_of_layers)], [[] for _ in range(number_of_layers)]

    # Start at the "beginning of sequence" token
    token_id = BOS
    sample = []
    for pos_id in range(context_length):
        scores = gpt(token_id, pos_id, keys, values)
        probs = softmax([score / temperature for score in scores])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])
    return ''.join(sample)

# A helper function to generate a list of names.
# We'll use this to view how training is going, as well as during
# the final inference.
def generate_names(num_names, temperature=0.5):
    return [generate(temperature) for _ in range(num_names)]

# Initialize the Adam optimizer, which will be used to update
# the model's weights after the backward pass.
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params) # first moment buffer
v = [0.0] * len(params) # second moment buffer

# Next, train the model.

# The number of steps is the number of times we'll update the weights of the model.
# In this case, each weight update means calculating the average loss
# on predictions for the tokens in each name.
num_steps = 1000
for step in range(num_steps):
    # Generate and print some sample names every 100 steps, just so we can
    # get a sense of how the training is progressing.
    if step == 0 or (step + 1) % 100 == 0:
        print(f"\n  samples: {', '.join(generate_names(5))}")

    # Take single document (in this case, a name).
    doc = docs[step % len(docs)]

    # Now:
    #   1. Tokenize it
    #   2. Surround it with BOS special token on both sides
    #
    # So here, the name "emma" becomes [BOS, e, m, m, a, BOS]
    # Or, more literally: [26, 4, 12, 12, 0, 26]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]

    # Each token predicts the one that comes after it.
    # So we'll make (number_of_tokens - 1) predictions because the last token has no token after it.
    number_of_predictions = min(context_length, len(tokens) - 1)

    # The forward pass.
    #
    #  Go through the name one token at a time. For each token:
    #   1. Ask the model to score every possible next token (that's what 'scores' contains)
    #   2. Turn those scores into probabilities (by calling softmax() on them)
    #   3. Check the probability of the correct next token,
    #      and record that as this position's loss
    #
    # So for "emma": given BOS, predict e. Given e, predict m. And so on.
    # The model also sees the earlier tokens, through keys and values (i.e., the key value cache).
    #
    # Every calculation is recorded along the way (the computation graph),
    # so that loss.backward() can trace back through it afterward.
    keys, values = [[] for _ in range(number_of_layers)], [[] for _ in range(number_of_layers)]
    losses = []
    for position_id in range(number_of_predictions):
        token_id, target_id = tokens[position_id], tokens[position_id + 1]
        scores = gpt(token_id, position_id, keys, values)
        probabilities = softmax(scores)
        position_loss = -probabilities[target_id].log()
        losses.append(position_loss)

    # Finally, average loss over the predictions that were made
    # This is the end of the so-called "forward pass"
    loss = (1 / number_of_predictions) * sum(losses)

    # The backward pass (a.k.a, "backpropagation").
    #
    # Starting at the loss, walk back through every recorded calculation,
    # using the chain rule at each step. Afterward, each parameter's .grad
    # says how the loss would change if you nudged that parameter up a little:
    #   - A positive grad means that nudging it up makes the loss worse
    #   - A negative grad means that nudging it up makes the loss better
    #
    # This doesn't change any parameters yet. The optimizer will do that next.
    loss.backward()

    # The optimizer pass using the "Adam optimizer."
    # This step updates the model parameters based on the corresponding gradients.
    lr_t = learning_rate * (1 - step / num_steps) # linear learning rate decay

    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
        p.grad = 0

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}", end='\r')

# Now that we have a trained model, perform a final set of inferences
# to generate imagined names.
temperature = 0.5 # Control the "creativity" of generated text
print("\n--- inference (new, hallucinated names) ---")
for sample_idx, name in enumerate(generate_names(20, temperature)):
    print(f"sample {sample_idx+1:2d}: {name}")