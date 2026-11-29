# The mathematics of the network, step by step

This explains the exact network in `src/model.py`, from a single neuron up to training. Every number in the worked example was calculated from the **saved app model** (`models/dnn.keras`), and a hand calculation reproduces Keras's output exactly.

## 1. One artificial neuron

A neuron receives numbers x₁ … xₙ. It multiplies each by a **weight**, adds a **bias**, and passes the result through an **activation function** f:

```
z = w₁x₁ + w₂x₂ + … + wₙxₙ + b        (weighted sum)
a = f(z)                               (activation / output)
```

- **Weights** say how much each input matters, and in which direction (positive weights push z up, negative weights push it down).
- **The bias** shifts the result, so the neuron can produce a non-zero output even when every input is 0.
- **Learning** means adjusting the weights and biases.

## 2. A layer is many neurons at once: matrix form

A Dense (fully connected) layer with m neurons and n inputs computes all neurons together:

```
z = W x + b        W is m × n, x is n × 1, b is m × 1, z is m × 1
a = f(z)           f is applied to each number separately
```

Note: Keras stores the weights transposed. Its kernel has shape n × m and it computes `x · kernel + bias`, which is the same calculation.

## 3. Our network: 5 → 16 → 8 → 1

**Input vector x (5 numbers, after preprocessing):**

| Position | Column | Meaning |
|---|---|---|
| 1 | school_MS | 1 if Mousinho da Silveira, 0 if Gabriel Pereira |
| 2 | higher_yes | 1 if the student wants higher education |
| 3 | failures | standardised: (failures − 0.243) / 0.632 |
| 4 | G1 | standardised: (G1 − 11.451) / 2.720 |
| 5 | G2 | standardised: (G2 − 11.557) / 2.849 |

The averages and spreads come from the 519 training students only.

**The layers:**

| Layer | Operation | W shape | b shape | Output shape | Parameters |
|---|---|---|---|---|---|
| Hidden 1 | a¹ = ReLU(W¹x + b¹) | 16 × 5 | 16 | 16 | 5·16 + 16 = **96** |
| Dropout 0.4 | (training only) | – | – | 16 | 0 |
| Hidden 2 | a² = ReLU(W²a¹ + b²) | 8 × 16 | 8 | 8 | 16·8 + 8 = **136** |
| Dropout 0.4 | (training only) | – | – | 8 | 0 |
| Output | p = σ(W³a² + b³) | 1 × 8 | 1 | 1 | 8·1 + 1 = **9** |
| **Total** | | | | | **241** |

`model.summary()` in Keras reports 241 trainable parameters, matching this calculation (checked in `tests/test_project.py`).

**Activations:**
- ReLU(z) = max(0, z)
- σ(z) = 1 / (1 + e^(−z))

## 4. A worked forward pass (real weights, hypothetical student)

**Student:** G1 = 9, G2 = 9, one past failure, school MS, doesn't want higher education. All other inputs are typical, but the model doesn't use them.

**Step 1: preprocessing.**

| Column | Raw | Calculation | x |
|---|---|---|---|
| school_MS | MS | one-hot | 1 |
| higher_yes | no | one-hot | 0 |
| failures | 1 | (1 − 0.243) / 0.632 | 1.198 |
| G1 | 9 | (9 − 11.451) / 2.720 | −0.901 |
| G2 | 9 | (9 − 11.557) / 2.849 | −0.897 |

So **x = [1, 0, 1.198, −0.901, −0.897]**.

**Step 2: hidden layer 1.** z¹ = W¹x + b¹ gives 16 numbers:

```
z¹ = [ 0.601 −0.588 −0.075 −1.673  1.444 −1.232  0.715 −0.299  0.023  0.829 −1.521 −1.310  0.749 −0.747 −0.931 −0.812 ]
```

ReLU keeps the positive values and turns the negative ones into 0, so a¹ has **6 active neurons out of 16**.

**Step 3: hidden layer 2.** z² = W²a¹ + b² gives 8 numbers:

```
z² = [ −0.027 −1.733  0.641 −1.812  1.713  1.150 −1.039 −0.609 ]
a² = [ 0      0       0.641  0      1.713  1.150  0       0     ]     (3 active)
```

**Step 4: output.** The output weights are W³ = [−0.683, −1.027, 0.389, 0.346, 0.221, 0.390, −0.525, −1.068] and b³ = −0.721:

```
z³ = 0.389·0.641 + 0.221·1.713 + 0.390·1.150 − 0.721 = 0.355
p  = σ(0.355) = 1 / (1 + e^(−0.355)) = 0.588
```

Keras gives 0.58794, the same.

**Step 5: decision.** p = 0.588 ≥ 0.5, so the prediction is **AT RISK**, with a 59% chance of failing.
- **Encoding:** 1 = at risk (G3 < 10) and 0 = pass. The output neuron estimates P(at risk).
- **Uncertainty:** a probability of 59% is not a certainty. Among students the model gives about 60% to, roughly 4 in 10 would still pass. The app marks results within 15 points of 50% as uncertain.

**Dropout at prediction time.** Dropout only acts during training. When predicting, all neurons are used. Keras scales the activations during training ("inverted dropout"), so nothing needs changing at prediction time.

## 5. The loss: binary cross-entropy

For one student with true label y (1 = at risk) and predicted probability p:

```
L = −[ y·log(p) + (1 − y)·log(1 − p) ]
```

- For the example student: if they really fail (y = 1), L = −log(0.588) = **0.531**. If they pass (y = 0), L = −log(0.412) = **0.887**.
- A confident wrong answer is punished heavily: p = 0.01 with y = 1 gives L = 4.6.
- Training minimises the **average** L over the students.
- **Why not mean squared error?** Cross-entropy is the negative log-likelihood of a yes/no outcome. Combined with sigmoid, its gradient with respect to z³ is simply **p − y**. With mean squared error the gradient has an extra factor p(1 − p), which is almost 0 when the network is confidently wrong, so learning stalls.

## 6. Backpropagation and gradient descent

Training changes every weight w to reduce the loss:

```
w ← w − η · ∂L/∂w        (η = learning rate = 0.01 for Adam here)
```

**Backpropagation** computes ∂L/∂w for every weight with the chain rule, working backwards from the output:

1. **Output:** δ³ = ∂L/∂z³ = p − y.
2. **Output weights:** ∂L/∂W³ = δ³ · a²ᵀ and ∂L/∂b³ = δ³.
3. **Hidden layer 2:** δ² = (W³ᵀ δ³) ⊙ ReLU′(z²). ReLU′ is 1 where z > 0 and 0 otherwise.
4. **Hidden-2 weights:** ∂L/∂W² = δ² · a¹ᵀ.
5. **Hidden layer 1:** δ¹ = (W²ᵀ δ²) ⊙ ReLU′(z¹), and ∂L/∂W¹ = δ¹ · xᵀ.

(⊙ means multiply element by element.) A neuron that was inactive (z ≤ 0) passes no gradient back, so its incoming weights don't change for that student.

**Mini-batches:** gradients are averaged over a **batch** of 32 students and then one update is made. One pass over all training students is an **epoch**: 441 students per epoch after the 15% validation hold-out, so 14 updates.

**Adam** (Adaptive Moment Estimation) improves on plain gradient descent:

```
m ← β₁m + (1 − β₁)g          running average of the gradient (momentum), β₁ = 0.9
v ← β₂v + (1 − β₂)g²         running average of the squared gradient, β₂ = 0.999
w ← w − η · m̂ / (√v̂ + ε)     m̂, v̂ = bias-corrected m and v
```

Each weight gets its own effective step size. Weights whose gradients are large or noisy take smaller steps; weights with small, steady gradients take larger ones. **SGD** uses the same step η·g for every weight. **SGD with momentum** adds the running average m. **RMSprop** uses only v. Our experiments compare all four (`EXPERIMENTS_AND_RESULTS.md`).

## 7. Overfitting, dropout and early stopping

- **Overfitting:** the network memorises the training students (training loss keeps falling) but does worse on new students (validation loss rises).
- **Underfitting:** the network is too simple or trained too little, so both losses stay high.
- **Generalisation:** doing well on students the network has never seen. This is what the test set measures.
- **Dropout (rate 0.4):** in every training step each hidden neuron is switched off with probability 0.4, and the survivors are scaled by 1/(1 − 0.4). The network cannot depend on any single neuron; the effect is like averaging many smaller networks.
- **Early stopping:**
  1. 15% of the training students (78) are held back as a validation set.
  2. After every epoch the validation loss is measured.
  3. If it hasn't improved for 20 epochs, training stops and the weights from the best epoch are restored.
  4. For the app model: 56 epochs trained, best epoch **36**.

## 8. Weight initialisation

The first weights are random. **He initialisation** draws each weight from a normal distribution with variance 2 / (number of inputs to the layer), truncated at 2 standard deviations in Keras.
- ReLU sets about half of its inputs to 0, so the factor 2 keeps the size of the signal roughly constant from layer to layer.
- **All-zero weights would fail:** every neuron in a layer would compute the same thing and receive the same update, so they would never become different (the symmetry problem).
- **The seed (42)** fixes these random numbers, so the same code on the same library versions gives the same network.

## 9. Activation functions and their gradients

| Function | Formula | Derivative | Range | Notes |
|---|---|---|---|---|
| ReLU | max(0, z) | 1 if z > 0, else 0 | [0, ∞) | No shrinking gradient for z > 0; cheap. A neuron can "die" if z ≤ 0 for every input |
| Sigmoid | 1 / (1 + e^−z) | σ(z)(1 − σ(z)), at most 0.25 | (0, 1) | Ideal for the output probability; in hidden layers gradients shrink (vanishing gradient) |
| Tanh | (e^z − e^−z) / (e^z + e^−z) | 1 − tanh²(z), at most 1 | (−1, 1) | Centred on 0, but also saturates for large \|z\| |

**Vanishing gradient:** backpropagation multiplies derivatives layer by layer. With sigmoid each factor is at most 0.25, so in deep networks the gradient reaching early layers becomes tiny. Our network has only 2 hidden layers, which is why sigmoid hidden layers still worked almost as well in our experiments.

**Dead ReLU:** a ReLU neuron whose z is negative for every input outputs 0 and gets no gradient, so it stops learning. In the saved app model, **1 of the 8 neurons in hidden layer 2 is never active for any training student**. The other 7 are active, and all 16 in layer 1 are active for at least some students.

**Why non-linearity matters:** without activation functions, stacked layers collapse into one linear function (W³W²W¹x is just one matrix times x), so the network could only draw straight boundaries.

## 10. Evaluation formulas

TP, TN, FP and FN are the counts of true positives, true negatives, false positives and false negatives. "Positive" means at risk.

| Metric | Formula | Saved app model on the 130 test students |
|---|---|---|
| Accuracy | (TP + TN) / all | (15 + 106) / 130 = 0.931 |
| Precision | TP / (TP + FP) | 15 / 19 = 0.789 |
| Recall | TP / (TP + FN) | 15 / 20 = 0.750 |
| F1 | 2·P·R / (P + R) | 0.769 |
| Macro-F1 | (F1 for pass + F1 for at risk) / 2 | 0.864 |
| ROC-AUC | Probability that a random at-risk student gets a higher p than a random passing student | 0.952 |
