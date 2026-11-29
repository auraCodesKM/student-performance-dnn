# Model architecture and the full pipeline

## 1. The pipeline: what happens to the data

```
data/student-por.csv  (649 students × 33 columns)
   │  load_data()          src/data.py   read CSV; add at_risk = 1 if G3 < 10 else 0; no cleaning needed (0 missing, 0 duplicates)
   ▼
split()                    src/data.py   stratified 80/20, seed 42
   ├── 519 training students (80 at risk)
   └── 130 test students (20 at risk)  ── kept aside, used once at the very end
   │
   ▼  everything below is learned from TRAINING students only
make_preprocessor(5)       src/data.py
   1. OneHotEncoder on 17 text columns + StandardScaler on 15 number columns  → 45 columns
   2. SelectKBest(information score = mutual information, k = 5)            → school_MS, higher_yes, failures, G1, G2
   │
   ▼
build_model()              src/model.py  Keras Sequential: 5 → Dense 16 ReLU → Dropout 0.4 → Dense 8 ReLU → Dropout 0.4 → Dense 1 sigmoid
train_model()              src/model.py  Adam (lr 0.01), binary cross-entropy, batch 32, 15% of training rows for validation,
                                         early stopping (patience 20, best weights restored)
   │
   ▼
evaluate once on the 130 test students   src/train.py   accuracy, precision, recall, F1, confusion matrix
save: models/preprocessor.joblib + models/dnn.keras + results/results.json + results/figures/
   │
   ▼
app.py (Streamlit)         load the two saved files once → for each entered student:
                           32 answers → same preprocessing (transform only, never refit) → network → P(at risk)
                           → AT RISK if P ≥ 0.5, else PASS
```

**How the choices were made** (`src/train.py`): every option was compared with 5-fold stratified cross-validation on the 519 training students, refitting the preprocessing inside every fold.

## 2. The network

```
            x (5)                 a¹ (16)                    a² (8)               p (1)
 school_MS ──┐
 higher_yes ─┤   W¹ (16×5), b¹     ReLU      W² (8×16), b²     ReLU     W³ (1×8), b³    sigmoid
 failures ───┼──────────────────► ○○○…○ ─────────────────────► ○○…○ ─────────────────► ○ ──► P(at risk)
 G1 ─────────┤                   (dropout 40%                  (dropout 40%
 G2 ─────────┘                    in training)                  in training)
 parameters:           96                        136                       9            = 241
```

## 3. Every component: what, why, alternatives, evidence

| Component | Choice | Why | Alternatives | Evidence (CV F1, training students) | Limitation |
|---|---|---|---|---|---|
| Model family | Feedforward neural network (multilayer perceptron, MLP) | Required by the brief; handles a table of numbers | CNN (needs images or grids), RNN/LSTM (needs sequences), Transformer (needs sequences or tokens and much more data) | – (not applicable to tabular rows) | A small table of data does not need deep learning; simple models do as well (section 6 of `EXPERIMENTS_AND_RESULTS.md`) |
| Inputs | Top 5 by mutual information | Fewer, stronger inputs; less noise | 10, 20, all 45 | 5: 0.767 · 10: 0.753 · 20: 0.654 · all: 0.667 | The model relies mostly on G1 and G2 |
| Hidden layers | 2 (16, 8) | Best in the grid search; "deep" as the brief requires | 1 layer (8 or 16), 3 layers, bigger | 16-8: 0.767 · 8: 0.761 · 16: 0.750 · 32-16: 0.738 · 64-32: 0.730 · 16-8-4: 0.723 | 1 layer is about as good (within noise) |
| Hidden activation | ReLU | Simple, no shrinking gradient for positive values | sigmoid, tanh | ReLU 0.767 · sigmoid 0.762 · tanh 0.684 | ReLU vs sigmoid is within noise; 1 of 8 layer-2 neurons is "dead" |
| Output | 1 neuron, sigmoid | Gives P(at risk) between 0 and 1 | 2 neurons + softmax (equivalent) | – | Probability not calibrated; threshold 0.5 not tuned |
| Loss | Binary cross-entropy | Standard for yes/no; gradient p − y | Mean squared error | – (theory: see `MATHEMATICAL_EXPLANATION.md`) | – |
| Optimizer | Adam, learning rate 0.01 | Adapts each weight's step size; works without much tuning | SGD, SGD + momentum, RMSprop | Adam 0.767 · RMSprop 0.719 · momentum 0.718 · SGD 0.679 | Only Adam vs plain SGD is clearly beyond noise |
| Learning rate | 0.01 | Better than 0.001 in the grid search | 0.001 | 0.767 vs 0.696 (16-8, dropout 0.4) | Only two values tried |
| Dropout | 0.4 after each hidden layer | Prevents memorising 519 students | 0, 0.2, 0.6 | 0: 0.685 · 0.2: 0.715 · 0.4: 0.767 · 0.6: 0.741 | 0.4 vs 0.6 within noise |
| Batch normalisation | **Not used** in this version | Network is shallow and inputs are already standardised | BatchNorm (used in the old `v2-advanced` PyTorch version) | – | – |
| L1/L2 weight penalty | Not used | Dropout and early stopping already regularise | L2 weight decay (used in `v2-advanced`) | – | Not tested here |
| Weight initialisation | He normal, seed 42 | Suits ReLU | Glorot/Xavier, zeros (fails: symmetry) | – | Results depend on the seed (±0.02 CV F1) |
| Batch size | 32 | Common middle ground | 1 (noisy, slow), all rows (slow progress) | – | Not tested here |
| Early stopping | patience 20 on validation loss, best weights restored | Stops at the right time without guessing epochs | Fixed number of epochs | App model: 56 epochs, best 36 | The validation set is the **last** 15% of training rows (Keras `validation_split`), not stratified |
| Threshold | 0.5 | Natural reading of a probability | Lower threshold to catch more at-risk students | – | Not tuned; recall 0.75 on test |

## 4. What is NOT in this version (but was in `v2-advanced`)

The tag `v2-advanced` holds an earlier, more complex version:
- a PyTorch training loop;
- an average of 5 networks;
- BatchNorm;
- Optuna tuning;
- XGBoost;
- many statistical tests.

It was replaced by this simpler version so every part can be explained and defended. Its results were similar: test accuracy 0.915, cross-validation accuracy 0.925.
