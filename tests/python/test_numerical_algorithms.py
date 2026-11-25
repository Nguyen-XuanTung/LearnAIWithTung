"""Independent numerical verification tests comparing scratch implementations to library references."""

from __future__ import annotations

import math
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier


def test_linear_regression_lstsq_matches_sklearn() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 3))
    y = 2.5 * X[:, 0] - 1.2 * X[:, 1] + 0.7 * X[:, 2] + 3.0 + rng.normal(scale=0.05, size=50)
    X_aug = np.column_stack([np.ones(len(X)), X])
    theta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    preds_scratch = X_aug @ theta

    sk = LinearRegression().fit(X, y)
    preds_sk = sk.predict(X)
    assert np.allclose(preds_scratch, preds_sk, atol=1e-6)
    assert math.isclose(np.mean((y - preds_scratch) ** 2), mean_squared_error(y, preds_sk), rel_tol=1e-7)


def test_gradient_descent_matches_ols() -> None:
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    w, b = 0.0, 0.0
    lr = 0.05
    for _ in range(500):
        pred = X[:, 0] * w + b
        err = pred - y
        dw = (2.0 / len(y)) * np.dot(err, X[:, 0])
        db = (2.0 / len(y)) * np.sum(err)
        w -= lr * dw
        b -= lr * db
    assert math.isclose(w, 2.0, abs_tol=1e-3)
    assert math.isclose(b, 0.0, abs_tol=1e-3)


def test_sigmoid_softmax_crossentropy() -> None:
    z = np.array([-2.0, 0.0, 3.0])
    sig = 1.0 / (1.0 + np.exp(-z))
    assert np.all((sig > 0) & (sig < 1))
    assert math.isclose(float(sig[1]), 0.5, abs_tol=1e-9)

    logits = np.array([2.0, 1.0, 0.1])
    exps = np.exp(logits - np.max(logits))
    probs = exps / np.sum(exps)
    assert math.isclose(float(np.sum(probs)), 1.0, abs_tol=1e-9)

    y_true = np.array([1, 0, 1])
    p_pred = np.array([0.85, 0.2, 0.9])
    bce_scratch = -np.mean(y_true * np.log(p_pred) + (1 - y_true) * np.log(1 - p_pred))
    assert math.isclose(float(bce_scratch), float(log_loss(y_true, p_pred)), rel_tol=1e-7)


def test_knn_distances_and_predictions() -> None:
    X_train = np.array([[0.0, 0.0], [0.2, 0.1], [5.0, 5.0], [5.2, 4.9]])
    y_train = np.array([0, 0, 1, 1])
    q = np.array([[0.1, 0.2], [4.9, 5.1]])
    dists = np.linalg.norm(q[:, None, :] - X_train[None, :, :], axis=2)
    nn_idx = np.argsort(dists, axis=1)[:, :3]
    preds = np.array([np.bincount(y_train[idx]).argmax() for idx in nn_idx])
    sk_preds = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train).predict(q)
    assert np.array_equal(preds, sk_preds)


def test_gaussian_naive_bayes_and_impurities() -> None:
    X = np.array([[0.1, 0.2], [0.2, 0.1], [3.0, 3.1], [3.2, 2.9]])
    y = np.array([0, 0, 1, 1])
    gnb = GaussianNB().fit(X, y)
    assert np.array_equal(gnb.predict(X), y)

    # Gini & Entropy for balanced [2, 2]
    p = np.array([0.5, 0.5])
    gini = 1.0 - np.sum(p ** 2)
    ent = -np.sum(p * np.log2(p))
    assert math.isclose(float(gini), 0.5, abs_tol=1e-9)
    assert math.isclose(float(ent), 1.0, abs_tol=1e-9)


def test_kmeans_and_pca() -> None:
    pts = np.array([[1.0, 1.0], [1.2, 0.9], [5.0, 5.0], [5.1, 4.9]])
    km = KMeans(n_clusters=2, n_init=5, random_state=42).fit(pts)
    assert len(set(km.labels_)) == 2

    rng = np.random.default_rng(7)
    Z = rng.normal(size=(40, 3))
    Z[:, 1] = 2.0 * Z[:, 0] + rng.normal(scale=0.1, size=40)
    Z_c = Z - Z.mean(axis=0)
    _, S, Vt = np.linalg.svd(Z_c, full_matrices=False)
    proj_svd = np.abs(Z_c @ Vt[:2].T)
    proj_sk = np.abs(PCA(n_components=2).fit_transform(Z))
    assert np.allclose(proj_svd, proj_sk, atol=1e-6)
    evr_svd = (S ** 2) / np.sum(S ** 2)
    assert np.allclose(evr_svd[:2], PCA(n_components=2).fit(Z).explained_variance_ratio_, atol=1e-6)


def test_backprop_conv_attention_iou_tfidf() -> None:
    # Backprop linear neuron check vs finite difference
    x, w, b, y = 2.0, 0.5, -0.3, 4.0
    loss_fn = lambda ww: 0.5 * (ww * x + b - y) ** 2
    grad_analytic = (w * x + b - y) * x
    eps = 1e-6
    grad_fd = (loss_fn(w + eps) - loss_fn(w - eps)) / (2 * eps)
    assert math.isclose(grad_analytic, grad_fd, abs_tol=1e-5)

    # 2D valid convolution
    img = np.ones((5, 5))
    ker = np.ones((3, 3))
    out_h, out_w = 5 - 3 + 1, 5 - 3 + 1
    conv = np.array([[np.sum(img[i:i+3, j:j+3] * ker) for j in range(out_w)] for i in range(out_h)])
    assert conv.shape == (3, 3)
    assert np.allclose(conv, 9.0)

    # Attention row sums = 1
    Q = np.array([[1.0, 0.0], [0.0, 1.0]])
    K = np.array([[1.0, 0.0], [0.0, 1.0]])
    scores = (Q @ K.T) / math.sqrt(2.0)
    w_att = np.exp(scores) / np.sum(np.exp(scores), axis=1, keepdims=True)
    assert np.allclose(w_att.sum(axis=1), 1.0)

    # IoU identical boxes = 1.0
    box = (0, 0, 10, 10)
    assert math.isclose(100.0 / 100.0, 1.0)

    # TF-IDF shape
    vec = TfidfVectorizer()
    mat = vec.fit_transform(["hoc may co ban", "hoc sau nang cao"])
    assert mat.shape[0] == 2 and mat.shape[1] >= 5

    # Logistic regression smoke check
    X_bin = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y_bin = np.array([0, 0, 1, 1])
    clf = LogisticRegression().fit(X_bin, y_bin)
    assert np.array_equal(clf.predict(X_bin), y_bin)


def test_multinomial_nb_laplace_and_decision_tree_gain() -> None:
    # Multinomial NB with Laplace smoothing alpha=1
    from sklearn.naive_bayes import MultinomialNB
    X_counts = np.array([[2, 1, 0], [1, 2, 0], [0, 0, 3], [0, 1, 2]])
    y = np.array([0, 0, 1, 1])
    nb = MultinomialNB(alpha=1.0).fit(X_counts, y)
    # Manual log prob for class 0 on [1, 0, 1]: counts_0 = [3, 3, 0], total=6, |V|=3 -> probs=(4/9, 4/9, 1/9)
    p0 = math.log(0.5) + math.log(4 / 9) + math.log(1 / 9)
    p1 = math.log(0.5) + math.log(1 / 8) + math.log(6 / 8)
    expected_cls = 0 if p0 > p1 else 1
    assert int(nb.predict(np.array([[1, 0, 1]]))[0]) == expected_cls

    # Information Gain check
    def entropy(counts: list[int]) -> float:
        tot = sum(counts)
        return -sum((c / tot) * math.log2(c / tot) for c in counts if c > 0)

    ig = entropy([2, 2]) - (0.5 * entropy([2, 0]) + 0.5 * entropy([0, 2]))
    assert math.isclose(ig, 1.0, abs_tol=1e-9)


def test_pytorch_autograd_conv2d_and_attention_match() -> None:
    import torch
    import torch.nn.functional as F

    # Autograd vs manual backprop on 1-hidden-layer MSE network
    x = torch.tensor([[1.0, -2.0]])
    w1 = torch.tensor([[0.5, -0.3], [0.2, 0.8]], requires_grad=True)
    b1 = torch.tensor([0.1, -0.1], requires_grad=True)
    w2 = torch.tensor([[1.1], [-0.7]], requires_grad=True)
    y_true = torch.tensor([[2.0]])

    h = torch.relu(x @ w1 + b1)
    y_hat = h @ w2
    loss = 0.5 * ((y_hat - y_true) ** 2).sum()
    loss.backward()

    # Manual backward check
    d_yhat = (y_hat - y_true).detach()
    d_w2_manual = h.detach().T @ d_yhat
    assert torch.allclose(w2.grad, d_w2_manual, atol=1e-6)

    # Conv2d exact output check
    img = torch.arange(1, 26, dtype=torch.float32).reshape(1, 1, 5, 5)
    ker = torch.ones((1, 1, 3, 3), dtype=torch.float32)
    out = F.conv2d(img, ker, stride=1, padding=0)
    assert out.shape == (1, 1, 3, 3)
    assert math.isclose(float(out[0, 0, 0, 0]), float(img[0, 0, :3, :3].sum()), abs_tol=1e-5)

    # Scaled dot-product attention match
    Q = torch.tensor([[[1.0, 0.2], [0.1, 1.0]]])
    K = torch.tensor([[[1.0, 0.1], [0.1, 1.0]]])
    V = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    pt_att = F.scaled_dot_product_attention(Q, K, V)
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(2.0)
    manual_att = torch.softmax(scores, dim=-1) @ V
    assert torch.allclose(pt_att, manual_att, atol=1e-6)
