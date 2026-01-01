"""
---------------------------------------------------------------------
Objectif pédagogique :
1) Apprendre des embeddings de mots avec Word2Vec en mode CBOW (gensim).
2) Transformer chaque document (review) en un unique vecteur (moyenne des
   embeddings des mots qui le composent).
3) Entraîner un classifieur binaire (régression logistique) pour prédire
   le sentiment (negative / positive).

Pourquoi cette architecture ?
- CBOW apprend vite un espace sémantique (non supervisé) : des mots
  contextuellement similaires sont proches dans ℝ^d.
- La moyenne des embeddings donne un "centre de gravité" sémantique du doc.
- La régression logistique sépare ensuite linéairement les docs positifs
  et négatifs dans cet espace (supervisé).

Avantages clés :
- Très rapide (gensim en C + multithread ; sklearn optimisé).
- Peu de code à maintenir, facile à expliquer en TP.
---------------------------------------------------------------------
"""

from __future__ import annotations
import re, os
from typing import List, Dict, Tuple, Iterable, Optional

import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression


# ---------- utils ----------
def simple_tokenize(text: str) -> List[str]:
    """
    Tokenisation minimaliste (basse casse + lettres/chiffres/apostrophe).

    Rôle dans le pipeline :
    - Prépare les textes pour Word2Vec et pour le calcul des vecteurs de doc.
    - Une tokenisation régulière et reproductible est cruciale : des tokens
      propres => un vocabulaire plus pertinent => embeddings de meilleure qualité.

    Paramètres
    ----------
    text : str
        La chaîne d'entrée (review brute).

    Retour
    ------
    List[str]
        La liste de tokens : ['i','loved','this','movie',...]
    """
    text = text.lower()
    return re.findall(r"[a-z0-9']+", text)


def _avg_vec(tokens: List[str], w2v: Word2Vec, dim: int) -> np.ndarray:
    """
    Moyenne des vecteurs de mots connus (doc vector = "centre de gravité").

    Importance (Phase 2) :
    - Transforme un document (liste de mots) en un vecteur fixe de dimension `dim`.
    - La moyenne est une agrégation simple, robuste et très rapide.
    - Elle capture la "tendance sémantique globale" du document.
      (On pourrait pondérer par IDF pour raffiner, mais la moyenne simple
       est un excellent compromis pour un TP rapide.)

    Paramètres
    ----------
    tokens : List[str]
        Tokens du document (après simple_tokenize).
    w2v : gensim.models.Word2Vec
        Modèle CBOW déjà entraîné (Phase 1).
    dim : int
        Dimension d'embedding (vector_size).

    Retour
    ------
    np.ndarray
        Vecteur doc de taille (dim,), zéro si aucun token connu.
    """
    vecs = []
    wv = w2v.wv
    for w in tokens:
        if w in wv:           # n'agrège que les mots présents dans le vocab
            vecs.append(wv[w])
    if not vecs:              # document vide / OOV complet => vecteur nul
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vecs, axis=0)


class CbowClassifier:
    """
    Pipeline complet : CBOW (gensim) -> doc vectors (moyenne) -> Logistic Regression.

    Étapes et rôles pédagogiques :
    1) (fit) Entraîner Word2Vec en mode CBOW (sg=0) :
       - Non supervisé : pas de label "positive/negative" utilisé ici.
       - Negative sampling : compare le contexte h au vrai mot cible + K faux
         pour accélérer (O(K) << O(|V|) du softmax complet).
    2) (fit) Construire X (matrice des doc vectors) :
       - Chaque review -> moyenne des embeddings de ses mots (centre de gravité).
    3) (fit) Entraîner LogisticRegression :
       - Supervision sentiment : sépare X en 0/1 via une frontière linéaire.
    4) (predict/proba) Inférence :
       - Même recette d'agrégation -> proba / label.

    Paramètres clés
    ---------------
    emb_dim : int
        Dimension des embeddings (vector_size dans gensim).
    window : int
        Fenêtre de contexte +/- autour du mot cible (CBOW).
    min_count : int
        Filtre les mots rares (réduit vocabulaire => +rapide, +robuste).
    max_final_vocab : Optional[int]
        Coupe dure du vocab (contrôle mémoire/temps).
    epochs : int
        Nombre de passages sur les données pour Word2Vec.
    negative : int
        Nombre d'échantillons négatifs (negative sampling).
    sample : float
        Subsampling des mots très fréquents (accélère + améliore qualité).
    workers : Optional[int]
        Threads de training (par défaut CPU-1).
    seed : int
        Reproductibilité.

    Attributs exposés (utiles en TP)
    ---------------------------------
    w2v_ : Word2Vec
        Modèle appris (accès aux embeddings via w2v_.wv).
    clf_ : LogisticRegression
        Classifieur binaire entraîné (0=negative, 1=positive).
    word_to_idx / idx_to_word / V
        Vocabulaire appris par Word2Vec (pratique pour inspection).
    train_losses / train_accs
        Logs "compatibles" avec l'ancienne version (indicatifs).
    """
    def __init__(
        self,
        emb_dim: int = 100,
        window: int = 5,
        min_count: int = 3,
        max_final_vocab: Optional[int] = 40000,
        epochs: int = 5,
        negative: int = 10,
        sample: float = 1e-3,
        workers: Optional[int] = None,
        seed: int = 0,
    ):
        self.emb_dim = emb_dim
        self.window = window
        self.min_count = min_count
        self.max_final_vocab = max_final_vocab
        self.epochs = epochs
        self.negative = negative
        self.sample = sample
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.seed = seed

        # mapping de labels (binaire)
        self.label_to_idx = {"negative": 0, "positive": 1}
        self.idx_to_label = {i: l for l, i in self.label_to_idx.items()}

        # objets entraînés
        self.w2v_: Optional[Word2Vec] = None
        self.clf_: Optional[LogisticRegression] = None

        # infos vocab
        self.word_to_idx: Dict[str, int] = {}
        self.idx_to_word: Dict[int, str] = {}
        self.V: int = 0

        # journaux (compat)
        self.train_losses: List[float] = []
        self.train_accs:   List[float] = []

    # ---------- helpers ----------
    def _build_vocab_maps(self):
        """
        Construit des structures d'index pour inspecter le vocabulaire.

        Importance :
        - Utile pour l'analyse pédagogique (afficher top-k mots, explorer
          les voisins, etc.).
        - Aligne word->idx et idx->word avec l'ordre interne de gensim.
        """
        wv = self.w2v_.wv
        self.word_to_idx = dict(wv.key_to_index)              # word -> idx
        self.idx_to_word = {i: w for i, w in enumerate(wv.index_to_key)}  # idx -> word
        self.V = len(self.word_to_idx)

    def _texts_to_doc_matrix(self, texts: Iterable[str]) -> np.ndarray:
        """
        Transforme une liste de textes en matrice X (n_docs x emb_dim),
        en moyennant les embeddings des tokens de chaque texte.

        Importance (pont Phase 1 -> Phase 3) :
        - C'est l'étape qui "aplatit" un texte de longueur variable en
          un vecteur fixe pour la classification.
        - Plus X est de qualité (embeddings pertinents + tokens propres),
          plus la séparation linéaire sera facile pour la logistic regression.

        Paramètres
        ----------
        texts : Iterable[str]
            Liste de documents bruts (reviews).

        Retour
        ------
        np.ndarray
            Matrice X : une ligne par document, emb_dim colonnes.
        """
        dim = self.emb_dim
        D = []
        for t in texts:
            toks = simple_tokenize(t)
            # Astuce optionnelle (si souhaité) :
            # if len(toks) > 400: toks = toks[:400]  # tronquer les très longs
            D.append(_avg_vec(toks, self.w2v_, dim))
        return np.vstack(D)

    # ---------- API ----------
    def fit(self, train_texts: Iterable[str], train_labels: Iterable[str]) -> "CbowClassifier":
        """
        Entraîne le pipeline complet :
        1) Word2Vec CBOW (non supervisé) pour apprendre les embeddings.
        2) Construction des vecteurs de documents (moyenne des embeddings).
        3) Entraînement d'une régression logistique (supervisé) sur les doc vectors.

        Importance :
        - C'est le cœur du TP : montrer la séparation claire entre
          apprentissage non supervisé (CBOW) et supervision (LR).
        - Démontre un design "embedding + classifieur" très utilisé en NLP.

        Paramètres
        ----------
        train_texts : Iterable[str]
            Reviews d'entraînement (brutes).
        train_labels : Iterable[str]
            Labels "negative"/"positive" alignés avec train_texts.

        Retour
        ------
        self : CbowClassifier
            L'instance entraînée (fluent API).
        """
        # 1) Tokeniser pour Word2Vec
        sentences = [simple_tokenize(t) for t in train_texts]

        # 2) Word2Vec (CBOW = sg=0). Negative sampling pour accélérer.
        #    compute_loss=False => entraînement plus rapide (pas de tracking de loss interne).
        self.w2v_ = Word2Vec(
            sentences=sentences,
            vector_size=self.emb_dim,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            sg=0,                 # CBOW
            negative=self.negative,
            sample=self.sample,
            hs=0,
            epochs=self.epochs,
            seed=self.seed,
            max_final_vocab=self.max_final_vocab,
            compute_loss=False,
        )

        # 3) Matrice des doc-vectors (moyenne des word vectors)
        X = self._texts_to_doc_matrix(train_texts)

        # 4) Encodage des labels (0/1)
        y = np.array([self.label_to_idx[str(lbl).lower()] for lbl in train_labels], dtype=int)

        # 5) Classifieur binaire (rapide et robuste)
        self.clf_ = LogisticRegression(
            penalty="l2",
            solver="lbfgs",   # adapté au binaire et multi-class, stable
            max_iter=1000,
            random_state=self.seed,
        )
        self.clf_.fit(X, y)

        # Logs "compatibles" (indicatifs)
        train_acc = float(np.mean(self.clf_.predict(X) == y))
        self.train_accs = [train_acc]
        self.train_losses = []  # non suivies ici (compute_loss=False)

        # Construit les maps du vocab (utile pour inspection)
        self._build_vocab_maps()
        return self

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        """
        Calcule P(y=0) et P(y=1) pour chaque texte via la régression logistique.

        Importance :
        - Donne des probabilités calibrées utiles pour :
          * courbes ROC/PR
          * décision avec seuil ≠ 0.5
          * interprétation "confiance" du modèle

        Paramètres
        ----------
        texts : Iterable[str]
            Reviews brutes à évaluer.

        Retour
        ------
        np.ndarray
            Matrice (n_docs x 2) : [P(negative), P(positive)] par doc.
        """
        X = self._texts_to_doc_matrix(texts)
        return self.clf_.predict_proba(X)  # colonnes alignées avec classes_[0/1]

    def predict(self, texts: Iterable[str]) -> List[str]:
        """
        Prédit le label binaire (negative/positive) pour chaque texte.

        Importance :
        - Fournit directement l'étiquette attendue par l'utilisateur final.
        - S'appuie sur la même représentation (moyenne d'embeddings), donc
          le temps d'inférence est très faible.

        Paramètres
        ----------
        texts : Iterable[str]
            Reviews brutes à étiqueter.

        Retour
        ------
        List[str]
            Liste de labels prédits ("negative" ou "positive").
        """
        X = self._texts_to_doc_matrix(texts)
        idxs = self.clf_.predict(X).tolist()
        return [self.idx_to_label[i] for i in idxs]

    def get_embeddings(self) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        Récupère la matrice des embeddings de mots et le mapping mot->index.

        Importance (pour TP/inspection) :
        - Permet d'extraire les vecteurs pour :
          * visualisation (PCA/TSNE/UMAP),
          * analogies, voisins les plus proches,
          * export/reuse (ex. initialiser un autre modèle).

        Retour
        ------
        (np.ndarray, Dict[str, int])
            - wv.vectors : np.ndarray de forme (V, emb_dim)
            - word_to_idx : dict {mot: index}
              (aligné avec wv.index_to_key et l'ordre des lignes de wv.vectors)
        """
        wv = self.w2v_.wv
        return wv.vectors, self.word_to_idx
