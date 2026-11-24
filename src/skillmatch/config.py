"""Configuration du projet : les chemins et tous les réglages du scoring.

On a mis tous les poids et les seuils au même endroit pour pouvoir les changer
facilement sans toucher au reste du code (voir docs/ANALYSE_EXIGENCES.md §5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

# Chemins
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
REFERENCE_DIR: Path = DATA_DIR / "reference"
RESPONSES_DIR: Path = DATA_DIR / "responses"
DEMO_PROFILES_PATH: Path = DATA_DIR / "demo_profiles.json"   # jeu de développement (réglages)
EVAL_DIR: Path = DATA_DIR / "eval"
TEST_PROFILES_PATH: Path = EVAL_DIR / "test_profiles.json"     # jeu de test (jamais utilisé pour régler)

# Modèle d'embeddings
# On prend un SBERT multilingue parce que les gens mélangent souvent français
# et anglais ("fine-tuning", "dashboard"...). Avec ce modèle, les deux langues
# sont dans le même espace de vecteurs.
DEFAULT_MODEL_NAME: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Bornes (tau0, tau1) pour recaler le cosinus SBERT entre 0 et 1.
# On les a mesurées sur nos données (voir notebook §4) :
#   tau0 = 75e centile du cosinus de toutes les paires phrase/compétence
#          -> c'est le "bruit de fond" entre deux textes sans rapport (0,334)
#   tau1 = 75e centile du meilleur cosinus de chaque phrase
#          -> c'est le niveau d'une vraie correspondance (0,593)
# On n'utilise pas les métiers attendus pour les calculer, donc pas de triche.
SBERT_CALIBRATION: tuple[float, float] = (0.33, 0.60)

# Pareil pour TF-IDF. Ses cosinus sont plus bas car seuls les mots
# exactement identiques comptent.
TFIDF_CALIBRATION: tuple[float, float] = (0.0, 0.35)

# Vecteurs de mots fastText (embeddings "statiques")
# Un vecteur par mot, peu importe la phrase. On s'en sert pour comparer avec
# SBERT, qui lui tient compte du contexte. Les fichiers sont créés par
# scripts/download_fasttext.py et ne sont pas mis sur Git (trop gros).
FASTTEXT_DIR: Path = DATA_DIR / "models"
FASTTEXT_VECTORS_PATH: Path = FASTTEXT_DIR / "fasttext_fr_vectors.npy"
FASTTEXT_VOCAB_PATH: Path = FASTTEXT_DIR / "fasttext_fr_vocab.txt"

# Bornes pour fastText, mesurées avec la même méthode que SBERT
# (scripts/evaluate.py) : tau0 = 0,549 et tau1 = 0,726.
# Elles sont plus hautes que pour SBERT : avec une moyenne de vecteurs de mots,
# même deux phrases sans rapport ont un cosinus assez élevé.
FASTTEXT_CALIBRATION: tuple[float, float] = (0.55, 0.73)


@dataclass(frozen=True)
class ScoringConfig:
    """Tous les paramètres du scoring. frozen=True : on ne peut pas les modifier par erreur.

    Attributes:
        semantic_weight: alpha, la part du texte libre dans le score d'une
            compétence. Le reste vient des réponses déclaratives (Likert, cases).
        explicit_weight: lambda, dans la partie déclarative, le poids des
            indices clairs (outil coché, "oui" à une question) par rapport au Likert.
        core_weight: poids d'une compétence principale d'un métier.
        secondary_weight: poids d'une compétence secondaire d'un métier.
        coverage_weight: beta, la part des compétences dans le score métier.
            Le reste, c'est l'affinité entre les envies de la personne et le poste.
        acquired_threshold: à partir de ce score, la compétence est "acquise".
        partial_threshold: à partir de ce score, elle est "partielle".
        strong_match: à partir de ce score, le métier colle "fortement".
        partial_match: à partir de ce score, le métier colle "partiellement".
        top_k: combien de métiers on recommande.
        max_strengths: combien de points forts on affiche au maximum par métier.
        aggregation: comment on combine les cosinus d'une compétence sur toutes les
            phrases : "max" (la meilleure phrase, notre choix) ou "mean" (la moyenne,
            comme dans le pseudo-code du sujet).
        segment_sentences: découper les réponses en phrases (sinon une réponse = un vecteur).
        use_calibration: recaler le cosinus entre 0 et 1 avec (tau0, tau1) (sinon cosinus brut).
        filter_polarity: enlever les phrases négatives et mettre les intentions
            ("j'aimerais apprendre...") avec les envies.

    Les quatre derniers réglages servent surtout à mesurer l'effet de chaque choix
    (ablations dans scripts/evaluate.py) ; l'application garde les valeurs par défaut.
    """

    semantic_weight: float = 0.7
    explicit_weight: float = 0.5
    core_weight: float = 2.0
    secondary_weight: float = 1.0
    coverage_weight: float = 0.8
    acquired_threshold: float = 0.60
    partial_threshold: float = 0.35
    # Seuils choisis en regardant les scores des profils de démo :
    # le bon métier est entre 0,50 et 0,76, les métiers classés 4e ou plus
    # ont une médiane de 0,20 et 90 % sont sous 0,36.
    strong_match: float = 0.60
    partial_match: float = 0.40
    top_k: int = 3
    max_strengths: int = 3
    aggregation: str = "max"
    segment_sentences: bool = True
    use_calibration: bool = True
    filter_polarity: bool = True

    def __post_init__(self) -> None:
        # On vérifie les valeurs dès le départ pour planter tout de suite
        # si la config n'a pas de sens, plutôt que d'avoir des résultats faux.
        for name in ("semantic_weight", "explicit_weight", "coverage_weight",
                     "acquired_threshold", "partial_threshold", "strong_match", "partial_match"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} doit être dans [0, 1] (reçu {value}).")
        if self.core_weight <= 0 or self.secondary_weight <= 0:
            raise ValueError("Les poids des compétences doivent être strictement positifs.")
        if self.partial_threshold > self.acquired_threshold:
            raise ValueError("partial_threshold doit être ≤ acquired_threshold.")
        if self.partial_match > self.strong_match:
            raise ValueError("partial_match doit être ≤ strong_match.")
        if self.top_k < 1:
            raise ValueError("top_k doit être ≥ 1.")
        if self.aggregation not in ("max", "mean"):
            raise ValueError("aggregation doit valoir 'max' ou 'mean'.")

    def to_dict(self) -> dict[str, float | int | str | bool]:
        return asdict(self)
