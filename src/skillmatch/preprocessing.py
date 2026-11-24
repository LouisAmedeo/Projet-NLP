"""Nettoyage et découpage du texte avant de le donner aux modèles.

On a deux façons de faire, exprès :

* Pour SBERT, on nettoie le minimum : accents/Unicode, puces, espaces, et on
  découpe en phrases. On ne retire pas les petits mots ("ne", "pas"...) parce
  que SBERT s'en sert pour comprendre le sens ("je ne maîtrise pas...").
* Pour TF-IDF (notre comparaison "mots-clés"), on fait le nettoyage classique :
  minuscules, sans accents, sans mots vides. Comme ça la comparaison est juste.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

# Regex (compilées une seule fois)
_BULLET_RE = re.compile(r"^\s*(?:[-*•·–]|\d+[.)])\s+", re.MULTILINE)
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
# Fin de phrase : un point (ou ! ? ;) suivi d'un espace, ou un retour à la ligne.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
# Coupe les phrases du genre "..., et j'utilise..." ou "puis nous avons..." :
# ce sont deux infos différentes, donc deux preuves différentes.
# Par contre on ne coupe pas devant "et je l'ai..." ou "et j'en ai..." parce que
# la deuxième partie fait référence à la première et n'aurait plus de sens seule.
_COORDINATED_CLAUSE_RE = re.compile(
    r",?\s+(?:et|puis|mais)\s+"
    r"(?=(?:j'|je\s|nous\s|on\s|i\s))"
    r"(?!(?:j'en\b|je\s+(?:l'|les\s|la\s|le\s|lui\s|leur\s|y\s)|nous\s+(?:l'|les\s|la\s|le\s|en\s|y\s)"
    r"|on\s+(?:l'|les\s|la\s|le\s|en\s|y\s)))",
    re.IGNORECASE)
# Plan B pour les phrases trop longues : on coupe aux virgules ou à "puis".
_CLAUSE_SPLIT_RE = re.compile(r",\s+|\s+puis\s+", re.IGNORECASE)
_MIN_CLAUSE_WORDS = 4
_TOKEN_RE = re.compile(r"[a-z0-9+#]+")

# Petite liste de mots vides en français et en anglais (utilisée seulement pour TF-IDF).
STOPWORDS: frozenset[str] = frozenset("""
a ai aie ainsi alors au aucun aussi autre aux avec avoir avons ce cela ces cet cette
chaque comme comment dans de des du elle elles en encore est et etc ete etre eu fait
faire fais il ils j je jai la le les leur leurs lui ma mais me meme mes moi mon ne nos
notre nous on ou par pas plus pour qu que quel quels qui sa sans se ses si son sont
sur ta te tes toi ton tous tout tres tu un une vos votre vous y d l n s c m t qu
the and or of to in for on with a an is are was were be been my our i we it this that
""".split())  # noqa: SIM905 — liste lisible, une ligne par thème


def normalize_text(text: str) -> str:
    """Nettoyage léger pour SBERT : Unicode, apostrophes, puces et espaces en trop."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("’", "'").replace("`", "'")
    text = _BULLET_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def _chunk_long_sentence(sentence: str, max_words: int) -> list[str]:
    """Coupe une phrase trop longue en morceaux (aux virgules, à "puis"...).

    Si un morceau est trop court, on le recolle au suivant pour garder du contexte.
    """
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c and c.strip()]
    chunks: list[str] = []
    current: list[str] = []
    for clause in clauses:
        if current and len(" ".join(current + [clause]).split()) > max_words:
            chunks.append(" ".join(current))
            current = []
        current.append(clause)
    if current:
        chunks.append(" ".join(current))
    # Plan C : une phrase de 100 mots sans une seule virgule reste d'un bloc après le plan B.
    # On la coupe alors tous les `max_words` mots, plutôt que de la donner trop longue au modèle.
    final: list[str] = []
    for chunk in chunks:
        words = chunk.split()
        final.extend(" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words))
    return final


def split_sentences(text: str, min_words: int = 2, max_words: int = 40) -> list[str]:
    """Découpe un texte en phrases, et chaque phrase sert de "preuve".

    Pourquoi ? Si on encode tout un paragraphe d'un coup, le vecteur fait la
    moyenne de toutes les idées. Une réponse qui parle de SQL et de Docker
    ne ressemblerait alors vraiment ni à l'un ni à l'autre. Donc on encode
    chaque phrase à part.

    Args:
        text: le texte brut.
        min_words: on jette les bouts trop courts (genre "Oui.").
        max_words: au-dessus, on recoupe la phrase en morceaux.
    """
    normalized = normalize_text(text)
    if not normalized:
        return []
    sentences: list[str] = []
    for raw in _SENTENCE_END_RE.split(normalized):
        sentence = raw.strip(" .;")
        if not sentence:
            continue
        for clause in split_coordinated_clauses(sentence):
            parts = _chunk_long_sentence(clause, max_words) if len(clause.split()) > max_words else [clause]
            # On ignore les morceaux sans aucune lettre ni chiffre (emojis, "...", "!!!") : pas des preuves.
            sentences.extend(p for p in parts if len(p.split()) >= min_words and any(ch.isalnum() for ch in p))
    return sentences


def split_coordinated_clauses(sentence: str) -> list[str]:
    """Sépare deux parties de phrase reliées par "et/puis/mais" si chacune a son propre sujet.

    Exemple : "J'écris des requêtes SQL, et j'utilise Power BI pour les rapports"
    donne ["J'écris des requêtes SQL", "j'utilise Power BI pour les rapports"].
    On ne coupe que si chaque morceau garde au moins 4 mots.
    """
    parts = [p.strip(" ,") for p in _COORDINATED_CLAUSE_RE.split(sentence) if p and p.strip(" ,")]
    if len(parts) > 1 and all(len(p.split()) >= _MIN_CLAUSE_WORDS for p in parts):
        return parts
    return [sentence]


# =============================================================================
# Polarité des phrases : négation et intention
# =============================================================================
# Un embedding de phrase capte très bien le *thème* d'une phrase, mais mal sa
# *polarité* : « Je n'ai jamais écrit de requête SQL » reste à un cosinus de 0,45
# de la compétence « Requêtage SQL » (mesure du 17/11/2026, SBERT multilingue).
# Sans traitement, une négation deviendrait une preuve de compétence. On repère
# donc ces phrases par des règles simples et transparentes, affichées à l'utilisateur.

# Négation : « ne/n' … pas/jamais/aucun/rien », « jamais », « pas encore »,
# « aucune expérience », et l'équivalent anglais.
_NEGATION_RE = re.compile(
    r"\bn(?:e\s+|')(?:[\w'-]+\s+){0,4}?(?:pas|jamais|aucun|aucune|rien|guère)\b"
    r"|\bjamais\b|\bpas\s+encore\b|\baucune?\s+(?:expérience|notion|connaissance|idée)s?\b"
    r"|\b(?:never|not|no\s+(?:experience|knowledge)|cannot)\b|n't\b",
    re.IGNORECASE)
# Tournures qui contiennent « pas »/« not » sans être des négations de compétence.
_NEGATION_EXCEPTIONS_RE = re.compile(
    r"\b(?:non|pas)\s+(?:seulement|uniquement)\b|\bpas\s+mal\b|\bn'h[ée]site\s+pas\b"
    r"|\bnot\s+only\b|\bne\s+manque\s+(?:pas|jamais)\b",
    re.IGNORECASE)
# Intention / projet : une envie d'apprendre n'est pas une preuve de compétence,
# mais c'est une information utile sur les aspirations.
_INTENTION_RE = re.compile(
    r"\b(?:j'aimerais|j'aimerai|je voudrais|je souhaite(?:rais)?|j'ai envie|j'espère|je rêve"
    r"|je compte|j'envisage|je prévois|mon objectif est"
    r"|je veux (?:apprendre|me former|découvrir|devenir|travailler)|je vais (?:apprendre|me former))\b"
    r"|\b(?:i would like|i'd like|i want to|i plan to|i hope to|i wish|i'm planning|i am planning"
    r"|i'm going to learn|i am going to learn)\b",
    re.IGNORECASE)
# Connecteurs de contraste : « J'utilise Python, mais je n'ai jamais fait de deep learning »
# contient une affirmation ET une négation, qu'il faut séparer avant de juger.
_CONTRAST_RE = re.compile(
    r",?\s+(?:mais|cependant|par contre|en revanche|but|however|whereas)\s+|\s*;\s*", re.IGNORECASE)

Polarity = Literal["affirmation", "négation", "intention"]


def sentence_polarity(sentence: str) -> Polarity:
    """Classe une phrase : « affirmation » (preuve), « négation » ou « intention ».

    Règles volontairement simples (expressions régulières) : elles sont
    explicables à l'oral et testées unitairement ; leurs limites sont documentées.
    """
    text = normalize_text(sentence).replace("\n", " ")
    # 1. Les intentions priment : « J'aimerais ne plus faire de reporting » est une intention.
    if _INTENTION_RE.search(text):
        return "intention"
    # 2. On neutralise les fausses négations (« pas mal de SQL ») avant de chercher les vraies.
    cleaned = _NEGATION_EXCEPTIONS_RE.sub(" ", text)
    if _NEGATION_RE.search(cleaned):
        return "négation"
    return "affirmation"


def split_on_contrast(sentence: str, min_words: int = 2) -> list[str]:
    """Sépare une phrase aux connecteurs de contraste SI l'une des parties change de polarité.

    Sinon la phrase est gardée entière (elle conserve tout son contexte pour SBERT).
    """
    parts = [p.strip(" ,") for p in _CONTRAST_RE.split(sentence) if p and len(p.split()) >= min_words]
    if len(parts) > 1 and len({sentence_polarity(p) for p in parts}) > 1:
        return parts
    return [sentence]


def strip_accents(text: str) -> str:
    # "é" devient "e", etc.
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def lexical_tokens(text: str) -> list[str]:
    """Découpe en mots pour TF-IDF : minuscules, sans accents, sans mots vides."""
    tokens = _TOKEN_RE.findall(strip_accents(text.lower()))
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def lexical_normalize(text: str) -> str:
    return " ".join(lexical_tokens(text))
