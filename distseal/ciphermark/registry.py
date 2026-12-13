"""
Base de donnees de tracabilite CipherMark.

C'est le seul etat persistant du systeme. Pour chaque generation on stocke
l'entree (nonce, parite Reed-Solomon, metadonnees).

Ce qu'on NE stocke PAS, volontairement :
  * ni h        -- le verifieur le recalcule sur l'image observee, c'est ce
                   qui lie le verdict au contenu ;
  * ni Omega    -- il se reconstruit a partir des cles et du nonce.

Mise a jour : la parite ne sert plus qu'au mode historique de correction
Reed-Solomon (hamming_threshold = 0), conserve pour reproduire le resultat de
transplantation 8/8. En mode comparaison, le mode par defaut, le verifieur lit
h_ref et la parite n'est plus stockee (colonne NULL) : 32 octets de moins par
entree, soit environ 141 Go au lieu de 173 Go pour un milliard de generations.

Discipline OTP : un nonce ne doit JAMAIS servir deux fois avec la meme
s_master, sous peine de reutilisation de keystream. La table impose donc
l'unicite du nonce au niveau du schema, et `put` refuse un doublon par
defaut.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator, Optional


class NonceReuseError(RuntimeError):
    """Leve quand on tente de reutiliser un nonce deja enregistre."""


@dataclass(frozen=True)
class TraceEntry:
    nonce: int
    parity: Optional[bytes]          # None en mode comparaison (par defaut)
    n_bits: int
    rs_nsym: int
    session: Optional[str]
    created_at: str
    # Identifiant de l'utilisateur dont la cle a signe cette trace. C'est la
    # moitie publique de l'attribution : le registre dit QUI, la cle derivee
    # prouve que c'est vrai. Sans cette colonne le verifieur ne sait pas
    # quelle cle rederiver, et l'attribution reste implicite.
    user: Optional[str] = None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    nonce      INTEGER PRIMARY KEY,
    parity     BLOB,
    n_bits     INTEGER NOT NULL,
    rs_nsym    INTEGER NOT NULL,
    h_ref      BLOB,
    user       TEXT,
    session    TEXT,
    created_at TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session);
"""

# Les registres crees avant la colonne user doivent continuer a s'ouvrir :
# SQLite ne fait pas d'IF NOT EXISTS sur les colonnes, on migre a la main.
_MIGRATION_USER = "ALTER TABLE traces ADD COLUMN user TEXT"

# Les registres crees quand la parite etait obligatoire (NOT NULL) doivent
# accepter des entrees sans parite. SQLite ne sait pas retirer une contrainte :
# on reconstruit la table a l'identique, contrainte en moins, dans une
# transaction (aucune donnee n'est perdue).
_MIGRATION_PARITY = """
CREATE TABLE traces_nouvelle (
    nonce      INTEGER PRIMARY KEY,
    parity     BLOB,
    n_bits     INTEGER NOT NULL,
    rs_nsym    INTEGER NOT NULL,
    h_ref      BLOB,
    user       TEXT,
    session    TEXT,
    created_at TEXT    NOT NULL
);
INSERT INTO traces_nouvelle
    (nonce, parity, n_bits, rs_nsym, h_ref, user, session, created_at)
    SELECT nonce, parity, n_bits, rs_nsym, h_ref, user, session, created_at
    FROM traces;
DROP TABLE traces;
ALTER TABLE traces_nouvelle RENAME TO traces;
CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session);
"""


class TraceRegistry:
    """
    Registre nonce -> (h_ref, utilisateur[, parite]), adosse a SQLite (stdlib, pas de dependance).

    Usage :

        with TraceRegistry("traces.db") as reg:
            reg.put(nonce=42, parity=pi, n_bits=256, rs_nsym=32)
            entry = reg.get(42)

    Passer ":memory:" donne un registre ephemere (tests).
    """

    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        # La colonne user est arrivee apres les premieres bases : on migre
        # AVANT de creer son index, sinon l'index echoue sur l'ancien schema.
        cols = [r[1] for r in self._conn.execute("PRAGMA table_info(traces)")]
        if "user" not in cols:
            self._conn.execute(_MIGRATION_USER)
        parity_notnull = [r[3] for r in self._conn.execute("PRAGMA table_info(traces)")
                          if r[1] == "parity"]
        if parity_notnull and parity_notnull[0]:
            self._conn.commit()
            self._conn.executescript("BEGIN;" + _MIGRATION_PARITY + "COMMIT;")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_traces_user ON traces(user)")
        self._conn.commit()

    # ------------------------------------------------------------- ecriture --

    def put(
        self,
        nonce: int,
        parity: Optional[bytes],
        n_bits: int,
        rs_nsym: int,
        session: Optional[str] = None,
        overwrite: bool = False,
        h_ref: Optional[bytes] = None,
        user: Optional[str] = None,
    ) -> None:
        """
        Enregistre une entree de tracabilite. parity=None en mode comparaison.

        Leve NonceReuseError si le nonce existe deja et overwrite=False.
        C'est volontaire : un nonce reutilise casse la garantie OTP, et on
        prefere un echec bruyant a un keystream reutilise en silence.
        """
        if parity is not None and not isinstance(parity, (bytes, bytearray)):
            raise TypeError("parity doit etre bytes ou None")
        if h_ref is not None and not isinstance(h_ref, (bytes, bytearray)):
            raise TypeError("h_ref doit etre bytes")
        if nonce < 0:
            raise ValueError("nonce doit etre positif")
        parity = bytes(parity) if parity is not None else None

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            if overwrite:
                self._conn.execute(
                    "INSERT OR REPLACE INTO traces "
                    "(nonce, parity, n_bits, rs_nsym, h_ref, user, session, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (nonce, parity, n_bits, rs_nsym,
                     bytes(h_ref) if h_ref is not None else None, user, session, now),
                )
            else:
                self._conn.execute(
                    "INSERT INTO traces "
                    "(nonce, parity, n_bits, rs_nsym, h_ref, user, session, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (nonce, parity, n_bits, rs_nsym,
                     bytes(h_ref) if h_ref is not None else None, user, session, now),
                )
        except sqlite3.IntegrityError as exc:
            raise NonceReuseError(
                f"nonce {nonce} deja enregistre : reutiliser un nonce avec la "
                f"meme s_master reutilise le keystream (cf. discipline OTP)"
            ) from exc
        self._conn.commit()

    def put_many(self, entries: list, session: Optional[str] = None) -> None:
        """
        entries: tuples (nonce, parity, n_bits, rs_nsym[, h_ref[, user]]).

        Une seule transaction pour tout le lot : put() commite chaque entree,
        soit une synchronisation disque par image (~30 ecritures/s sur un
        disque portable, mesure de tests/charge/charge_registre.py). Le lot
        est atomique : un seul nonce deja vu et rien n'est enregistre.
        """
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = []
        for e in entries:
            nonce, parity, n_bits, rs_nsym = e[:4]
            h_ref = e[4] if len(e) > 4 else None
            user = e[5] if len(e) > 5 else None
            if parity is not None and not isinstance(parity, (bytes, bytearray)):
                raise TypeError("parity doit etre bytes ou None")
            if h_ref is not None and not isinstance(h_ref, (bytes, bytearray)):
                raise TypeError("h_ref doit etre bytes")
            if nonce < 0:
                raise ValueError("nonce doit etre positif")
            rows.append((nonce, bytes(parity) if parity is not None else None,
                         n_bits, rs_nsym,
                         bytes(h_ref) if h_ref is not None else None,
                         user, session, now))
        try:
            with self._conn:
                self._conn.executemany(
                    "INSERT INTO traces "
                    "(nonce, parity, n_bits, rs_nsym, h_ref, user, session, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
        except sqlite3.IntegrityError as exc:
            raise NonceReuseError(
                "un nonce du lot est deja enregistre : lot entier refuse "
                "(reutiliser un nonce reutilise le keystream)"
            ) from exc

    # ------------------------------------------------------------- lecture ---

    def get(self, nonce: int) -> Optional[TraceEntry]:
        row = self._conn.execute(
            "SELECT * FROM traces WHERE nonce = ?", (nonce,)
        ).fetchone()
        if row is None:
            return None
        return TraceEntry(
            nonce=row["nonce"],
            parity=bytes(row["parity"]) if row["parity"] is not None else None,
            n_bits=row["n_bits"],
            rs_nsym=row["rs_nsym"],
            session=row["session"],
            created_at=row["created_at"],
            user=row["user"],
        )

    def parity_for(self, nonce: int) -> bytes:
        """Raccourci verifieur. Leve KeyError si le nonce est inconnu."""
        entry = self.get(nonce)
        if entry is None:
            raise KeyError(f"nonce {nonce} absent du registre")
        if entry.parity is None:
            raise KeyError(
                f"nonce {nonce} enregistre sans parite : entree creee en mode "
                "comparaison (hamming_threshold > 0), verifier avec h_ref_for")
        return entry.parity

    def h_ref_for(self, nonce: int) -> bytes:
        """Hash de reference associe a un nonce.

        Utilise par la verification en distance de Hamming : le verifieur
        compare PHash(image observee) a ce hash au lieu de le reconstruire par
        correction Reed-Solomon. Stocker h_ref est ce qui permet au verifieur
        de CONSULTER reellement le contenu -- la correction, elle, retrouvait
        la reference quelle que soit l'image presentee.
        """
        row = self._conn.execute(
            "SELECT h_ref FROM traces WHERE nonce = ?", (nonce,)
        ).fetchone()
        if row is None:
            raise KeyError(f"nonce {nonce} absent du registre")
        if row["h_ref"] is None:
            raise KeyError(
                f"nonce {nonce} enregistre sans h_ref : entree creee par une "
                "version anterieure, ou embed() lance sans hamming_threshold"
            )
        return bytes(row["h_ref"])

    def user_for(self, nonce: int) -> Optional[str]:
        """Identifiant enregistre pour ce nonce -- la cle a rederiver."""
        entry = self.get(nonce)
        if entry is None:
            raise KeyError(f"nonce {nonce} absent du registre")
        return entry.user

    def next_free_nonce(self) -> int:
        """Plus grand nonce enregistre + 1 (0 si la table est vide)."""
        row = self._conn.execute("SELECT MAX(nonce) AS m FROM traces").fetchone()
        return 0 if row["m"] is None else int(row["m"]) + 1

    def sessions(self) -> list:
        rows = self._conn.execute(
            "SELECT DISTINCT session FROM traces WHERE session IS NOT NULL"
        ).fetchall()
        return [r["session"] for r in rows]

    # ------------------------------------------------------------- dunder ----

    def __contains__(self, nonce: int) -> bool:
        return self.get(nonce) is not None

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS n FROM traces").fetchone()
        return int(row["n"])

    def __iter__(self) -> Iterator[TraceEntry]:
        for row in self._conn.execute("SELECT nonce FROM traces ORDER BY nonce"):
            entry = self.get(row["nonce"])
            if entry is not None:
                yield entry

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TraceRegistry":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
