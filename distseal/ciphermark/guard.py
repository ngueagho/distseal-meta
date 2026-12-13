"""
Garde du verifieur CipherMark : limitation du nombre de verifications.

Pourquoi : le verdict tolere jusqu'a 6 bits faux sur 64, d'ou une securite
effective de 37,7 bits PAR TENTATIVE (chapitre 2 du memoire). Cette borne
n'est acceptable que si la forge ne peut pas se jouer en boucle : sans les
cles, un faussaire doit soumettre chaque candidat au verifieur. Les normes qui
admettent des tags courts (GCM a 32 ou 64 bits, NIST SP 800-38D) exigent
precisement de limiter et de surveiller ces tentatives.

Deux protections, par client :
  * un plafond de verifications par fenetre glissante (max_requests sur
    window_s secondes) ;
  * un plafond d'ECHECS par fenetre (max_failures) : un faussaire echoue
    presque toujours, un utilisateur honnete presque jamais. Au-dela, le
    client est bloque pendant lockout_s secondes.

Chaque echec est journalise, pour la surveillance du taux d'echec.

Usage :

    garde = VerificationGuard(max_requests=100, window_s=3600)
    garde.check("client-42")                 # leve RateLimitExceeded si trop
    rapport = ciphermark.verify(img, [nonce])[0]
    garde.record("client-42", rapport.verdict == Verdict.AUTHENTIC)
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict

log = logging.getLogger("ciphermark.guard")


class RateLimitExceeded(RuntimeError):
    """Le client a depasse son quota de verifications ou d'echecs."""


@dataclass
class _ClientState:
    requests: Deque[float] = field(default_factory=deque)
    failures: Deque[float] = field(default_factory=deque)
    blocked_until: float = 0.0


class VerificationGuard:
    """Limite les verifications par client, en fenetre glissante."""

    def __init__(
        self,
        max_requests: int = 100,
        window_s: float = 3600.0,
        max_failures: int = 20,
        lockout_s: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_requests <= 0 or max_failures <= 0 or window_s <= 0:
            raise ValueError("quotas et fenetre doivent etre strictement positifs")
        self.max_requests = max_requests
        self.window_s = window_s
        self.max_failures = max_failures
        self.lockout_s = lockout_s
        self._clock = clock  # injectable pour les tests
        self._clients: Dict[str, _ClientState] = defaultdict(_ClientState)

    def _purge(self, q: Deque[float], now: float) -> None:
        while q and now - q[0] > self.window_s:
            q.popleft()

    def check(self, client_id: str) -> None:
        """A appeler AVANT chaque verification. Leve RateLimitExceeded."""
        now = self._clock()
        st = self._clients[client_id]
        if now < st.blocked_until:
            raise RateLimitExceeded(
                f"client {client_id} bloque encore {st.blocked_until - now:.0f} s "
                f"(trop d'echecs de verification)")
        self._purge(st.requests, now)
        if len(st.requests) >= self.max_requests:
            raise RateLimitExceeded(
                f"client {client_id} : {self.max_requests} verifications "
                f"deja faites sur {self.window_s:.0f} s")
        st.requests.append(now)

    def record(self, client_id: str, success: bool) -> None:
        """A appeler APRES chaque verification, avec son issue."""
        if success:
            return
        now = self._clock()
        st = self._clients[client_id]
        self._purge(st.failures, now)
        st.failures.append(now)
        log.warning("verification echouee pour le client %s (%d echecs sur la fenetre)",
                    client_id, len(st.failures))
        if len(st.failures) >= self.max_failures:
            st.blocked_until = now + self.lockout_s
            log.error("client %s bloque %.0f s : %d echecs en %.0f s",
                      client_id, self.lockout_s, len(st.failures), self.window_s)

    def failure_rate(self, client_id: str) -> float:
        """Taux d'echec sur la fenetre courante (0 si aucune requete)."""
        now = self._clock()
        st = self._clients[client_id]
        self._purge(st.requests, now)
        self._purge(st.failures, now)
        return len(st.failures) / len(st.requests) if st.requests else 0.0
