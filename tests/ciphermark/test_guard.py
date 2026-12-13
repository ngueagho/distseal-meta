"""Tests de la garde du verifieur (limitation des verifications)."""

from distseal.ciphermark.guard import RateLimitExceeded, VerificationGuard


class _Horloge:
    """Horloge manuelle : les tests ne dependent pas du temps reel."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _leve(fn, *a):
    try:
        fn(*a)
    except RateLimitExceeded:
        return True
    return False


def test_quota_de_requetes():
    h = _Horloge()
    g = VerificationGuard(max_requests=3, window_s=60, max_failures=100, clock=h)
    for _ in range(3):
        g.check("a")
    assert _leve(g.check, "a")          # 4e requete dans la fenetre
    assert not _leve(g.check, "b")      # un autre client n'est pas touche
    h.t = 61                            # la fenetre glisse
    assert not _leve(g.check, "a")


def test_blocage_apres_trop_d_echecs():
    h = _Horloge()
    g = VerificationGuard(max_requests=100, window_s=60, max_failures=2,
                          lockout_s=300, clock=h)
    g.check("f"); g.record("f", False)
    g.check("f"); g.record("f", False)  # 2e echec : blocage
    assert _leve(g.check, "f")
    h.t = 299
    assert _leve(g.check, "f")
    h.t = 301
    assert not _leve(g.check, "f")


def test_succes_non_comptes_et_taux_d_echec():
    h = _Horloge()
    g = VerificationGuard(max_requests=10, window_s=60, max_failures=5, clock=h)
    for ok in (True, True, False, True):
        g.check("u")
        g.record("u", ok)
    assert abs(g.failure_rate("u") - 0.25) < 1e-9
