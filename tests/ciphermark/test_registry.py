"""Tests du registre de tracabilite (nonce -> parite RS)."""

from distseal.ciphermark.registry import (
    NonceReuseError,
    TraceRegistry,
)


def test_put_get_roundtrip():
    with TraceRegistry() as reg:
        pi = b"\xab" * 32
        reg.put(nonce=7, parity=pi, n_bits=256, rs_nsym=32, session="s1")
        entry = reg.get(7)
        assert entry is not None
        assert entry.parity == pi
        assert entry.n_bits == 256
        assert entry.rs_nsym == 32
        assert entry.session == "s1"
        assert reg.parity_for(7) == pi


def test_nonce_inconnu():
    with TraceRegistry() as reg:
        assert reg.get(999) is None
        try:
            reg.parity_for(999)
        except KeyError:
            pass
        else:
            raise AssertionError("parity_for aurait du lever KeyError")


def test_rejet_du_nonce_reutilise():
    """Le coeur de la discipline OTP : jamais deux fois le meme nonce."""
    with TraceRegistry() as reg:
        reg.put(nonce=1, parity=b"\x00" * 32, n_bits=256, rs_nsym=32)
        try:
            reg.put(nonce=1, parity=b"\xff" * 32, n_bits=256, rs_nsym=32)
        except NonceReuseError:
            pass
        else:
            raise AssertionError("la reutilisation de nonce aurait du lever")
        # la premiere entree n'a pas ete ecrasee
        assert reg.parity_for(1) == b"\x00" * 32


def test_overwrite_explicite():
    with TraceRegistry() as reg:
        reg.put(nonce=1, parity=b"\x00" * 32, n_bits=256, rs_nsym=32)
        reg.put(nonce=1, parity=b"\xff" * 32, n_bits=256, rs_nsym=32,
                overwrite=True)
        assert reg.parity_for(1) == b"\xff" * 32


def test_next_free_nonce():
    with TraceRegistry() as reg:
        assert reg.next_free_nonce() == 0
        reg.put(nonce=0, parity=b"\x00" * 32, n_bits=256, rs_nsym=32)
        reg.put(nonce=5, parity=b"\x00" * 32, n_bits=256, rs_nsym=32)
        assert reg.next_free_nonce() == 6


def test_len_contains_iter():
    with TraceRegistry() as reg:
        for i in range(3):
            reg.put(nonce=i, parity=bytes([i]) * 32, n_bits=256, rs_nsym=32)
        assert len(reg) == 3
        assert 1 in reg
        assert 42 not in reg
        assert [e.nonce for e in reg] == [0, 1, 2]


if __name__ == "__main__":
    test_put_get_roundtrip()
    test_nonce_inconnu()
    test_rejet_du_nonce_reutilise()
    test_overwrite_explicite()
    test_next_free_nonce()
    test_len_contains_iter()
    print("[registry] OK")


def test_put_many_atomique():
    """Un lot contenant un nonce deja vu est refuse en entier."""
    reg = TraceRegistry()
    reg.put_many([(1, b"a" * 32, 64, 32), (2, b"b" * 32, 64, 32, b"h" * 32, "u")])
    assert len(reg) == 2 and reg.h_ref_for(2) == b"h" * 32
    try:
        reg.put_many([(3, b"c" * 32, 64, 32), (2, b"d" * 32, 64, 32)])
        raise AssertionError("un nonce reutilise a ete accepte")
    except NonceReuseError:
        pass
    assert len(reg) == 2 and reg.get(3) is None


def test_parite_facultative_mode_comparaison():
    """En mode comparaison, l'entree se passe de parite et garde h_ref."""
    with TraceRegistry() as reg:
        reg.put(nonce=3, parity=None, n_bits=64, rs_nsym=0, h_ref=b"\x01" * 32)
        reg.put_many([(4, None, 64, 0, b"\x02" * 32, "alice")])
        assert reg.get(3).parity is None
        assert reg.h_ref_for(4) == b"\x02" * 32
        assert reg.user_for(4) == "alice"
        try:
            reg.parity_for(3)
        except KeyError:
            pass
        else:
            raise AssertionError("parity_for aurait du lever KeyError")


def test_migration_ancien_registre_parite_obligatoire(tmp_path=None):
    """Un registre cree avec parity NOT NULL s'ouvre et accepte parity=None."""
    import os
    import sqlite3
    import tempfile
    d = tempfile.mkdtemp()
    chemin = os.path.join(d, "ancien.db")
    c = sqlite3.connect(chemin)
    c.executescript("""
        CREATE TABLE traces (nonce INTEGER PRIMARY KEY, parity BLOB NOT NULL,
            n_bits INTEGER NOT NULL, rs_nsym INTEGER NOT NULL, h_ref BLOB,
            session TEXT, created_at TEXT NOT NULL);
        INSERT INTO traces VALUES (1, x'ab', 64, 32, NULL, 's', '2026-01-01');
    """)
    c.commit(); c.close()
    with TraceRegistry(chemin) as reg:
        assert reg.parity_for(1) == b"\xab"          # donnee conservee
        reg.put(nonce=2, parity=None, n_bits=64, rs_nsym=0, h_ref=b"\x00" * 32)
        assert len(reg) == 2
