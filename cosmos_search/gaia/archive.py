"""Gaia archive endpoints, login and the shared TAP handle."""

import os
import threading

from cosmos_search.net import Tap, get_client

# Each endpoint can be replaced through the environment, which is how a practice run points the release-day code
# at the local stand-in for ESA's servers (`gaia.dr4_fake serve` prints the lines to export).
TAP_URL = os.environ.get("COSMOS_GAIA_TAP_URL", "https://gea.esac.esa.int/tap-server/tap")
LOGIN_URL = os.environ.get("COSMOS_GAIA_LOGIN_URL", "https://gea.esac.esa.int/tap-server/login")
DATALINK_URL = os.environ.get("COSMOS_GAIA_DATALINK_URL", "https://gea.esac.esa.int/data-server/data")
CDN_URL = os.environ.get("COSMOS_GAIA_CDN_URL", "https://cdn.gea.esac.esa.int")
CDN_LIST_URL = os.environ.get("COSMOS_GAIA_CDN_LIST_URL", "https://gaia.eu-1.cdn77-storage.com")
# DR4 is in a bucket of its own (found 2026-12-05): the DR1-3 bucket above never lists Gaia/gdr4/, which hid the
# DR4 bulk files from the release-day checks for three days. cdn.gea.esac.esa.int serves files from both.
DR4_CDN_LIST_URL = os.environ.get("COSMOS_GAIA_DR4_CDN_LIST_URL", "https://gaia-dr4.eu-1.cdn77-storage.com")

# The archive runs at most 5 jobs per user (2026-10-14 release); keep one free for interactive use.
JOB_SLOTS = 4

_lock = threading.Lock()
_tap = None
_logged_in = False


def login(client=None, *, force=False):
    """Cookie login with GAIA_USER / GAIA_PASSWORD. Without them, stay anonymous (row limits apply)."""
    global _logged_in
    client = client or get_client()
    user, password = os.environ.get("GAIA_USER"), os.environ.get("GAIA_PASSWORD")
    with _lock:
        if (_logged_in and not force) or not (user and password):
            return _logged_in
        resp = client.post(LOGIN_URL, data={"username": user, "password": password})
        resp.raise_for_status()
        _logged_in = True
        return True


def tap():
    global _tap
    login()
    with _lock:
        if _tap is None:
            _tap = Tap(TAP_URL, job_slots=JOB_SLOTS)
        return _tap
