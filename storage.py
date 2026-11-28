"""Persistent key-value storage for the app's state.

Keys used by the app:
  config      parameters + campus profile (JSON, no secrets)
  admin       {"password_hash": ...} (JSON)
  model_meta  model status, accuracy, training rows... (JSON, small)
  model       the trained model bundle (compressed joblib bytes)

Backends
  LocalStore  - files next to app.py; used when running locally.
  RedisStore  - Upstash Redis over its REST API (stdlib only, no extra package); used when
                KV_REST_API_URL/KV_REST_API_TOKEN (Vercel Marketplace) or
                UPSTASH_REDIS_REST_URL/UPSTASH_REDIS_REST_TOKEN are set.
  ReadOnlyStore - on Vercel without Redis: reads return nothing, writes raise a clear error
                  (Vercel's file system is read-only and not persistent).
"""
import base64
import json
import os
import tempfile
import urllib.error
import urllib.request


class StorageError(Exception):
    """A storage problem the user should see (shown as a JSON error message)."""


class LocalStore:
    name = "local files"
    FILES = {
        "config": "parameters.json",
        "admin": ".admin_password.json",
        "model_meta": "faculty_model.json",
        "model": "faculty_model.pkl",
    }

    def __init__(self, directory):
        self.directory = directory

    def _path(self, key):
        return os.path.join(self.directory, self.FILES.get(key, key))

    def get(self, key):
        try:
            with open(self._path(key), "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None
        except OSError as e:
            raise StorageError(f"Could not read {self.FILES.get(key, key)}: {e}")

    def put(self, key, data):
        path = self._path(key)
        try:
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)          # atomic: never leaves a half-written file
        except OSError as e:
            raise StorageError(f"Could not save {self.FILES.get(key, key)}: {e}")

    def delete(self, key):
        try:
            os.remove(self._path(key))
        except FileNotFoundError:
            pass
        except OSError as e:
            raise StorageError(f"Could not delete {self.FILES.get(key, key)}: {e}")


class RedisStore:
    name = "Upstash Redis"

    def __init__(self, url, token, prefix="facultyfit:", timeout=20):
        self.url = url.rstrip("/")
        self.token = token
        self.prefix = prefix
        self.timeout = timeout

    def _cmd(self, *args):
        req = urllib.request.Request(
            self.url, data=json.dumps(list(args)).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read().decode("utf-8")).get("error", "")
            except Exception:
                detail = ""
            if e.code in (401, 403):
                raise StorageError("Upstash Redis rejected the credentials. Check KV_REST_API_TOKEN "
                                   "(or UPSTASH_REDIS_REST_TOKEN) in the Vercel project settings.")
            raise StorageError(f"Upstash Redis error (HTTP {e.code}){': ' + detail if detail else ''}.")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise StorageError(f"Could not reach Upstash Redis: {getattr(e, 'reason', e)}.")
        if isinstance(body, dict) and body.get("error"):
            raise StorageError(f"Upstash Redis error: {body['error']}")
        return body.get("result") if isinstance(body, dict) else None

    def get(self, key):
        value = self._cmd("GET", self.prefix + key)
        return None if value is None else base64.b64decode(value)

    def put(self, key, data):
        self._cmd("SET", self.prefix + key, base64.b64encode(data).decode("ascii"))

    def delete(self, key):
        self._cmd("DEL", self.prefix + key)


class ReadOnlyStore:
    name = "not configured"
    MESSAGE = ("Persistent storage is not set up for this Vercel deployment, so nothing can be saved "
               "(Vercel's file system is read-only). In the Vercel dashboard add Upstash Redis to the "
               "project (Storage tab > Upstash for Redis > Connect), then redeploy.")

    def get(self, key):
        return None

    def put(self, key, data):
        raise StorageError(self.MESSAGE)

    def delete(self, key):
        raise StorageError(self.MESSAGE)


def on_vercel():
    return bool(os.environ.get("VERCEL"))


def make_store(base_dir):
    url = os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL")
    token = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    if url and token:
        return RedisStore(url, token, prefix=os.environ.get("STORAGE_PREFIX", "facultyfit:"))
    if on_vercel():
        return ReadOnlyStore()
    return LocalStore(base_dir)
