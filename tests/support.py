"""In-memory Redis stand-in for the commands the queue uses."""

from __future__ import annotations


class FakeRedis:
    def __init__(self):
        self.lists: dict[str, list[str]] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.sets: dict[str, set[str]] = {}
        self.kv: dict[str, str] = {}

    def pipeline(self):
        return _Pipeline(self)

    def hset(self, name, mapping=None, **kwargs):
        fields = dict(mapping or {})
        fields.update(kwargs)
        bucket = self.hashes.setdefault(name, {})
        bucket.update({str(key): str(value) for key, value in fields.items()})
        return len(fields)

    def hgetall(self, name):
        return dict(self.hashes.get(name, {}))

    def expire(self, name, seconds):
        return True

    def rpush(self, name, *values):
        bucket = self.lists.setdefault(name, [])
        bucket.extend(values)
        return len(bucket)

    def lpush(self, name, *values):
        bucket = self.lists.setdefault(name, [])
        for value in values:
            bucket.insert(0, value)
        return len(bucket)

    def lpop(self, name):
        bucket = self.lists.get(name) or []
        if not bucket:
            return None
        return bucket.pop(0)

    def lmove(self, first, second, src="LEFT", dest="RIGHT"):
        source = self.lists.get(first) or []
        if not source:
            return None
        item = source.pop(0) if src == "LEFT" else source.pop()
        target = self.lists.setdefault(second, [])
        if dest == "LEFT":
            target.insert(0, item)
        else:
            target.append(item)
        return item

    def lrem(self, name, count, value):
        bucket = self.lists.get(name) or []
        removed = 0
        kept = []
        for item in bucket:
            if item == value and (count == 0 or removed < count):
                removed += 1
                continue
            kept.append(item)
        self.lists[name] = kept
        return removed

    def lrange(self, name, start, end):
        bucket = list(self.lists.get(name) or [])
        if end == -1:
            return bucket[start:]
        return bucket[start:end + 1]

    def blpop(self, keys, timeout=0):
        if isinstance(keys, str):
            keys = [keys]
        for key in keys:
            item = self.lpop(key)
            if item is not None:
                return key, item
        return None

    def sadd(self, name, *values):
        bucket = self.sets.setdefault(name, set())
        before = len(bucket)
        bucket.update(values)
        return len(bucket) - before

    def smembers(self, name):
        return set(self.sets.get(name, set()))

    def set(self, name, value, ex=None):
        self.kv[name] = value
        return True

    def get(self, name):
        return self.kv.get(name)

    def incr(self, name):
        current = int(self.kv.get(name) or 0) + 1
        self.kv[name] = str(current)
        return current


class _Pipeline:
    def __init__(self, db: FakeRedis):
        self.db = db
        self.ops: list[tuple] = []

    def execute(self):
        results = []
        for name, args, kwargs in self.ops:
            results.append(getattr(self.db, name)(*args, **kwargs))
        self.ops.clear()
        return results

    def __getattr__(self, name):
        def caller(*args, **kwargs):
            self.ops.append((name, args, kwargs))
            return self

        return caller
