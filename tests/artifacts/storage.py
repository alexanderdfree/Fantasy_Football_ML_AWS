"""In-memory object storage for publication, retention and maintenance tests."""

import hashlib
import io
from pathlib import Path

from botocore.exceptions import ClientError


class MemoryS3:
    def __init__(self):
        self.objects = {}
        self.metadata = {}
        self.reads, self.writes, self.deleted = [], [], []
        self.before_put = lambda key, body: None
        self.before_delete = lambda: None

    def etag(self, key):
        return hashlib.sha256(self.objects[key]).hexdigest()

    def get_object(self, Bucket, Key):
        self.reads.append(Key)
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[Key]), "ETag": self.etag(Key)}

    def head_object(self, Bucket, Key):
        obj = self.get_object(Bucket=Bucket, Key=Key)
        return {"ContentLength": len(obj["Body"].read()), "ETag": obj["ETag"]}

    def put_object(self, Bucket, Key, Body, IfMatch=None, IfNoneMatch=None, **kwargs):
        self.before_put(Key, Body)
        if (IfNoneMatch == "*" and Key in self.objects) or (
            IfMatch is not None and (Key not in self.objects or self.etag(Key) != IfMatch)
        ):
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        self.writes.append(Key)
        self.objects[Key] = bytes(Body)
        self.metadata[Key] = kwargs.get("Metadata", {})
        return {"ETag": self.etag(Key)}

    def upload_file(self, path, bucket, key, ExtraArgs=None):
        self.put_object(Bucket=bucket, Key=key, Body=Path(path).read_bytes(), **(ExtraArgs or {}))

    def download_file(self, bucket, key, path):
        Path(path).write_bytes(self.get_object(Bucket=bucket, Key=key)["Body"].read())

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        return self

    def paginate(self, Bucket, Prefix):
        yield {"Contents": [{"Key": k} for k in self.objects if k.startswith(Prefix)]}

    def delete_object(self, *, Bucket, Key, IfMatch):
        if self.etag(Key) != IfMatch:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "DeleteObject")
        del self.objects[Key]
        self.deleted.append(Key)

    def delete_objects(self, Bucket, Delete):
        self.before_delete()
        for item in Delete["Objects"]:
            self.objects.pop(item["Key"], None)
            self.deleted.append(item["Key"])
        return {}
