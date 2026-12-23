"""Download exactly one file or one byte range and verify it before conversion."""
import hashlib
import http.client
import urllib.request

BASE = "https://huggingface.co/KittenML/kitten-tts-2/resolve/c93cb7c271baa51d9ae8204d5277988906f235a2/"
S3 = "https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/749d1c1a46eb10492095d68fbcf55691ccf137cd/"


def digest(stream, size, out=None):
    h = hashlib.sha256()
    while size:
        block = stream.read(min(1 << 20, size))
        if not block:
            raise ValueError("unexpected end of file")
        size -= len(block)
        h.update(block)
        if out:
            out.write(block)
    return h.hexdigest()


def valid(path, size, sha):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return digest(f, size) == sha


def download(name, dest, start, size, sha, partial=False):
    end = start + size - 1
    url = (S3 if name.startswith("s3gen") else BASE) + name
    print(f"Fetching {name} ({size:,} bytes)", flush=True)
    dest.seek(start)
    h = hashlib.sha256()
    for attempt in range(4):
        pos = dest.tell()
        ranged = partial or pos > start
        headers = {"Range": f"bytes={pos}-{end}"} if ranged else {}
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=45) as response:
                if ranged and (response.status != 206 or
                               not response.headers.get("Content-Range", "").startswith(f"bytes {pos}-{end}/")):
                    raise ValueError(f"{name}: server did not return the requested range")
                while pos <= end:
                    block = response.read(min(1 << 20, end-pos+1))
                    if not block:
                        raise OSError("incomplete response")
                    h.update(block)
                    dest.write(block)
                    pos += len(block)
                if response.read(1) or h.hexdigest() != sha:
                    raise ValueError(f"{name}: size or SHA-256 mismatch")
                return
        except (OSError, http.client.HTTPException):
            if attempt == 3 or dest.tell() > end:
                raise
