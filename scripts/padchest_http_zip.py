# Helpers to read members of remote PadChest zips with HTTP Range requests.
#
# PRIVACY: the download base link is read at run time from a private file and is NEVER printed, logged
# or written anywhere. All network errors are re-raised as RuntimeError(<exception type>) so that no
# URL can appear in a message or traceback.
import struct
import time
import zlib
from urllib.parse import urlsplit, urlunsplit

import os
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kadwrap.paths import P  # noqa: E402

# # location of the private link file only (configs/paths.yaml); its content is never printed
DEFAULT_BASE_FILE = P["padchest_private_link_file"]
UA = "kad-repro-range-client/1.0"


class NetError(RuntimeError):
    pass


def load_base(path=DEFAULT_BASE_FILE):
    with open(path, "r", encoding="utf-8") as fh:
        base = fh.read().strip()
    if not base:
        raise ValueError("private base file is empty")
    return base


def describe_base(base):
    # # structure only (booleans), never the link itself
    p = urlsplit(base)
    return {"scheme": p.scheme, "has_userinfo": "@" in p.netloc, "has_query": bool(p.query),
            "path_ends_with_slash": p.path.endswith("/")}


def zip_url(base, n):
    p = urlsplit(base)
    path = p.path if p.path.endswith("/") else p.path + "/"
    return urlunsplit((p.scheme, p.netloc, f"{path}{n}.zip", p.query, ""))


class RangeClient:
    # # one requests.Session = one connection; a pause after every request to be gentle with the server
    def __init__(self, base, pause_s=0.5, timeout=60, retries=3):
        self.base = base
        self.pause_s = pause_s
        self.timeout = timeout
        self.retries = retries
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.n_requests = 0
        self.bytes_in = 0

    def _call(self, method, n, headers=None, max_body=None):
        # # streams the response; the body is read ONLY for status 206 (a 200 answer to a range request
        # # would be the whole multi-GB zip, so it is closed without reading). Returns (status, headers, body).
        last = None
        for attempt in range(self.retries):
            try:
                with self.s.request(method, zip_url(self.base, n), headers=headers or {}, timeout=self.timeout,
                                    allow_redirects=True, stream=True) as r:
                    self.n_requests += 1
                    status, hdrs = r.status_code, requests.structures.CaseInsensitiveDict(r.headers)
                    body = b""
                    if method == "GET" and status == 206:
                        chunks = []
                        got = 0
                        for chunk in r.iter_content(1 << 20):
                            chunks.append(chunk)
                            got += len(chunk)
                            if max_body is not None and got > max_body:
                                raise NetError("range response larger than requested")
                        body = b"".join(chunks)
                        self.bytes_in += len(body)
                time.sleep(self.pause_s)
                if status in (429, 500, 502, 503, 504):
                    last = f"HTTP {status}"
                    time.sleep(2 ** attempt * 2)
                    continue
                return status, hdrs, body
            except requests.RequestException as err:
                last = type(err).__name__
                time.sleep(2 ** attempt * 2)
        raise NetError(f"request failed after {self.retries} attempts ({last})")

    def head(self, n):
        status, h, _ = self._call("HEAD", n)
        return {"status": status, "content_length": int(h.get("Content-Length", -1)),
                "accept_ranges": h.get("Accept-Ranges")}

    def get_range(self, n, start, end_inclusive):
        status, h, body = self._call("GET", n, {"Range": f"bytes={start}-{end_inclusive}"},
                                     max_body=end_inclusive - start + 1)
        if status != 206:
            raise NetError(f"range request returned HTTP {status}")
        return body, h.get("Content-Range", "")

    def get_suffix(self, n, nbytes):
        status, h, body = self._call("GET", n, {"Range": f"bytes=-{nbytes}"}, max_body=nbytes)
        return status, body, h.get("Content-Range", "")


def content_range_total(cr):
    # # "bytes 100-199/12345" -> 12345
    try:
        return int(cr.rsplit("/", 1)[1])
    except (IndexError, ValueError):
        return None


def parse_eocd(tail, tail_start, total_size, client=None, n=None):
    # # returns dict(entries, cd_size, cd_offset, zip64)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("end of central directory not found in the tail")
    (_sig, _disk, _cd_disk, _n_disk, n_total, cd_size, cd_off, _clen) = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    zip64 = n_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF
    if zip64:
        j = tail.rfind(b"PK\x06\x07", 0, i)
        if j < 0:
            raise ValueError("ZIP64 locator not found")
        (_sig, _disk, z64_off, _ndisks) = struct.unpack("<IIQI", tail[j:j + 20])
        rel = z64_off - tail_start
        if 0 <= rel and rel + 56 <= len(tail):
            rec = tail[rel:rel + 56]
        else:
            rec, _ = client.get_range(n, z64_off, z64_off + 55)
        (sig, _size, _vm, _vn, _d, _dcd, _ndisk, n_total, cd_size, cd_off) = struct.unpack("<IQHHIIQQQQ", rec)
        if sig != 0x06064B50:
            raise ValueError("bad ZIP64 end of central directory record")
    return {"entries": n_total, "cd_size": cd_size, "cd_offset": cd_off, "zip64": zip64}


def parse_central_directory(cd):
    # # yields dicts: name, method, crc, csize, usize, offset, flags
    pos = 0
    out = []
    while pos + 46 <= len(cd) and cd[pos:pos + 4] == b"PK\x01\x02":
        (_sig, _vm, _vn, flags, method, _t, _d, crc, csize, usize, nlen, xlen, clen, _ds, _ia, _ea,
         off) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[pos:pos + 46])
        name = cd[pos + 46:pos + 46 + nlen].decode("utf-8" if flags & 0x800 else "cp437")
        extra = cd[pos + 46 + nlen:pos + 46 + nlen + xlen]
        # # ZIP64 extended information extra field (0x0001)
        k = 0
        while k + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[k:k + 4])
            if hid == 0x0001:
                vals = extra[k + 4:k + 4 + hlen]
                q = 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[q:q + 8])[0]; q += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[q:q + 8])[0]; q += 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", vals[q:q + 8])[0]; q += 8
            k += 4 + hlen
        out.append({"name": name, "method": method, "crc": crc, "csize": csize, "usize": usize,
                    "offset": off, "flags": flags, "cd_extra_len": xlen})
        pos += 46 + nlen + xlen + clen
    return out


def read_central_directory(client, n, tail_bytes=1 << 20):
    # # EOCD + central directory of remote zip n, by range requests only
    status, tail, cr = client.get_suffix(n, tail_bytes)
    if status != 206:
        raise NetError(f"suffix range returned HTTP {status}")
    total = content_range_total(cr)
    tail_start = total - len(tail)
    eocd = parse_eocd(tail, tail_start, total, client, n)
    start, size = eocd["cd_offset"], eocd["cd_size"]
    if start >= tail_start:
        cd = tail[start - tail_start:start - tail_start + size]
    else:
        cd, _ = client.get_range(n, start, start + size - 1)
    entries = parse_central_directory(cd)
    return {"total_size": total, "eocd": eocd, "entries": entries}


def fetch_member(client, n, e, slack=1024):
    # # one range request for local header + data (+ a second one if the local extra field is longer)
    want = 30 + len(e["name"].encode("utf-8")) + e["cd_extra_len"] + e["csize"] + slack
    blob, _ = client.get_range(n, e["offset"], e["offset"] + want - 1)
    sig, _v, _f, method, _t, _d, _crc, _cs, _us, nlen, xlen = struct.unpack("<IHHHHHIIIHH", blob[:30])
    if sig != 0x04034B50:
        raise ValueError("bad local file header")
    data_start = 30 + nlen + xlen
    data = blob[data_start:data_start + e["csize"]]
    if len(data) < e["csize"]:
        more, _ = client.get_range(n, e["offset"] + len(blob), e["offset"] + data_start + e["csize"] - 1)
        data = (blob + more)[data_start:data_start + e["csize"]]
    if e["method"] == 0:
        raw = data
    elif e["method"] == 8:
        raw = zlib.decompress(data, -15)
    else:
        raise ValueError(f"unsupported compression method {e['method']}")
    crc_ok = (zlib.crc32(raw) & 0xFFFFFFFF) == e["crc"] and len(raw) == e["usize"]
    return raw, crc_ok
